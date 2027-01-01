//! Private, single-transfer bridge. Only the installer publishes verified files.
use prism_engine::{ConflictPolicy, DownloadRequest, Engine, EngineConfig, ResumeKind, ResumeState, Url};
use std::{env, fs, io::{self, Read, Write}, path::{Path, PathBuf}, process::ExitCode,
          sync::atomic::{AtomicBool, Ordering}, time::{Duration, Instant}};

static STOP: AtomicBool = AtomicBool::new(false);

fn suffix(p: &Path, s: &str) -> PathBuf {
    let mut name = p.as_os_str().to_owned();
    name.push(s);
    name.into()
}

fn persist(path: &Path, mut state: ResumeState) -> io::Result<()> {
    if !state.resumable {return Ok(())}
    // The original source will issue a fresh signed redirect on the next run.
    state.final_url = None;
    let tmp = suffix(path, ".new");
    let mut f = fs::File::create(&tmp)?;
    f.write_all(state.to_json().as_bytes())?;
    f.sync_all()?;
    drop(f);
    fs::rename(tmp, path)
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> ExitCode {
    match download().await {
        Ok(code) => ExitCode::from(code),
        Err(_) => ExitCode::from(1),
    }
}

async fn download() -> Result<u8, Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let url = Url::parse(&args.next().ok_or("source")?)?;
    let path = PathBuf::from(args.next().ok_or("stage")?);
    let size = args.next().ok_or("size")?.parse::<u64>()?;
    let connections = args.next().ok_or("connections")?.parse::<u8>()?.clamp(1, 8);
    if !prism_engine::staff_url(&url, false)
        || !path.is_absolute() || !path.to_string_lossy().ends_with(".prism") || size == 0 {
        return Ok(2)
    }
    let part = suffix(&path, ".prismpart");
    let meta = suffix(&path, ".json");
    let resume = fs::read_to_string(&meta).ok()
        .and_then(|json| ResumeState::from_json(&json).ok())
        .filter(|r| r.kind == ResumeKind::Http && r.resumable && r.validate().is_ok()
            && r.part_path == part && r.final_path == path && r.url == url
            && r.final_url.is_none() && r.total_size == Some(size)
            && part.is_file() && !part.is_symlink() && r.media.is_none());
    if part.is_symlink() || path.is_symlink() || suffix(&meta, ".new").is_symlink() {
        return Ok(2)
    }
    let mut req = DownloadRequest::new(url, path.parent().ok_or("parent")?);
    req.destination.file_name = Some(path.file_name().ok_or("filename")?.to_string_lossy().into());
    req.destination.conflict = ConflictPolicy::Overwrite;
    req.connections = connections;
    req.expect_file = true;
    let engine = Engine::new(EngineConfig {
        max_connections_cap: connections,
        initial_connections: connections.min(4),
        default_connections: connections,
        connect_timeout: Duration::from_secs(10),
        read_timeout: Duration::from_secs(20),
        max_retries: 2,
        ..Default::default()
    });
    // A stop command or a closed pipe (installer exited) both request a durable pause.
    std::thread::spawn(|| {
        let _ = io::stdin().read(&mut [0u8;1]);
        STOP.store(true, Ordering::Relaxed);
    });
    let job = engine.start(req, resume, vec![]);
    let mut saved = Instant::now();
    let mut active = Instant::now();
    let mut last = 0;
    while !job.is_finished() {
        let p = job.snapshot();
        if p.downloaded != last {
            active = Instant::now();
            last = p.downloaded;
        }
        if p.total.is_some_and(|n| n != size) || p.downloaded > size {
            job.cancel(true);
            let _ = job.wait().await;
            return Ok(3)
        }
        let stopped = STOP.load(Ordering::Relaxed);
        if stopped || active.elapsed().as_secs() > 45 {
            if let Some(state) = job.pause().await { persist(&meta, state)?; }
            return Ok(if stopped { 4 } else { 5 });
        }
        let _ = writeln!(io::stdout(), "{} {}", p.downloaded, p.active_connections);
        if saved.elapsed().as_secs() >= 2 && p.resumable {
            if let Some(state) = job.checkpoint().await { persist(&meta, state)?; }
            saved = Instant::now();
        }
        tokio::select! {
            _ = job.wait() => break,
            _ = tokio::time::sleep(Duration::from_millis(180)) => {}
        }
    }
    match job.wait().await {
        Ok(done) if done.path == path && done.size == size => Ok(0),
        _ => {
            if let Some(state) = job.checkpoint().await { persist(&meta, state)?; }
            Ok(1)
        }
    }
}
