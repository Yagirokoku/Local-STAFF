"""The embedded CPython 3.13 x64 package set. No live index resolution."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from . import model_trust
from pathlib import Path
import sys
import threading

from . import downloader as dl
from .bootmsg import plain

CATALOG = Path(__file__).with_name("win-wheels.json")
PIP = "pip==26.3.1"
# Only srt ships as source. Install its build tools first, also from checked files.
BUILD = ("packaging==26.4", "setuptools==84.2.1", "wheel==0.48.0")
RUNTIME = (
    "annotated-doc==0.0.7", "annotated-types==0.8.0", "cffi==2.1.1", "colorama==0.4.6",
    "flatbuffers==25.12.19", "mpmath==1.3.0", "opentelemetry-api==1.45.2", "protobuf==7.36.2",
    "pycparser==3.12", "pydantic-core==2.50.4", "sympy==1.14.0", "tqdm==4.70.1",
)
PYPI = "https://files.pythonhosted.org"
MIRRORS = ("https://repo.huaweicloud.com/repository/pypi", "https://mirrors.aliyun.com/pypi")

def sources(pin):
    url = pin["url"]
    if url.startswith(PYPI + "/packages/"):
        return [url, *(host + url[len(PYPI):] for host in MIRRORS)]
    return [url, *pin.get("mirrors", [])]

def fetch(root, cache, pin, prog, urls):
    url, size, digest = pin["url"], pin["size"], pin["sha256"]
    dst = cache / url.rsplit("/", 1)[-1]
    if (not dst.is_symlink() and dst.is_file()
            and dl.verify(dst, size, digest, None, None)[0]):
        return dst
    ok, why = dl.download(urls, dst, size=size, sha256=digest, progress=prog,
                          pack_dir=root / "pack")
    if not ok:
        raise OSError(f"{dst.name}: {plain(why)}")
    return dst

def keys_from(requirements):
    lines = requirements.read_text("utf8").splitlines()
    keys = [line.strip() if " @ " in line else line.split("#", 1)[0].strip() for line in lines]
    return [k for k in keys if k]

def prepare(root, requirements, progress, base, *, no_deps):
    if sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32 or sys.platform != "win32":
        raise ValueError("Expected the bundled Python 3.13 x64")
    catalog = model_trust.read_catalog(CATALOG, model_trust.WHEELS_SHA256)
    keys = keys_from(requirements)
    if not keys or any(k not in catalog for k in keys):
        raise ValueError("No verified package for this version")
    groups = [keys] if no_deps else [BUILD, [*keys, *RUNTIME]]
    pins = {key: catalog[key] for group in groups for key in group}
    cache = root / "runtime/.tmp/prism-wheels"
    cache.mkdir(parents=True, exist_ok=True)
    sizes = {k: 0 for k in pins}
    paths = {}
    lock = threading.Lock()
    preferred = None

    def get(key):
        nonlocal preferred
        if progress.stopped():
            raise OSError("stopped")
        pin = pins[key]
        urls = sources(pin)
        with lock:
            # Once a CDN has failed, avoid repeating its timeout for every wheel.
            urls.sort(key=lambda u: dl.host_of(u) != preferred)

        def report(_, done, total, msg, url):
            nonlocal preferred
            with lock:
                if done is not None:
                    sizes[key] = min(done, pin["size"])
                    if url in urls and pin["url"].startswith(PYPI + "/"):
                        preferred = dl.host_of(url)
                progress.update(base + sum(sizes.values()), None, msg, url)

        sub = dl.Progress(progress.art_id, report, progress.stop)
        path = fetch(root, cache, pin, sub, urls)
        with lock:
            sizes[key] = pin["size"]
            paths[key] = path
            progress.update(base + sum(sizes.values()), None, key.split(" @ ")[0])

    # One segmented transfer OR up to four small transfers. Never 4 x 8 lanes.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, [k for k in pins if pins[k]["size"] < dl.prism.MIN_SIZE]))
    for key, pin in pins.items():
        if pin["size"] >= dl.prism.MIN_SIZE:
            get(key)

    batches = []
    for i, group in enumerate(groups):
        batch = cache / f"{requirements.stem}-{i}.txt"
        rows = [f'{paths[k].resolve().as_uri()} --hash=sha256:{pins[k]["sha256"]}' for k in group]
        batch.write_text("\n".join(rows) + "\n", encoding="utf8")
        batches.append(batch)
    return batches, list(paths.values())
