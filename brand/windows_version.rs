//! Shared version resource for the two Local STAFF native Rust targets.
//! Keep the product version independent of the crate's implementation version.
use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "windows" {
        return;
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let version_path = root.join("VERSION");
    println!("cargo:rerun-if-changed={}", version_path.display());
    println!("cargo:rerun-if-changed=../windows_version.rs");
    let raw = fs::read_to_string(version_path).expect("Read VERSION");
    let version = raw.trim();
    let nums: Vec<_> = version.split('.').collect();
    assert!(
        nums.len() == 3
            && nums
                .iter()
                .all(|n| n.parse::<u16>().is_ok_and(|i| i.to_string() == *n)),
        "VERSION must be MAJOR.MINOR.PATCH with 16-bit numbers"
    );
    let numeric = nums.join(",");
    let (name, description, kind) = match env!("CARGO_PKG_NAME") {
        "staff-audio" => ("_staff_audio.pyd", "Audio engine", 2),
        "staff-download" => ("staff-download.exe", "Download helper", 1),
        _ => panic!("Unexpected native target"),
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let rc = format!(
        r#"
1 VERSIONINFO
 FILEVERSION {numeric},0
 PRODUCTVERSION {numeric},0
 FILEOS 0x40004
 FILETYPE {kind}
BEGIN
 BLOCK "StringFileInfo"
 BEGIN
  BLOCK "040904b0"
  BEGIN
   VALUE "FileDescription", "Local STAFF {description}\0"
   VALUE "ProductName", "Local STAFF\0"
   VALUE "OriginalFilename", "{name}\0"
   VALUE "FileVersion", "{version}.0\0"
   VALUE "ProductVersion", "{version}\0"
   VALUE "LegalCopyright", "Copyright 2026-2027 Yagirokoku\0"
  END
 END
 BLOCK "VarFileInfo"
 BEGIN
  VALUE "Translation", 0x409, 1200
 END
END
"#
    );
    fs::write(out.join("version.rc"), rc).expect("Write version.rc");
    let (program, args, object): (_, &[&str], _) =
        match env::var("CARGO_CFG_TARGET_ENV").unwrap().as_str() {
            "gnu" => (
                "windres",
                &["-O", "coff", "-i", "version.rc", "-o", "version.o"],
                "version.o",
            ),
            "msvc" => (
                "rc.exe",
                &["/nologo", "/foversion.res", "version.rc"],
                "version.res",
            ),
            _ => panic!("Unsupported Windows toolchain"),
        };
    let status = Command::new(program)
        .current_dir(&out)
        .args(args)
        .status()
        .expect("Install the Windows resource compiler for this toolchain");
    assert!(status.success(), "Compiling version.rc failed");
    println!("cargo:rustc-link-arg={}", out.join(object).display());
}
