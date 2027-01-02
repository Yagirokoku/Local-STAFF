"""Collect dependency notices from the locked, target-specific Cargo graph."""
import json
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--format-version", "1", "--manifest-path", str(here / "Cargo.toml"),
    "--locked", "--offline", "--filter-platform", sys.argv[1]]))
groups = {}


def add(name, text):
    terms = "\n".join(line.rstrip() for line in text.strip().splitlines())
    groups.setdefault(terms, []).append(name)


for package in sorted(metadata["packages"], key=lambda p: p["name"]):
    if not package["source"]:
        continue
    where = Path(package["manifest_path"]).parent
    name = package["name"] + " " + package["version"]
    path = where / "LICENSE-MIT"
    if not path.exists():
        path = where / "LICENSE"
    add(name, path.read_text(encoding="utf8"))
    if "Unicode" in package["license"]:
        add(name, (where / "LICENSE-UNICODE").read_text(encoding="utf8"))

add("TinyASR by dkaraush (Telegram), modified to expose decoder scores. "
    "https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31",
    (here / "vendor/tinyasr/LICENSE").read_text(encoding="utf8"))
portable = root / "tmp" / "prbuild"
if sys.argv[1].endswith("-gnu"):
    runtime = portable / "w64devkit" / "COPYING.MinGW-w64-runtime.txt"
    add("MinGW-w64 runtime", runtime.read_text(encoding="utf8"))
out = root / "licenses" / "audio-core" / "NOTICE.txt"
out.parent.mkdir(parents=True, exist_ok=True)
header = "Third-party software used to build _staff_audio.pyd\n"
header += "Rust standard library, Copyright The Rust Project Developers\n"
header += "https://github.com/rust-lang/rust/blob/master/LICENSE-MIT\n"
body = ["\n\n" + ", ".join(names) + "\n\n" + text for text, names in groups.items()]
out.write_text(header + "".join(body) + "\n", encoding="utf8", newline="\n")
