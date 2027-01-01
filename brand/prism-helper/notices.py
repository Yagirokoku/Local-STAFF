"""Collect upstream license texts for the pinned Cargo dependency tree before shipping."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tmp/prism-src"
DIST = ROOT / "licenses/prism"
DIST.mkdir(parents=True, exist_ok=True)
license_bytes = subprocess.check_output(
    ["git", "-C", str(ENGINE), "show", "79916ec5301fed888f890aac2273a8762827da86:LICENSE"])
if hashlib.sha256(license_bytes).hexdigest() != "25a36f52335b77308ed7ed587d1b70e074e1757d997686ef6eb936952c5da956":
    raise ValueError("Unexpected Prism license")
DIST.joinpath("LICENSE.txt").write_bytes(license_bytes)
packages = json.loads(subprocess.check_output([
    "cargo", "metadata", "--format-version", "1", "--locked",
    "--filter-platform", "x86_64-pc-windows-gnu"], cwd=Path(__file__).parent))["packages"]
dirs = {p["name"]: Path(p["manifest_path"]).parent for p in packages}
groups = defaultdict(list)
for pkg in packages:
    name = pkg["name"]
    if name in ("staff-download", "prism-engine"):
        continue
    root = Path(pkg["manifest_path"]).parent
    if name == "lazy-regex-proc_macros":
        root = dirs["lazy-regex"]
    if name == "defmt-parser":
        root = dirs["defmt"]
    texts = [p.read_text("utf-8-sig").strip() for p in sorted(root.iterdir())
             if p.is_file() and p.name.lower().startswith(("licen", "copying", "notice", "unlicense"))]
    if name == "suppaftp":
        revision = "64baf7faef22eec8e90b78462ef548833bfb7ce8"
        if json.loads((root / ".cargo_vcs_info.json").read_text("utf8"))["git"]["sha1"] != revision:
            raise ValueError("Review the updated suppaftp license")
        url = f"https://raw.githubusercontent.com/veeso/suppaftp/{revision}/LICENSE-MIT"
        with urllib.request.urlopen(url, timeout=20) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != "4e883a0c89656afe3aaa559b3d4096a8aaa7534f00937f1c0054e231b2928078":
            raise ValueError("Unexpected suppaftp license")
        texts.append(raw.decode().strip())
    if name == "aws-lc-sys":
        texts.append((root / "aws-lc/third_party/fiat/LICENSE").read_text("utf8").strip())
    if not texts:
        raise ValueError(name)
    for text in texts:
        groups[text].append(f'{name} {pkg["version"]} ({pkg["license"]})')
dev = ROOT / "tmp/prbuild"
for text_path, title in [(dev / "w64devkit/COPYING.MinGW-w64-runtime.txt", "MinGW-w64 runtime"),
                         (dev / "rust/share/doc/rust/licenses/MIT.txt", "Rust standard library")]:
    text = text_path.read_text("utf8")
    if title == "Rust standard library":
        text = text.replace("Copyright (c) <year> <copyright holders>",
                            "Copyright The Rust Project Developers (https://thanks.rust-lang.org)")
    groups[text].append(title)
out = ["staff-download | Prism Engine 1.4.2 | upstream dependencies and notices"]
for text, names in groups.items():
    out.extend(["\n" + "-" * 70, "\n".join(names), "", text])
(DIST / "NOTICE.txt").write_text("\n".join(out) + "\n", encoding="utf8", newline="\n")
