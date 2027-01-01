"""Export the pinned engine into tmp and restrict its HTTP client before cargo build."""
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app import downloader

REV = "79916ec5301fed888f890aac2273a8762827da86"
SOURCE = ROOT / "tmp/prism-src"
OUT = ROOT / "tmp/prism-pinned"
ENGINE = OUT / "crates/prism-engine/src"


def prepare():
    # Never edit the developer's checkout or rely on uncommitted upstream files.
    data = subprocess.check_output(["git", "-C", str(SOURCE), "archive", "--format=zip",
                                    REV, "Cargo.toml", "crates/prism-engine"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(OUT)
    workspace = OUT / "Cargo.toml"
    text = re.sub(r"(?ms)^members = \[.*?\]", 'members = ["crates/prism-engine"]',
                  workspace.read_text("utf8"), count=1)
    workspace.write_text(text, "utf8")

    # The exposed function also guards initial URLs in the CLI. One allowlist
    # for the sequential path and the native engine, including resumed requests.
    policy = (Path(__file__).parent / "policy.rs.in").read_text("utf8")
    for key, values in [("SOURCES", downloader._SOURCES), ("CDNS", downloader._CDNS),
                        ("SUFFIXES", downloader._CDN_SUFFIXES)]:
        policy = policy.replace(f"@{key}@", json.dumps(sorted(values)))
    with (ENGINE / "lib.rs").open("a", encoding="utf8") as lib:
        lib.write("\n" + policy + "\n")
    client = ENGINE / "http/client.rs"
    text = client.read_text("utf8")
    original = ".redirect(Policy::limited(MAX_REDIRECTS))"
    if text.count(original) != 1:
        raise RuntimeError("Review redirect handling in the pinned Prism engine")
    text = text.replace(original, """
        .referer(false)
        .redirect(Policy::custom(|a| {
            let next = a.url();
            if a.previous().len() >= MAX_REDIRECTS
                || !crate::staff_url(next, true)
                || !a.previous().first().is_some_and(|first| {
                    first.scheme() == next.scheme()
                    && (first.scheme() != "http" || first.origin() == next.origin())
                }) {
                return a.error("download redirect blocked");
            }
            a.follow()
        }))""")
    client.write_text(text, "utf8")


if __name__ == "__main__":
    prepare()
