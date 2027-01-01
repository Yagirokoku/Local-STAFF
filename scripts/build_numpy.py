"""Fetch one catalogued wheel for a developer build in the embedded interpreter."""
from pathlib import Path
import subprocess
import sys
from app import model_trust, packages, downloader

root = Path(__file__).resolve().parents[1]
if not (root / "runtime/python/python.exe").samefile(sys.executable):
    raise SystemExit("Expected the embedded interpreter")
pin = model_trust.read_catalog(packages.CATALOG, model_trust.WHEELS_SHA256)["numpy==2.5.4"]
cache = root / "runtime/.tmp/prism-wheels"
cache.mkdir(parents=True, exist_ok=True)
wheel = packages.fetch(root, cache, pin, downloader.Progress("numpy"), packages.sources(pin))
subprocess.run([sys.executable, "-B", "-m", "pip", "--isolated", "install", "--no-index",
                "--no-cache-dir", "--disable-pip-version-check", "--no-deps", str(wheel)], check=True)
