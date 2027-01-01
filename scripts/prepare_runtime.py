"""First run only. Install pip for the private Windows interpreter without using system Python."""
from pathlib import Path
import subprocess
import sys
import tempfile

from app import downloader, packages, model_trust

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "runtime/python"

def install(stage):
    pin = model_trust.read_catalog(packages.CATALOG, model_trust.WHEELS_SHA256)[packages.PIP]
    wheel = packages.fetch(ROOT, stage, pin, downloader.Progress("getpip"), packages.sources(pin))
    sys.path.insert(0, str(wheel))
    from pip._internal.cli.main import main
    rc = main(["--isolated", "install", "--disable-pip-version-check", "--no-index",
               "--no-deps", "--no-cache-dir", "--no-compile", "--no-warn-script-location",
               "--force-reinstall", str(wheel)])
    if rc:
        raise RuntimeError(f"pip install returned {rc}")

if __name__ == "__main__":
    if not (PY / "python.exe").samefile(sys.executable):
        raise SystemExit("Use the bundled Python")
    site = PY / "Lib/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    if not (site / "pip/__main__.py").is_file():
        with tempfile.TemporaryDirectory(dir=PY.parent) as tmp:
            install(Path(tmp))
    subprocess.run([sys.executable, "-B", "-X", "utf8=1", "-m", "pip", "--version"], check=True)
    import app.bootstrap  # Verify the embedded interpreter can resolve the project root.
