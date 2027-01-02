"""Required language packs are verified before and after extraction, including during setup."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app import bootstrap, dl, downloader, model_trust, model_download


def pin(data):
    return dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())


def check(root):
    manifest = model_trust.manifest(ROOT)
    downloads = model_download.ModelDownloads(root, None, None, manifest=manifest)
    group = downloads.rows["asr_tiny"]
    model_download._validate(root, group)
    sources = model_trust.provider(group)
    assert set(sources["hosts"]) == {"huggingface.co", "api.github.com"}
    assert downloads.start("asr_tiny", [{"id": "asr_tiny", "exists": False}], cpu=False) == 404
    for row in group["files"]:
        if row.get("copy"):
            continue
        assert len(row["gzip"]) == len(row["url"]) == 2
        assert all(downloader.allowed_url(u) for u in row["url"])
    plain = b"verified weights" * 200
    original = gzip.compress(plain, mtime=1)
    alternate = gzip.compress(plain, mtime=2)
    pack = root / "pack"
    pack.mkdir()
    dest = root / "models" / "asr-tinyasr" / "example.tzf"
    src = pack / (dest.name + ".gz")
    meta = dict(path=dest.relative_to(root).as_posix(), url=group["files"][0]["url"],
                gzip=[pin(original), pin(alternate)], **pin(plain))
    art = dict(id="asr_tiny", files=[meta])

    def install():
        report = dl.Report()
        report.total_bytes = len(original)
        return dl.install_files(art, root, report)[0]

    with patch.object(dl, "pack_dir", return_value=pack), patch.object(
            downloader, "_open", side_effect=AssertionError("network used")):
        src.write_bytes(alternate)
        assert install() and dest.read_bytes() == plain
        src.unlink()
        assert install()  # previously installed file is verified and reused
        for bad in (b"broken", gzip.compress(plain + b"extra"), gzip.compress(plain[:-1]),
                    gzip.compress(b"X" * len(plain)), gzip.compress(plain)[:-1]):
            dest.write_bytes(b"previous")
            src.write_bytes(bad)
            meta["gzip"] = [pin(bad), pin(bad)]
            assert not install()
            assert dest.read_bytes() == b"previous"
            assert list(dest.parent.iterdir()) == [dest]
        meta["gzip"] = [pin(original), pin(alternate)]
        with patch.object(dl.gzip, "open", side_effect=AssertionError("unverified data opened")):
            assert not install()
        assert dest.read_bytes() == b"previous"
        src.write_bytes(original)
        stopped = downloader.Progress("asr_tiny", stop={"stop": True})
        assert not dl._install_gzip(meta, root, dest, stopped, 0)[0]
        assert dest.read_bytes() == b"previous"

        # Exercise the installer itself, including upgrading an older install.
        test_row = dict(group, files=[meta], size=len(original),
                        expect=[dict(path=meta["path"], **pin(plain))])
        with patch.object(bootstrap, "ROOT", root):
            for profile in ("cpu", "standard"):
                dest.write_bytes(b"previous")
                setup = bootstrap.State({"artifacts": [test_row]})
                setup.profile = profile
                setup.refresh()
                assert setup.missing_for_launch() == ["asr_tiny"]
                assert [r["id"] for r in setup.need_rows()] == ["asr_tiny"]
                assert setup.start_download(["asr_tiny"])
                setup.worker.join(10)
                assert setup.phase == "ready" and dest.read_bytes() == plain
                assert not setup.missing_for_launch() and not setup.need_rows()
                assert setup.rep.done_bytes == setup.rep.total_bytes == len(original)


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        # Match bootstrap.ROOT and server.ROOT even when Windows supplies
        # an 8.3 TEMP path. Containment checks compare resolved paths.
        check(Path(work).resolve(strict=True))
    print("TinyASR mirror pins, rejection, cancellation and atomic installation OK")
