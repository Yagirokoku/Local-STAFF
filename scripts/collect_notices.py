"""Inventory pinned dependencies without installing, importing or running any archive.

From the development checkout use
    python -B scripts/collect_notices.py --pins <verified-archive-directory> --write
Omit --write to compare an existing notice bundle with the original archives.
Publisher-supplied texts outside archives are described in THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import email
import hashlib
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "licenses/packages"
LEGAL = re.compile(r"(^|/)(licen[cs]e|copying|thirdparty|notice|author|copyright|ofl|legal|unlicense|eula)", re.I)
LIMIT = 10 * 1024 * 1024


def pins():
    packages = json.loads((ROOT / "app/win-wheels.json").read_bytes())
    for key, spec in packages.items():
        yield "package", spec["url"], spec
    for art in json.loads((ROOT / "manifest.json").read_bytes())["artifacts"]:
        if art["id"] in {"python", "vc_redist", "llama_vulkan"}:
            yield art["id"], art["mirrors"][0], art
        elif art["id"] == "llama_cuda":
            for part in art["files"]:
                yield art["id"], part["mirrors"][0], part


def canonical(data):
    text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if "\0" in text or not text.strip():
        raise ValueError("Missing plain license text")
    # Preserve all words, punctuation and notices. Normalize layout only.
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n") + "\n"


def contents(path):
    if path.suffix == ".exe":
        return
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as source:
            for f in source:
                if f.isfile() and f.size <= LIMIT and (LEGAL.search(f.name) or f.name.count("/") == 1
                                                       and f.name.endswith("/PKG-INFO")):
                    yield f.name, source.extractfile(f).read()
        return
    with zipfile.ZipFile(path) as source:
        for f in source.infolist():
            name = f.filename
            if f.is_dir() or name.endswith((".py", ".pyc", ".pyi")):
                continue
            if LEGAL.search(name) or name.endswith(".dist-info/METADATA") and name.count("/") == 1:
                if f.file_size > LIMIT:
                    raise ValueError(f"Oversized notice in {path.name}")
                yield name, source.read(f)


def records(folder):
    seen = set()
    for kind, url, pin in pins():
        name = Path(urlsplit(url).path).name
        path = folder / name
        if name in seen or not path.is_file() or path.stat().st_size != pin["size"]:
            raise ValueError(f"Missing, duplicate or truncated archive {name}")
        seen.add(name)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
                raise ValueError(f"Invalid archive {name}")
        meta, files = None, {}
        for n, data in contents(path):
            if n.endswith(("/METADATA", "/PKG-INFO")):
                meta = email.message_from_bytes(data)
            else:
                files[n] = canonical(data)
        if kind == "package":
            if not meta or not meta.get("Name") or not meta.get("Version"):
                raise ValueError(f"Package metadata missing from {name}")
            title = f"{meta['Name']} {meta['Version']}"
            term = meta.get("License-Expression") or meta.get("License") or ""
            if len(term) > 145 or "\n" in term or not term:
                term = "See included terms"
            if title == "flatbuffers 25.12.19" and not files:
                # Its wheel supplies only a metadata label. The text at this tag matches LICENSE.
                key = "https://github.com/google/flatbuffers/blob/v25.12.19/LICENSE"
                files[key] = canonical((ROOT / "docs/licenses/APACHE-2.0.txt").read_bytes())
            if not files:
                raise ValueError(f"No legal text for {title}")
        else:
            title, term = name, "See THIRD_PARTY_NOTICES.md"
            if name.startswith("python-") and "LICENSE.txt" not in files:
                raise ValueError("Missing PSF terms")
            if name.startswith("llama-") and "LICENSE-LLVM-OpenMP" not in files:
                raise ValueError("Missing OpenMP terms")
        yield name, {"name": title, "kind": kind, "source": url, "sha256": pin["sha256"],
                     "size": pin["size"], "metadata": term, "files": files}


def bundle(folder):
    archive = dict(sorted(records(folder), key=lambda pair: pair[0].lower()))
    groups = defaultdict(list)
    for name, entry in archive.items():
        for filename, text in entry["files"].items():
            groups[text].append((name, filename))
    outputs = {}
    blocks = ["Upstream license texts and notices from the pinned distributions.",
              "Identical texts are printed once. See INDEX.md for the archive names.", ""]
    for n, (text, refs) in enumerate(groups.items(), 1):
        label = f"L{n:03d}"
        blocks.extend(["=" * 74, f"[{label}]"])
        for name, filename in refs:
            blocks.append(f"{name} / {filename}")
            archive[name]["files"][filename] = label
        blocks.extend(["", text])
    outputs["TEXTS.txt"] = "\n".join(blocks)
    lines = ["# Dependency inventory", "",
             "This list describes downloads. The installation profile decides which ones are used.",
             "Package labels are metadata, not the terms of every embedded library. Find each ID",
             "in [TEXTS.txt](TEXTS.txt). Source URLs, filenames, SHA-256 and notice paths are in",
             "[the archive index](archives.json). See [additional terms](../../THIRD_PARTY_NOTICES.md)",
             "for vendor licenses, unofficial conversions and companion components.", "",
             "| Distribution | Package license label | Text IDs |", "| --- | --- | --- |"]
    for x in archive.values():
        label = x["metadata"].replace("|", r"\|")
        refs = ", ".join(sorted(set(x["files"].values()))) or "Vendor terms"
        lines.append(f"| {x['name']} | {label} | {refs} |")
    outputs["INDEX.md"] = "\n".join(lines) + "\n"
    outputs["archives.json"] = json.dumps(archive, ensure_ascii=False, indent=2) + "\n"
    print(f"{len(archive)} verified archives, {sum(len(a['files']) for a in archive.values())} "
          f"notice references, {len(groups)} distinct texts")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    files = bundle(args.pins)
    if args.write:
        DEST.mkdir(parents=True, exist_ok=True)
    for filename, text in files.items():
        path = DEST / filename
        if args.write:
            path.write_bytes(text.encode("utf8"))
        if not path.is_file() or path.read_bytes() != text.encode("utf8"):
            raise SystemExit(f"Outdated dependency notices in {filename}")


if __name__ == "__main__":
    main()
