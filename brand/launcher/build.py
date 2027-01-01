"""Build the launcher with Zig 0.14.1 on Windows x64. See BUILDING.md."""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = ROOT / "tmp"
VERSION = (ROOT / "VERSION").read_text("ascii").strip()
if (not re.fullmatch(r"(?:0|[1-9]\d{0,4})(?:\.(?:0|[1-9]\d{0,4})){2}", VERSION)
        or any(int(n) > 65535 for n in VERSION.split("."))):
    raise ValueError("VERSION must be MAJOR.MINOR.PATCH with 16-bit numbers")
if f'const PAGE_VER = "{VERSION}";' not in (ROOT / "app/web/index.html").read_text("utf8"):
    raise ValueError("Update PAGE_VER to match VERSION before building")
WIN_VERSION = VERSION.replace(".", ",") + ",0"
ZIG = shutil.which("zig") or TMP / "launcher-tools/ziglang/zig.exe"


def sdk(stage):
    # Only developer builds need the SDK. Keep the original signed x64 loader in the release.
    version = "1.0.4402.50"
    src = TMP / "webview2" / version / "WebView2.h"
    loader = ROOT / "app/native/WebView2Loader.dll"
    if not src.exists() or not loader.exists():
        url = f"https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/{version}/microsoft.web.webview2.{version}.nupkg"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != "ce932a5fc2e49a050839434eec3d31f8ff0b7cb8e2ffcc79cb541b256f4b1f2b":
            raise ValueError("Unexpected WebView2 SDK")
        with zipfile.ZipFile(io.BytesIO(data)) as package:
            header = package.read("build/native/include/WebView2.h")
            dll = package.read("runtimes/win-x64/native/WebView2Loader.dll")
            for path, data in ((src, header), (loader, dll)):
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
    if hashlib.sha256(src.read_bytes()).hexdigest() != "048394849ecbb20f1c60f1f6adfe08d0b78bf9ab17d22193f8876d911db2b17d":
        raise ValueError("Unexpected WebView2 header")
    if hashlib.sha256(loader.read_bytes()).hexdigest() != "aab9cedc175f7c4173a864e4d8b5708ccde7a2bd5fd07ea7365e85944e6aaff3":
        raise ValueError("Unexpected WebView2 loader")
    shutil.copyfile(src, stage / "WebView2.h")
    # MinGW lacks the Windows SDK's EventToken.h.
    (stage / "EventToken.h").write_text("typedef struct EventRegistrationToken { INT64 value; } EventRegistrationToken;\n")


def header(title):
    manifest = json.loads((ROOT / "manifest.json").read_text("utf8"))
    py = next(x for x in manifest["artifacts"] if x["id"] == "python")
    version = py["version"]
    if not re.fullmatch(r"3\.\d+\.\d+", version) or not re.fullmatch(r"[a-f0-9]{64}", py["sha256"]):
        raise ValueError("Expected a pinned embedded Python archive")
    tag = "python" + "".join(version.split(".")[:2])
    archive = f"python-{version}-embed-amd64.zip"
    rows = []
    for url in py["mirrors"]:
        u = urlsplit(url)
        if u.scheme != "https" or not u.hostname or not u.path.endswith("/" + archive):
            raise ValueError(url)
        rows.append("    {L%s, L%s}," % (json.dumps(u.hostname), json.dumps(u.path)))
    return f'''static const wchar_t product[] = L"{title}";
static const wchar_t pythonTag[] = L"{tag}";
static const wchar_t pack[] = L"pack\\\\{archive}";
static const char paths[] = "{tag}.zip\\r\\n.\\r\\nLib\\\\site-packages\\r\\n..\\\\..\\r\\nimport site\\r\\n";
static const unsigned char expected[] = {{{", ".join(map(str, bytes.fromhex(py["sha256"])))}}};
struct Mirror {{ const wchar_t *host, *path; }};
static const Mirror mirrors[] = {{
{chr(10).join(rows)}
}};
'''


def build(title, dest, logo, stage):
    exe = title + ".exe"
    (stage / "edition.h").write_text(header(title), encoding="ascii")
    shutil.copyfile(logo, stage / "logo.ico")
    (stage / "edition.rc").write_text(f'''
101 ICON "logo.ico"
1 24 "app.manifest"
1 VERSIONINFO
 FILEVERSION {WIN_VERSION}
 PRODUCTVERSION {WIN_VERSION}
 FILEOS 0x40004
 FILETYPE 1
BEGIN
 BLOCK "StringFileInfo"
 BEGIN
  BLOCK "040904b0"
  BEGIN
   VALUE "FileDescription", "{title} Launcher"
   VALUE "ProductName", "{title}"
   VALUE "OriginalFilename", "{exe}"
   VALUE "FileVersion", "{VERSION}.0"
   VALUE "ProductVersion", "{VERSION}"
   VALUE "LegalCopyright", "Copyright 2026-2027 Yagirokoku"
  END
 END
 BLOCK "VarFileInfo"
 BEGIN
  VALUE "Translation", 0x409, 1200
 END
END
''', encoding="ascii")
    subprocess.run([ZIG, "rc", "/fo", "edition.res", "edition.rc"], cwd=stage, check=True)
    subprocess.run([ZIG, "c++", "-target", "x86_64-windows-gnu", "-std=c++17", "-Os", "-s",
                    "-municode", "-Wl,--subsystem,windows", "-nostdlib++", "-fno-exceptions", "-fno-rtti",
                    "-Wall", "-Wextra", "-fms-extensions", "-I.", HERE / "launcher.cpp", "edition.res",
                    "-lwinhttp", "-lbcrypt", "-luser32", "-lshell32", "-lgdi32", "-lole32", "-luuid", "-o", exe],
                   cwd=stage, check=True)
    data = (stage / exe).read_bytes()
    pe = int.from_bytes(data[60:64], "little")
    if data[pe:pe+4] != b"PE\0\0" or data[pe+92:pe+94] != b"\x02\0":
        raise RuntimeError("Expected a Windows GUI binary")
    (stage / exe).replace(dest / exe)
    print(dest / exe)


if __name__ == "__main__":
    TMP.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        stage = Path(d)
        sdk(stage)
        resource = (HERE / "app.manifest").read_text("utf8")
        (stage / "app.manifest").write_text(resource.replace("@VERSION@", VERSION + ".0"), "utf8")
        build("Local STAFF", ROOT, ROOT / "app/web/img/logos/logo.ico", stage)
