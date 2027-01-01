# Build Local STAFF 0.1.0 on Windows x64

Use a new, short, writable local path and a standard account. Keep your
development checkout separate from any installed copy. Run the commands in
PowerShell from the top of the source tree. Stop at any error.

## Prerequisites

* Git, Python 3.13 x64 and Zig 0.14.1 on PATH.
* Rust 1.100.1 with a native `x86_64-pc-windows-gnu` host, Cargo, CMake,
  Ninja and Perl. Confirm the host using `rustc -vV`. The Rust MSVC host
  is not the build used for the download helper.
* Extract the x64 w64devkit 2.12.1 distribution into
  `tmp/prbuild/w64devkit`, including its bin directory and runtime notices.
  Add its bin directory to this PowerShell session's PATH.
* Obtain an unmodified Git checkout of
  [Prism Download Manager](https://github.com/FortoGraphy/prism-download-manager)
  in `tmp/prism-src`. The build exports the exact commit below into
  `tmp/prism-pinned` and applies the application's redirect policy there.
  Do not use unreviewed code from a different branch.
* Allow downloads from the upstream SDK, crates registry and the runtime
  sources listed in [SECURITY.md](SECURITY.md). An offline build needs a
  populated Cargo cache, the original SDK header and DLL, and verified local
  copies of the Python, pip and NumPy files under `pack/`.

## Steps

Verify the upstream commit. Build the launcher, which checks the NuGet
package, WebView2 header and original signed loader by SHA-256.

```powershell
git -C tmp/prism-src cat-file -e "79916ec5301fed888f890aac2273a8762827da86^{commit}"
python -B -X utf8 brand/launcher/build.py
```

Build the downloader first. It also prepares the GNU support library for
the audio extension. Prepare the embedded Python and its pinned NumPy wheel.
Wait for the launcher to exit successfully before proceeding.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File brand/prism-helper/build.ps1
& '.\Local STAFF.exe' --prepare | Out-Null
if ($LASTEXITCODE) { throw "Runtime setup failed" }
& .\runtime\python\python.exe -B -X utf8 scripts/build_numpy.py
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File brand/audio-core/build.ps1
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File scripts/check_windows_release.ps1 -ReleaseDir .
```

The locally built EXE, PYD and helper are unsigned until signed by the
publisher. A warning about these signatures is expected for developer builds.
The original Microsoft DLL must pass its signature check. Never sign that DLL
with your own certificate. Review PowerShell files and follow local execution
policy. Do not turn off Windows protections.

Run **Local STAFF.exe** normally and install the selected components. The
embedded Python can then run the following checks without using a GPU or
opening a microphone.

```powershell
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_model_trust.py
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_model_download.py
```

## Updating dependencies

The application pins source URLs, expected file sizes and hashes. Changes to
`manifest.json` or `app/win-wheels.json` require review and an update of the
corresponding canonical JSON digest in `app/model_trust.py`. Review the GGUF
shape table against the verified translator before updating a model, recheck
the firmware and driver requirements, and regenerate legal notices. Never
refresh trusted hashes automatically after a verification failure.

Publishers should build clean packages from tracked files and verified
artifacts only. Never zip a used checkout. Exclude runtime, user settings,
models other than their license files, recordings, logs, build output and Git
metadata. Verify clean setup and restart in a new folder. Sign and timestamp
the three original native artifacts before packaging a signed build.
