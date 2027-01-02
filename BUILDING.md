# Build Local STAFF 0.1.5 on Windows x64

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
* The [TinyASR source](brand/audio-core/vendor/tinyasr) ships with the Rust
  audio extension. See the [local changes](brand/audio-core/vendor/tinyasr/CHANGES.md).
  Cargo builds this copy with the extension. No speech model is needed to compile it.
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
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_tinyasr.py
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_tiny_download.py
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_hybrid_native.py
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_hybrid_prefix.py
& .\runtime\python\python.exe -B -X utf8 scripts/tests/test_inline_id.py
```

The speech tests use synthetic token timings and recognizer outputs. Build
the Rust extension first to exercise its [alignment checks](docs/ENGINE.md#what-runs-in-rust).

## Windows build and code signing

The [Windows workflow](.github/workflows/windows.yml) uses GitHub-hosted
runners. Select **Run workflow** on `main` with signing unchecked for a build
check. It also runs on changes to the workflow, native build sources, version
or release checker on `main`. The build tests the installer, model integrity,
TinyASR and first-turn language selection without model weights or microphone
input. It checks the three native version resources
with `-RequireMetadata` and records their SHA-256 digests in the run summary.
The hash of an unsigned native file will change when it is signed.

The optional signing job is disabled by default. It covers only the launcher.
Keep it disabled unless the maintainer has an authorized signing account
and has verified the controls below against the [code signing policy](SIGNING.md).

1. Link the exact GitHub repository to the GitHub.com trusted build system
   in SignPath. Restrict signing to this repository and reviewed commits on
   `main`. Set the [launcher configuration](.github/signpath/launcher.xml),
   a submitter without approval rights and a separate human approver.
   Require MFA. Verify that the certificate matches the publisher check in the workflow.
2. In GitHub, protect the `signpath` environment for `main` and require
   approval before job access. Store the submitter token as the environment
   secret `SIGNPATH_API_TOKEN`. Set the environment variables
   `SIGNPATH_ORGANIZATION_ID`, `SIGNPATH_PROJECT_SLUG`, `SIGNPATH_POLICY_SLUG`
   and `SIGNPATH_ARTIFACT_SLUG` to the corresponding values. Never paste
   credentials into source, issue reports or workflow inputs.
3. Only then set the repository variable `SIGNPATH_ENABLED` to `true`.
   Request signing explicitly from the workflow on `main`. Inspect the
   trusted build and approve each request separately in SignPath.
   The signing job uses a fresh Windows runner with read-only GitHub access.
   It does not check out or execute project code.
4. Check the returned launcher and timestamp. No release or tag is created.
   Signing the launcher alone does not pass the full `-RequireSignature`
   check for all three native files. Do not label a partial build as fully
   signed. Keep the signing job limited to the launcher.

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
