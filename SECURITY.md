# Security and downloads

Use the latest reviewed version. For private reports use GitHub's **Security**
tab and **Report a vulnerability** when enabled. Otherwise ask the maintainer
for a private contact channel without posting sensitive details. Include the
app version, Windows version, failed component name and reproducible steps.
Leave out voice samples, conversations, keys, user names and unredacted logs.

## Before opening the app

* Start with a trusted release of the **whole folder**. A signature on the EXE
  alone does not cover the Python modules, web assets or external catalogs.
  A checksum stored next to a compromised archive can also be replaced.
  Verify the publisher and compare hashes against an independently trusted
  release record. For example, in PowerShell run
  `Get-ChildItem -File 'Local-STAFF-0.1.0-windows-x64*.zip' | Get-FileHash -Algorithm SHA256`.
* Use an ordinary Windows account and a private, writable folder on a local drive.
  Keep Windows, WebView2, your graphics driver and antivirus updated.
  Do not run from a shared writable directory or grant exceptions to blocked files.
  If a file fails verification, stop and obtain a fresh copy from the publisher.
* The local web interface listens on loopback. Browser requests are restricted
  by host, origin and framing checks. They do not authenticate local programs.
  Use a trusted computer. Do not expose local services through a proxy.
  Enable recording and debugging tools only with appropriate permission.

## Network activity

The launcher can download Python before the model selection window appears.
It verifies the Python archive against a compiled SHA-256. The embedded
interpreter then installs the pinned pip wheel. The model selection window
shows model developers and the publishers of converted files. Selecting
**Download** requests the selected components. New weights are optional in
model settings. A download may resume, retry, switch hosts or use an
already available offline copy. Source sites can redirect to their file CDNs.
Network providers can see request metadata, including IP address and file path.

* Python and packages come from python.org, files.pythonhosted.org,
  GitHub and the listed Huawei Cloud and Aliyun mirrors.
* Native inference engines come from GitHub releases. The optional Visual C++
  runtime comes from Microsoft. Review its separate installer.
* Model sources are Hugging Face, ModelScope (.cn and .ai) and Handy.
  Consult [model origins](docs/licenses/README.md), [manifest.json](manifest.json)
  and [win-wheels.json](app/win-wheels.json) for exact files and pins.
* The model installer accepts only listed downloads. Prism and the built-in
  downloader share the origin policy. A complete file must match both its
  pinned size and SHA-256 before installation, including offline files.

## Model loading

Released model and package catalogs are pinned in the program. The fast
inventory is only a preliminary check. Before a selected model is used, its
files, including ONNX companion data, must match the full expected digest.
The process can reuse checks for unchanged files. Unknown alternatives in
the models folder do not become selected because of their file extension.
Use settings to redownload a rejected file. Restore the whole release if
the catalog itself fails verification.

GGUF and ONNX files are data consumed by native code. Correct hashes prove
a byte match, not the safety of the upstream model, its behavior, its training
data or the runtime that loads it. The app does not sandbox inference or
protect against other programs controlling the user account. Do not add
untrusted weights, Python packages, native libraries or remote endpoints.

Maintainers should independently review each release, upstream changes and
license terms, examine untrusted artifacts only in an isolated environment,
and regenerate pins only from verified files. Consult the upstream
[llama.cpp security policy](https://github.com/ggml-org/llama.cpp/security/policy)
and [ONNX Runtime security notes](https://onnxruntime.ai/docs/).
