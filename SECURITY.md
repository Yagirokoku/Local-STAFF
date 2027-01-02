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
  `Get-ChildItem -File 'Local-STAFF-0.1.6-windows-x64*.zip' | Get-FileHash -Algorithm SHA256`.
* Use an ordinary Windows account and a private, writable folder on a local drive.
  Keep Windows, WebView2, your graphics driver and antivirus updated.
  Do not run from a shared writable directory or grant exceptions to blocked files.
  If a file fails verification, stop and obtain a fresh copy from the publisher.
* The local web interface listens on loopback. Browser requests are restricted
  by host, origin and framing checks. They do not authenticate local programs.
  Use a trusted computer. Do not expose local services through a proxy.
  Enable recording and debugging tools only with appropriate permission.

## Privacy policy

Local STAFF runs speech recognition, voice matching and translation on the
computer. It does not send conversation audio, transcripts, translations or
voice profiles to a cloud service. In normal use these stay in session memory.
**Stop** ends the session and clears the conversation and learned voices.
Settings, dictionary entries, hardware information and downloaded models can
persist on disk. The operating system can manage memory, caches and crash
reports separately. Avoid entering personal data in dictionary entries.

No account or analytics service is required. The network requests described
below are for setup and downloads. The embedded browser and system components
are subject to their vendors' policies. Operators are responsible for informing
participants and complying with local rules for microphone use.

### Download providers

Depending on the files requested, the network providers' privacy terms can apply.
See [Python](https://www.python.org/privacy/), [PyPI](https://policies.python.org/pypi.org/Privacy-Notice/),
[GitHub](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement),
[Microsoft](https://privacy.microsoft.com/privacystatement),
[Hugging Face](https://huggingface.co/privacy), [ModelScope](https://modelscope.cn/),
[Handy](https://handy.computer/privacy), [Huawei Cloud](https://www.huaweicloud.com/intl/en-us/declaration/sa_prp.html)
and [Alibaba Cloud](https://www.alibabacloud.com/help/en/legal/latest/alibaba-cloud-privacy-policy).
The application does not need to send recorded speech to any of these sites.

## Uninstall

1. Press **Stop** and quit Local STAFF. If a tray icon remains, choose its exit command.
2. If you want to keep a custom dictionary, save a copy first. Remove the
   extracted application folder, including its settings, models, private
   Python installation and WebView2 profile. Delete the downloaded ZIP and
   any shortcuts you created if you no longer need them.
3. After closing all copies, remove the optional hardware cache
   `%LOCALAPPDATA%\Local STAFF\hw.json` and any leftover application browser
   profiles under `%LOCALAPPDATA%\localstaff-app` if present. Multiple copies
   can share these locations. Do not remove your normal browser profile.
4. Leave shared Windows components, including Microsoft Edge WebView2, Visual
   C++ runtimes and graphics drivers, in place. Other applications can use them.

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
* Model sources include Hugging Face, ModelScope (.cn and .ai), Handy and
  GitHub. TinyASR and TinyLID use Telegram Messenger’s Hugging Face repository
  and a pinned copy from dkaraush/tinyasr on GitHub. Both paths must pass the
  checks in the release catalog.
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
