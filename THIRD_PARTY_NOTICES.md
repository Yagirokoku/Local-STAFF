# Third-party notices

The [Apache license](LICENSE) applies to the original Local STAFF code. It does
not replace any third-party terms. Keep this file, [NOTICE](NOTICE), the
license directories and the font credits with the application. Names and logos
belong to their respective owners. A source link identifies a component and
does not imply endorsement.

## Shipped with the app

| Component | Origin and included terms |
| --- | --- |
| Microsoft WebView2Loader.dll, x64 | [WebView2 SDK 1.0.4402.50](https://www.nuget.org/packages/Microsoft.Web.WebView2/1.0.4402.50), [license](licenses/webview2/LICENSE.txt) and [notices](licenses/webview2/NOTICE.txt). The browser runtime on the computer is a separate Microsoft product. |
| Audio processing extension | The local Rust extension uses the [listed Rust crates, standard library and MinGW-w64 runtime](licenses/audio-core/NOTICE.txt). |
| CPU speech recognition | The Rust extension includes a modified copy of [TinyASR](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31) with decoder scores exposed to Local STAFF. See [credits and changes](docs/licenses/tinyasr_NOTICE.txt) and [Apache 2.0](docs/licenses/APACHE-2.0.txt). |
| Download helper | [Prism Engine 1.4.2](https://github.com/FortoGraphy/prism-download-manager/tree/79916ec5301fed888f890aac2273a8762827da86), [MIT](licenses/prism/LICENSE.txt), [Rust and native dependencies](licenses/prism/NOTICE.txt). Local changes restrict download origins and redirects and disable referrer forwarding. The app supplies a separate command-line interface. |
| Rust standard library | Both Rust components use the [standard library and its dependencies](licenses/runtime/Rust-standard-library.txt). |
| Windows launcher | Built with Zig 0.14.1 and the bundled Windows toolchain. See [Zig](licenses/runtime/Zig.txt) and [MinGW-w64](licenses/runtime/MinGW-w64.txt). |
| Interface fonts | [Google Fonts](https://github.com/google/fonts), [family-specific credits and SIL Open Font License 1.1](app/web/fonts/OFL.txt). |
| Diagnostic speech | A synthetic English sentence in app/speech-check.wav checks the speech engine locally. Created with the default US English formant voice of [eSpeak NG](https://github.com/espeak-ng/espeak-ng) at 162 words per minute. No synthesizer, voice files or customer recordings are distributed. |

## Downloaded during setup or model selection

The application retrieves the selected upstream components. The [manifest](manifest.json)
and [package catalog](app/win-wheels.json) pin the downloads. A clean release
does not contain neural network weights, a Python installation, a GPU driver or a
Visual C++ installer. Review the applicable terms before downloading. Do not
redistribute an installed directory as if it were a clean release.

* [Model credits](docs/licenses/README.md) identify the model sources,
  revisions, conversions and terms including CC BY 4.0 for TitaNet.
* [Package index](licenses/packages/INDEX.md), [archive identities](licenses/packages/archives.json)
  and [full texts](licenses/packages/TEXTS.txt) cover embedded Python 3.13.5,
  the pinned Python packages and the notices shipped inside the runtime archives.
  A package's primary license may differ from the terms of a library it loads.
* [transcribe.cpp](licenses/transcribe-cpp/README.md) includes separate notices for
  ggml, miniz and Silero VAD. See also the package index for the available versions.
* [llama.cpp b12413](https://github.com/ggml-org/llama.cpp/tree/b12413)
  uses [MIT](docs/licenses/MIT-llama.cpp.txt). See [vendored components](licenses/runtime/llama-vendors.txt)
  and the LLVM OpenMP text in the package index for both runtime builds.
* [Microsoft Visual C++ 2015–2022 x64 Runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  uses [Microsoft terms](licenses/runtime/Microsoft-VC-Runtime.txt), transcribed from
  the English license in the signed 14.44.35211.0 installer. Review the installer
  terms in the applicable language. The app does not grant redistribution rights.
* [DirectML 1.15.4](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4)
  in ONNX Runtime uses [Microsoft terms](licenses/runtime/DirectML.txt) and
  [additional notices](licenses/runtime/DirectML-ThirdPartyNotices.txt).
  The ONNX Runtime packages include their own MIT text and third-party notices.
* NVIDIA [CUDA 12.4](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html),
  cuBLAS and CUDA runtime have [separate vendor terms](licenses/runtime/NVIDIA-CUDA-12.4.1.txt).
  NVIDIA cuDNN and cuFFT package terms are included in the package index.
  Check the requirements of the GPU vendor and the installed driver.
* [PortAudio](licenses/runtime/PortAudio.txt), [libffi](licenses/runtime/libffi.txt)
  and [Mozilla Public License 2.0](licenses/runtime/MPL-2.0.txt) supplement the
  package notices. The soundfile wheel includes [libsndfile](https://github.com/libsndfile/libsndfile)
  and other audio libraries. The package texts include its LGPL 2.1 terms and
  license notes identifying the sources of the codecs. For the exact upstream
  releases see [SoundFile](https://pypi.org/project/soundfile/0.14.0/),
  [certifi](https://pypi.org/project/certifi/2026.10.23/) and
  [tqdm](https://pypi.org/project/tqdm/4.70.1/).
* The [FlatBuffers 25.12.19 license](https://github.com/google/flatbuffers/blob/v25.12.19/LICENSE)
  is supplied from its upstream tag because the Python wheel includes a license
  label without the full text.

The index records the origin of the license texts. It is not a grant of rights
to redistribute the downloaded software, models, voices, training data or trademarks.
