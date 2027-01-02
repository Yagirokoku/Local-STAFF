# How Local STAFF translates a conversation

[Quick start for staff](../README.md) · [System requirements](#recommended-system-requirements) · [Budget graphics cards](#budget-graphics-cards) · [Model sources and licenses](licenses/README.md) · [Build for Windows](../BUILDING.md) · [Security](../SECURITY.md)

Imagine a customer asks, “When can I pick up my order?” Before translating, the app has to do three things. It needs a clear stretch of audio, a language to listen for and a decision about which person spoke. Those decisions can change at different times. That is why a sentence can appear as a draft and then change when the person pauses.

ASR means *automatic speech recognition*. Choose [TinyASR on the CPU](#how-does-tinyasr-work-on-the-cpu) for the full language list or [Nemotron in Performance mode](#why-hybrid-speech-recognition) for voice filtering and optional hybrid recognition.

## Follow one turn

| Stage | What happens | Start reading here |
| --- | --- | --- |
| Capture | Windows delivers audio blocks. The app timestamps them and keeps a bounded history of each input. | [Audio input](../app/audio.py), [Windows endpoints](../app/win_endpoints.py) |
| Find speech | Voice activity detection separates possible speech from silence. With two microphones the app compares corresponding time windows. | [VAD](../app/vad.py), [PairEngine](../app/acengine.py) |
| Read the words | The speech recognizer can show provisional text. A final read can revisit a phrase ending or a disputed word. | [TinyASR](../app/asr_tiny.py), [NemotronASR](../app/asr_nemotron.py), [turn coordinator](../app/server.py) |
| Choose a column | The router weighs language, position and available speaker evidence. Staff speech must pass the staff language check. | [Language checks](../app/langlock.py), [speaker routing](../app/v2core.py) |
| Translate | A local model translates the turn into the other person's language. A background pass can improve the displayed source sentence. | [Translation](../app/mt.py), [short continuations](../app/continuation.py) |
| Display | The interface updates a bubble for that turn. When the session ends, outstanding work for it must no longer update the screen. | [UI](../app/web/index.html), [session logic](../app/server.py) |

The Windows [launcher](../brand/launcher/launcher.cpp) starts the local components. The translation process uses llama.cpp on the loopback interface. The web interface talks to a local Python server. No cloud translation account is needed.

## How does TinyASR work on the CPU?

**Standard mode** pairs TinyASR with Index 2B by default. The 73 spoken languages are the ones enabled for both recognition and translation. The installer downloads 37 speech packs and the TinyLID language detector. The recognizer keeps at most two speech packs in its in-memory cache. The 22 interface languages are a separate setting.

The [TinyASR adapter](../app/asr_tiny.py) sends audio to a [Rust worker](../brand/audio-core/src/tiny.rs). While someone speaks, the recognizer revises provisional text in the same bubble. It checks the complete audio for the final text. The translator can then work on that text without translating every partial revision. Standard mode uses the full streaming correction path.

### How the first language is chosen

The staff member selects their own language. In Auto, TinyLID considers [73 spoken languages](../app/tiny_languages.py) for the first visitor turn. The default customer list roughly follows worldwide speaker counts, including second-language speakers. It uses the [2026 Ethnologue summary](https://www.orioles.it/materiali/Ethnologue_L1_L2.pdf) for the largest languages and approximate estimates for the rest. Reorder it before Start with the drag handles or Alt + Up, Down, Home or End.

Each installation stores the operator's preferred order in `runtime/customer-order.json`. The file contains only language codes, including languages hidden when you switch engines. Suggestions and automatic detections never change this order.

TinyASR only uses this preference if the ordinary first-turn checks were inconclusive. The weight decreases with each row. The raw and smoothed signals must agree, and a check emphasizing the higher frequencies must confirm their choice. Consistent evidence over more voiced speech can reduce the required score. The decoder still needs a strong transcript. A clear result, the staff language and a manually selected pair are unaffected. Nemotron uses the order for the menu only.

If the evidence is weak, the menu can temporarily put up to three candidates at the top. A clear reading from the other microphone can help rank these choices, but it cannot set the visitor’s language by itself. The operator can still pick any supported language. TinyASR can retry one eligible first utterance in memory when a language is selected within 30 seconds. A new turn, an audio gap or Stop discards that pending clip. Once a language is confirmed or selected, the recognizer considers only the chosen pair until Stop.

### How both inputs help

When a language reading is uncertain, Local STAFF can compare the same speech interval on both microphones. It learns how each speaker normally sounds across the two inputs, so the louder microphone need not be the closer one. TinyLID must confirm a change within the selected pair before the final transcription. For a long turn, both recordings must also support the language near the end. The check skips gaps and unreliable timing. It does not create a voiceprint or change the selected languages. If one person interrupts the other, a sustained change in microphone levels can trigger a check for two different languages. When both checks pass, the app can keep the end of one turn and the start of the next from different microphones. Strong overlap can still hide words.

## Why hybrid speech recognition?

**Performance mode** uses NVIDIA Nemotron for 17 spoken languages. Its optional hybrid recognizer compares two readings. Standard mode also offers Nemotron on the CPU with manual language selection and a single recognition path.

Imagine a visitor asking, “Can I pick it up on … **Friday afternoon**?” The streaming recognizer can show the first words during the pause. The ordinary recognizer can listen to a longer stretch of the same audio. Local STAFF compares their readings before sending the final text for translation.

### Two ways to read the same speech

Both paths use the **same Nemotron ASR model**. Each follows the current speaker. The two microphones help determine where speech came from.

| Path | What it contributes |
| --- | --- |
| Ordinary recognition | Reads buffered audio in chunks. Tracks how far it has read so it can revisit an uncertain boundary or finish a sentence. |
| Streaming recognition | Processes small batches as they arrive. Provides a draft, a stable portion of the text and timing information that can help recover a missed word. |

To use hybrid ASR, select **Performance**, **two ordinary microphones**, GPU speech recognition (CUDA or Vulkan) and **Refine text as people speak**. With enough GPU memory, a second session can stream in parallel. On eligible devices with less free memory, the two paths can take turns using one session. A slow or unavailable stream can be dropped while ordinary recognition continues.

### What happens when the readings disagree?

1. **Verify the turn.** The server checks the conversation, language, microphone source and audio already processed. A late draft loses its place if the input has changed.
2. **Compare the words and their timing.** The [Rust extension](#what-runs-in-rust) finds matching text and checks where the recognizer heard the words. If “pick it up” appears in two overlapping chunks, the timing helps distinguish a duplicate from someone deliberately repeating the phrase.
3. **Check the meaning.** The server looks for changed quantities, dates and negatives. A high text similarity score alone cannot resolve “seventeen guests” versus “18 guests.” Where the number parser can verify equivalent forms, such as “十七” and “17,” the surrounding words and speaker evidence still have to agree.
4. **Finish the sentence.** For a short or uncertain fragment, the server can recheck the buffered audio within a limited processing budget. An opening such as “予約は Sakura Hotel…” can wait for more Japanese speech before the language check decides. The name alone cannot establish the speaker or language.

These checks work across different businesses. Both readings can still make the same mistake, especially when voices overlap. Ask the speaker to confirm a critical name, quantity or deadline. A later [back-translation](#how-translation-uses-context) can also change the smaller line of text on screen.

**Code guide.** Start with `_configure_hybrid` and `_HybridTurn` in [server.py](../app/server.py). Follow `_context_end`, `_hybrid_quantity_match` and `_hybrid_gap` for final checks. [NemotronASR](../app/asr_nemotron.py) manages the decoding sessions. [Language checks](../app/langlock.py) handle mixed writing systems.

## What two microphones can tell you

A quiet visitor close to a low-gain microphone may still sound louder on a more sensitive microphone across the desk. Comparing raw volume alone can put a sentence in the wrong column.

* **Time.** Two USB devices can start at different times and run on slightly different clocks. The acoustic engine maps samples onto a common timeline and tracks alignment quality and drift. When alignment is unreliable it reduces reliance on paired measurements.
* **Signal quality.** The app compares speech with the recent noise level on each input. It can select a clearer signal for ASR while using both inputs as evidence. It adapts to the two sides as reliable speech becomes available.
* **Speaker.** A microphone choice alone cannot establish a person's identity or teach the voice profile. Language checks and, in Performance mode, speaker changes and optional voice matching contribute independent evidence. A voice match is a filter for the conversation, never a credential.
* **Limits.** Loud music, automatic gain changes, echoes and two people speaking over each other can still confuse the system. Separate the microphones and ask people to take turns. Use the cardioid profile only with a directional pair aimed at the two speakers.

With automatic detection, the visitor speaks first. In Performance mode the operator can change a detected language during a conversation. In Standard mode Nemotron requires a manual selection before Start. TinyASR supports either manual selection or first-turn detection.

## What runs in Rust?

The Windows build loads [`_staff_audio.pyd`](../brand/audio-core/src/lib.rs) through PyO3. Rust handles repeated calculations on audio, queues and recognition results. Python runs the conversation, manages the models and decides which speaker and text to send to the translator.

### Comparing two transcripts

[`hybrid.rs`](../brand/audio-core/src/hybrid.rs) works on text, token times and confidence scores supplied by the recognizer. A token is a word or part of a word. The comparison runs locally and retains no audio or decoder state between calls.

| Rust function | Question it helps answer |
| --- | --- |
| `hybrid_matches` | Which runs of Unicode characters occur in both readings, in the same order? |
| `hybrid_overlap` | Do a short final fragment and a longer reading place the same ending at the same time? |
| `hybrid_gap` | Does the stable stream contain a passage that the full reading skipped between matching words? |
| `hybrid_protected` | Does the timing support keeping a negative that would otherwise disappear? |
| `hybrid_witness` | Does a second read of the disputed interval support the same word at the chunk boundary? |

The server checks the proposed change against speaker, language and meaning constraints. If the native module is unavailable, basic text alignment falls back to Python. Repairs that require native timing evidence are skipped. The ordinary recognizer can still complete the turn.

### From microphones to translation

| Rust source | Responsibility |
| --- | --- |
| [capture.rs](../brand/audio-core/src/capture.rs), [queue.rs](../brand/audio-core/src/queue.rs) | Capture buffers, per-input clock tracking and the queue of incoming audio frames |
| [sync.rs](../brand/audio-core/src/sync.rs) | Sample ring, lag estimation, correlation and interpolation for aligned comparisons |
| [meter.rs](../brand/audio-core/src/meter.rs), [physical.rs](../brand/audio-core/src/physical.rs) | Signal levels, drift statistics, direction and confidence for microphone pairs |
| [gate.rs](../brand/audio-core/src/gate.rs) | Optional noise reduction using a short history of the signal spectrum |
| [turn.rs](../brand/audio-core/src/turn.rs), [scan.rs](../brand/audio-core/src/scan.rs) | Buffered speech for a turn and scanning the other input for missed speech |
| [tiny.rs](../brand/audio-core/src/tiny.rs) | TinyLID language scores, streaming recognition and final transcription with TinyASR |
| [jobs.rs](../brand/audio-core/src/jobs.rs) | Translation job queue |

[The Python adapter](../app/audio_core.py) checks the extension's binary interface before use. The separate [Rust download helper](../brand/prism-helper/src) uses Prism to download components and models. It does not process conversations.

To reproduce the checks without recording a conversation, follow the [Windows build instructions](../BUILDING.md). The tests cover [CPU recognition and language selection](../scripts/tests/test_tinyasr.py), [TinyASR installation](../scripts/tests/test_tiny_download.py), [token alignment and missing words](../scripts/tests/test_hybrid_native.py), [numbers, pauses and repeated phrases](../scripts/tests/test_hybrid_prefix.py) and [names in mixed scripts](../scripts/tests/test_inline_id.py).

## Which models are used?

The [model catalog](licenses/README.md) identifies the original developers, conversion authors, revisions and licenses. The Windows ZIP contains no model weights. Setup downloads the selected components.

| Task | Model | Use |
| --- | --- | --- |
| Find speech | Silero VAD, ONNX | Detect speech activity |
| Transcribe and detect language on CPU | TinyASR and TinyLID | Standard mode default, 73 languages, live corrections and first-turn detection |
| Transcribe | NVIDIA Nemotron 3.5 ASR 0.6B, GGUF Q8_0 | 17 languages, optional GPU hybrid recognition in Performance mode or manual language selection in Standard mode |
| Detect language | SpeechBrain VoxLingua107 ECAPA, GGUF | Help identify a visitor's language in Performance mode |
| Track speaker changes | NVIDIA Nemotron 3 Diarization, ONNX | Estimate when speakers change or overlap |
| Match a voice | NVIDIA TitaNet-Large, ONNX | Compare a segment with a session voice profile |
| Translate | Index-Translate 2B, GGUF Q4_K_M | Standard mode and smaller GPU configurations |
| Translate | Tencent Hy-MT2 7B or Index-Translate 9B, GGUF Q4_K_M | Larger alternatives for Performance mode |

Diarization estimates *who spoke when*. Voice matching estimates *whether this sounds like the person already learned*. They answer different questions. The voice reset button clears the learned voice for that side. Closing a bubble only dismisses that turn. **Stop** clears the active conversation and learned voices.

## How translation uses context

The translator receives the current source text and a limited amount of recent dialogue. Final translations take priority over optional background work. A back-translation can turn the translated sentence into a clearer source-language paraphrase. If its checks fail, the display can keep the original ASR text. The smaller source line may therefore differ from a verbatim transcript.

When the GPU translation option for joining phrases is enabled, a short pause followed by a continuation from the same speaker can trigger a new translation of the combined thought. A change of speaker should keep the turns separate. These checks reduce errors but cannot establish that a name, amount or deadline is correct.

## Recommended system requirements

**Start with the PC you have.** Standard mode works without a dedicated graphics card. For a new customer service station, a good starting point is a six-core PC, 16 GB of system RAM, an SSD and two ordinary USB microphones. TinyASR already detects the customer’s language on the CPU. Consider a supported 8 GB graphics card for speaker filtering, hybrid Nemotron recognition or larger translation models.

These are practical targets for the v0.1.5 preview. Performance depends on the driver, background apps, speech and microphone placement.

| Component | Recommended setup |
| --- | --- |
| Operating system | Windows 11 x64 with the Microsoft Edge WebView2 Runtime. Keep the graphics driver up to date. |
| Processor | A modern x86-64 CPU with AVX2, preferably 6 cores and 12 threads. Examples include the [Intel Core i5-12400](https://www.intel.com/content/www/us/en/products/sku/134586/intel-core-i512400-processor-18m-cache-up-to-4-40-ghz/specifications.html) and [AMD Ryzen 5 5600G](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-5-5600g.html). Try an existing 4-core, 8-thread PC with short exchanges first. |
| System RAM | 16 GB for everyday use. Consider 32 GB if the PC also runs booking, sales or other business software. With 8 GB, you can try Standard mode. Memory pressure may delay replies or prevent models from loading. |
| Storage | Allow 20 GB of free SSD space for setup, extraction and one translation model. Allow 30 GB if you plan to keep several models. The ZIP is a launcher package. The initial downloads are much larger. |
| Microphones | Standard requires two distinct inputs. Performance can also use one shared input. For hybrid recognition, use two ordinary microphones, one near each speaker. |
| Display | One shared 1920 × 1080 screen or larger helps both people read the two columns. |
| Internet | Needed to install components and download models. Once installed, the conversation runs locally. |

## Budget graphics cards

For a used or refurbished PC, check the **exact desktop model and dedicated video memory**. The same name can cover different cards. Check the case, power supply and power connectors before buying. Prices vary by region.

**If buying a card**, compare an RTX 2060 SUPER 8 GB and a Radeon RX 6600 8 GB first. At similar prices, the RTX card can move more of the voice processing off the CPU in this version. For a compact office PC, the [70 W RTX 3050 6 GB](https://www.nvidia.com/en-in/geforce/news/rtx-3050-6gb-out-now/) is worth considering. Look for the 12 GB RTX 3060 if you want the larger 7B translator.

| Card | VRAM | Suggested use in Local STAFF |
| --- | --- | --- |
| [GeForce GTX 1660 SUPER](https://www.nvidia.com/content/nvidiaGDC/my/en_MY/geforce/graphics-cards/gtx-1660-super.html) or [RTX 2060](https://www.nvidia.com/en-gb/geforce/graphics-cards/rtx-2060/) | 6 GB | Entry-level CUDA option. Start with GPU speech recognition and Index 2B. Speaker tracking and voice matching normally stay on the CPU. |
| [GeForce RTX 3050](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/) | 6 or 8 GB | The 6 GB edition follows the smaller CUDA profile. The 8 GB edition has more room for speaker processing. |
| [GeForce RTX 2060 SUPER](https://www.nvidia.com/content/nvidiaGDC/gb/en_GB/geforce/graphics-cards/rtx-2060-super.html) or [RTX 3060 Ti](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/) | 8 GB | Balanced CUDA setup. With enough free VRAM, Index 2B, hybrid recognition, speaker tracking and voice matching can all run on the GPU. |
| [Radeon RX 6600](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6600.html) or [RX 5700 XT](https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-rx/radeon-rx-5000-series/amd-radeon-rx-5700-xt.html) | 8 GB | Vulkan can run recognition and Index 2B. Plan for speaker processing on the CPU. Prefer the RX 6600 if prices are close. |
| [GeForce RTX 3060](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/) | 12 GB edition | More room for Hy-MT2 7B and hybrid recognition. The 8 GB edition follows the smaller profile. |

**Already have an older card?** Try these before upgrading.

- **[GeForce GTX 1070, 8 GB](https://www.nvidia.com/en-us/geforce/news/geforce-gtx-1070/)** — start with the default device selection and Index 2B. The [speech backend](../app/asr_nemotron.py) in this release requires compute capability 7.5 or newer for CUDA. The GTX 1070 is [6.1](https://developer.nvidia.com/cuda/gpus/legacy), so recognition needs a working Vulkan path or the CPU. Translation selects its backend separately.
- **[Radeon RX 5600 or RX 5600 XT, 6 GB](https://ir.amd.com/news-events/press-releases/detail/925/amd-unveils-four-new-desktop-and-mobile-gpus-including-amd-radeon-rx-5600-series-ultimate-1080p-gaming-breath-taking-visuals-and-game-changing-software-features)** — try Vulkan recognition with Index 2B on the CPU. With 5.4 GiB available, the default plan leaves translation and speaker processing on the CPU. A fast processor still matters.

### How to check your own PC

These examples use [the hardware planner](../app/hw.py) and vendor specifications. We tested 12 simulated card configurations at seven memory budgets each. The device choices assume working drivers, supported backends and about 90% of VRAM available. Actual speeds and compatibility on individual cards still need a local test.

1. **Start with defaults.** Use Standard on integrated graphics. For Performance on a smaller dedicated card, begin with Index 2B. Check which devices the app actually selected after loading.
2. **Try a full conversation.** Keep your normal work apps open. Take turns for a few minutes, including a long answer. Compare the memory estimate with dedicated GPU memory in Windows Task Manager. Recognition buffers can grow after the first words.
3. **If a memory warning appears**, close other GPU-heavy apps, switch to Index 2B, then turn off **Refine text as people speak** if needed. Retest before serving customers. If acceleration fails, switch to Standard mode with two inputs. TinyASR can still detect the customer’s language automatically.

The [CPU planner](../app/cpu_runtime.py) accounts for physical cores and Windows efficiency classes. The [memory planner](../app/hw.py) budgets for active inference and reserves headroom. The [live monitor](../app/vram_watch.py) can warn when memory comes under pressure.

## Trust and limitations

The [download catalog](../manifest.json) records expected sizes and SHA-256 digests. [Model verification](../app/model_trust.py) checks trusted catalogs and selected files. A matching digest verifies that the bytes agree with the catalog. It cannot guarantee the quality or safety of the original model. Read [Security and downloads](../SECURITY.md) before deployment.

For a local check, install the required models, disconnect the network and have two people try a question and reply. Test a price, a time, a pause and a language correction. Press **Stop** and start a new session. Check that no previous turn reappears. Use made-up examples and keep real customer data out of bug reports.

[Windows build instructions](../BUILDING.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md) · [Back to Local STAFF](../README.md)
