# How Local STAFF translates a conversation

[Front desk guide](../README.md) · [Model sources and licenses](licenses/README.md) · [Build for Windows](../BUILDING.md) · [Security](../SECURITY.md)

For a question like “Can I leave my suitcase here?”, the app has to do three things before translating. It needs a clear stretch of audio, a language to listen for and a decision about which person spoke. Those decisions can change at different times. That is why a sentence can appear as a draft and then change when the person pauses.

## Follow one turn

| Stage | What happens | Start reading here |
| --- | --- | --- |
| Capture | Windows delivers audio blocks. The app timestamps them and keeps a bounded history of each input. | [Audio input](../app/audio.py), [Windows endpoints](../app/win_endpoints.py) |
| Find speech | Voice activity detection separates possible speech from silence. With two microphones the app compares corresponding time windows. | [VAD](../app/vad.py), [PairEngine](../app/acengine.py) |
| Read the words | The speech recognizer can show provisional text. A final read can revisit a phrase ending or a disputed word. | [NemotronASR](../app/asr_nemotron.py), [turn coordinator](../app/server.py) |
| Choose a column | The router weighs language, position and available speaker evidence. Staff speech must pass the staff language check. | [Language checks](../app/langlock.py), [speaker routing](../app/v2core.py) |
| Translate | A local model translates the turn into the other person's language. A background pass can improve the displayed source sentence. | [Translation](../app/mt.py), [short continuations](../app/continuation.py) |
| Display | The interface updates a bubble for that turn. When the session ends, outstanding work for it must no longer update the screen. | [UI](../app/web/index.html), [session logic](../app/server.py) |

The Windows [launcher](../brand/launcher/launcher.cpp) starts the local components. The translation process uses llama.cpp on the loopback interface. The web interface talks to a local Python server. No cloud translation account is needed.

## Why hybrid speech recognition?

ASR means *automatic speech recognition*. Imagine a guest saying “I need the room until … **Friday**.” The first few words can be displayed immediately, but translating them as a complete thought would lose the date. Waiting for silence on every turn makes the screen feel unresponsive. Local STAFF keeps the provisional words separate from the final decision.

### Two ways to read the same speech

1. The ordinary recognizer reads buffered speech. It retains the audio position used to recover missed words and finish the turn.
2. When **Refine text as people speak** is enabled and the hardware and microphone profile are eligible, a streaming session receives new audio in small batches. It can replay the opening or continue after an already recognized prefix. A full replay must match the opening so that the same words don't appear twice.
3. The coordinator checks that the stream still belongs to this turn. A change in the audio prefix, speaker route or language can invalidate its draft. A slow stream is allowed to fall behind and be abandoned instead of building an unbounded queue.
4. At the end of the turn, the server can compare a streaming candidate with a fresh read of the buffered audio. Checks look for lost details such as a number, a relative date or a negation. The regular recognizer can finish the turn even if streaming fails.

The default hybrid path applies to **two standard microphones with ASR on CUDA or Vulkan**. When there is room, a second instance of the same ASR model supplies the draft. On eligible devices with less headroom, the app can share one session between ordinary reads and streaming. If the streaming check fails it keeps ordinary recognition. Two ASR sessions do not correspond to two people.

For the implementation, look for `_prepare_hybrid`, `_HybridTurn`, `_feed_preview`, `_hybrid_preserves` and `_hybrid_word_conflict` in [server.py](../app/server.py). See `prepare_preview`, `prepare_shared_preview` and `preview` in [asr_nemotron.py](../app/asr_nemotron.py).

## What two microphones can tell you

A quiet visitor close to a low-gain microphone may still sound louder on a more sensitive microphone across the desk. Comparing raw volume alone can put a sentence in the wrong column.

* **Time.** Two USB devices can start at different times and run on slightly different clocks. The acoustic engine maps samples onto a common timeline and tracks alignment quality and drift. When alignment is unreliable it reduces reliance on paired measurements.
* **Signal quality.** The app compares speech with the recent noise level on each input. It can select a clearer signal for ASR while using both inputs as evidence. It adapts to the two sides as reliable speech becomes available.
* **Speaker.** A microphone choice alone cannot establish a person's identity or teach the voice profile. Language checks and, in Performance mode, speaker changes and optional voice matching contribute independent evidence. A voice match is a filter for the conversation, never a credential.
* **Limits.** Loud music, automatic gain changes, echoes and two people speaking over each other can still confuse the system. Separate the microphones and ask people to take turns. Use the cardioid profile only with a directional pair aimed at the two speakers.

With automatic language detection, the visitor speaks first. A usable opening sets the visitor's language. The operator can correct a wrong choice. In Standard mode both languages are chosen manually before the conversation starts.

## What runs in Rust?

The [Rust audio extension](../brand/audio-core/src/lib.rs) exports a Python module through PyO3. Rust handles repetitive operations on audio and queues. Python controls the models, language policy, session lifetime and final routing decisions.

| Rust source | Responsibility |
| --- | --- |
| [capture.rs](../brand/audio-core/src/capture.rs), [queue.rs](../brand/audio-core/src/queue.rs) | Capture buffers, per-input clock tracking and the queue of incoming audio frames |
| [sync.rs](../brand/audio-core/src/sync.rs) | Sample ring, lag estimation, correlation and interpolation for aligned comparisons |
| [meter.rs](../brand/audio-core/src/meter.rs), [physical.rs](../brand/audio-core/src/physical.rs) | Signal levels, drift statistics, direction and confidence for microphone pairs |
| [turn.rs](../brand/audio-core/src/turn.rs), [scan.rs](../brand/audio-core/src/scan.rs) | Buffered speech for a turn and scanning the other input for missed speech |
| [jobs.rs](../brand/audio-core/src/jobs.rs) | Translation job queue |

[The Python adapter](../app/audio_core.py) checks the module ABI and keeps a reference path for systems where the native extension is unavailable. The separate [Rust download helper](../brand/prism-helper/src) uses Prism during setup. It does not process conversations.

## Which models are used?

The [model catalog](licenses/README.md) identifies the original developers, conversion authors, revisions and licenses. The Windows ZIP contains no model weights. Setup downloads the selected components.

| Task | Model | Use |
| --- | --- | --- |
| Find speech | Silero VAD, ONNX | Detect speech activity |
| Transcribe | NVIDIA Nemotron 3.5 ASR 0.6B, GGUF Q8_0 | Ordinary recognition and optional streaming |
| Detect language | SpeechBrain VoxLingua107 ECAPA, GGUF | Help identify a visitor's language from speech |
| Track speaker changes | NVIDIA Nemotron 3 Diarization, ONNX | Estimate when speakers change or overlap |
| Match a voice | NVIDIA TitaNet-Large, ONNX | Compare a segment with a session voice profile |
| Translate | Index-Translate 2B, GGUF Q4_K_M | Standard mode and smaller GPU configurations |
| Translate | Tencent Hy-MT2 7B or Index-Translate 9B, GGUF Q4_K_M | Larger alternatives for Performance mode |

Diarization estimates *who spoke when*. Voice matching estimates *whether this sounds like the person already learned*. They answer different questions. The voice reset button clears the learned voice for that side. Closing a bubble only dismisses that turn. **Stop** clears the active conversation and learned voices.

## How translation uses context

The translator receives the current source text and a limited amount of recent dialogue. Final translations take priority over optional background work. A back-translation can turn the translated sentence into a clearer source-language paraphrase. If its checks fail, the display can keep the original ASR text. The smaller source line may therefore differ from a verbatim transcript.

When the GPU translation option for joining phrases is enabled, a short pause followed by a continuation from the same speaker can trigger a new translation of the combined thought. A change of speaker should keep the turns separate. These checks reduce errors but cannot establish that a name, amount or deadline is correct.

## Choosing hardware

* **Standard** uses the CPU, two distinct inputs, manual language selection and Index-Translate 2B. A lightweight draft can show progress when there is time. Voice matching and diarization are off. The [CPU planner](../app/cpu_runtime.py) considers physical cores and Windows efficiency classes when assigning work to recognition and translation.
* **Performance** can place different components on different devices. ASR supports CUDA and Vulkan on compatible systems. A 6–8 GB discrete GPU is a starting point for a smaller configuration. Available memory, supported drivers and the selected models determine which features fit.
* **Memory during speech** can be higher than at load time. Streaming, active inference buffers and other GPU applications share the budget. Check the [memory estimates](../app/hw.py) and [runtime warnings](../app/vram_watch.py). If memory is tight, try Index 2B first, then turn off the extra refinement pass if needed.

## Trust and limitations

The [download catalog](../manifest.json) records expected sizes and SHA-256 digests. [Model verification](../app/model_trust.py) checks trusted catalogs and selected files. A matching digest verifies that the bytes agree with the catalog. It cannot guarantee the quality or safety of the original model. Read [Security and downloads](../SECURITY.md) before deployment.

For a local check, install the required models, disconnect the network and have two people try a question and reply. Test a price, a time, a pause and a language correction. Press **Stop** and start a new session. Check that no previous turn reappears. Use made-up examples and keep real customer data out of bug reports.

[Windows build instructions](../BUILDING.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md) · [Back to Local STAFF](../README.md)
