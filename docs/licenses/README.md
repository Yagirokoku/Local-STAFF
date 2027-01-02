# Model sources and licenses

The app retrieves the selected models from the pinned revisions below.
The links lead to the model repositories at those revisions. See the
[download manifest](../../manifest.json) for the exact paths and SHA-256
digests. The model weights are not part of the application source or clean ZIP.

| Purpose | Source and conversion | Terms and notices |
| --- | --- | --- |
| Default CPU speech recognition and automatic language detection (73 languages) | [TinyASR and TinyLID](https://huggingface.co/TelegramMessenger/TinyASR/tree/c9188f4fb1fc75333a4e3141d91e841c4d7965c9), [upstream mirror](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31), including Silero VAD | [Apache 2.0](APACHE-2.0.txt), [notices and MIT terms](tinyasr_NOTICE.txt) |
| Performance mode and alternative CPU speech recognition (17 languages) | [Nemotron 3.5 ASR 0.6B](https://huggingface.co/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/tree/53ce288f69326b415aeef030cfcb02a08a8096dd), NVIDIA weights converted to GGUF Q8_0 by handy-computer | [OpenMDW 1.1](OpenMDW-1.1.txt), [conversion notice](nemotron-asr_NOTICE.txt) |
| Language detection in Performance mode | [VoxLingua107 ECAPA](https://huggingface.co/handy-computer/lang-id-voxlingua107-ecapa-gguf/tree/e59f0f3847e77723b7d58447ef9456fa0c7e9436), SpeechBrain converted to F32 GGUF by handy-computer | [Apache 2.0](APACHE-2.0.txt), [conversion notice](langid_NOTICE.txt) |
| Speech activity | [Silero VAD](https://huggingface.co/onnx-community/silero-vad/tree/e71cae966052b992a7eca6b17738916ce0eca4ec), ONNX Community, [original model](https://github.com/snakers4/silero-vad) from the Silero Team | [MIT](MIT.txt) |
| Speaker diarization | [Nemotron 3 Diarization](https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX/tree/353b6f8ad2cac3580e982d7fbdf0a010786b0406), NVIDIA model distributed by ONNX Community as quantized ONNX | [OpenMDW 1.1](OpenMDW-1.1.txt), [origin](OPENMDW-1.1.notice.txt) |
| Speaker verification | [TitaNet-Large](https://huggingface.co/osa911/wasper-speaker-titanet-v1/tree/f51c5fd7a2ded387463ecd9292da95e091918853), [original NVIDIA checkpoint](https://huggingface.co/nvidia/speakerverification_en_titanet_large), ONNX frontend and encoder/decoder conversion for Wasper published by osa911 | [CC BY 4.0 full text](CC-BY-4.0.txt), [attribution](titanet_ATTRIBUTION.md), [upstream notice](titanet_NOTICE), [license reference](titanet_CC-BY-4.0.txt) |
| Translation | [Index-Translate 2B](https://huggingface.co/IndexTeam/Index-Translate-2B-GGUF/tree/3a0eca6ce931d88d00614d427ab3ed8ff0743902), IndexTeam GGUF Q4_K_M | [Apache 2.0](APACHE-2.0.txt), [model card](idx2b_README.md), [hashes](idx2b_SHA256SUMS.txt) |
| Translation | [Hy-MT2 7B](https://huggingface.co/tencent/Hy-MT2-7B-GGUF/tree/0924f827befbb4f3db4cea8a07dc74fa94024662), Tencent GGUF Q4_K_M | [Tencent notice and Apache 2.0 terms](hymt2-7b_LICENSE.txt) |
| Translation | [Index-Translate 9B](https://huggingface.co/IndexTeam/Index-Translate-9B-GGUF/tree/645939fbab839a656f1bc39975a872bc8ad749f8), IndexTeam GGUF Q4_K_M | [Apache 2.0](APACHE-2.0.txt), [model card](idx9b_README.md), [hashes](idx9b_SHA256SUMS.txt) |

The application does not fine-tune these downloads. Some files are stored under
shorter local names. Previous conversions and quantizations are acknowledged above.
The TitaNet citation credits NVIDIA and the Wasper conversion. No endorsement
is implied. The [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)
is provided in addition to the short reference supplied with that conversion.

Keep the included notices with their corresponding models. For other software
and fonts see the [third-party notices](../../THIRD_PARTY_NOTICES.md).
