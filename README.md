# Local STAFF · Offline real-time AI voice translator for Windows

- **Completely free for businesses. No ads.**
- **Local AI.** No internet needed for translation after setup.
- **73 spoken languages on a CPU.** Automatic language detection with two microphones. No dedicated graphics card required.

Local STAFF is a two-way translator for face-to-face conversations with international customers. The customer asks a question in their language. You read the translation and reply in yours. Both of you see the conversation on one Windows PC.

**[Get Local STAFF for Windows x64](https://github.com/Yagirokoku/Local-STAFF/releases/tag/v0.1.5)** · [Setup](#set-up-local-staff) · [Languages](#supported-languages) · [PC requirements](docs/ENGINE.md#recommended-system-requirements) · [Speech engine](docs/ENGINE.md)

> **Preview v0.1.5 is unsigned.** Windows may warn you. Review the [security notes](SECURITY.md) and check the SHA-256 before running it. Keep Windows protection on.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/front-desk-92334e2aadb8.svg?still=1#still">
  <img src="docs/media/front-desk-92334e2aadb8.svg" alt="A hotel guest asks in English to leave her suitcase. The receptionist reads the Japanese translation and answers in Japanese. She sees his reply in English.">
</picture>

## Where can I use it?

You can use the same setup at a retail counter, a reception desk or any other place where staff meet customers in person.

- **Shops and service centers** — explain a return, give a repair estimate or agree on a pickup time.
- **Ticket offices and rental counters** — compare options, prices and departure times.
- **Salons, hotel front desks and visitor centers** — arrange an appointment, check in a guest or give directions.

## Built for noisy reception desks

In **Performance mode**, Local STAFF can learn your voice for the current conversation. When several people talk at once, this helps filter out nearby colleagues, even if they speak your language.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/voice-filter-67e710a67f53.svg?still=1#still">
  <img src="docs/media/voice-filter-67e710a67f53.svg" alt="Two colleagues chat in Japanese while a staff member helps a visitor. The colleagues’ voices are filtered out. Only the staff member’s reply is translated into English.">
</picture>

*Everyone behind the counter speaks Japanese. The visitor sees “Your tickets are ready.” The colleagues’ chat about lunch stays off the screen.*

For best results, place one microphone near each speaker. Overlapping voices can still cause mistakes, so take turns when you can.

## How it works

The customer just speaks. They don't need an app, an account or a QR code.

1. **Choose your language.** Leave **Customer language** on **Auto**, press **Start** and let the visitor speak first. A full question gives the app more to work with than a greeting.
2. **Take turns.** Each person reads the translation in the other person's column. The app displays text. It doesn't speak the translation aloud.
3. **Press Stop** before serving the next person. This clears the conversation and any voice profiles learned during it. Installed models and settings stay on the PC.

![Local STAFF showing an example hotel conversation. Japanese replies have English translations on the left. English questions have Japanese translations on the right.](docs/media/window.png)

*One example in the Windows app. A hotel guest speaks English and the staff member replies in Japanese. The dialogue is scripted.*

## Set up Local STAFF

1. **Download** the Windows x64 ZIP from the [v0.1.5 release](https://github.com/Yagirokoku/Local-STAFF/releases/tag/v0.1.5). Choose the Windows package under **Assets**. GitHub's “Source code” archives are for developers.
2. **Check and extract** the whole ZIP into a private, writable folder on your PC. Read the [verification instructions](SECURITY.md) before opening **Local STAFF.exe** as a normal user.
3. **Install once while online.** The launcher prepares Python and other components. Review the model sources, licenses and download size, then choose **Download**. Allow several GB for setup. The installer includes TinyASR and its language detector. Standard mode also needs the Index 2B translator.
4. **Choose your microphones and languages.** Put one microphone near each person. If you use one shared microphone in Performance mode, place it between you.

| Mode and speech recognition | Spoken languages | Customer language | Microphones |
| --- | --- | --- | --- |
| **Standard · TinyASR** (default on CPU) | **73** | Auto or manual | Two |
| **Performance · Nemotron** (supported graphics card) | 17 | Auto or manual, with optional voice filtering | One or two |
| **Standard · Nemotron** (alternative on CPU) | 17 | Choose manually before Start | Two |

**Only see 17 languages?** Open model settings, choose **Standard** and **TinyASR**, then select **Apply and load**. This works on a PC with a graphics card, too. Both language menus update together.

Two ordinary desktop microphones are a good starting point. Choose the cardioid setting only for a pair of directional microphones. For Performance mode, start with 6–8 GB of dedicated video memory. Larger models and other apps can require more. See [budget graphics cards](docs/ENGINE.md#budget-graphics-cards) for NVIDIA and AMD options.

### Why do the words change while someone speaks?

Someone asks for “a table for seven” and then adds “at eight.” On the CPU, TinyASR updates the words in the same bubble as it hears more. It checks the full sentence before translation.

In Performance mode, **Refine text as people speak** compares two readings of the same speech. This option needs two ordinary microphones and GPU speech recognition. [How hybrid speech recognition works](docs/ENGINE.md#why-hybrid-speech-recognition)

Always confirm important names, prices and times.

## Supported languages

**TinyASR and Index 2B** support 73 spoken languages in Standard mode. Staff and visitors can use any two different languages from this list.

<details>
<summary>All 73 spoken languages</summary>

Afrikaans, Albanian, Amharic, Arabic, Armenian, Assamese, Azerbaijani, Bashkir, Belarusian, Bengali, Bosnian, Bulgarian, Burmese, Cantonese, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, Georgian, German, Greek, Gujarati, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Italian, Japanese, Kannada, Kazakh, Khmer, Korean, Kurdish (Kurmanji), Kyrgyz, Lao, Latvian, Lithuanian, Macedonian, Malay, Malayalam, Marathi, Mongolian, Norwegian Bokmål, Odia, Persian, Polish, Portuguese, Punjabi (Gurmukhi), Romanian, Russian, Serbian (Cyrillic), Sinhala, Slovak, Slovenian, Spanish, Swedish, Tajik, Tamil, Tatar, Telugu, Thai, Turkish, Turkmen, Ukrainian, Urdu, Uzbek (Latin) and Vietnamese.

</details>

<details>
<summary>17 spoken languages with Nemotron in either mode</summary>

Arabic, Chinese, Czech, Dutch, English, French, German, Hindi, Italian, Japanese, Korean, Polish, Portuguese, Russian, Spanish, Turkish and Vietnamese.

</details>

**If Auto is unsure**, open **Customer language**. Up to three likely matches appear first. Choose the right language and the app will try to use the sentence it just heard. Ask the visitor to repeat it only if prompted. With TinyASR, the pair stays fixed until you press **Stop**.

**Put frequent languages first.** Before you press Start, drag the numbered handles in **Customer language**. Drop a language on the heading to put it first. TinyASR uses this order as a hint when the first sentence is ambiguous. The order stays on this PC. The curved arrow restores the default order.

The interface is available in 22 languages. You can keep the menus in one language while translating between two others.

## Questions from business owners

**Can my business use it for free?** Yes. There is no subscription, per-minute fee, paid API key or advertising. You supply the Windows PC and microphones. [Model and component licenses](THIRD_PARTY_NOTICES.md) apply.

**Does it work without Wi-Fi?** Yes, once you have installed the components and models you need. Speech recognition and translation run on your PC. In normal use, Local STAFF keeps the conversation in memory and does not save a recording or transcript.

**What if a translation looks wrong?** Ask the speaker to repeat a short phrase. Confirm names, prices, dates and other important details. Noise and overlapping voices can cause errors. Use a qualified interpreter when a mistake could have serious consequences.

## Code signing policy

The Windows preview (v0.1.5) is unsigned. See [who reviews builds and what a signature covers](SIGNING.md), the [privacy policy](SECURITY.md#privacy-policy) and [how to uninstall](SECURITY.md#uninstall).

## For developers

[TinyASR on the CPU](docs/ENGINE.md#how-does-tinyasr-work-on-the-cpu) · [Hybrid ASR](docs/ENGINE.md#why-hybrid-speech-recognition) · [Rust audio processing and transcript alignment](docs/ENGINE.md#what-runs-in-rust) · [Models and licenses](docs/licenses/README.md) · [Build from source](BUILDING.md) · [Security](SECURITY.md)

## Development credits

Yagirokoku developed Local STAFF with help from **Astra 6.3** and **Qwen 3.8 Flash Next**. Neither model is required to run the app. See [the models used for live translation](docs/ENGINE.md#which-models-are-used).

Copyright 2026–2027 Yagirokoku. Original code is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md). Model weights are downloaded separately. Follow the rules for processing speech in your workplace.
