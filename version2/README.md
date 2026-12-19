# Version 2 – AI course instructor (free GPU or CPU)

Turn a **chapter script** and **one instructor photo** into a **talking-instructor video** (10+ minutes per chapter).
Version 1 (the simple lip-sync notebook in the repository root) is unchanged.

## ▶️ Open it (free, pick one)

| Platform | Free tier | Open |
|---|---|---|
| **Google Colab** | free GPU (limited) or CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/version2/VideoGenerationAI_v2.ipynb) |
| **Kaggle** | free GPU, about 30 h/week | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/saqibkafeel/videoGenerationAi/blob/main/version2/VideoGenerationAI_v2.ipynb) |
| **Amazon SageMaker Studio Lab** | free CPU / GPU (approval needed) | [![Open in Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/saqibkafeel/videoGenerationAi/blob/main/version2/VideoGenerationAI_v2.ipynb) |
| **Deepnote** | free CPU | [![Launch in Deepnote](https://deepnote.com/buttons/launch-in-deepnote.svg)](https://deepnote.com/launch?url=https%3A%2F%2Fgithub.com%2Fsaqibkafeel%2FvideoGenerationAi%2Fblob%2Fmain%2Fversion2%2FVideoGenerationAI_v2.ipynb) |
| Any Jupyter / Lightning AI / Paperspace / your PC | depends | download `version2/VideoGenerationAI_v2.ipynb` and open it there |

I could not click through these launch links from my environment. If one does not open, use Colab or download the notebook.

## Quick start

1. Open the notebook (Colab: *Runtime → Run all* up to cell 5. GPU is optional, **CPU works**. Kaggle: switch **Internet ON** first).
2. **Cell 3 – Voice Studio:** pick a voice (its recommended settings load automatically), press **▶ Demo**, adjust, press **▶ Demo with MY settings**, then **💾 Use these settings**.
3. **Cell 4:** paste the chapter text (or load a `.md/.txt`), press **🔍 Analyze** and check the headings, emotions and pauses.
4. **Cell 5:** upload the instructor photo. The notebook shows whether it found the face and eyes.
5. Run cells **6 → 8**. Cell 6 makes the voice-over, cell 7 the video (slow, resumable), cell 8 gives the MP4 and `.srt` subtitles.

## Script format

```
# Chapter 3: Compound interest        heading
## Why money grows                    heading  (pause after it, default 2 s)
### The rule of 72                    sub-heading (shorter pause, default 1.2 s)
---                                   slide break (0.6 s silence)
[pause 1.5]                           explicit silence
[emotion: excited]                    force an emotion for the following sentences ([emotion: auto] resets)
```
Plain text works as well: short lines without final punctuation between blank lines, numbered titles ("1. Intro", "Chapter 2") and ALL-CAPS lines are guessed as headings. **Always check the Analyze table**, the guess can be wrong.
Write for the ear: explain with everyday examples, avoid colons and semicolons (they are read as commas), avoid sentences under 4 words, and say "the link is in the resource section" instead of pasting URLs. The Analyze step warns about these.

## How the voice is made

- **Engine:** Kokoro v1.0 (`kokoro-v1.0.onnx`), offline, espeak-ng phonemes. Optional smaller `int8` model.
- **Defaults for `af_heart`** are your spec: blend `af_heart 0.72 + af_nicole 0.28`, constant speed 1.1, question gain 0.97, whole sentences (commas split only above 26 words, chunks of 12+ words), silence trimmed from each chunk, pauses 0.38–0.50 s (question 0.50, exclamation 0.40), a silent 0.80–0.95 s pause every 3rd–4th sentence and at paragraph ends, 0.15 s before headings, then high-pass 70 Hz, compressor 2.5, +2.5 dB @ 200 Hz, +1.5 dB @ 3.5 kHz, loudness −16 LUFS (2-pass).
- **Heading pause is 2.0 s** because you asked for 2 s in this request. Your older spec said 0.60 s. It is one slider ("After heading").
- **Other voices** start from a plain, natural single-voice setting (speed 1.0–1.05). **I could not listen to them, so they are starting points, not tuned.** Use the demo button, adjust, then save. Your `af_heart` blend is the only voice tuned by you.
- **Pronunciation:** numbers, money, percentages, years, times, ordinals, dates, abbreviations (Dr., e.g., vs.), acronyms (A P I, but words like NASA stay words) and links are rewritten for speech. Cell 6 prints every sentence that is read differently from how it is written so you can catch mistakes. Add your own fixes in the pronunciation dictionary (`word = how to say it`).
- Settings with the ▲/▼ explanation are in the Voice Studio. Save them to `voice_settings.json` and reuse with `SETTINGS_JSON`.

## Emotion and the avatar

Each sentence gets an emotion (confident, excited, happy, serious, emphatic, empathetic, curious, surprised, encouraging, calm). The default delivery is **confident and energetic**. The rule-based detector looks at questions, exclamations, key words and CAPS, and tells you why it chose each label. Emotion does **not** change speaking speed (your spec says constant speed). It changes:

- **Pauses:** serious/emphatic/empathetic sentences take the longer end of the pause range, excited/happy the shorter end.
- **Lite engine (free tier, CPU):** exact lip sync (Wav2Lip), natural blinking, a nod at the start of each sentence, micro-movement that follows the voice, slow push-ins on emphatic lines, head tilt on questions and empathy, and more or less movement by emotion.
- **InfiniteTalk engine (big GPU only):** every ~20 s part gets its own prompt built from your avatar prompt plus the dominant emotion, which is how hands and expressions are requested.

### What it cannot do (please read)

- The **free-tier lite engine cannot move hands or change the facial expression.** It moves the head/camera and the mouth/eyes only.
- **Hands and expressions need InfiniteTalk**, which downloads ~80 GB, needs a 15 GB+ GPU and 12 GB+ RAM. Free Colab and free Kaggle usually cannot run it, so the notebook falls back to the lite engine and tells you. Even on a big GPU, prompt-driven gestures are not guaranteed, and a half-body photo works best.
- **No AI video can promise zero mistakes.** The speech side is deterministic and every sentence is shown before rendering. The mouth area is generated by a model, so always watch the result.

## Time on free hardware (rough)

| Chapter length | 144p on 2 CPU cores | 360p on 2 CPU cores |
|---|---|---|
| 10 min | ~20 min + 10 min speech | ~60 min + 10 min speech |

A free GPU is several times faster for the lite engine. The video is made in 60-second parts, **finished parts are kept**, so if the session disconnects just run cells 1–7 again.

## Settings (cell 1)

`QUALITY` (`eco` default, `balanced`, `best`), `ENGINE` (`auto`/`lite`/`infinitetalk`), `RESOLUTION` (`auto`, 144, 240, 360, 480, 720), `ADD_MOTION`, `ADD_BLINK`, `AUTO_FALLBACK`, `AVATAR_PROMPT` (your prompt text is the default), `IMAGE_PATH`, `SETTINGS_JSON`. `auto` resolution is 360p. For InfiniteTalk the 144/240/360p sizes are patched into the upstream code (it officially supports 480/720 only and was trained at 480p).

## Troubleshooting

| Problem | Fix |
|---|---|
| Voice Studio buttons do nothing in Colab | re-run cell 2 then cell 3 (it enables Colab's widget support) |
| Model download fails | Kaggle: Internet ON. Then re-run the cell |
| `No face found` | use a clear, front-facing photo, face not tiny, no sunglasses |
| A word is mispronounced | add it to the pronunciation dictionary in cell 4, run cell 6 again (fast, cached) |
| Disconnected during cell 7 | re-run cells 1–7, finished parts are skipped |
| "InfiniteTalk is not possible here" | expected on free tiers, the lite engine is used |

## Tested and not tested

- **Tested (CPU sandbox, real Kokoro model):** script parsing, heading detection, number/abbreviation normalization, emotion rules, pause rules, voice blending, 2-pass loudness mastering (−16.0 LUFS verified, 2.0 s heading silence verified), the Voice Studio logic (presets, save, preview), resumable multi-part rendering, concatenation, subtitles, and a full run of all notebook cells. Run `python version2/tests/test_units.py` for the unit tests.
- **Not tested:** the real Wav2Lip weights (lip quality; the sandbox could only use stand-in weights), downloads from Hugging Face, the Colab/Kaggle widget behaviour, the InfiniteTalk engine and the optional AI emotion model (no big GPU available), and the platform launch links.
- Parts of your pipeline note do not apply to an avatar video and are **not included**: slide renders, 1080p slide zoom, xfade transitions, background music pad and whoosh sounds.

## Licences and responsible use

Kokoro (Apache-2.0), InfiniteTalk and Wan2.1 (Apache-2.0). **Wav2Lip (lite engine) is for research / non-commercial use only**, so paid course content should use the InfiniteTalk engine or a licensed lip-sync model. Only use photos of people who agreed, and label AI-generated instructors where laws or platforms require it.
