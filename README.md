# videoGenerationAi – Influencer talking video, free & low-power

> ## 🆕 Version 2 is here: AI course instructor
> Script formatting (headings, pauses), Kokoro voice studio with demo players, emotion per sentence, resumable 10-minute videos, CPU-friendly.
> **[Read the Version 2 guide](version2/README.md)** &nbsp;|&nbsp; [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/version2/VideoGenerationAI_v2.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/saqibkafeel/videoGenerationAi/blob/main/version2/VideoGenerationAI_v2.ipynb)
>
> ## 🆕 Version 3: locked-character AI teacher (Wan2.1 1.3B)
> Upload a photo → detailed prompt → lock the character → voice-over text **or** mp3 → emotion-driven, lip-synced teacher video. **[Read the Version 3 guide](version3/README.md)** &nbsp;|&nbsp; [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/version3/VideoGenerationAI_v3.ipynb)
>
> Version 1 below is unchanged.


Upload **one influencer image**, give it **voice-over text** (or your own audio), get a **lip-synced talking video (.mp4)**.
The video length is calculated from the voice-over. It runs on a **free GPU or on plain CPU**, and picks the right model by itself.

## ▶️ Open it (free, pick one)

| Platform | Free tier | Open |
|---|---|---|
| **Google Colab** | free GPU (limited) or CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/VideoGenerationAI.ipynb) |
| **Kaggle** | free GPU, about 30 h/week | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/saqibkafeel/videoGenerationAi/blob/main/VideoGenerationAI.ipynb) |
| **Amazon SageMaker Studio Lab** | free CPU / GPU (account approval needed) | [![Open in Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/saqibkafeel/videoGenerationAi/blob/main/VideoGenerationAI.ipynb) |
| **Deepnote** | free CPU | [![Launch in Deepnote](https://deepnote.com/buttons/launch-in-deepnote.svg)](https://deepnote.com/launch?url=https%3A%2F%2Fgithub.com%2Fsaqibkafeel%2FvideoGenerationAi%2Fblob%2Fmain%2FVideoGenerationAI.ipynb) |
| Any Jupyter / Lightning AI / Paperspace / local PC | depends | download `VideoGenerationAI.ipynb` and open it there |

The notebook detects which platform it runs on. Only Colab and Kaggle were written with platform-specific handling; the others use the generic path (files are saved next to the notebook).
I could not click through these launch links from my environment, so if one does not open, use Colab or download the notebook.

## Quick start (no setup)

1. Open the notebook with a button above.
2. **Colab:** *Runtime → Run all*. Works with **GPU or without** (CPU runtime is fine). **Kaggle:** turn **Internet ON** in the right-hand settings (needs a verified phone number), then *Run All*.
3. When asked, **upload the influencer image** and **paste the voice-over text**. (Kaggle: add the image with *Add Input → Upload*, or set `IMAGE_PATH` in cell 1.)
4. Wait. The finished `.mp4` is previewed and downloaded (Kaggle: find it under *Output*).

## Which model does it use? (lowest power first)

| Setting `QUALITY` | Engine | Hardware needed | What you get |
|---|---|---|---|
| **`eco`** (default) | **Wav2Lip** (tiny, ~0.5 GB) | any CPU, GPU optional | accurate lip sync on the face, gentle natural head/camera motion, very low power. Face stays mostly still, mouth area is a bit soft |
| `balanced` | **InfiniteTalk** 14B, fp8, fewer steps | GPU ≥ 15 GB, ≥ 12 GB RAM, ~100 GB free disk | full head/body motion, much more natural |
| `best` | InfiniteTalk, 40 steps | same, stronger GPU recommended | highest quality, slowest |

**Honest expectation for free tiers:** InfiniteTalk downloads about 80 GB of weights. Free Colab (T4) and a normal free Kaggle session usually do **not** have enough disk/RAM for it, so on those the notebook will **automatically use the eco engine** and tell you why. InfiniteTalk is realistic on Colab Pro / paid GPUs (L4, A100) or your own machine. If InfiniteTalk starts but crashes (out of memory), `AUTO_FALLBACK` re-makes the video with the eco engine instead of failing.

## Resolutions

`RESOLUTION`: `auto`, **144p, 240p, 360p, 480p, 720p**. `auto` = 360p for eco, 480p for balanced/best.
Smaller = faster and less power. The value is the **shorter side** of the video, so a portrait photo gives e.g. 360 wide.
For InfiniteTalk the notebook patches the 144p / 240p / 360p sizes into the upstream code (it officially supports only 480p and 720p, and was trained at 480p, so very small sizes look rough there).

## Settings (cell 1)

| Setting | Meaning |
|---|---|
| `QUALITY` | `eco` / `balanced` / `best` (table above) |
| `ENGINE` | `auto` picks by hardware; force `lite` or `infinitetalk` |
| `RESOLUTION` | see above |
| `VOICE`, `SPEECH_RATE` | text-to-speech voice (edge-tts: English, Hindi, Urdu, Arabic, Spanish, French, German... you can type any [edge-tts voice](https://github.com/rany2/edge-tts)) |
| `ADD_MOTION` | subtle head/camera movement for the eco engine so it does not look frozen |
| `LITE_MODEL` | `wav2lip_gan` (sharper) or `wav2lip` (more stable) |
| `FAST_LORA` | InfiniteTalk with the FusionX LoRA (4–8 steps, faster) but needs a lot of RAM |
| `AUTO_FALLBACK` | fall back to eco if InfiniteTalk fails |
| `IMAGE_PATH`, `AUDIO_PATH`, `VOICEOVER_TEXT` | optional: skip the prompts (useful for Kaggle "Run All"). `AUDIO_PATH` uses your own recording instead of text-to-speech |

## Tips for the best result

- Image: sharp, **front-facing**, whole face visible, no sunglasses, mouth not covered, face not tiny in the frame.
- The eco engine edits only the lower face, so a closed, neutral mouth in the photo works best.
- Your own studio-quality audio (`AUDIO_PATH`) always beats a synthetic voice for lip sync.
- InfiniteTalk: clips up to ~1 minute from one image look best.
- On CPU, 144p–360p is practical. 720p works but is slow.

## Troubleshooting

| Message / problem | Fix |
|---|---|
| `NO_FACE` | use a clearer front-facing portrait, or crop closer to the face |
| Text-to-speech fails | it needs internet. Kaggle: Internet ON. Or provide `AUDIO_PATH` |
| Model download fails on Kaggle/Studio Lab | Internet must be ON; retry the cell |
| Colab says no GPU available | do nothing: run on the CPU runtime, the notebook adapts |
| "InfiniteTalk is not possible here" | expected on free tiers, the eco engine is used instead |
| InfiniteTalk out of memory | keep `AUTO_FALLBACK` on, or use `eco`, or a bigger GPU |
| Mouth looks soft/blurry | use `wav2lip_gan`, 480p+, a sharper source image |
| Install errors from a very new library version | open an issue with the error text |

## What has and has not been tested

- **Tested** (in a CPU sandbox, with stand-in model weights because model hosts are blocked there): hardware detection and engine fallback logic, the whole eco pipeline from image + audio to an MP4 whose length matches the audio, 144p–720p output sizes, the InfiniteTalk low-resolution patch applied to the upstream source.
- **Not tested:** the real Wav2Lip/InfiniteTalk weights, downloads from Hugging Face, text-to-speech, real GPU runs, and the Kaggle / Studio Lab / Deepnote launch links. The first real run may need a small fix. Please open an issue with the error text.

## Licences and responsible use

- InfiniteTalk and Wan2.1: Apache 2.0.
- **Wav2Lip (eco engine): the code and pretrained weights are for research / non-commercial use.** For commercial influencer content use the InfiniteTalk engine or get a licence from the Wav2Lip authors.
- Only use images of people who consented, and label AI-generated video where laws or platforms require it.

## Credits

[InfiniteTalk](https://github.com/MeiGen-AI/InfiniteTalk) · [Wan2.1](https://github.com/Wan-Video/Wan2.1) · [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) · [edge-tts](https://github.com/rany2/edge-tts)

`lite_infer.py` is the eco-engine script; the notebook embeds the same code, so the notebook alone is enough.
