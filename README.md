# videoGenerationAi – Influencer Talking Video on Google Colab

Upload **one influencer image**, paste **your voice-over text**, and get a **lip-synced talking-head MP4**.
The video length is calculated automatically from the voice-over.

Built on [InfiniteTalk](https://github.com/saqibkafeel/InfiniteTalk) (Wan2.1-I2V-14B + InfiniteTalk audio weights).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/InfiniteTalk_Colab.ipynb)

---

## Quick start (no setup)

1. Click the **Open In Colab** badge above.
2. **Runtime → Change runtime type** → choose a GPU (**A100** best, **L4** works with fp8) and enable **High-RAM** if offered.
3. **Runtime → Run all.**
4. When the cells ask:
   - **Upload the influencer image** (front-facing, face and mouth clearly visible, good lighting).
   - **Paste the voice-over text** and press Enter.
5. Wait. The finished `.mp4` is previewed and downloaded automatically.

The first run installs everything and downloads the models (very large, so it takes a while). Everything is automated by the notebook, nothing to clone or configure.

## What the notebook does

| Cell | Step |
|------|------|
| 1 | Settings + GPU check |
| 2 | Clones InfiniteTalk and installs the **latest** PyTorch, xformers and all requirements (no version pins; works on Colab's newest Python) |
| 3 | Downloads Wan2.1-I2V-14B-480P, chinese-wav2vec2-base and the InfiniteTalk weights from Hugging Face |
| 4 | Asks you to upload the influencer image |
| 5 | Asks you for the voice-over text |
| 6 | Turns the text into speech (edge-tts), measures its length and sets the video length (25 fps) |
| 7 | Runs InfiniteTalk (streaming mode) to generate the lip-synced video |
| 8 | Re-encodes to a universally playable H.264/AAC MP4, previews it and downloads it |

To make another video in the same session, re-run cells **4 to 8**.

## Settings (cell 1)

| Setting | Default | Notes |
|---------|---------|-------|
| `RESOLUTION` | `480` | `720` is sharper but needs more memory and time |
| `SAMPLE_STEPS` | `40` | Upstream default. Lower is faster, lower quality |
| `USE_TEACACHE` | `True` | Faster generation. Turn off for maximum quality |
| `QUANT` | `auto` | `auto` uses fp8 weights on GPUs under 40 GB. `off` gives best quality if you have memory |
| `VOICE` | `en-US-AriaNeural` | Any [edge-tts voice](https://github.com/rany2/edge-tts), including Hindi, Urdu, Arabic and more |
| `SPEECH_RATE` | `+0%` | For example `-10%` for slower speech |
| `SCENE_PROMPT` | natural speaking | Describe the scene or mood if you like |

## Hardware reality check

InfiniteTalk runs a **14-billion-parameter** model. Be realistic about Colab:

- **Free T4 (16 GB VRAM, ~12 GB RAM):** very likely to run out of memory. Not recommended.
- **L4 (24 GB) or A100 (40/80 GB) with High-RAM:** the intended targets. Colab Pro or pay-as-you-go compute units are needed for these.
- The model download is tens of GB. Make sure the runtime has enough free disk (the notebook prints it).
- Generation is slow (it is a large diffusion model). Longer voice-overs take proportionally longer, and Colab sessions have time limits.

## Quality tips

- Use a sharp, front-facing image with the mouth visible and no hand covering the face.
- Videos up to about **1 minute** from a single image look best. Beyond that, colour drift gets stronger. For long scripts, split the text and generate several clips.
- Audio quality drives lip sync. The default TTS is clean, but you can edit the notebook to use your own recorded audio.

## Notes on the install

- All packages are installed at their **latest** versions, so this works with Colab's current Python (3.13 included).
- `flash-attn` is skipped on purpose (it is optional, InfiniteTalk falls back to PyTorch's built-in attention and compiling it takes very long).
- `xfuser` is only used for multi-GPU, so a tiny stand-in module is used on single-GPU Colab.
- Because upstream was developed against older libraries, a very new release of some package could still break something. If so, please open an issue with the error text.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| "No GPU found" | Runtime → Change runtime type → pick a GPU, then run all again |
| CUDA out of memory | Set `QUANT = "on"`, `RESOLUTION = "480"`, enable High-RAM, **Runtime → Restart session**, run all again |
| Session crashes during model load (RAM) | Use High-RAM runtime or an A100 |
| Install cell reports `WARN: could not install ...` | Usually harmless. The cell then checks that InfiniteTalk imports and installs any missing module automatically. If that check fails, copy the error into an issue |
| `CUDA not usable` message during install | The cell automatically retries with the CUDA 12.6 build of PyTorch |
| Disk full | Use a runtime with more disk (A100 runtimes have more) and **Runtime → Disconnect and delete runtime** before retrying |
| TTS fails | edge-tts needs internet access to Microsoft's service. Retry, or change `VOICE` |

I wrote the notebook from the upstream InfiniteTalk README and code, but it has **not been executed on a live Colab GPU**. If a cell fails in your session, open an issue with the error text.

## Responsible use

Only use images of people who have given you permission, and label AI-generated videos where required by law or platform rules. InfiniteTalk's license terms prohibit misleading or harmful content.

## Credits

- [InfiniteTalk](https://github.com/MeiGen-AI/InfiniteTalk) by MeiGen-AI (Apache 2.0)
- [Wan2.1](https://github.com/Wan-Video/Wan2.1) by Alibaba
- [edge-tts](https://github.com/rany2/edge-tts) for text-to-speech
