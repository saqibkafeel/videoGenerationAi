# Version 3 – AI teacher with a **locked character** (Wan2.1 1.3B)

Upload **one photo** → the notebook measures it and writes a **detailed prompt** → Wan2.1 generates the teacher → you **lock the look** and save it
as a *character pack* → give it **voice-over text or an mp3** → the teacher acts out the emotions, lip-synced. Every later video reuses the same character.
Versions 1 and 2 are unchanged (Version 3 re-uses the Version 2 voice studio, script format and emotion rules).

## ⚠️ Read first – what is true and what is not

| You asked | What really happens |
|---|---|
| Use **Wan2.1-T2V-1.3B** (17.5 GB) | Supported (`IDENTITY_MODE = text`). But T2V-1.3B makes **silent video from text only**: it has **no audio input** and **cannot copy a photo**. |
| "Lip sync perfectly with audio" | Done by a **second model, Wav2Lip** (0.5 GB), which repaints the mouth to the audio. Quality is limited by Wav2Lip (96 px mouth, soft at high resolutions). Wav2Lip's licence is **non-commercial**. |
| "Character looks like my photo" | Only with **`IDENTITY_MODE = reference`**, which uses the official **Wan2.1-VACE-1.3B** (19.0 GB, same size class) with your photo as reference. In `text` mode the teacher resembles the *description*, not your face. **Recommended: reference.** |
| Emotion from text or audio | Text: v2 rules (10 emotions). Audio: loudness, pitch, pitch movement, pace and question-rise of each spoken segment, plus the words if you let it transcribe. |
| Same character every time | Locked identity prompt + locked seed + locked photo + same settings, stored in a **character pack**. Clips are generated once per emotion and **reused** by all later videos. Identity can still drift slightly *between emotions* (Wan 1.3B is a small model). Preview and lock the look you like. |
| Under 100 GB | ≈ **26–30 GB** total (table below). |
| Resolutions 144p … 1080p (default 720p) | The size you pick is the size of the **finished file**. Wan itself generates at `GEN_QUALITY`: 352×624 on a free T4 (`auto`), 480×832 on bigger GPUs, 256×448 in emergencies. 720p/1080p are scaled up with sharpening, so they are bigger, not more detailed. |
| "Small clips merged so nobody can tell" | Clips are 2–5 s (`CLIP_SECONDS`). Joins are hidden by (1) starting each new clip at the frame whose pose best matches the previous clip, (2) a 0.6 s smooth cross-fade, (3) looping long stretches forward-and-back, (4) the same identity prompt, seed and photo in every clip. This hides joins well for a talking head; it cannot make an invented 10-minute performance. A very different emotion can still show a small pose change. |

**Not yet verified (I could not test these here – no GPU, no model download access):** the real Wan models, their speed on a free T4 (T4 has no native bf16, so it may be slow), free-GPU quota,
Colab/Kaggle widget behaviour, and Wav2Lip quality with the real weights. What *was* tested: all logic end to end with a **test-only fake clip generator** and stand-in Wav2Lip weights, the low-RAM text-encoder loader (gives identical output to Wan's loader on a tiny model), character save/load/zip, emotion-from-audio, assembly and lip-sync plumbing.
Expect rough edges on the first real run; the notebook explains every error.

**Free T4 memory (what was fixed after the first Colab report):** the video model must fit in 15 GB. Wan's attention needs the `flash_attn` package (not installable on a T4) and its fallback builds a 25 GB score matrix. `vgai3/wan_attn.py` now computes the same attention in small blocks (exact result, ~0.6 GB). The video model (8–9 GB in fp32) stays on the GPU the whole time so the 12 GB of system RAM is never asked to hold it; on an out-of-memory error the clip is retried with half-size blocks (up to 3 times); on a T4 `PRECISION=auto` uses fp16 (fast) and falls back to bf16 if the picture is invalid. Peak GPU memory per clip is printed so you can see the margin. These changes are tested on CPU (exactness of the attention, the real Wan `generate()` code for both modes on a tiny model at non-standard sizes, the retry logic) but **not yet on a real T4**.

Other honest limits: clips are ~5 s, so long lectures **repeat movements** (looping with cross-fades; `CLIP_VARIANTS` 2–3 reduces it). Hands are the weakest part of 1.3B models. Free Colab RAM is 12.7 GB; Wan's own code needs ~23 GB to load its text encoder, so this version loads it straight onto the GPU instead (`vgai3/wan_runner.py`).

## ▶️ Open it

| Platform | Free tier | Open |
|---|---|---|
| **Google Colab** (target) | free T4 GPU (limited hours) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saqibkafeel/videoGenerationAi/blob/main/version3/VideoGenerationAI_v3.ipynb) |
| **Kaggle** | free GPU T4 ×2, ~30 h/week | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/saqibkafeel/videoGenerationAi/blob/main/version3/VideoGenerationAI_v3.ipynb) |
| **SageMaker Studio Lab** | free GPU (approval) | [![Open in Studio Lab](https://studiolab.sagemaker.aws/studiolab.svg)](https://studiolab.sagemaker.aws/import/github/saqibkafeel/videoGenerationAi/blob/main/version3/VideoGenerationAI_v3.ipynb) |
| Any Jupyter / Lightning AI / Paperspace / your PC | needs an NVIDIA GPU for new clips | download `version3/VideoGenerationAI_v3.ipynb` |

I could not click these launch links from my environment. If one fails, use Colab or download the notebook. Colab: **Runtime → Change runtime type → T4 GPU**. Kaggle: **Accelerator GPU + Internet ON**.

## Quick start

1. **Cell 1** – settings + hardware check. Cell 2 – install and download (once, ~20 GB, resumes).
2. **Cell 3** – upload your avatar photo. You see what was measured (framing, skin, hair, clothes, background, lighting) and the **identity prompt**. Fill **WHO / OUTFIT / EXTRA** (gender, age, hairstyle, clothes, glasses – a photo analysis cannot know these) and run again until the prompt is right, or paste your own in `PROMPT_OVERRIDE`.
3. **Cell 4** (optional) – generate 1–3 candidate looks. **Cell 5** – pick one → **lock + save** (character pack, optional zip download / Google Drive).
4. **Cell 6** – choose `text` (Voice Studio, script format `## Heading`, `### Sub-heading`, `---`) **or** `audio` (upload mp3/wav/m4a). **Cell 7** – builds the voice-over and shows the emotion of every sentence.
5. **Cell 8** – generates only the **missing emotion clips** (GPU). **Cell 9** – assembles, lip-syncs, adds audio → MP4 (+ subtitles when words are known).

**Next video, same teacher:** run cells 1, 2, then in cell 3 set `LOAD_FROM` to the pack folder (or `.zip`), then 6 → 9. Already-generated emotions need no GPU.

## How the character stays the same

* One **identity prompt** (from the photo + your words) is repeated word for word at the start of every clip prompt; only the emotion sentence changes.
* One **seed** and one **reference photo** (reference mode) are used for every clip.
* Clips are cached under a key made from prompt, seed, mode, size, steps, guidance, shift and photo. Change any of them and old clips are not reused (no mixed looks).
* Export the pack (zip) or keep it in Drive to use it in any later session.

## What is downloaded (free tier: 100 GB disk)

| Item | Size |
|---|---|
| Wan2.1-T2V-1.3B (`text` mode): DiT 5.7 + text encoder 11.4 + VAE 0.5 | 17.6 GB |
| **or** Wan2.1-VACE-1.3B (`reference` mode) | 19.1 GB |
| Kokoro voice model + voices (text input) | 0.35 GB |
| Wav2Lip GAN + face detector | 0.5 GB |
| faster-whisper `small` (only if `TRANSCRIBE`) | ~0.5 GB |
| BLIP caption model (only if `USE_CAPTION`) | ~1 GB |
| Python packages (diffusers, transformers, …; PyTorch is already on Colab/Kaggle) | ~6–8 GB |
| Each emotion clip | a few MB |
| Final video files | ~3–8 MB per minute at 720p |
| **Total** | **≈ 26–30 GB** |

## Options (every one is also explained inside the notebook)

See the **Options guide** table at the top of the notebook: IDENTITY_MODE, RESOLUTION, STEPS, GUIDE_SCALE, CLIP_VARIANTS, LIPSYNC, SEED, SAVE_TO_DRIVE, WHO/OUTFIT/EXTRA, USE_CAPTION, BEHAVIOUR, PROMPT_OVERRIDE, PREVIEW_COUNT, INPUT_MODE, TRANSCRIBE, TEXT_WEIGHT, NORMALIZE_AUDIO – each with *what it does / if you raise it / if you lower it*.

## Troubleshooting

`NO_GPU` → switch to a GPU runtime. `OUT_OF_MEMORY` → restart the session and run again (finished clips are kept). `NO_FACE` → use a front-facing photo. Face differs from the photo → use `reference` mode. Mouth soft → closer framing or 480p. Repeated movement → `CLIP_VARIANTS` 2–3 or shorter chapters.

## Files

`VideoGenerationAI_v3.ipynb` (built by `tools/build_notebook.py`), `vgai3/` (`analysis.py` photo → prompt, `character.py` pack/lock, `audio_in.py` audio → emotions, `wan_runner.py` low-RAM Wan stage, `wan_setup.py`, `compose.py` clip assembly, `lipsync_video.py`, `pipeline3.py`, `nb.py`), `tests/` (`test_units.py` – 9 tests; `sim_notebook.py` + `fake_wan_runner.py` – test-only end-to-end simulation).
Run the tests: `python tests/test_units.py` (optional env `WAN_REPO`, `W2L_REPO`, `W2L_CKPT`, `FACE_IMG` enable the Wan-encoder and lip-sync tests).
