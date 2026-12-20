"""Builds VideoGenerationAI_v3.ipynb. Run: python tools/build_notebook.py"""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r'''
# 🎓 AI Teacher with a Locked Character – Version 3 (Wan2.1 1.3B)

Upload **one photo** → the notebook analyses it and writes a **detailed prompt** → Wan2.1 generates the teacher → you **lock the look** and save it
as a **character pack** → give it a **voice-over text *or* an mp3** → the teacher acts out the emotions and is lip-synced. **Same character in every video.**

> ⚠️ **Read this first (honest limits)**
> * **Wan2.1-T2V-1.3B only makes silent video from text.** It has no audio input and cannot reproduce a photo. So this notebook adds two things:
>   **Wav2Lip** does the lip sync, and **VACE-1.3B** (the official Wan model that accepts a reference photo, 19.0 GB) keeps the face close to **your photo**. Mode `text` uses the pure T2V-1.3B (17.5 GB) as you asked: it follows the *description*, not the exact face.
> * Wan 1.3B makes **short clips (2–5 s) at 256p–480p**. Longer speech reuses the clips of each emotion (looping, with pose-matched cross-fades), so a 10-minute lecture shows repeated movements. **The video size you pick (144p … 1080p) is only the size of the finished file** – it does not change how much GPU memory Wan uses; that is set by `GEN_QUALITY` and `CLIP_SECONDS`. 720p/1080p are scaled up from Wan's real detail (no extra real detail).
> * It **needs a GPU** (Colab T4 is the target) to make new clips. Lip sync and assembly also work on CPU. Clips are cached in the character pack, so after the first time most videos need **little or no GPU time**.
> * Speed on a free T4 is **not measured yet** (bf16 is emulated on T4). Expect minutes per clip. Free GPU quota is limited by Google.

**Order:** run cell 1 → 2 → 3, then 4 (optional previews) → 5 (lock) → 6 → 7 → 8 → 9.
Next video with the same teacher: *only* cells 1, 2, 3 (load the saved pack), 6, 7, 8, 9 – no photo needed.

Disk (free tier has ~100 GB): Wan model 17.5–19 GB + Kokoro 0.35 GB + Wav2Lip 0.5 GB + Python packages ~6–8 GB ≈ **26–30 GB**. Each emotion clip is a few MB.
''')

md(r'''
## 📘 Options guide – what every option does and what happens if you change it

| Option | What it does | If you raise / change it | If you lower it |
|---|---|---|---|
| **IDENTITY_MODE** `reference` | Uses **VACE-1.3B** (19.0 GB) with your photo as a reference → face, hair, clothes stay close to the photo. | – | – |
| **IDENTITY_MODE** `text` | Uses **T2V-1.3B** (17.5 GB) with the text description only → the teacher *resembles the description*, not your exact face. | Switching mode later changes the model and **invalidates saved clips** (they are regenerated). | – |
| **RESOLUTION** | Size of the **finished** video, short side (144/240/360/480/720/1080). Default 720. | Bigger file, slower final encoding. Above Wan's real detail (352–480) the picture is scaled up with sharpening, so it is *larger*, not more detailed. 1080 gives 1080 × ~1872 for portrait photos (same shape as your photo). | Faster, smaller files. 144–240 look soft but are fine on phones. **It does not reduce GPU memory** (that is GEN_QUALITY / CLIP_SECONDS). |
| **GEN_QUALITY** | The size Wan itself generates: `auto`, `standard` (480×832), `low` (352×624), `tiny` (256×448); portrait/landscape follows your photo. `auto` = `low` on a free T4, `standard` on GPUs with 22 GB+. | Higher = sharper face and hands, **more GPU memory and time** (standard ≈ 1.8× the work of low). | Lower = fits small GPUs, faster, but softer. `tiny` only if `low` still runs out of memory. |
| **CLIP_SECONDS** (2–5) | Length of every Wan clip (33/49/65/81 frames at 16 fps). Longer speech loops these clips. | Longer = less visible repetition, but memory and time grow quickly (5 s ≈ 1.6× the work of 3 s). | Shorter = least memory and fastest; movements repeat sooner (hidden by cross-fades; use CLIP_VARIANTS 2–3 to vary them). |
| **PRECISION** | Number format of the video model. `auto`: fp16 on a T4 (fast: it has fp16 cores but no bf16 cores), bf16 on newer GPUs. | `bf16` = the safest numbers, but **very slow on a T4**. | `fp16` is fast on a T4 but may overflow (black/garbled picture). If that happens the notebook automatically retries that clip in bf16. |
| **STEPS** (15–50) | Denoising steps per clip. | More = cleaner face/hands, **time grows linearly** (50 ≈ 1.7× the time of 30). | Fewer = faster but flickery, blurry mouth/hands. Below 20 is not recommended. |
| **GUIDE_SCALE** (3–8) | How strictly the video follows the prompt. | Higher = follows emotions/gestures more but can look stiff/over-sharp. | Lower = more natural/loose but may ignore gestures. 5 is Wan's default. |
| **CLIP_VARIANTS** (1–3) | How many different clips per emotion. | More = less visible repetition in long videos but **N× more GPU time** and a bit more disk. | 1 = cheapest; movements repeat. |
| **LIPSYNC** | Runs Wav2Lip on the mouth. | – | Off = silent-looking mouth (mouth moves as Wan made it, **not** synced to the audio). Only useful for testing. |
| **SEED** | Starting point of the random generator. | Different seed = a different-looking person/pose for the same prompt. Locked when you press *Lock* (cell 5). | – |
| **SAVE_TO_DRIVE** (Colab) | Keeps the character pack in your Google Drive, so it survives a session end. | – | Off = pack lives on the temporary disk; download the zip in cell 5 instead. |
| **WHO / OUTFIT / EXTRA** | Words you add to the prompt: gender, age, ethnicity, hairstyle, glasses, clothes, jewellery. The photo analysis **cannot know** these. | More precise words = closer likeness in `text` mode. Contradicting the photo confuses the model. | Empty = generic "professional teacher". |
| **USE_CAPTION** | Also runs a small image-caption model (~1 GB download) and shows its sentence. | Adds a hint for you to copy into EXTRA. | Off = nothing is downloaded. |
| **BEHAVIOUR** | The teaching behaviour prompt (eye contact, blinking, lip movement, confidence, hands). Locked into the character. | Add what you want; keep it under ~80 words. | Shorter = less control over gestures. |
| **PROMPT_OVERRIDE** | Paste your own edited identity prompt (the text shown by cell 3) to replace the generated one. | Full control. Keep it descriptive, 60–120 words. | Empty = use the generated prompt. |
| **PREVIEW_COUNT** | How many candidate looks to generate in cell 4 (different seeds). | More = more choice, one GPU clip each. | 0 = skip previews and lock the SEED directly. |
| **INPUT_MODE** `text` / `audio` | `text`: Voice Studio makes the voice with Kokoro (v2). `audio`: you upload an mp3/wav/m4a/mp4. | – | – |
| **TRANSCRIBE** (audio) | Writes down the words (faster-whisper, ~0.5 GB) so the *words* also drive the emotion and you get subtitles. | – | Off = emotion comes from the sound only (always works). |
| **TEXT_WEIGHT** (0–1) | In audio mode with a transcript: how much the words count versus the sound of the voice. | Higher = words win (good for flat voices). | Lower = voice sound wins (good for expressive speakers). |
| **NORMALIZE_AUDIO** | Evens out the loudness of your uploaded audio to −16 LUFS. | – | Off = keeps your original loudness. |

**Emotions used:** confident, excited, happy, serious, emphatic, empathetic, curious, surprised, encouraging, calm. Each has its own Wan prompt (face + hands).
''')

code(r'''
#@title ⚙️ 1. Settings + hardware check (run first)
#@markdown **IDENTITY_MODE** – `reference`: your photo guides the face (VACE-1.3B, 19 GB, recommended). `text`: only the description (T2V-1.3B, 17.5 GB).
IDENTITY_MODE = "reference"   #@param ["reference", "text"]
#@markdown **RESOLUTION** – size of the finished video (short side). 720 default. Only changes the output file, NOT the GPU memory.
RESOLUTION = "720"            #@param ["144", "240", "360", "480", "720", "1080"]
#@markdown **GEN_QUALITY** – size Wan generates. `auto` = low on a free T4 (fits in 15 GB). `standard` = 480p (sharper, more memory). `tiny` = emergency.
GEN_QUALITY = "auto"         #@param ["auto", "standard", "low", "tiny"]
#@markdown **CLIP_SECONDS** – length of each Wan clip. Shorter = less GPU memory and faster. 3 is a good balance.
CLIP_SECONDS = 3              #@param [2, 3, 4, 5] {type:"raw"}
#@markdown **PRECISION** – `auto` = fast fp16 on T4 with automatic bf16 fallback. `bf16` = safest but slow on T4.
PRECISION = "auto"            #@param ["auto", "fp16", "bf16"]
#@markdown **STEPS** – quality vs time for each Wan clip (30 default). More = cleaner but slower.
STEPS = 30                    #@param {type:"slider", min:15, max:50, step:1}
#@markdown **GUIDE_SCALE** – how strictly the prompt is followed (5 = default). Higher = stiffer, lower = looser.
GUIDE_SCALE = 5.0             #@param {type:"slider", min:3, max:8, step:0.5}
#@markdown **CLIP_VARIANTS** – different clips per emotion. More = less repetition, N× more GPU time.
CLIP_VARIANTS = 1             #@param [1, 2, 3] {type:"raw"}
#@markdown **LIPSYNC** – Wav2Lip mouth sync. Keep ON; off only for testing.
LIPSYNC = True                #@param {type:"boolean"}
#@markdown **SEED** – the starting look. Becomes permanent when you lock the character (cell 5).
SEED = 2024                   #@param {type:"integer"}
#@markdown **CHARACTER_NAME** – name of the saved character pack (letters, digits, - _).
CHARACTER_NAME = "my_teacher" #@param {type:"string"}
#@markdown **SAVE_TO_DRIVE** – Colab only: keep the pack in Google Drive (asks permission). Survives session end.
SAVE_TO_DRIVE = False         #@param {type:"boolean"}
#@markdown ---
REPO_URL = "https://github.com/saqibkafeel/videoGenerationAi" #@param {type:"string"}

import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

_home = "/content" if os.path.isdir("/content") else ("/kaggle/temp" if os.path.isdir("/kaggle/temp") else str(Path.home()))
REPO_DIR = f"{_home}/videoGenerationAi"
if not os.path.isdir(f"{REPO_DIR}/.git"):
    r = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("Could not download the project from GitHub (is Internet ON for this notebook?):\n" + r.stderr[-400:])
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "-q", "--ff-only"], capture_output=True)
V2, V3 = f"{REPO_DIR}/version2", f"{REPO_DIR}/version3"
for p in (V2, V3):
    if p not in sys.path:
        sys.path.insert(0, p)
for _m in [m for m in sys.modules if m in ("vgai", "vgai3") or m.startswith(("vgai.", "vgai3."))]:
    del sys.modules[_m]          # always use the freshly downloaded code (an older copy may still be loaded in this session)

CHARACTER_NAME = re.sub(r"[^A-Za-z0-9_-]", "_", CHARACTER_NAME.strip()) or "my_teacher"
RES, VARIANTS, STEPS, SEED = int(RESOLUTION), int(CLIP_VARIANTS), int(STEPS), int(SEED)

from vgai import hw
HW = hw.detect("eco", "lite")
BASE = str(Path(HW["base"]).parent / "vgai3")
WORK, OUT_DIR = f"{BASE}/work", HW["out_dir"]
for d in (BASE, WORK, OUT_DIR):
    os.makedirs(d, exist_ok=True)


def run(cmd, cwd=None, env=None, quiet=False):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        tail = (tail + [line])[-60:]
        if not quiet:
            print(line, end="")
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("".join(tail) or f"command failed: {cmd}")


FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    run([sys.executable, "-m", "pip", "install", "-q", "imageio-ffmpeg"], quiet=True)
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    Path(f"{BASE}/bin").mkdir(exist_ok=True)
    if not (Path(BASE) / "bin" / "ffmpeg").exists():
        (Path(BASE) / "bin" / "ffmpeg").symlink_to(FFMPEG)
    os.environ["PATH"] = f"{BASE}/bin:" + os.environ["PATH"]
    FFMPEG = str(Path(BASE) / "bin" / "ffmpeg")

if SAVE_TO_DRIVE and HW["platform"] == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
    PACKS_DIR = "/content/drive/MyDrive/VideoGenAI_characters"
else:
    PACKS_DIR = f"{BASE}/characters"
    if SAVE_TO_DRIVE:
        print("ℹ️ SAVE_TO_DRIVE only works in Google Colab - using local disk. Download the zip in cell 5.")
os.makedirs(PACKS_DIR, exist_ok=True)

GPU_GB = HW["gpu_gb"]
print(f"🖥️  {HW['platform']} | CPU cores: {HW['cpus']} | RAM: {HW['ram_gb']:.0f} GB | free disk: {HW['free_gb']:.0f} GB")
print(f"🎮 GPU: {HW['gpu_name']} ({GPU_GB:.0f} GB)" if HW["gpu_name"] else "🎮 GPU: none")
need = 30
if HW["free_gb"] < need:
    print(f"⚠️ Only {HW['free_gb']:.0f} GB free; about {need} GB are needed. Free some space or use a bigger disk.")
if not HW["gpu_name"]:
    print("⚠️ No GPU: new Wan clips cannot be generated. In Colab choose Runtime → Change runtime type → T4 GPU. "
          "Lip sync and assembly work on CPU, and clips already stored in a loaded character pack can be reused.")
if HW["ram_gb"] < 11:
    print("⚠️ Less than 12 GB RAM. Wan may crash while loading; Kaggle/Colab free normally have enough.")
print(f"\n✅ Mode: {IDENTITY_MODE} | final video {RES}p | Wan quality {GEN_QUALITY} | {CLIP_SECONDS}s clips | {STEPS} steps | {PRECISION} | {VARIANTS} variant(s) per emotion | packs in {PACKS_DIR}")
''')

code(r'''
#@title 📦 2. Install + download models (once; resumes if interrupted)
#@markdown Downloads Wan2.1 (17.5 GB for `text`, 19.0 GB for `reference`), Wav2Lip (0.5 GB) and helpers. Takes a while the first time. Safe to run again.
def pip(*pkgs):
    run([sys.executable, "-m", "pip", "install", "-q", *pkgs], quiet=True)

from vgai3 import wan_setup
print("Installing packages ...")
pip(*wan_setup.PIP, "kokoro-onnx", "num2words", "ipywidgets", "scipy")
if HW["platform"] == "colab":
    from google.colab import output
    output.enable_custom_widget_manager()          # makes the Voice Studio buttons work in Colab

from vgai import lite_setup
W2L_DIR = lite_setup.setup(BASE)
W2L_CKPT = f"{W2L_DIR}/checkpoints/wav2lip_gan.pth"
WAN_REPO = wan_setup.wan_code(BASE)
if HW["gpu_name"]:
    WAN_CKPT = wan_setup.download_model(BASE, IDENTITY_MODE)
else:
    WAN_CKPT = ""
    print("ℹ️ No GPU → the Wan model is not downloaded now (it is only needed to create clips). Switch to a GPU runtime and run this cell again when needed.")
WAN_CFG = dict(wan_repo=WAN_REPO, ckpt_dir=WAN_CKPT, ffmpeg=FFMPEG, workdir=WORK, precision=PRECISION)
print("✅ Installed.")
''')

code(r'''
#@title 🧑‍🏫 3. Create or load the character (upload photo → deep analysis → prompt)
#@markdown **LOAD_FROM** – to reuse a saved teacher: path of a character folder or a `.zip` pack. Leave empty to create a new one from a photo.
LOAD_FROM = ""        #@param {type:"string"}
#@markdown **IMAGE_PATH** – photo path (optional; otherwise Colab asks you to upload). Front-facing, sharp, whole face visible, head & shoulders or half body.
IMAGE_PATH = ""       #@param {type:"string"}
#@markdown **WHO** – what the photo cannot tell: gender, age, ethnicity, hairstyle, glasses. e.g. `a woman in her early 30s with shoulder-length wavy hair`
WHO = ""              #@param {type:"string"}
#@markdown **OUTFIT** – clothes, e.g. `a navy blazer over a white shirt`. Empty = only the measured colour is used.
OUTFIT = ""           #@param {type:"string"}
#@markdown **EXTRA** – anything else that must stay identical (glasses, earrings, beard, watch).
EXTRA = ""            #@param {type:"string"}
#@markdown **USE_CAPTION** – also run a small captioning model (≈1 GB download) and show its sentence as a hint.
USE_CAPTION = False   #@param {type:"boolean"}
#@markdown **BEHAVIOUR** – how the teacher acts (locked into the character).
BEHAVIOUR = "A person is speaking directly to the camera in a natural, expressive way, with clear lip movements, lip sync perfectly with the audio, natural eye blinking, subtle head movements and relaxed shoulders. Professional lighting, sharp focus, high quality. Full of confidence, with confident facial expressions and natural hand movements. Emotions follow the voice-over. A real, natural teacher." #@param {type:"string"}
#@markdown **PROMPT_OVERRIDE** – paste an edited identity prompt here to replace the generated one (empty = generated).
PROMPT_OVERRIDE = ""  #@param {type:"string"}

from vgai3 import nb
from vgai3.character import Pack, Character
from IPython.display import display, Image as IPImage
import cv2

PACK = Pack(f"{PACKS_DIR}/{CHARACTER_NAME}")
if LOAD_FROM.strip():
    src = LOAD_FROM.strip()
    if src.lower().endswith(".zip"):
        PACK = Pack.import_zip(src, f"{PACKS_DIR}/{CHARACTER_NAME}")
    else:
        PACK = Pack(src)
        if not PACK.exists():
            raise SystemExit(f"No character found in {src} (needs character.json and reference.png).")
    CH = PACK.load()
    A = PACK.analysis()
    if CH.mode != IDENTITY_MODE:
        print(f"ℹ️ The saved character uses mode '{CH.mode}'. Using it (cell 1 IDENTITY_MODE='{IDENTITY_MODE}' is ignored for this character).")
        if HW["gpu_name"] and CH.mode != IDENTITY_MODE:
            from vgai3 import wan_setup as _ws
            WAN_CKPT = _ws.download_model(BASE, CH.mode); WAN_CFG["ckpt_dir"] = WAN_CKPT
    print(f"✅ Loaded character '{CH.name}' – look locked with seed {CH.seed}; {len(PACK.cached())} clip(s) already saved.")
    print(f"   Locked Wan settings: {CH.size}, {CH.frame_num} frames, {CH.steps} steps (GEN_QUALITY / CLIP_SECONDS in cell 1 only apply to NEW characters).")
else:
    img = IMAGE_PATH.strip()
    if not img:
        if HW["platform"] == "colab":
            from google.colab import files
            print("👉 Choose the photo of your AI avatar (png/jpg).")
            up = files.upload()
            img = next(iter(up)) if up else ""
        else:
            found = nb.find_files(["png", "jpg", "jpeg", "webp"])
            img = found[0] if found else ""
            if img:
                print("Found image:", img)
    if not img or not os.path.exists(img):
        raise SystemExit("No photo. Set IMAGE_PATH or upload one when asked.")
    CH, A, IDENT = nb.build_character(img, CHARACTER_NAME, WHO, OUTFIT, EXTRA, USE_CAPTION, BEHAVIOUR, PROMPT_OVERRIDE,
                                      IDENTITY_MODE, SEED, STEPS, GUIDE_SCALE, PACK, GEN_QUALITY, CLIP_SECONDS, GPU_GB)
    print("🔎 What I measured in your photo:\n" + nb.describe(A))
    print("\n📝 IDENTITY PROMPT (locked into every clip):\n" + CH.identity)
    print("\nℹ️ Not happy? Edit WHO / OUTFIT / EXTRA above (or paste your own text in PROMPT_OVERRIDE) and run this cell again.")
    if not (WHO.strip() or OUTFIT.strip()):
        print("💡 Tip: fill WHO and OUTFIT (gender, age, hair style, clothes). The photo analysis can only measure colours and framing.")
ref = cv2.cvtColor(cv2.imread(str(PACK.reference)), cv2.COLOR_BGR2RGB)
s = 320.0 / max(ref.shape[:2])
display(IPImage(data=cv2.imencode(".png", cv2.cvtColor(cv2.resize(ref, None, fx=s, fy=s), cv2.COLOR_RGB2BGR))[1].tobytes()))
print("\n🎬 Full prompt of one clip (confident):\n" + CH.clip_prompt("speaks with calm confidence and a warm, friendly expression"))
''')

code(r'''
#@title 👀 4. (Optional) Preview looks – pick the best one
#@markdown **PREVIEW_COUNT** – how many candidate looks (different seeds) to generate. 0 = skip. **Each is a full Wan clip: on a free T4 expect several minutes to tens of minutes each** (a log line per step shows the estimate). Use 1 to save time.
PREVIEW_COUNT = 1     #@param [0, 1, 2, 3] {type:"raw"}
from IPython.display import Video, display
PREVIEWS = []
if PREVIEW_COUNT:
    PREVIEWS = nb.preview_clips(PACK, CH, int(PREVIEW_COUNT), f"{WORK}/previews", WAN_CFG)
    for k, (sd, pth) in enumerate(PREVIEWS, 1):
        print(f"Look {k}  (seed {sd})")
        display(Video(pth, embed=True, width=240))
    print("👉 Choose your favourite in cell 5 (CHOSEN_LOOK). To get more looks, change SEED in cell 1 and run cells 3–4 again.")
else:
    print("Skipped. Cell 5 will lock the SEED from cell 1.")
''')

code(r'''
#@title 🔒 5. Lock the character + save it (reuse it forever)
#@markdown **CHOSEN_LOOK** – number of the preview you liked (1, 2, 3). 0 = keep SEED from cell 1.
CHOSEN_LOOK = 1       #@param [0, 1, 2, 3] {type:"raw"}
#@markdown **EXPORT_ZIP** – also create a `.zip` of the character (photo + prompt + seed + clips) to download and keep.
EXPORT_ZIP = True     #@param {type:"boolean"}
if PREVIEWS and CHOSEN_LOOK and int(CHOSEN_LOOK) <= len(PREVIEWS):
    sd, pth = PREVIEWS[int(CHOSEN_LOOK) - 1]
    CH = nb.lock(PACK, CH, sd, pth, A)
else:
    CH = nb.lock(PACK, CH, CH.seed, None, A)
print(f"🔒 Character '{CH.name}' locked: seed {CH.seed}, mode {CH.mode}, frame {CH.size}.")
print(f"💾 Saved in: {PACK.root}")
if EXPORT_ZIP:
    z = PACK.export_zip(f"{OUT_DIR}/{CH.name}_character_pack.zip")
    print(f"📦 Zip for backup: {z} ({os.path.getsize(z) / 1e6:.0f} MB)")
    if HW["platform"] == "colab":
        from google.colab import files
        files.download(z)
print("➡️ Next time: cell 3 → LOAD_FROM = that folder or the zip. The same teacher appears in every video.")
''')

code(r'''
#@title 🎙️ 6. Voice-over input: type text OR upload audio
#@markdown **INPUT_MODE** – `text`: paste a script; a natural Kokoro voice reads it (Voice Studio from v2). `audio`: use your own mp3/wav/m4a/mp4.
INPUT_MODE = "text"          #@param ["text", "audio"]
#@markdown **AUDIO_PATH** – (audio mode) file path; empty = Colab upload dialog.
AUDIO_PATH = ""              #@param {type:"string"}
#@markdown **TRANSCRIBE** – (audio mode) write down the words so they also drive the emotion and give subtitles (downloads ≈0.5 GB once).
TRANSCRIBE = True            #@param {type:"boolean"}
#@markdown **TEXT_WEIGHT** – (audio mode with transcript) 0 = only the sound of the voice decides emotion, 1 = the words decide.
TEXT_WEIGHT = 0.5            #@param {type:"slider", min:0, max:1, step:0.1}
#@markdown **NORMALIZE_AUDIO** – (audio mode) even out loudness to −16 LUFS.
NORMALIZE_AUDIO = True       #@param {type:"boolean"}
SCRIPT_FORMAT_HELP = "Script format: '## Heading' (2 s pause after), '### Sub-heading', '---' = slide break; optional [emotion] tags per sentence."
if INPUT_MODE == "text":
    from vgai.tts import TTS
    from vgai.studio import Studio
    TTS_ENGINE = TTS(f"{BASE}/kokoro", f"{BASE}/kokoro/cache")
    STUDIO = Studio(TTS_ENGINE, f"{WORK}/studio", FFMPEG, Path(f"{V2}/sample_script.md").read_text())
    print("1) Pick a voice, listen (▶ demo / preview), press 'Use these settings'.  2) Paste your script and press 'Analyze'.\n" + SCRIPT_FORMAT_HELP)
    STUDIO.show_voice()
    STUDIO.show_script()
else:
    AUDIO_FILE = AUDIO_PATH.strip()
    if not AUDIO_FILE:
        if HW["platform"] == "colab":
            from google.colab import files
            print("👉 Choose your voice-over file (mp3, wav, m4a, mp4 ...).")
            up = files.upload()
            AUDIO_FILE = next(iter(up)) if up else ""
        else:
            from vgai3 import nb
            found = nb.find_files(["mp3", "wav", "m4a", "ogg", "flac"])
            AUDIO_FILE = found[0] if found else ""
    if not AUDIO_FILE or not os.path.exists(AUDIO_FILE):
        raise SystemExit("No audio file. Set AUDIO_PATH or upload one when asked.")
    print("Audio file:", AUDIO_FILE, "→ now run cell 7.")
''')

code(r'''
#@title 🔊 7. Build the voice-over + detect emotions
from IPython.display import Audio, display
from vgai import pipeline as p2, studio as vstudio
if INPUT_MODE == "text":
    from vgai import script as vscript, emotion as vemotion
    VS = STUDIO.settings()
    if STUDIO.saved is None:
        print("ℹ️ You did not press 'Use these settings', so the current slider values are used.\n")
    text = STUDIO.script.value.strip()
    if not text:
        raise SystemExit("The script is empty. Paste it in cell 6 first.")
    PRON = vstudio.parse_pron(STUDIO.pron.value)
    BLOCKS = vscript.parse_script(text)
    EMO = vemotion.analyze(BLOCKS, VS.emotion_backend)
    t0 = time.time()
    def _prog(i, n, t):
        if i == 1 or i % 10 == 0 or i == n:
            print(f"  speech {i}/{n}  ({time.time() - t0:.0f}s)  {t[:60]}")
    AUDIO24, TL = TTS_ENGINE.render(BLOCKS, EMO, VS, PRON, _prog)
    AUDIO48 = TTS_ENGINE.master(AUDIO24, f"{WORK}/voice.wav", VS, FFMPEG)
else:
    from vgai3 import audio_in
    AUDIO48 = audio_in.convert(AUDIO_FILE, f"{WORK}/voice.wav", FFMPEG, loudnorm=NORMALIZE_AUDIO)
    TR = None
    if TRANSCRIBE:
        pip("faster-whisper")
        TR = audio_in.transcribe(AUDIO48)
    TL = audio_in.build_timeline(AUDIO48, TR, TEXT_WEIGHT)
AUDIO16 = f"{WORK}/voice16k.wav"
run([FFMPEG, "-y", "-loglevel", "error", "-i", AUDIO48, "-ar", "16000", "-ac", "1", AUDIO16], quiet=True)
FPS = p2.FPS
N_FRAMES, DURATION = p2.total_frames(TL, FPS), TL[-1]["t1"]
print(f"\n✅ Voice-over: {vstudio.fmt_time(DURATION)}\n\nEmotion per sentence/segment:")
for it in TL:
    if it["type"] == "speech":
        print(f"  {it['t0']:6.1f}s–{it['t1']:6.1f}s  {it['emotion']:<11} {(it.get('text') or '')[:70]}")
display(Audio(AUDIO48, autoplay=False))
''')

code(r'''
#@title 🎞️ 8. Make the emotion clips (GPU – only the missing ones are generated)
from vgai3 import compose, pipeline3
RUNS = compose.plan_runs(TL)
LABELS = compose.needed_emotions(RUNS)
have = len(PACK.cached())
print(f"This voice-over needs clips for: {', '.join(LABELS)}  ({len(LABELS) * VARIANTS} clips, {have} already saved in the pack)")
print(f"Each clip: {CH.size} px, {CH.frame_num} frames (~{(CH.frame_num - 1) / 16:.0f}s), {CH.steps} steps. Progress is printed per clip; finished clips are kept if the session stops.")
BANK = pipeline3.ensure_clips(PACK, CH, LABELS, VARIANTS, WAN_CFG)
print("✅ Clips ready:", {k: len(v) for k, v in BANK.items()})
''')

code(r'''
#@title 🚀 9. Assemble + lip sync + final MP4 (slow step – resumable, safe to re-run)
from IPython.display import Video, display
CFG = dict(workdir=WORK, ffmpeg=FFMPEG, python=sys.executable, wav2lip_repo=W2L_DIR, wav2lip_ckpt=W2L_CKPT, res=RES, lipsync=LIPSYNC,
           batch=16 if GPU_GB else 8, device="auto", max_part_s=60, fps=FPS)
if not GPU_GB:
    print(f"⏱️ CPU only: lip sync is slow (very roughly {N_FRAMES * 0.08 * (RES / 144.0) ** 1.4 / max(1.0, HW['cpus'] / 2.0) / 60:.0f} min). If the session disconnects just run this cell again – finished parts are kept.")
try:
    PARTS = pipeline3.render_video(CFG, CH, TL, AUDIO16, BANK)
except RuntimeError as err:
    if "NO_FACE" in str(err):
        raise SystemExit("❌ The face could not be tracked in the generated clips. Try IDENTITY_MODE reference, a closer photo, or a different SEED.")
    raise
VIDEO_ONLY = f"{WORK}/video_only.mp4"
p2.concat_parts(PARTS, VIDEO_ONLY, FFMPEG)
stamp = time.strftime("%Y%m%d_%H%M%S")
FINAL = f"{OUT_DIR}/{CH.name}_video_{stamp}.mp4"
p2.mux(VIDEO_ONLY, AUDIO48, FINAL, FFMPEG, reencode=False)
if any(it.get("text") for it in TL if it["type"] == "speech"):
    p2.write_srt(TL, f"{OUT_DIR}/{CH.name}_video_{stamp}.srt")
Path(f"{OUT_DIR}/{CH.name}_video_{stamp}_timeline.json").write_text(json.dumps(
    [dict(t0=round(i["t0"], 2), t1=round(i["t1"], 2), kind=i["type"], emotion=i.get("emotion", ""), text=i.get("text", ""),
          reasons=i.get("reasons", [])) for i in TL], indent=1, ensure_ascii=False))
size_mb = os.path.getsize(FINAL) / 1e6
print(f"✅ {FINAL} ({size_mb:.0f} MB, {vstudio.fmt_time(DURATION)}) – character '{CH.name}', seed {CH.seed}")
if size_mb < 40:
    display(Video(FINAL, embed=True, width=360))
if HW["platform"] == "colab":
    from google.colab import files
    files.download(FINAL)
elif HW["platform"] == "kaggle":
    print("📥 Kaggle: find the file in the Output tab / /kaggle/working.")
print("🔁 Another video with the SAME teacher: run cell 6 and 7 again (new text/audio), then 8 and 9. Clips are reused.")
''')

md(r'''
## 🛠️ Troubleshooting

| Message | Meaning / fix |
|---|---|
| `NO_GPU` | Colab: Runtime → Change runtime type → T4 GPU, then run cells 1, 2, 3 (load) and continue. Kaggle: Settings → Accelerator → GPU T4. |
| `OUT_OF_MEMORY` | The runner already retries with smaller memory blocks. If it still fails: Runtime → Restart session, set `GEN_QUALITY = low` (or `tiny`) and/or `CLIP_SECONDS = 2`, make a **new** character (size is locked per character) and run again. Finished clips are kept. Picking a smaller RESOLUTION does **not** help (it is only the output size). |
| `NO_FACE` | Use a front-facing photo with the whole face visible; in `text` mode the generated person must also face the camera. |
| Face does not look like the photo | Use `IDENTITY_MODE = reference`. In `text` mode fill WHO / OUTFIT / EXTRA precisely. |
| Mouth looks soft | Wav2Lip works at 96 px. Use a closer framing, or RESOLUTION 480. |
| Same movement repeats | CLIP_VARIANTS 2–3 (more GPU time) or split the lecture into shorter chapters. |
| Session disconnected | Run cells 1, 2, 3 (LOAD_FROM = saved pack), 6, 7, 8, 9 again – nothing finished is lost if SAVE_TO_DRIVE was on or you kept the zip. |
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "name": "VideoGenerationAI_v3.ipynb"},
                                    "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "VideoGenerationAI_v3.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote notebook with", len(cells), "cells")
