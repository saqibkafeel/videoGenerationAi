"""Builds VideoGenerationAI_v2.ipynb from the cell sources below. Run: python tools/build_notebook.py"""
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
# 🎓 AI Course Instructor – Version 2 (free GPU **or** CPU)

Turn a **chapter script** + **one instructor photo** into a **natural talking-instructor video** (up to ~10+ minutes per chapter).

**What is new in v2**
- **Script formatting:** `## Heading`, `### Sub-heading`, `---` slide breaks. Headings get a real pause (default 2 s) before the content starts.
- **Human voice (Kokoro v1.0, offline):** voice blending, per-voice presets, **play a demo and a preview of your own script with your settings before you commit**. Every setting explains what ▲ / ▼ does.
- **Pronunciation:** numbers, money, dates, acronyms, links are rewritten for speech; add your own pronunciation dictionary.
- **Emotion per sentence:** each sentence is classified (curious, excited, serious, empathetic …). It controls the pause length and the avatar's motion.
- **Free-tier friendly:** works on CPU. Long videos are rendered in **resumable parts**, so a Colab disconnect does not lose your work.

**How to use:** *Run all* up to cell 5. Then use the panels: pick a voice → listen → **Save** → paste the script → **Analyze** → upload photo → run cells 6–8.

> ⚠️ Be realistic: on the free tier the avatar can do **lip sync, blinking, nods, head tilt and emotion-dependent movement**. It cannot move **hands** or change **facial expressions**; that needs the InfiniteTalk engine on a large GPU (Colab Pro / paid) and is driven by a text prompt, so results vary. No AI video tool can promise zero mistakes, so always watch the result.
''')

code(r'''
#@title ⚙️ 1. Settings + hardware check (run first)
#@markdown **QUALITY**: `eco` = lightest, works on CPU (default). `balanced` / `best` = InfiniteTalk (hands + expressions, needs a big GPU; falls back to eco automatically).
QUALITY = "eco"            #@param ["eco", "balanced", "best"]
ENGINE = "auto"            #@param ["auto", "lite", "infinitetalk"]
RESOLUTION = "auto"        #@param ["auto", "144", "240", "360", "480", "720"]
ADD_MOTION = True          #@param {type:"boolean"}
ADD_BLINK = True           #@param {type:"boolean"}
AUTO_FALLBACK = True       #@param {type:"boolean"}
#@markdown ---
AVATAR_PROMPT = "A person is speaking directly to the camera in a natural, expressive way, with clear lip movements, natural blinking, subtle head movements and relaxed shoulders. Professional lighting, sharp focus, high quality. full of confidence face expressions and hand movements.there must be emotions as per the voice over audio.natural eyes blink" #@param {type:"string"}
#@markdown *Optional: paths to skip the upload prompts (handy on Kaggle)*
IMAGE_PATH = ""            #@param {type:"string"}
SETTINGS_JSON = ""         #@param {type:"string"}
REPO_URL = "https://github.com/saqibkafeel/videoGenerationAi" #@param {type:"string"}

import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

# ---- get the code (version2/vgai) from the repository
_home = "/content" if os.path.isdir("/content") else ("/kaggle/temp" if os.path.isdir("/kaggle/temp") else str(Path.home()))
REPO_DIR = f"{_home}/videoGenerationAi"
if not os.path.isdir(f"{REPO_DIR}/.git"):
    r = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("Could not download the project from GitHub (is Internet ON for this notebook?):\n" + r.stderr[-400:])
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "-q", "--ff-only"], capture_output=True)
V2 = f"{REPO_DIR}/version2"
if V2 not in sys.path:
    sys.path.insert(0, V2)

from vgai import hw
HW = hw.detect(QUALITY, ENGINE)
ENGINE_USED, BASE = HW["engine"], HW["base"]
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

# ---- resolution + InfiniteTalk presets
GPU_GB = HW["gpu_gb"]
RES = int(RESOLUTION) if RESOLUTION != "auto" else (360 if ENGINE_USED == "lite" or QUALITY == "eco" else 480)
STEPS = {"eco": 16, "balanced": 24, "best": 40}[QUALITY]
USE_FP8, LOW_VRAM = GPU_GB < 40, GPU_GB < 70
ROOT, W_IT = f"{BASE}/InfiniteTalk", f"{BASE}/InfiniteTalk/weights"

print(f"🖥️  {HW['platform']} | CPU cores: {HW['cpus']} | RAM: {HW['ram_gb']:.0f} GB | free disk: {HW['free_gb']:.0f} GB")
print(f"🎮 GPU: {HW['gpu_name']} ({GPU_GB:.0f} GB)" if HW["gpu_name"] else "🎮 GPU: none → running on CPU (that is fine)")
for n in HW["notes"]:
    print("ℹ️", n)
print(f"\n✅ Plan: {'LITE engine (lip sync + emotion motion + blinking)' if ENGINE_USED == 'lite' else 'INFINITETALK engine (full-body, GPU)'} | {RES}p")
if ENGINE_USED == "lite" and RES > 480 and not HW["gpu_name"]:
    print("⚠️ 720p/480p on CPU works but is slow. 360p is a good balance.")
''')

code(r'''
#@title 📦 2. Install + download models (runs once, resumes if interrupted)
def pip(*pkgs):
    run([sys.executable, "-m", "pip", "install", "-q", *pkgs], quiet=True)

print("Installing the speech engine and helpers ...")
pip("kokoro-onnx", "num2words", "ipywidgets", "soundfile", "librosa", "scipy", "huggingface_hub", "tqdm")
import importlib.util
if importlib.util.find_spec("cv2") is None:
    pip("opencv-python-headless<5")
if importlib.util.find_spec("torch") is None:
    pip("torch")
if HW["platform"] == "colab":
    from google.colab import output
    output.enable_custom_widget_manager()          # needed so the Voice Studio buttons work in Colab

from vgai import lite_setup, it_setup
LITE_DIR = lite_setup.setup(BASE)                  # Wav2Lip code + weights (about 0.5 GB), also the fallback engine
LOWRES_OK = False
if ENGINE_USED == "infinitetalk":
    print("Installing InfiniteTalk (large download, be patient) ...")
    LOWRES_OK = it_setup.install(BASE, run)
    it_setup.download(BASE, run, USE_FP8, False)
print("✅ Installed. (The Kokoro voice model downloads the first time you press a play button.)")
''')

code(r'''
#@title 🎙️ 3. Voice Studio – choose a voice, listen, adjust, save
from vgai.tts import TTS
from vgai.studio import Studio

TTS_ENGINE = TTS(f"{BASE}/kokoro", f"{BASE}/kokoro/cache")
STUDIO = Studio(TTS_ENGINE, f"{WORK}/studio", FFMPEG, Path(f"{V2}/sample_script.md").read_text())
if SETTINGS_JSON and os.path.exists(SETTINGS_JSON):
    STUDIO.load_settings(json.load(open(SETTINGS_JSON)))
    print("Loaded saved settings from", SETTINGS_JSON)
STUDIO.show_voice()
''')

code(r'''
#@title 📝 4. Paste the chapter voice-over and press "Analyze"
STUDIO.show_script()
''')

code(r'''
#@title 🖼️ 5. Upload the instructor photo (and check the face)
from PIL import Image
from IPython.display import display

def _find(exts):
    found = []
    for r in ["/kaggle/input", "/kaggle/working", "/content", str(Path.cwd())]:
        for e in exts:
            found += glob.glob(f"{r}/**/*.{e}", recursive=True)
    return [f for f in found if "/vgai" not in f and "/videoGenerationAi" not in f and "sample_data" not in f and "/." not in f]

def get_image():
    if IMAGE_PATH and os.path.exists(IMAGE_PATH):
        return IMAGE_PATH
    if HW["platform"] == "colab":
        from google.colab import files
        print("👉 Choose the instructor photo: sharp, front-facing, good light. Half-body framing is best (head + shoulders + hands visible).")
        up = files.upload()
        if up:
            return next(iter(up))
    c = _find(["png", "jpg", "jpeg", "webp"])
    if c:
        print("Found image:", c[0]); return c[0]
    p = input("Path to the instructor image: ").strip().strip('"')
    if not os.path.exists(p):
        raise SystemExit("Image not found. Set IMAGE_PATH in cell 1 or upload the image first.")
    return p

img = Image.open(get_image()).convert("RGB")
img.thumbnail((1600, 1600))
IMG_PATH = f"{WORK}/instructor.png"
img.save(IMG_PATH)

# --- safety check: can we find the face and eyes? (avoids a long render with a bad photo)
import cv2, numpy as np
sys.path.insert(0, LITE_DIR)
from vgai import avatar_lite
bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
rect, eyes = avatar_lite.detect_face(bgr, False, "")
prev = bgr.copy()
if rect is None:
    print("❌ No face found. Use a clearer, front-facing photo with the whole face visible (no sunglasses, face not tiny).")
else:
    cv2.rectangle(prev, rect[:2], rect[2:], (0, 200, 0), 2)
    for (cx, cy, rx, ry) in eyes:
        cv2.ellipse(prev, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (0, 128, 255), 2)
    fw = (rect[2] - rect[0]) / bgr.shape[1]
    print(f"✅ Face found (green) and eyes (orange). Face is {fw * 100:.0f}% of the image width.")
    if fw < 0.12:
        print("⚠️ The face is small in the frame; lip sync will look soft. Crop closer or use a larger photo.")
prev = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
display(Image.fromarray(prev).resize((min(480, prev.shape[1]), int(prev.shape[0] * min(480, prev.shape[1]) / prev.shape[1]))))
''')

code(r'''
#@title 🔊 6. Generate the voice-over (uses your saved settings)
from vgai import script as vscript, emotion as vemotion, pipeline, studio as vstudio
from vgai.normalize import normalize_for_speech
from IPython.display import Audio, display

VS = STUDIO.settings()
if STUDIO.saved is None:
    print("ℹ️ You did not press 'Use these settings for the video', so the current slider values are used.\n")
text = STUDIO.script.value.strip()
if not text:
    raise SystemExit("The script is empty. Paste it in cell 4 first.")
PRON = vstudio.parse_pron(STUDIO.pron.value)
BLOCKS = vscript.parse_script(text)
EMO = vemotion.analyze(BLOCKS, VS.emotion_backend)
t0 = time.time()
def _prog(i, n, t):
    if i == 1 or i % 10 == 0 or i == n:
        print(f"  speech {i}/{n}  ({time.time() - t0:.0f}s)  {t[:60]}")
AUDIO24, TL = TTS_ENGINE.render(BLOCKS, EMO, VS, PRON, _prog)
AUDIO48 = TTS_ENGINE.master(AUDIO24, f"{WORK}/voice.wav", VS, FFMPEG)
AUDIO16 = f"{WORK}/voice16k.wav"
run([FFMPEG, "-y", "-loglevel", "error", "-i", AUDIO48, "-ar", "16000", "-ac", "1", AUDIO16], quiet=True)
N_FRAMES, FPS = pipeline.total_frames(TL), pipeline.FPS
DURATION = TL[-1]["t1"]
labels = {}
for it in TL:
    if it["type"] == "speech":
        labels[it["emotion"]] = labels.get(it["emotion"], 0) + 1
print(f"\n✅ Voice-over: {vstudio.fmt_time(DURATION)} | {sum(labels.values())} sentences | emotions: " + ", ".join(f"{k} {v}" for k, v in sorted(labels.items(), key=lambda x: -x[1])))
# show where the spoken text differs from the written text (numbers, abbreviations, links ...)
diff = [(it["text"], it["spoken"]) for it in TL if it["type"] == "speech" and it["text"].strip().rstrip(".!?") != it["spoken"].strip().rstrip(".!?")]
if diff:
    print(f"\n🔎 {len(diff)} sentences are read differently from how they are written (numbers, abbreviations, symbols). First ones:")
    for a, b in diff[:8]:
        print("  written:", a[:90], "\n  spoken :", b[:90], "\n")
    print("   If a word is read wrongly, add it to the Pronunciation dictionary in cell 4 and run this cell again (cached, fast).")
display(Audio(AUDIO48, autoplay=False))
''')

code(r'''
#@title 🚀 7. Generate the video (slow step – safe to re-run, it resumes)
ENGINE_FINAL = ENGINE_USED
PARTS = None
est_frame = (0.02 if GPU_GB else 0.08 * (RES / 144.0) ** 1.4 / max(1.0, HW["cpus"] / 2.0))
if ENGINE_USED == "lite":
    print(f"⏱️ Rough time: {N_FRAMES * est_frame / 60:.0f} min on this machine (resumable; re-run this cell if the session disconnects).")
LITE_CFG = dict(repo=LITE_DIR, checkpoint=f"{LITE_DIR}/checkpoints/wav2lip_gan.pth", image=IMG_PATH, workdir=WORK, res=min(max(RES, 144), 720),
                fps=FPS, ffmpeg=FFMPEG, python=sys.executable, script=f"{V2}/vgai/avatar_lite.py", motion=ADD_MOTION, blink=ADD_BLINK,
                batch=16 if GPU_GB else 8, device="auto", max_part_s=60)
try:
    if ENGINE_USED == "lite":
        PARTS = pipeline.render_lite(LITE_CFG, TL, AUDIO16)
    else:
        it_cfg = dict(root=ROOT, W=W_IT, image=IMG_PATH, workdir=WORK, res=RES if (RES >= 480 or LOWRES_OK) else 480, fps=FPS, python=sys.executable,
                      env={"PYTHONPATH": f"{BASE}/stubs:{ROOT}", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                      steps=STEPS, teacache=QUALITY != "best", fp8=USE_FP8, low_vram=LOW_VRAM, lora=False,
                      sample_shift=7 if RES <= 480 else 11, base_prompt=AVATAR_PROMPT, max_part_s=20)
        try:
            PARTS = pipeline.render_infinitetalk(it_cfg, TL, AUDIO16)
        except Exception as err:
            print("\n❌ InfiniteTalk failed:", str(err)[-700:])
            if not AUTO_FALLBACK:
                raise
            print("\n↩️ AUTO_FALLBACK is on → continuing with the lite engine.\n")
            ENGINE_FINAL = "lite"
            PARTS = pipeline.render_lite(LITE_CFG, TL, AUDIO16)
except RuntimeError as err:
    msg = str(err)
    if "NO_FACE" in msg:
        raise SystemExit("❌ No face found in the photo. Use a clearer front-facing portrait.")
    raise
VIDEO_ONLY = f"{WORK}/video_only.mp4"
pipeline.concat_parts(PARTS, VIDEO_ONLY, FFMPEG)
print(f"\n✅ Video frames ready ({len(PARTS)} parts, engine: {ENGINE_FINAL}).")
''')

code(r'''
#@title 🎞️ 8. Final MP4 + subtitles – preview and download
from IPython.display import Video, display
stamp = time.strftime("%Y%m%d_%H%M%S")
FINAL = f"{OUT_DIR}/instructor_video_{stamp}.mp4"
pipeline.mux(VIDEO_ONLY, AUDIO48, FINAL, FFMPEG, reencode=(ENGINE_FINAL != "lite"))
SRT = f"{OUT_DIR}/instructor_video_{stamp}.srt"
pipeline.write_srt(TL, SRT)
pipeline.write_report(BLOCKS, EMO, TL, f"{OUT_DIR}/instructor_video_{stamp}_timeline.json")
size_mb = os.path.getsize(FINAL) / 1e6
print(f"✅ {FINAL} ({size_mb:.0f} MB, {vstudio.fmt_time(DURATION)})\n   subtitles: {SRT}")
if size_mb < 40:
    display(Video(FINAL, embed=True, width=480))
if HW["platform"] == "colab":
    from google.colab import files
    files.download(FINAL); files.download(SRT)
elif HW["platform"] == "kaggle":
    print("📥 Kaggle: open the Output tab / file browser under /kaggle/working to download the files.")
else:
    print("📥 Download the files from the paths above.")
''')

md(r'''
### ✅ Done
- Another chapter with the **same voice and photo**: edit the script in cell 4, then run cells **6 → 8**.
- Change voice/pauses: go back to cell 3, listen, **Save**, then run **6 → 8**.
- Session disconnected during cell 7? Run cells **1, 2, 3, 4, 5, 6, 7** again — finished parts are skipped.
''')

for i, c in enumerate(cells):
    c["id"] = f"cell{i:02d}"
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "name": "VideoGenerationAI_v2.ipynb"},
                   "kaggle": {"accelerator": "none", "isInternetEnabled": True},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": cells}
out = HERE / "VideoGenerationAI_v2.ipynb"
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out, len(cells), "cells")
