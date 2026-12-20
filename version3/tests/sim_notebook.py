"""Runs every code cell of VideoGenerationAI_v3.ipynb end to end with TEST-ONLY stand-ins (fake Wan clips, stand-in Wav2Lip weights).
Usage: python tests/sim_notebook.py   (env: S=<scratchpad with kmodels/, w2l_t/, t/face.png>)"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
REPO = V3.parent
S = Path(os.environ["S"])
home = Path(tempfile.mkdtemp())
os.environ["HOME"] = str(home)
(home / "videoGenerationAi").symlink_to(REPO)
os.environ["VGAI3_RUNNER_MODULE"] = "fake_wan_runner"
os.environ["PYTHONPATH"] = str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["FAKE_FACE"] = str(S / "t" / "face.png")
sys.path.insert(0, str(V3)); sys.path.insert(0, str(REPO / "version2"))

nb = json.load(open(V3 / "VideoGenerationAI_v3.ipynb"))
code = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}


def setp(src, **kv):
    for k, v in kv.items():
        src, n = re.subn(rf"^{k} = [^\n#]*", f"{k} = {v!r}", src, count=1, flags=re.M)
        assert n == 1, k
    return src


def X(i, **kv):
    print(f"\n######## cell {i + 1}")
    exec(compile(setp(code[i], **kv), f"cell{i + 1}", "exec"), ns)


mode = sys.argv[1] if len(sys.argv) > 1 else "reference"
X(0, IDENTITY_MODE=mode, RESOLUTION=(sys.argv[2] if len(sys.argv) > 2 else "144"), STEPS=15, CLIP_VARIANTS=1)
os.makedirs(ns["BASE"] + "/kokoro", exist_ok=True)
for f in (S / "kmodels").iterdir():
    d = Path(ns["BASE"]) / "kokoro" / f.name
    if not d.exists():
        d.symlink_to(f)
from vgai import lite_setup
from vgai3 import wan_setup
lite_setup.setup = lambda base, *a, **k: str(S / "w2l_t")
wan_setup.wan_code = lambda base, *a, **k: str(S / "wan21")
shutil_ck = S / "w2l_t" / "checkpoints"
shutil_ck.mkdir(exist_ok=True)
if not (shutil_ck / "wav2lip_gan.pth").exists():
    (shutil_ck / "wav2lip_gan.pth").symlink_to(S / "t" / "fake_wav2lip.pth")
X(1)
X(2, IMAGE_PATH=str(S / "t" / "face.png"), WHO="a man in his 40s with short hair", OUTFIT="a white spacesuit")
X(3, PREVIEW_COUNT=2)
X(4, CHOSEN_LOOK=2, EXPORT_ZIP=True)
assert (Path(ns["PACK"].root) / "character.json").is_file()
print("locked seed", ns["CH"].seed, "cached clips", ns["PACK"].cached())
assert len(ns["PACK"].cached()) == 1, "chosen preview must be reused as the confident clip"

# ---- video 1: text input
X(5, INPUT_MODE="text")
ns["STUDIO"].script.value = (REPO / "version2" / "tests" / "sample_text.md").read_text()[:900]
X(6)
X(7)
X(8)
v1 = ns["FINAL"]
print("VIDEO 1", v1)

# ---- video 2: SAME character, uploaded audio
import numpy as np, soundfile as sf
t = np.arange(48000 * 6) / 48000.0
sf.write(str(home / "my_voice.wav"), (0.3 * np.sin(2 * np.pi * (150 + 40 * np.sin(t * 2)) * t) * (np.sin(t * 3) > -0.6)).astype(np.float32), 48000)
X(5, INPUT_MODE="audio", AUDIO_PATH=str(home / "my_voice.wav"), TRANSCRIBE=False)
n_before = len(ns["PACK"].cached())
X(6)
X(7)
X(8)
X(9) if len(code) > 9 else None
print("VIDEO 2", ns["FINAL"], "clips in pack:", n_before, "->", len(ns["PACK"].cached()))

# ---- reload the saved pack as a brand-new session would
from vgai3.character import Pack
p2 = Pack(ns["PACK"].root)
ch2 = p2.load()
assert ch2.identity == ns["CH"].identity and ch2.seed == ns["CH"].seed
print("reloaded pack OK; identity identical:", ch2.identity == ns["CH"].identity)
for f in (v1, ns["FINAL"]):
    assert os.path.getsize(f) > 5000
print("SIM PASSED")
