"""InfiniteTalk (GPU engine) install, model download and the 144p/240p/360p patch. Only used when the hardware allows it."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

REPO = "https://github.com/MeiGen-AI/InfiniteTalk.git"

LOWRES_PY = '''import math


def make_buckets(name):
    """Extra small resolution buckets: infinitetalk-144 / -240 / -360 (square area, side = 4/3 * N)."""
    n = int(name.split("-")[-1])
    side = n * 4 / 3.0
    area = side * side
    out = {}
    for r in (0.5, 0.5625, 0.625, 0.75, 0.8, 1.0, 1.25, 1.333, 1.6, 1.778, 2.0):  # h / w
        h = max(16, int(round(math.sqrt(area * r) / 16.0)) * 16)
        w = max(16, int(round(math.sqrt(area / r) / 16.0)) * 16)
        out[str(r)] = [[h, w]]
    return out
'''
CFG_PATCH = '''

# LOWRES_PATCH: extra small sizes added by videoGenerationAi
try:
    for _n, _s in (("infinitetalk-144", 192), ("infinitetalk-240", 320), ("infinitetalk-360", 480)):
        SIZE_CONFIGS[_n] = (_s, _s)
    SUPPORTED_SIZES["infinitetalk-14B"] = tuple(SUPPORTED_SIZES["infinitetalk-14B"]) + (
        "infinitetalk-144", "infinitetalk-240", "infinitetalk-360")
except Exception as _e:  # noqa: BLE001
    print("low-resolution patch skipped:", _e)
'''
STUB = '''
def get_sequence_parallel_rank(): return 0
def get_sequence_parallel_world_size(): return 1
def get_sp_group(): return None
def __getattr__(name):
    def _unsupported(*a, **k):
        raise RuntimeError("Multi-GPU (xfuser) is not available in this single-GPU setup")
    return _unsupported
'''
SMOKE = '''
import re, subprocess, sys
MAP = {"cv2": "opencv-python", "skimage": "scikit-image", "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit-learn"}
for attempt in range(12):
    r = subprocess.run([sys.executable, "-c", "import generate_infinitetalk"], cwd=sys.argv[1], capture_output=True, text=True)
    if r.returncode == 0:
        print("import check OK"); sys.exit(0)
    m = re.search(r"No module named '([^']+)'", r.stderr)
    if not m or m.group(1).split(".")[0] in ("wan", "src"):
        print(r.stderr[-3500:]); sys.exit(1)
    mod = m.group(1).split(".")[0]
    pkg = MAP.get(mod, mod)
    print("missing module", mod, "-> installing", pkg, flush=True)
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", pkg]).returncode != 0:
        print("could not install", pkg); print(r.stderr[-3500:]); sys.exit(1)
sys.exit(1)
'''
INSTALL_SH = r'''
set -e
cd "$BASE"
if [ ! -d InfiniteTalk ]; then git clone --depth 1 https://github.com/MeiGen-AI/InfiniteTalk.git; fi
(apt-get -qq update && apt-get -qq install -y libsndfile1 espeak-ng) >/dev/null 2>&1 || true
pip install -q -U torch torchvision torchaudio xformers
pip install -q -U ninja psutil packaging wheel
cd "$BASE/InfiniteTalk"
grep -v -i -E '^(xfuser|gradio|dashscope|decord|torch|torchvision|torchaudio|xformers)' requirements.txt \
  | sed -E 's/[[:space:]]*[<>=!~].*$//; s/[[:space:]]+$//' | grep -v '^[[:space:]]*$' > "$BASE/requirements_latest.txt" || true
while read -r pkg; do pip install -q -U "$pkg" || echo "WARN: could not install $pkg"; done < "$BASE/requirements_latest.txt"
pip install -q -U librosa soundfile pyloudnorm einops edge-tts huggingface_hub kokoro "misaki[en]"
'''
DL_PY = '''
import sys
from huggingface_hub import snapshot_download, hf_hub_download
W, use_quant, use_lora = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
snapshot_download("Wan-AI/Wan2.1-I2V-14B-480P", local_dir=W + "/Wan2.1-I2V-14B-480P")
snapshot_download("TencentGameMate/chinese-wav2vec2-base", local_dir=W + "/chinese-wav2vec2-base")
hf_hub_download("TencentGameMate/chinese-wav2vec2-base", "model.safetensors", revision="refs/pr/1", local_dir=W + "/chinese-wav2vec2-base")
snapshot_download("MeiGen-AI/InfiniteTalk", local_dir=W + "/InfiniteTalk",
                  allow_patterns=["single/*"] + (["quant_models/infinitetalk_single_*"] if use_quant else []))
if use_lora:
    hf_hub_download("vrgamedevgirl84/Wan14BT2VFusioniX", "FusionX_LoRa/Wan2.1_I2V_14B_FusionX_LoRA.safetensors", local_dir=W)
print("ALL MODELS READY")
'''


def patch_lowres(root: str) -> bool:
    cfg, mt = Path(root) / "wan/configs/__init__.py", Path(root) / "wan/multitalk.py"
    try:
        s = mt.read_text()
        if "wan.lowres" not in s:
            new, n = re.subn(r"^(\s*)if size_buckget == 'infinitetalk-480':",
                             r"\1if size_buckget in ('infinitetalk-144', 'infinitetalk-240', 'infinitetalk-360'):\n"
                             r"\1    from wan.lowres import make_buckets\n\1    bucket_config = make_buckets(size_buckget)\n"
                             r"\1elif size_buckget == 'infinitetalk-480':", s, count=1, flags=re.M)
            if n != 1:
                return False
            mt.write_text(new)
        (Path(root) / "wan/lowres.py").write_text(LOWRES_PY)
        c = cfg.read_text()
        if "LOWRES_PATCH" not in c:
            cfg.write_text(c + CFG_PATCH)
        return True
    except Exception as e:  # noqa: BLE001
        print("low-res patch failed:", e)
        return False


def install(base: str, run: Callable, log: Callable = print) -> bool:
    """Install InfiniteTalk. Returns True if low-res sizes are available."""
    root, stubs = f"{base}/InfiniteTalk", f"{base}/stubs"
    mark = Path(base) / ".it_installed"
    if mark.exists():
        return patch_lowres(root)
    run(["bash", "-c", INSTALL_SH], env={"BASE": base})
    ok = patch_lowres(root)
    os.makedirs(f"{stubs}/xfuser/core/distributed", exist_ok=True)
    for p, txt in (("xfuser/__init__.py", ""), ("xfuser/core/__init__.py", ""), ("xfuser/core/distributed/__init__.py", STUB),
                   ("xfuser/core/long_ctx_attention.py", STUB)):
        Path(f"{stubs}/{p}").write_text(txt)
    chk = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available())"], capture_output=True, text=True)
    if not chk.stdout.strip().endswith("True"):
        log("CUDA not usable with the default PyTorch build, retrying with the CUDA 12.6 build...")
        run(["pip", "install", "-q", "-U", "torch", "torchvision", "torchaudio", "xformers", "--index-url",
             "https://download.pytorch.org/whl/cu126"])
    Path(f"{base}/smoke.py").write_text(SMOKE)
    run([sys.executable, f"{base}/smoke.py", root], env={"PYTHONPATH": f"{stubs}:{root}"})
    mark.touch()
    return ok


def download(base: str, run: Callable, fp8: bool, lora: bool):
    Path(f"{base}/dl_it.py").write_text(DL_PY)
    run([sys.executable, f"{base}/dl_it.py", f"{base}/InfiniteTalk/weights", "1" if fp8 else "0", "1" if lora else "0"],
        env={"HF_HUB_DISABLE_PROGRESS_BARS": "1"})
