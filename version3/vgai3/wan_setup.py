"""Install Wan2.1 code + dependencies and download the chosen model (T2V-1.3B 17.5 GB or VACE-1.3B 19.0 GB)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

REPOS = {"text": "Wan-AI/Wan2.1-T2V-1.3B", "reference": "Wan-AI/Wan2.1-VACE-1.3B"}
SIZE_GB = {"text": 17.6, "reference": 19.1}
# Only what Wan 1.3B needs (flash_attn, gradio, dashscope and a torch re-install are deliberately left out:
# Wan falls back to PyTorch attention, and Colab/Kaggle already ship torch).
PIP = ["diffusers", "transformers", "tokenizers", "accelerate", "einops", "easydict", "ftfy", "imageio", "imageio-ffmpeg",
       "safetensors", "huggingface_hub", "tqdm", "opencv-python-headless<5", "soundfile", "librosa", "sentencepiece", "protobuf"]


def pip_install(pkgs, log: Callable = print):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", *pkgs], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("pip install failed: " + r.stderr[-500:])


def wan_code(base: str, log: Callable = print) -> str:
    repo = Path(base) / "Wan2.1"
    if not (repo / "wan" / "__init__.py").is_file():
        if repo.exists():
            shutil.rmtree(repo)
        r = subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Wan-Video/Wan2.1.git", str(repo)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("Could not download the Wan2.1 code from GitHub: " + r.stderr[-300:])
    return str(repo)


def download_model(base: str, mode: str, log: Callable = print) -> str:
    """Download only the needed files (no demo videos, no README). Resumes automatically if interrupted."""
    from huggingface_hub import snapshot_download
    dst = Path(base) / ("Wan2.1-T2V-1.3B" if mode == "text" else "Wan2.1-VACE-1.3B")
    needed = ["diffusion_pytorch_model.safetensors", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "config.json"]
    if all((dst / n).is_file() for n in needed) and (dst / "google" / "umt5-xxl").is_dir():
        return str(dst)
    log(f"downloading {REPOS[mode]} (~{SIZE_GB[mode]:.1f} GB) - this is the long step, only needed once ...")
    snapshot_download(REPOS[mode], local_dir=str(dst), allow_patterns=["*.safetensors", "*.json", "*.pth", "google/**"],
                      ignore_patterns=["assets/*", "examples/*", "*.md", "*.mp4"])
    missing = [n for n in needed if not (dst / n).is_file()]
    if missing:
        raise RuntimeError(f"Download incomplete, missing: {missing}. Run the cell again (it resumes).")
    return str(dst)


def setup(base: str, mode: str, log: Callable = print):
    """Returns (wan_repo_dir, checkpoint_dir)."""
    log("installing Wan dependencies ...")
    pip_install(PIP, log)
    repo = wan_code(base, log)
    return repo, download_model(base, mode, log)
