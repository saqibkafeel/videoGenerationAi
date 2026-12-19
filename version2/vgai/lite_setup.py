"""Lite avatar engine setup: Wav2Lip code (GitHub) + checkpoints (Hugging Face mirror)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable


def setup(base: str, model: str = "wav2lip_gan", log: Callable = print) -> str:
    """Return the Wav2Lip repo directory with checkpoint + face-detector weights in place."""
    repo = Path(base) / "wav2lip"
    if not (repo / "models").is_dir():
        r = subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Rudrabha/Wav2Lip.git", str(repo)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("Could not download the Wav2Lip code from GitHub: " + r.stderr[-300:])
    (repo / "checkpoints").mkdir(exist_ok=True)
    from huggingface_hub import hf_hub_download
    for rel, dst in ((f"checkpoints/{model}.pth", repo / "checkpoints" / f"{model}.pth"),
                     ("face_detection/detection/sfd/s3fd.pth", repo / "face_detection/detection/sfd/s3fd.pth")):
        if dst.exists() and dst.stat().st_size > 1_000_000:
            continue
        log(f"downloading {rel} ...")
        p = hf_hub_download("camenduru/Wav2Lip", rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst)
    return str(repo)
