"""GPU stage: generate motion clips with Wan2.1 (T2V-1.3B or VACE-1.3B). Runs as a separate process:

    python -m vgai3.wan_runner job.json

Why this file exists: the official Wan code builds the 11.4 GB text encoder on the CPU and then loads another 11.4 GB
state dict next to it (about 23 GB of RAM, but free Colab has 12.7 GB). Here the text encoder is loaded once, straight
onto the GPU, used to encode every prompt of the job, and then freed. Wan's own code is then given those cached
encodings instead of its text encoder, so the rest of Wan runs unchanged.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


def log(*a):
    print("[wan]", *a, flush=True)


# ------------------------------------------------------------------ low-RAM text encoding
def load_t5_low_ram(ckpt_path: str, dtype, device, t5_kwargs: Optional[dict] = None):
    """Build umt5-xxl encoder on the meta device (no memory), memory-map the weights, attach them, move to `device`."""
    import torch
    from wan.modules.t5 import umt5_xxl
    kw = dict(encoder_only=True, return_tokenizer=False, dtype=dtype, device="meta")
    kw.update(t5_kwargs or {})
    model = umt5_xxl(**kw).eval().requires_grad_(False)
    try:
        sd = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # noqa: BLE001  (old non-zip checkpoint format cannot be memory-mapped)
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, assign=True)
    del sd
    if any(b.is_meta for b in model.buffers()) or any(p.is_meta for p in model.parameters()):
        raise RuntimeError("Text encoder weights did not fully load (checkpoint does not match the model).")
    return model.to(device)


def encode_prompts(texts: List[str], ckpt_path: str, tokenizer, text_len: int, dtype, device, t5_kwargs: Optional[dict] = None) -> Dict[str, "object"]:
    """text -> context tensor (cpu), exactly as Wan's T5EncoderModel.__call__ would return it."""
    import torch
    model = load_t5_low_ram(ckpt_path, dtype, device, t5_kwargs)
    out = {}
    with torch.no_grad():
        for t in dict.fromkeys(texts):
            ids, mask = tokenizer([t], return_mask=True, add_special_tokens=True)
            ids, mask = ids.to(device), mask.to(device)
            n = int(mask.gt(0).sum(dim=1).long()[0])
            ctx = model(ids, mask)[0][:n]
            out[t] = ctx.detach().to("cpu")
    del model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return out


class _NoOp:
    def to(self, *a, **k):
        return self

    def cpu(self):
        return self


def make_cached_encoder(store: Dict[str, "object"]):
    class CachedT5:
        """Drop-in for wan.modules.t5.T5EncoderModel that returns pre-computed encodings."""

        def __init__(self, *a, **k):
            self.model = _NoOp()

        def __call__(self, texts, device):
            miss = [t for t in texts if t not in store]
            if miss:
                raise KeyError("Prompt was not pre-encoded: " + miss[0][:80])
            return [store[t].to(device) for t in texts]
    return CachedT5


# ------------------------------------------------------------------ video writing
def write_mp4(video, out: str, fps: int, ffmpeg: str = "ffmpeg", crf: int = 14):
    """video: torch tensor (C, N, H, W) in [-1, 1] -> h264 mp4 (written to a temp name, then renamed: no half files)."""
    import numpy as np
    arr = ((video.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()  # N,H,W,C (rgb)
    n, h, w, _ = arr.shape
    tmp = out + ".part.mp4"
    p = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", tmp],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(arr).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg could not write the clip")
    os.replace(tmp, out)


# ------------------------------------------------------------------ main
def main(job_path: str) -> int:
    job = json.load(open(job_path))
    sys.path.insert(0, job["wan_repo"])
    import torch
    if not torch.cuda.is_available():
        log("NO_GPU: Wan2.1 needs a GPU. In Colab choose Runtime > Change runtime type > T4 GPU.")
        return 2
    todo = [c for c in job["clips"] if not (os.path.exists(c["out"]) and os.path.getsize(c["out"]) > 10000)]
    if not todo:
        log("all clips already exist (resume) - nothing to do")
        return 0
    import wan
    from wan.configs import SIZE_CONFIGS, WAN_CONFIGS
    from wan.modules.tokenizers import HuggingfaceTokenizer
    mode = job["mode"]
    cfg = WAN_CONFIGS["t2v-1.3B"]
    ckpt = job["ckpt_dir"]
    dev = torch.device("cuda:0")
    neg = (cfg.sample_neg_prompt + ", " + job["negative"]).strip(", ") if job.get("negative") else cfg.sample_neg_prompt

    t0 = time.time()
    log(f"step 1/3: encoding {len(todo)} prompt(s) with the text encoder (11 GB, loaded straight to the GPU)")
    tok = HuggingfaceTokenizer(name=os.path.join(ckpt, cfg.t5_tokenizer), seq_len=cfg.text_len, clean="whitespace")
    store = encode_prompts([c["prompt"] for c in todo] + [neg], os.path.join(ckpt, cfg.t5_checkpoint), tok, cfg.text_len, cfg.t5_dtype, dev)
    log(f"   done in {time.time() - t0:.0f}s, text encoder freed")

    import wan.text2video as t2v_mod
    import wan.vace as vace_mod
    Cached = make_cached_encoder(store)
    t2v_mod.T5EncoderModel = Cached
    vace_mod.T5EncoderModel = Cached

    log("step 2/3: loading the video model")
    common = dict(config=cfg, checkpoint_dir=ckpt, device_id=0, rank=0, t5_fsdp=False, dit_fsdp=False, use_usp=False, t5_cpu=False)
    pipe = wan.WanVace(**common) if mode == "reference" else wan.WanT2V(**common)
    size = SIZE_CONFIGS[job["size"]]
    log("step 3/3: generating clips")
    for i, c in enumerate(todo):
        t1 = time.time()
        log(f"CLIP {i + 1}/{len(todo)}: {c['label']}")
        try:
            kw = dict(size=size, frame_num=job["frame_num"], shift=job["shift"], sample_solver="unipc", sampling_steps=job["steps"],
                      guide_scale=job["guide_scale"], n_prompt=neg, seed=c["seed"], offload_model=True)
            if mode == "reference":
                sv, sm, sr = pipe.prepare_source([None], [None], [[job["reference"]]], job["frame_num"], size, dev)
                video = pipe.generate(c["prompt"], sv, sm, sr, **kw)
            else:
                video = pipe.generate(c["prompt"], **kw)
        except torch.cuda.OutOfMemoryError:
            log("OUT_OF_MEMORY on the GPU. Lower 'steps' will not help; restart the runtime and run again (finished clips are kept).")
            return 3
        write_mp4(video, c["out"], cfg.sample_fps, job.get("ffmpeg", "ffmpeg"))
        del video
        gc.collect()
        torch.cuda.empty_cache()
        el = time.time() - t0
        log(f"   clip done in {time.time() - t1:.0f}s ({(i + 1)}/{len(todo)}; about {(el / (i + 1)) * (len(todo) - i - 1) / 60:.0f} min left)")
    log("all clips finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
