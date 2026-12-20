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


# ------------------------------------------------------------------ building one clip
def prepare_reference(ref_path: str, frame_num: int, size, device):
    """What WanVace.prepare_source does for 'no source video + one reference photo', but for ANY size.
    (The official method refuses every size except 480x832 and 720x1280.) The photo must already have the exact size."""
    import numpy as np
    import torch
    from PIL import Image
    W, H = size
    sv = torch.zeros((3, frame_num, H, W), device=device)
    sm = torch.ones_like(sv)
    im = Image.open(ref_path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BICUBIC)
    ref = torch.from_numpy(np.asarray(im).copy()).float().div(127.5).sub(1.0).permute(2, 0, 1).unsqueeze(1).to(device)   # 3,1,H,W in [-1,1]
    return [sv], [sm], [[ref]]


def make_clip_fn(pipe, mode: str, job: dict, prompt: str, seed: int, neg: str, size, dev):
    def make():
        kw = dict(size=size, frame_num=job["frame_num"], shift=job["shift"], sample_solver="unipc", sampling_steps=job["steps"],
                  guide_scale=job["guide_scale"], n_prompt=neg, seed=seed, offload_model=False)
        if mode == "reference":
            sv, sm, sr = prepare_reference(job["reference"], job["frame_num"], size, dev)
            return pipe.generate(prompt, sv, sm, sr, **kw)
        return pipe.generate(prompt, **kw)
    return make


# ------------------------------------------------------------------ progress
def progress(iterable, *a, **k):
    """Replacement for tqdm inside Wan: one clear log line per denoising step with a time estimate
    (tqdm's carriage-return bar never reaches the notebook, which looked like a hang)."""
    items = list(iterable)
    n = len(items)
    t0 = time.time()
    for i, x in enumerate(items, 1):
        yield x
        el = time.time() - t0
        left = el / i * (n - i)
        extra = ""
        if i == 2 and left > 25 * 60:
            extra = "  <- slow on this GPU; consider GEN_QUALITY=low, CLIP_SECONDS=2 or fewer STEPS"
        log(f"   sampling step {i}/{n}  {el:.0f}s elapsed, about {left / 60:.1f} min left for this clip{extra}")


# ------------------------------------------------------------------ memory-safe generation
def _is_oom(e: BaseException) -> bool:
    import torch
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def _cleanup():
    import torch
    gc.collect()
    try:                                     # give freed memory back to the OS (keeps the 12 GB RAM machine healthy)
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick_dtype(precision: str):
    """bf16 on GPUs that have it natively (A100, L4, ...). On a T4 (no bf16 tensor cores) 'auto' uses fp16, which is much faster."""
    import torch
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    try:
        major = torch.cuda.get_device_capability(0)[0]
    except Exception:  # noqa: BLE001
        major = 8
    return torch.bfloat16 if major >= 8 else torch.float16


def video_ok(video) -> bool:
    import torch
    return bool(torch.isfinite(video).all().item()) and float(video.float().std().item()) > 0.02


def generate_with_retries(make_video, pipe, attn, base_budget: int, log=log, max_tries: int = 4):
    """Runs make_video() and survives the two things that go wrong on small GPUs:
    1. out-of-memory -> free memory, halve the attention memory budget, try the same clip again (same settings, same result);
    2. fp16 overflow (NaN / flat picture) -> switch to bf16 and try again.
    Returns the video tensor. Raises RuntimeError('OUT_OF_MEMORY ...') if all tries fail."""
    import torch
    budget = base_budget
    last = None
    for attempt in range(1, max_tries + 1):
        attn.set_budget(budget)
        try:
            video = make_video()
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            last = e
            log(f"   GPU memory full (try {attempt}/{max_tries}); freeing memory and using {budget // 2 // 1_000_000} MB attention blocks")
            _cleanup()                     # the model stays on the GPU (moving 8 GB to a 12 GB RAM machine could crash the session)
            budget //= 2
            continue
        if not video_ok(video):
            if pipe.param_dtype == torch.float16:
                log("   fp16 gave an invalid picture (overflow) - switching to bf16 for this and the next clips")
                pipe.param_dtype = torch.bfloat16
                del video
                _cleanup()
                continue
            raise RuntimeError("The generated clip is invalid (NaN or flat). Try another SEED or more STEPS.")
        return video
    raise RuntimeError("OUT_OF_MEMORY: " + str(last)[:200])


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
    from wan.configs import WAN_CONFIGS
    from wan.modules.tokenizers import HuggingfaceTokenizer
    from vgai3 import wan_attn
    mode = job["mode"]
    cfg = WAN_CONFIGS["t2v-1.3B"]
    ckpt = job["ckpt_dir"]
    dev = torch.device("cuda:0")
    neg = (cfg.sample_neg_prompt + ", " + job["negative"]).strip(", ") if job.get("negative") else cfg.sample_neg_prompt
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB)")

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
    t2v_mod.tqdm = progress
    vace_mod.tqdm = progress
    wan_attn.install()                      # memory-safe attention (also replaces the flash_attn requirement)

    dtype = pick_dtype(job.get("precision", "auto"))
    cfg.param_dtype = dtype
    log(f"step 2/3: loading the video model (precision {str(dtype).replace('torch.', '')})")
    common = dict(config=cfg, checkpoint_dir=ckpt, device_id=0, rank=0, t5_fsdp=False, dit_fsdp=False, use_usp=False, t5_cpu=False)
    pipe = wan.WanVace(**common) if mode == "reference" else wan.WanT2V(**common)
    _cleanup()                              # the video model stays on the GPU the whole time (a CPU copy would need 8+ GB of the 12 GB RAM)
    W, H = (int(v) for v in job["size"].split("*"))
    size = (W, H)
    free, total = torch.cuda.mem_get_info()
    model_bytes = sum(p.numel() * p.element_size() for p in pipe.model.parameters())
    on_gpu = next(pipe.model.parameters()).is_cuda
    base_budget = int(min(2.0e9, max(0.25e9, 0.10 * (free if on_gpu else free - model_bytes))))
    log(f"   GPU memory free {free / 1e9:.1f} GB with the video model ({model_bytes / 1e9:.1f} GB) loaded (attention block budget {base_budget // 1_000_000} MB)")
    log(f"step 3/3: generating {len(todo)} clip(s) at {W}x{H}, {job['frame_num']} frames, {job['steps']} steps")
    for i, c in enumerate(todo):
        t1 = time.time()
        log(f"CLIP {i + 1}/{len(todo)}: {c['label']}")
        torch.cuda.reset_peak_memory_stats()
        log("   preparing (VAE encode / moving model to GPU) ...")

        make = make_clip_fn(pipe, mode, job, c["prompt"], c["seed"], neg, size, dev)

        try:
            video = generate_with_retries(make, pipe, wan_attn, base_budget)
        except RuntimeError as e:
            if str(e).startswith("OUT_OF_MEMORY"):
                log("OUT_OF_MEMORY on the GPU even with the smallest blocks. Lower GEN_QUALITY or CLIP_SECONDS, restart the session and run again.")
                return 3
            raise
        log("   writing clip ...")
        write_mp4(video, c["out"], cfg.sample_fps, job.get("ffmpeg", "ffmpeg"))
        del video
        _cleanup()
        el = time.time() - t0
        log(f"   clip done in {time.time() - t1:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB "
            f"({i + 1}/{len(todo)}; about {(el / (i + 1)) * (len(todo) - i - 1) / 60:.0f} min left)")
    log("all clips finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
