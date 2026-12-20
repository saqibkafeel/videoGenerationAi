"""Runs the REAL Wan2.1 generate() code (WanT2V and WanVace) end to end on CPU with a tiny random model and a fake VAE,
through this project's runner helpers (own reference preparation, chunked attention, progress, retries, mp4 writer).
It checks shapes, sizes (352x624 style, not only 480x832), that nothing raises, and that the written clip is valid.
Needs env WAN_REPO (a clone of Wan-Video/Wan2.1). Run:  WAN_REPO=... python tests/test_wan_pipeline_cpu.py"""
import os
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
WAN = os.environ.get("WAN_REPO")
if not WAN:
    print("skipped: set WAN_REPO")
    sys.exit(0)

import cv2
import numpy as np
import torch
import torch.nn.functional as F

torch.cuda.current_device = lambda: 0
torch.cuda.synchronize = lambda *a, **k: None
try:
    import torchvision  # noqa: F401
except ImportError:
    import importlib.machinery
    for m in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional"):
        mod = types.ModuleType(m); mod.__spec__ = importlib.machinery.ModuleSpec(m, None); mod.__path__ = []
        sys.modules[m] = mod
    sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
    sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
sys.path.insert(0, WAN)

import vgai3  # noqa: F401
from vgai3 import wan_attn, wan_runner
from vgai3.character import Character, Pack, fit_reference
import wan.text2video as t2v_mod
import wan.vace as vace_mod
from wan.modules.model import WanModel
from wan.modules.vace_model import VaceWanModel

wan_attn.install()
t2v_mod.tqdm = wan_runner.progress
vace_mod.tqdm = wan_runner.progress
TMP = Path(tempfile.mkdtemp())
TEXT_DIM = 48


class FakeVAE:
    class model:
        z_dim = 16

    def encode(self, videos):
        out = []
        for v in videos:                                   # [3, F, H, W] -> [16, (F-1)//4+1, H/8, W/8]
            f = v.shape[1]
            t = (f - 1) // 4 + 1
            x = F.adaptive_avg_pool3d(v.unsqueeze(0), (t, v.shape[2] // 8, v.shape[3] // 8))[0]
            out.append(x.repeat(6, 1, 1, 1)[:16])
        return out

    def decode(self, zs):
        out = []
        for z in zs:                                       # [16, t, h, w] -> [3, (t-1)*4+1, 8h, 8w]
            t = z.shape[1]
            x = F.interpolate(z[:3].unsqueeze(0), size=((t - 1) * 4 + 1, z.shape[2] * 8, z.shape[3] * 8), mode="trilinear")[0]
            out.append(torch.tanh(x))
        return out


def tiny_cfg():
    return dict(patch_size=(1, 2, 2), text_len=16, in_dim=16, dim=64, ffn_dim=128, freq_dim=32, text_dim=TEXT_DIM, out_dim=16,
                num_heads=4, num_layers=2)


def build(mode, store):
    Cached = wan_runner.make_cached_encoder(store)
    cls = vace_mod.WanVace if mode == "reference" else t2v_mod.WanT2V
    pipe = object.__new__(cls)
    pipe.device = torch.device("cpu"); pipe.rank = 0; pipe.t5_cpu = False; pipe.sp_size = 1
    pipe.num_train_timesteps = 1000; pipe.param_dtype = torch.float32
    pipe.vae_stride = (4, 8, 8); pipe.patch_size = (1, 2, 2); pipe.sample_neg_prompt = "neg"
    pipe.text_encoder = Cached(); pipe.vae = FakeVAE()
    torch.manual_seed(0)
    if mode == "reference":
        pipe.model = VaceWanModel(vace_layers=[0], vace_in_dim=96, model_type="vace", **tiny_cfg()).eval().requires_grad_(False)
    else:
        pipe.model = WanModel(model_type="t2v", **tiny_cfg()).eval().requires_grad_(False)
    return pipe


def check(mode, size, frames):
    W, H = size
    face = np.random.RandomState(1).randint(40, 200, (300, 200, 3)).astype(np.uint8)
    cv2.circle(face, (100, 110), 60, (170, 190, 230), -1)
    img = TMP / f"face_{mode}.png"
    cv2.imwrite(str(img), face)
    ch = Character(identity="a teacher", mode=mode, size=f"{W}*{H}", frame_num=frames)
    pk = Pack(str(TMP / f"pack_{mode}"))
    pk.save(ch, str(img))
    ref = fit_reference(pk, ch.size) if mode == "reference" else ""
    prompt, neg = "a teacher speaks", "bad"
    g = torch.Generator().manual_seed(0)
    store = {prompt: torch.randn(7, TEXT_DIM, generator=g), neg: torch.randn(5, TEXT_DIM, generator=g)}
    pipe = build(mode, store)
    job = dict(frame_num=frames, shift=5.0, steps=3, guide_scale=5.0, reference=ref)
    make = wan_runner.make_clip_fn(pipe, mode, job, prompt, 7, neg, (W, H), torch.device("cpu"))
    video = wan_runner.generate_with_retries(make, pipe, wan_attn, 50_000_000, log=print)
    assert video.shape == (3, frames, H, W), video.shape
    assert torch.isfinite(video).all()
    out = str(TMP / f"clip_{mode}_{W}x{H}.mp4")
    wan_runner.write_mp4(video, out, 16)
    cap = cv2.VideoCapture(out)
    assert (int(cap.get(3)), int(cap.get(4)), int(cap.get(7))) == (W, H, frames), (cap.get(3), cap.get(4), cap.get(7))
    print(f"OK {mode:9s} {W}x{H} {frames} frames")


if __name__ == "__main__":
    for mode in ("text", "reference"):
        check(mode, (96, 160), 9)          # fast
        check(mode, (160, 96), 9)          # landscape
    check("reference", (176, 304), 17)     # same 'not 480x832' situation as 352x624, at tiny scale
    print("ALL OK")
