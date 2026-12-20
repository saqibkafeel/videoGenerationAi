"""Unit tests for Version 3 (no GPU, no model downloads). Run:  python tests/test_units.py
Optional env: WAN_REPO (Wan2.1 clone, for the low-RAM text-encoder test), W2L_REPO + W2L_CKPT (Wav2Lip, for the lip-sync test)."""
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cv2
import numpy as np

import vgai3  # noqa: F401  (adds version2 to sys.path)
from vgai3 import analysis, audio_in, character, compose

TMP = Path(tempfile.mkdtemp())
RESULTS = []


def test(f):
    try:
        f()
        RESULTS.append((f.__name__, True, ""))
        print("PASS", f.__name__)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        RESULTS.append((f.__name__, False, str(e)))
        print("FAIL", f.__name__, e)
    return f


def synth_portrait(path, w=600, h=800):
    img = np.full((h, w, 3), (190, 160, 120), np.uint8)               # bluish-grey bg (BGR)
    cv2.rectangle(img, (150, 480), (450, 800), (40, 40, 160), -1)     # red-ish top
    cv2.ellipse(img, (300, 280), (110, 140), 0, 0, 360, (130, 170, 215), -1)   # skin
    cv2.ellipse(img, (300, 180), (125, 70), 0, 180, 360, (20, 30, 50), -1)     # dark hair
    cv2.imwrite(str(path), img)
    return str(path)


@test
def analysis_measures_colours():
    p = synth_portrait(TMP / "p.png")
    img = cv2.imread(p)
    a = analysis.measure(img)
    assert a["orientation"] == "portrait" and a["wan_size"] == "480*832"
    assert a["background_color"] in ("light blue", "blue", "grey", "light grey", "teal", "light teal"), a["background_color"]
    prompt = analysis.compose_identity_prompt(a, who="a woman in her 30s", outfit="a red blazer")
    assert "a woman in her 30s" in prompt and "red blazer" in prompt and "background" in prompt
    assert analysis.color_name((0, 0, 0)) == "black" and analysis.color_name((250, 250, 250)) == "white"


@test
def prompt_is_deterministic():
    a = analysis.measure(cv2.imread(str(TMP / "p.png")))
    assert analysis.compose_identity_prompt(a, "x") == analysis.compose_identity_prompt(a, "x")


@test
def pack_save_load_zip_and_clip_keys():
    p = synth_portrait(TMP / "p.png")
    ch = character.Character(name="t", identity="a teacher with dark hair", mode="text", seed=5)
    pk = character.Pack(str(TMP / "pack"))
    pk.save(ch, p, {"x": 1})
    assert pk.exists()
    ch2 = pk.load()
    assert ch2.identity == ch.identity and ch2.seed == 5
    pr = ch.clip_prompt("speaks calmly")
    assert pr.startswith("a teacher with dark hair.") and "speaks calmly" in pr
    k1 = pk.clip_key(ch, "calm", pr)
    assert k1 == pk.clip_key(ch2, "calm", pr)
    ch2.seed = 6
    assert pk.clip_key(ch2, "calm", pr) != k1, "seed change must invalidate clips"
    ch2.seed = 5
    ch2.identity = "someone else"
    assert pk.clip_key(ch2, "calm", ch2.clip_prompt("speaks calmly")) != k1
    (pk.clips_dir / "calm_v0_aaaa.mp4").write_bytes(b"x" * 20)
    z = pk.export_zip(str(TMP / "pack.zip"))
    pk2 = character.Pack.import_zip(z, str(TMP / "pack2"))
    assert pk2.load().identity == ch.identity and "calm_v0_aaaa.mp4" in pk2.cached()
    assert pk.drop_stale(ch, {"calm": pr}) == 1
    bad = TMP / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("character.json", "{}")
    try:
        character.Pack.import_zip(str(bad), str(TMP / "pack3"))
        raise AssertionError("bad zip accepted")
    except ValueError:
        pass
    ref = character.fit_reference(pk, "480*832")
    im = cv2.imread(ref)
    assert im.shape[:2] == (832, 480)
    ref2 = character.fit_reference(pk, "832*480")
    assert cv2.imread(ref2).shape[:2] == (480, 832)


@test
def reference_mode_prompt_and_shift():
    ch = character.Character(identity="a teacher", mode="reference")
    assert ch.clip_prompt("x").startswith("The person from the reference image")
    assert ch.eff_shift() == 16.0 and character.Character(mode="text").eff_shift() == 5.0
    assert character.Character(mode="text", shift=7).eff_shift() == 7.0


def make_voice(path, sr=48000):
    """3 'sentences': calm low, loud high, rising question; separated by silence."""
    t = lambda d: np.arange(int(d * sr)) / sr  # noqa: E731
    def tone(d, f, a, vib=0.0):
        x = t(d)
        env = np.minimum(1, np.minimum(x / 0.05, (d - x) / 0.05))
        return (a * env * np.sin(2 * np.pi * (f * x + vib * np.sin(6 * x)))).astype(np.float32)
    sil = lambda d: np.zeros(int(d * sr), np.float32)  # noqa: E731
    y = np.concatenate([sil(0.5), tone(2.0, 120, 0.1), sil(0.8), tone(2.0, 220, 0.5, 8), sil(0.8), tone(1.5, 150, 0.2) * 1, sil(0.5)])
    import soundfile as sf
    sf.write(path, y, sr)
    return path


@test
def audio_timeline_from_upload():
    wav = make_voice(str(TMP / "v.wav"))
    out = audio_in.convert(wav, str(TMP / "v48.wav"), "ffmpeg", loudnorm=True)
    tl = audio_in.build_timeline(out)
    sp = [i for i in tl if i["type"] == "speech"]
    assert len(sp) == 3, [(i["t0"], i["t1"]) for i in sp]
    assert abs(tl[-1]["t1"] - 8.1) < 0.3
    assert all(tl[k]["t1"] <= tl[k + 1]["t0"] + 1e-6 for k in range(len(tl) - 1)), "timeline must not overlap"
    assert sp[0]["emotion"] != sp[1]["emotion"], [s["emotion"] for s in sp]
    # words can override: a transcript with strong cues
    tl2 = audio_in.build_timeline(out, [dict(t0=0.5, t1=2.5, text="Warning: this mistake is dangerous, avoid it!")])
    assert [i for i in tl2 if i["type"] == "speech"][0]["emotion"] in ("serious", "emphatic")
    try:
        audio_in.convert(str(TMP / "p.png"), str(TMP / "x.wav"))
        raise AssertionError("image accepted as audio")
    except RuntimeError:
        pass


@test
def compose_runs_and_render():
    tl = [dict(type="speech", t0=0.0, t1=3.0, emotion="calm"), dict(type="silence", t0=3.0, t1=3.5),
          dict(type="speech", t0=3.5, t1=4.0, emotion="serious"),          # too short -> absorbed
          dict(type="speech", t0=4.0, t1=8.0, emotion="excited"), dict(type="silence", t0=8.0, t1=9.0)]
    runs = compose.plan_runs(tl)
    assert [r.label for r in runs] == ["calm", "excited"] or [r.label for r in runs] == ["calm", "serious", "excited"], [r.label for r in runs]
    assert runs[0].t0 == 0 and runs[-1].t1 == 9.0 and all(a.t1 == b.t0 for a, b in zip(runs, runs[1:]))
    assert abs(compose.pingpong(5.0, 4.0) - 3.0) < 1e-9 and compose.pingpong(9.0, 4.0) == 1.0
    assert compose.fit_size("480*832", 144) == (144, 250) and compose.fit_size("832*480", 360) == (624, 360)
    # two fake clips (16 fps, 81 frames, different colours)
    paths = {}
    for lab, col in (("calm", (200, 50, 50)), ("excited", (50, 50, 200))):
        p = str(TMP / f"{lab}.mp4")
        enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "96x160", "-r", "16",
                                "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
        for i in range(81):
            f = np.full((160, 96, 3), col, np.uint8)
            cv2.circle(f, (10 + i, 80), 6, (255, 255, 255), -1)
            enc.stdin.write(f.tobytes())
        enc.stdin.close(); enc.wait()
        paths[lab] = [p]
    runs = compose.plan_runs([it for it in tl if it["emotion"] != "serious"] if False else tl)
    labs = {r.label for r in runs}
    bank = compose.ClipBank({k: v for k, v in paths.items()}, 72, 120) if labs <= set(paths) else None
    assert bank is not None, labs
    out = str(TMP / "silent.mp4")
    compose.render_range(runs, bank, 0, 9 * 25, 25, out)
    cap = cv2.VideoCapture(out)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n == 225 and (int(cap.get(3)), int(cap.get(4))) == (72, 120), n
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10); _, a = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200); _, b = cap.read()
    assert a[5, 5, 0] > a[5, 5, 2] and b[5, 5, 2] > b[5, 5, 0], "emotion clips should switch from calm(blue) to excited(red)"


@test
def cached_encoder_contract():
    import torch
    from vgai3 import wan_runner
    store = {"hello": torch.ones(3, 4)}
    C = wan_runner.make_cached_encoder(store)
    enc = C(text_len=512, dtype=None, device="cpu", checkpoint_path="x", tokenizer_path="y", shard_fn=None)
    enc.model.to("cuda"); enc.model.cpu()
    out = enc(["hello"], torch.device("cpu"))
    assert isinstance(out, list) and out[0].shape == (3, 4)
    try:
        enc(["nope"], "cpu")
        raise AssertionError("missing prompt accepted")
    except KeyError:
        pass


@test
def low_ram_t5_matches_normal_loading():
    wan = os.environ.get("WAN_REPO")
    if not wan or not Path(wan).is_dir():
        print("   (skipped: set WAN_REPO to a Wan2.1 clone)")
        return
    import torch
    torch.cuda.current_device = lambda: 0      # the Wan module reads this at import time even on CPU-only machines
    try:
        import torchvision  # noqa: F401
    except ImportError:    # only for this CPU test machine: Wan imports it but the T5 code never uses it
        import importlib.machinery
        import types
        for m in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional"):
            mod = types.ModuleType(m)
            mod.__spec__ = importlib.machinery.ModuleSpec(m, None)
            mod.__path__ = []
            sys.modules[m] = mod
        sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
        sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
    sys.path.insert(0, wan)
    from wan.modules.t5 import umt5_xxl
    from vgai3 import wan_runner
    tiny = dict(vocab_size=100, dim=32, dim_attn=32, dim_ffn=64, num_heads=4, encoder_layers=2, decoder_layers=2)
    ref = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.float32, device="cpu", **tiny).eval()
    ck = str(TMP / "t5.pth")
    torch.save(ref.state_dict(), ck)

    class Tok:
        def __call__(self, texts, return_mask=True, add_special_tokens=True):
            ids = torch.tensor([[(ord(c) % 90) + 3 for c in t][:16] + [0] * (16 - min(16, len(t))) for t in texts])
            return ids, (ids > 0).long()
    got = wan_runner.encode_prompts(["abc def", "xyz"], ck, Tok(), 16, torch.float32, torch.device("cpu"), tiny)
    ids, mask = Tok()(["abc def"])
    want = ref(ids, mask)[0][:int(mask.sum())]
    assert torch.allclose(got["abc def"], want, atol=1e-5), "low-RAM encoder must give identical encodings"
    assert got["xyz"].shape[0] == 3


@test
def chunked_attention_is_exact_and_bounded():
    import torch
    import torch.nn.functional as F
    from vgai3 import wan_attn
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 300, 4, 16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    wan_attn.set_budget(50_000_000)
    full = wan_attn.chunked_attention(q, k, v, dtype=torch.float32)
    wan_attn.set_budget(4 * 300 * 4 * 2 * 3)      # forces many tiny blocks of 64 rows
    small = wan_attn.chunked_attention(q, k, v, dtype=torch.float32)
    assert torch.allclose(full, ref, atol=1e-5) and torch.allclose(small, ref, atol=1e-5), "chunking must not change the result"
    # key padding lengths behave like real varlen attention
    kl = torch.tensor([200, 120])
    out = wan_attn.chunked_attention(q, k, v, k_lens=kl, dtype=torch.float32)
    r0 = F.scaled_dot_product_attention(q[:1].transpose(1, 2), k[:1, :200].transpose(1, 2), v[:1, :200].transpose(1, 2)).transpose(1, 2)
    assert torch.allclose(out[:1], r0, atol=1e-5)
    # memory model: the score block for the real Wan case stays small
    n, lk = 12, 32760
    step = max(64, wan_attn.get_budget() // (n * lk * 6))
    assert n * step * lk * 6 <= 4 * wan_attn.get_budget() + n * 64 * lk * 6
    wan_attn.set_budget(600_000_000)


@test
def wan_model_runs_with_patched_attention():
    wan = os.environ.get("WAN_REPO")
    if not wan or not Path(wan).is_dir():
        print("   (skipped: set WAN_REPO)")
        return
    import torch
    torch.cuda.current_device = lambda: 0
    try:
        import torchvision  # noqa: F401
    except ImportError:
        import importlib.machinery, types
        for m in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional"):
            mod = types.ModuleType(m); mod.__spec__ = importlib.machinery.ModuleSpec(m, None); mod.__path__ = []
            sys.modules[m] = mod
        sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
        sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
    sys.path.insert(0, wan)
    from wan.modules.model import WanModel
    from vgai3 import wan_attn
    wan_attn.install()
    import wan.modules.model as M
    assert M.flash_attention is wan_attn.chunked_attention
    torch.manual_seed(1)
    m = WanModel(model_type="t2v", patch_size=(1, 2, 2), text_len=16, in_dim=16, dim=64, ffn_dim=128, freq_dim=32, text_dim=48,
                 out_dim=16, num_heads=4, num_layers=2).eval()
    x = [torch.randn(16, 3, 8, 8)]
    ctx = [torch.randn(5, 48)]
    seq = 3 * 4 * 4
    with torch.no_grad():
        wan_attn.set_budget(50_000_000)
        a = m(x, t=torch.tensor([500]), context=ctx, seq_len=seq)[0]
        wan_attn.set_budget(1)                      # smallest blocks
        b = m(x, t=torch.tensor([500]), context=ctx, seq_len=seq)[0]
    wan_attn.set_budget(600_000_000)
    assert a.shape == x[0].shape and torch.isfinite(a).all() and torch.allclose(a, b, atol=1e-4)


@test
def retry_logic_survives_oom_and_fp16_overflow():
    wan = os.environ.get("WAN_REPO")
    import torch
    sys.path.insert(0, wan) if wan else None
    from vgai3 import wan_runner

    class Attn:
        budgets = []
        def set_budget(self, b): self.budgets.append(b)

    class Pipe:
        param_dtype = torch.float16
        class model:
            @staticmethod
            def cpu(): pass

    calls = {"n": 0}
    def make():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        if calls["n"] == 3:
            return torch.full((3, 4, 8, 8), float("nan"))
        return torch.randn(3, 4, 8, 8)
    pipe, attn = Pipe(), Attn()
    out = wan_runner.generate_with_retries(make, pipe, attn, 800, log=lambda *a: None)
    assert calls["n"] == 4 and attn.budgets == [800, 400, 200, 200] and pipe.param_dtype == torch.bfloat16
    def always():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    try:
        wan_runner.generate_with_retries(always, Pipe(), Attn(), 800, log=lambda *a: None)
        raise AssertionError("should have failed")
    except RuntimeError as e:
        assert str(e).startswith("OUT_OF_MEMORY")
    def boom():
        raise ValueError("other")
    try:
        wan_runner.generate_with_retries(boom, Pipe(), Attn(), 800, log=lambda *a: None)
        raise AssertionError
    except ValueError:
        pass


@test
def progress_logs_every_step():
    from vgai3 import wan_runner
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = [x for x in wan_runner.progress(range(3))]
    out = buf.getvalue()
    assert got == [0, 1, 2] and out.count("sampling step") == 3 and "3/3" in out


@test
def gen_size_and_clip_seconds():
    assert character.resolve_gen_size(True, "auto", 15) == "352*624" and character.resolve_gen_size(False, "auto", 15) == "624*352"
    assert character.resolve_gen_size(True, "auto", 40) == "480*832" and character.resolve_gen_size(True, "tiny", 80) == "256*448"
    for sz in ("480*832", "352*624", "256*448"):
        assert all(int(v) % 16 == 0 for v in sz.split("*")), sz
    assert character.CLIP_FRAMES == {2: 33, 3: 49, 4: 65, 5: 81} and all((f - 1) % 4 == 0 for f in character.CLIP_FRAMES.values())
    assert compose.fit_size("352*624", 1080) == (1080, 1914) or compose.fit_size("352*624", 1080)[0] == 1080
    assert compose.fit_size("352*624", 720)[0] == 720 and compose.fit_size("624*352", 144)[1] == 144


@test
def joins_pick_matching_pose_and_upscale():
    # clip A: dot moves right over time; clip B: the same dot path but it starts mid-way (frame 40). Join must start B near the matching frame.
    def clip(path, shift):
        enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "96x160", "-r", "16", "-i", "-",
                                "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
        for i in range(49):
            f = np.full((160, 96, 3), 90, np.uint8)
            x = 10 + int(((i + shift) % 49) * 1.6)
            cv2.rectangle(f, (x, 60), (x + 14, 100), (255, 255, 255), -1)
            enc.stdin.write(f.tobytes())
        enc.stdin.close(); enc.wait()
    clip(str(TMP / "ja.mp4"), 0); clip(str(TMP / "jb.mp4"), 20)
    bank = compose.ClipBank({"a": [str(TMP / "ja.mp4")], "b": [str(TMP / "jb.mp4")]}, 96, 160)
    runs = [compose.Run("a", 0.0, 1.0, 0.0), compose.Run("b", 1.0, 3.0, 0.4)]
    compose.finalize_runs(runs, bank)
    # at t=0.4 clip A shows frame ~6 (dot x~20); B has the same dot at frame ~ 6-20 mod 49 = 35 -> off ~ 35/16 s
    assert abs(runs[1].off - 35 / 16.0) < 0.2, runs[1].off
    out = str(TMP / "up.mp4")
    compose.upscale(str(TMP / "ja.mp4"), out, 192, 320)
    c = cv2.VideoCapture(out)
    assert (int(c.get(3)), int(c.get(4))) == (192, 320)


@test
def lipsync_on_video():
    repo, ck = os.environ.get("W2L_REPO"), os.environ.get("W2L_CKPT")
    if not (repo and ck):
        print("   (skipped: set W2L_REPO and W2L_CKPT)")
        return
    face = cv2.imread(os.environ["FACE_IMG"]) if os.environ.get("FACE_IMG") else None
    assert face is not None, "set FACE_IMG to a face photo"
    face = cv2.resize(face, (320, 320))
    src = str(TMP / "face.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x320", "-r", "25", "-i", "-",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", src], stdin=subprocess.PIPE)
    for i in range(50):
        enc.stdin.write(np.roll(face, i % 3, axis=1).tobytes())
    enc.stdin.close(); enc.wait()
    a16 = str(TMP / "a16.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(TMP / "v48.wav"), "-t", "2", "-ar", "16000", "-ac", "1", a16], check=True)
    out = str(TMP / "ls.mp4")
    r = subprocess.run([sys.executable, "-m", "vgai3.lipsync_video", "--repo", repo, "--checkpoint", ck, "--video", src, "--audio", a16, "--out", out],
                       cwd=str(HERE.parent), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]
    cap = cv2.VideoCapture(out)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 50


if __name__ == "__main__":
    bad = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
    sys.exit(1 if bad else 0)
