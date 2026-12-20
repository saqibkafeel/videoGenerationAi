"""Version 3 orchestration: clips (Wan) -> assembly -> lip sync (Wav2Lip) -> final mp4. Imports Version 2 helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import compose
from .character import Character, Pack, fit_reference

from vgai import pipeline as p2          # noqa: E402  (version2 on sys.path via vgai3/__init__)
from vgai.emotion import EMOTIONS        # noqa: E402

V3_DIR = str(Path(__file__).resolve().parents[1])
FPS = 25
GPU_NEEDED_MSG = ("Wan2.1 needs a GPU. In Colab: Runtime > Change runtime type > T4 GPU, then run again. "
                  "Everything you generated before (character, clips, audio) is kept.")


def emotion_phrase(label: str) -> str:
    return EMOTIONS.get(label, EMOTIONS["confident"])["prompt"]


def clip_plan(pack: Pack, ch: Character, labels: List[str], variants: int = 1) -> List[dict]:
    out = []
    for lab in labels:
        prompt = ch.clip_prompt(emotion_phrase(lab))
        for v in range(variants):
            out.append(dict(label=f"{lab} (variant {v + 1})", emotion=lab, variant=v, prompt=prompt, seed=ch.seed + 101 * v,
                            out=str(pack.clip_path(ch, lab, prompt, v))))
    return out


def run_wan(cfg: dict, ch: Character, pack: Pack, clips: List[dict], log: Callable = print):
    """cfg: wan_repo, ckpt_dir, ffmpeg, workdir. Generates the missing clips in one GPU process."""
    missing = [c for c in clips if not (os.path.exists(c["out"]) and os.path.getsize(c["out"]) > 10000)]
    if not missing:
        log("all needed clips already exist in the character pack - no GPU work needed")
        return
    Path(cfg["workdir"]).mkdir(parents=True, exist_ok=True)
    ref = fit_reference(pack, ch.size) if ch.mode == "reference" else ""
    job = dict(wan_repo=cfg["wan_repo"], ckpt_dir=cfg["ckpt_dir"], mode=ch.mode, size=ch.size, steps=ch.steps, guide_scale=ch.guide_scale,
               shift=ch.eff_shift(), frame_num=ch.frame_num, precision=cfg.get("precision", "auto"), reference=ref, negative=ch.extra_negative, ffmpeg=cfg.get("ffmpeg", "ffmpeg"),
               clips=[dict(label=c["label"], prompt=c["prompt"], seed=c["seed"], out=c["out"]) for c in missing])
    jp = Path(cfg["workdir"]) / "wan_job.json"
    jp.write_text(json.dumps(job, ensure_ascii=False))
    pack.clips_dir.mkdir(parents=True, exist_ok=True)
    for c in missing:
        Path(c["out"]).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=V3_DIR + os.pathsep + str(Path(V3_DIR).parent / "version2") + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
    log(f"{len(missing)} clip(s) to generate ...")
    pr = subprocess.Popen([sys.executable, "-u", "-m", cfg.get("runner_module") or os.environ.get("VGAI3_RUNNER_MODULE", "vgai3.wan_runner"), str(jp)], cwd=V3_DIR, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    tail: List[str] = []
    for line in pr.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-25:]
        if line.startswith("[wan]") or "Error" in line or "error" in line:
            log(line)
    rc = pr.wait()
    if rc == 2:
        raise RuntimeError("NO_GPU: " + GPU_NEEDED_MSG)
    if rc == 3:
        raise RuntimeError("OUT_OF_MEMORY: the GPU ran out of memory. Restart the runtime (Runtime > Restart session) and run again; finished clips are kept.")
    if rc != 0:
        raise RuntimeError("Wan failed (exit %d). Last lines:\n%s" % (rc, "\n".join(tail[-12:])))


def ensure_clips(pack: Pack, ch: Character, labels: List[str], variants: int, cfg: dict, log: Callable = print) -> Dict[str, List[str]]:
    plan = clip_plan(pack, ch, labels, variants)
    run_wan(cfg, ch, pack, plan, log)
    bank: Dict[str, List[str]] = {}
    for c in plan:
        if not os.path.exists(c["out"]):
            raise RuntimeError("Clip was not created: " + c["label"])
        bank.setdefault(c["emotion"], []).append(c["out"])
    return bank


def render_video(cfg: dict, ch: Character, timeline: List[dict], audio16: str, bank_paths: Dict[str, List[str]],
                 log: Callable = print) -> List[str]:
    """cfg: workdir, ffmpeg, python, wav2lip_repo, wav2lip_ckpt, res, lipsync(bool), batch, device, max_part_s.
    Returns the list of part files (resumable)."""
    fps = cfg.get("fps", FPS)
    res = cfg["res"]
    w, h = compose.fit_size(ch.size, res)                      # final size
    gen_short = min(int(v) for v in ch.size.split("*"))
    ww, wh = compose.fit_size(ch.size, min(res, gen_short))    # lip sync works at the real detail level, then it is scaled up
    runs = compose.plan_runs(timeline)
    bank = compose.ClipBank(bank_paths, ww, wh)
    compose.finalize_runs(runs, bank)
    work = Path(cfg["workdir"]) / "parts"
    work.mkdir(parents=True, exist_ok=True)
    tf = p2.total_frames(timeline, fps)
    parts = p2.plan_parts(timeline, fps, cfg.get("max_part_s", 60))
    sig = [[(r.label, round(r.t0, 2), round(r.t1, 2), round(r.off, 2)) for r in runs], res, ch.size, cfg.get("lipsync", True),
           sorted((k, [os.path.basename(x) for x in v]) for k, v in bank_paths.items()), cfg.get("wav2lip_ckpt", "")]
    outs: List[str] = []
    t_start = time.time()
    for k, (f0, f1) in enumerate(parts):
        a16 = str(work / f"part{k:03d}.wav")
        p2.slice_wav16(audio16, f0, f1, fps, a16)
        key = p2._md5(json.dumps([sig, f0, f1, p2._md5(a16)]).encode())
        out = str(work / f"part{k:03d}_{key}.mp4")
        outs.append(out)
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            log(f"part {k + 1}/{len(parts)}: already rendered (resume) - skipped")
            continue
        for old in work.glob(f"part{k:03d}_*.mp4"):
            old.unlink()
        log(f"part {k + 1}/{len(parts)}: frames {f0}-{f1} ({(f1 - f0) / fps:.0f}s)")
        silent = str(work / f"part{k:03d}_silent.mp4")
        compose.render_range(runs, bank, f0, f1, fps, silent, cfg["ffmpeg"], log=log)
        mid = out if (ww, wh) == (w, h) else str(work / f"part{k:03d}_mid.mp4")
        if cfg.get("lipsync", True):
            cmd = [cfg["python"], "-m", "vgai3.lipsync_video", "--repo", cfg["wav2lip_repo"], "--checkpoint", cfg["wav2lip_ckpt"],
                   "--video", silent, "--audio", a16, "--out", mid, "--fps", str(fps), "--batch", str(cfg.get("batch", 8)),
                   "--ffmpeg", cfg["ffmpeg"], "--device", cfg.get("device", "auto")]
            env = dict(os.environ, PYTHONPATH=V3_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
            r = subprocess.run(cmd, cwd=V3_DIR, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("Lip sync failed: " + (r.stdout + r.stderr)[-600:])
            os.remove(silent)
        else:
            os.replace(silent, mid)
        if mid != out:
            compose.upscale(mid, out, w, h, cfg["ffmpeg"])
            os.remove(mid)
        done = sum(x[1] - x[0] for x in parts[:k + 1])
        el = time.time() - t_start
        log(f"   {done / tf * 100:.0f}% done, about {el / max(done, 1) * (tf - done) / 60:.0f} min left")
    return outs
