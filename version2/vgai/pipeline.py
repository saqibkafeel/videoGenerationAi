"""Turn (timeline + voice-over wav + image) into the final MP4: parts, resume, concat, mux, subtitles."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .emotion import EMOTIONS, canonical

FPS = 25
TILT = {"curious": 1.3, "empathetic": -1.1, "surprised": 0.6, "serious": 0.0}


def _md5(path_or_bytes) -> str:
    h = hashlib.md5()
    if isinstance(path_or_bytes, (bytes, bytearray)):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
    return h.hexdigest()[:10]


def motion_segments(timeline: List[dict]) -> List[dict]:
    """One motion segment per spoken sentence/heading (absolute seconds) carrying the emotion's behaviour."""
    segs = []
    for it in timeline:
        if it["type"] != "speech":
            continue
        lab = canonical(it.get("emotion")) or "confident"
        p = EMOTIONS[lab]
        k = 0.75 + 0.25 * float(it.get("intensity", 0.6))
        segs.append(dict(t0=it["t0"], t1=it["t1"], label=lab, energy=min(1.0, p["energy"] * k), nod=p["nod"], sway=p["sway"],
                         zoom=p["zoom"], blink=p["blink"], tilt=TILT.get(lab, 0.0)))
    return segs


def total_frames(timeline: List[dict], fps: int = FPS) -> int:
    return int(math.ceil(timeline[-1]["t1"] * fps)) if timeline else 0


def plan_parts(timeline: List[dict], fps: int, max_seconds: float) -> List[Tuple[int, int]]:
    """Frame ranges [f0, f1). Cuts are made in the middle of silences, so the cut is never inside a word."""
    n = total_frames(timeline, fps)
    cuts = [0.5 * (it["t0"] + it["t1"]) for it in timeline if it["type"] == "silence" and it["t1"] - it["t0"] >= 0.3]
    parts, start = [], 0
    while start < n:
        limit = start + int(max_seconds * fps)
        if limit >= n:
            parts.append((start, n))
            break
        ok = [int(c * fps) for c in cuts if start + int(0.4 * max_seconds * fps) <= int(c * fps) <= limit]
        end = ok[-1] if ok else limit
        parts.append((start, end))
        start = end
    return parts


def slice_wav16(src16: str, f0: int, f1: int, fps: int, dst: str):
    import soundfile as sf
    x, sr = sf.read(src16, dtype="float32")
    a, b = int(round(f0 / fps * sr)), int(round(f1 / fps * sr))
    seg = x[a:b]
    need = int(round((f1 - f0) / fps * sr))
    if len(seg) < need:
        seg = np.pad(seg, (0, need - len(seg)))
    sf.write(dst, seg, sr)


def run(cmd, cwd=None, env=None, log: Callable = print, quiet_prefix: Optional[str] = None):
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    last_print = 0.0
    for line in p.stdout:
        tail.append(line)
        tail = tail[-60:]
        if "progress" in line:
            if time.time() - last_print > 20:
                log(line.rstrip())
                last_print = time.time()
        else:
            log(line.rstrip())
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("".join(tail))


# ------------------------------------------------------------------ LITE engine (Wav2Lip + emotion motion + blink)
def render_lite(cfg: dict, timeline: List[dict], audio16: str, log: Callable = print) -> List[str]:
    """cfg keys: repo, checkpoint, image, workdir, res, fps, ffmpeg, python, script, motion(bool), blink(bool),
    batch, device, max_part_s"""
    fps = cfg.get("fps", FPS)
    work = Path(cfg["workdir"]) / "parts"
    work.mkdir(parents=True, exist_ok=True)
    segs = motion_segments(timeline)
    mjson = work / "motion.json"
    mjson.write_text(json.dumps(segs))
    tf = total_frames(timeline, fps)
    parts = plan_parts(timeline, fps, cfg.get("max_part_s", 60))
    img_md5, mot_md5 = _md5(cfg["image"]), _md5(str(mjson))
    outs = []
    t_start = time.time()
    for k, (f0, f1) in enumerate(parts):
        a16 = str(work / f"part{k:03d}.wav")
        slice_wav16(audio16, f0, f1, fps, a16)
        key = _md5(json.dumps([f0, f1, cfg["res"], cfg.get("motion", True), cfg.get("blink", True), img_md5, mot_md5,
                               _md5(a16), cfg["checkpoint"]]).encode())
        out = str(work / f"part{k:03d}_{key}.mp4")
        outs.append(out)
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            log(f"part {k + 1}/{len(parts)}: already rendered (resume) - skipped")
            continue
        for old in work.glob(f"part{k:03d}_*.mp4"):
            old.unlink()
        log(f"part {k + 1}/{len(parts)}: frames {f0}-{f1} ({(f1 - f0) / fps:.0f}s)")
        cmd = [cfg["python"], cfg["script"], "--repo", cfg["repo"], "--checkpoint", cfg["checkpoint"], "--image", cfg["image"],
               "--audio", a16, "--out", out, "--motion_json", str(mjson), "--frame_start", str(f0), "--n_frames", str(f1 - f0),
               "--total_frames", str(tf), "--short_side", str(cfg["res"]), "--fps", str(fps), "--batch", str(cfg.get("batch", 8)),
               "--motion", "1" if cfg.get("motion", True) else "0", "--blink", "1" if cfg.get("blink", True) else "0",
               "--face_cache", str(work / "face.json"), "--ffmpeg", cfg["ffmpeg"], "--device", cfg.get("device", "auto")]
        run(cmd, env=cfg.get("env"), log=log)
        done = sum(x[1] - x[0] for x in parts[:k + 1])
        el = time.time() - t_start
        log(f"   {done / tf * 100:.0f}% of the video done, about {el / max(done, 1) * (tf - done) / 60:.0f} min left")
    return outs


# ------------------------------------------------------------------ InfiniteTalk engine (GPU, per-part emotion prompts)
def dominant_emotion(timeline: List[dict], f0: int, f1: int, fps: int) -> str:
    t0, t1 = f0 / fps, f1 / fps
    score: Dict[str, float] = {}
    for it in timeline:
        if it["type"] == "speech" and it["t1"] > t0 and it["t0"] < t1:
            d = min(it["t1"], t1) - max(it["t0"], t0)
            lab = canonical(it.get("emotion")) or "confident"
            score[lab] = score.get(lab, 0) + d * (0.5 + float(it.get("intensity", 0.5)))
    return max(score, key=score.get) if score else "confident"


def part_prompt(base_prompt: str, emotion: str) -> str:
    return f"{base_prompt} The person {EMOTIONS[emotion]['prompt']}. Natural eye blinks, natural body language."


def render_infinitetalk(cfg: dict, timeline: List[dict], audio16: str, log: Callable = print) -> List[str]:
    """cfg keys: root, W (weights dir), image, workdir, res, fps, python, env, steps, teacache, fp8, low_vram, lora(bool),
    sample_shift, base_prompt, max_part_s"""
    fps = cfg.get("fps", FPS)
    work = Path(cfg["workdir"]) / "it_parts"
    work.mkdir(parents=True, exist_ok=True)
    parts = plan_parts(timeline, fps, cfg.get("max_part_s", 20))
    W = cfg["W"]
    img_md5 = _md5(cfg["image"])
    outs = []
    for k, (f0, f1) in enumerate(parts):
        emo = dominant_emotion(timeline, f0, f1, fps)
        a16 = str(work / f"part{k:03d}.wav")
        slice_wav16(audio16, f0, f1, fps, a16)
        prompt = part_prompt(cfg["base_prompt"], emo)
        key = _md5(json.dumps([f0, f1, cfg["res"], cfg["steps"], emo, prompt, img_md5, _md5(a16)]).encode())
        name = f"it{k:03d}_{key}"
        final = work / f"{name}.mp4"
        outs.append(str(final))
        if final.exists() and final.stat().st_size > 1000:
            log(f"part {k + 1}/{len(parts)}: already rendered (resume) - skipped")
            continue
        (work / f"{name}.json").write_text(json.dumps({"prompt": prompt, "cond_video": cfg["image"], "cond_audio": {"person1": a16}}))
        cmd = [cfg["python"], "generate_infinitetalk.py", "--ckpt_dir", f"{W}/Wan2.1-I2V-14B-480P",
               "--wav2vec_dir", f"{W}/chinese-wav2vec2-base", "--infinitetalk_dir", f"{W}/InfiniteTalk/single/infinitetalk.safetensors",
               "--input_json", str(work / f"{name}.json"), "--size", f"infinitetalk-{cfg['res']}", "--sample_steps", str(cfg["steps"]),
               "--mode", "streaming", "--motion_frame", "9", "--max_frame_num", str(max(f1 - f0 + fps, 81)),
               "--sample_shift", str(cfg.get("sample_shift", 7)), "--save_file", str(work / name)]
        if cfg.get("lora"):
            cmd += ["--lora_dir", f"{W}/FusionX_LoRa/Wan2.1_I2V_14B_FusionX_LoRA.safetensors", "--lora_scale", "1.0",
                    "--sample_text_guide_scale", "1.0", "--sample_audio_guide_scale", "2.0"]
        else:
            cmd += ["--sample_text_guide_scale", "5", "--sample_audio_guide_scale", "4"]
            if cfg.get("teacache"):
                cmd += ["--use_teacache"]
        if cfg.get("low_vram"):
            cmd += ["--num_persistent_param_in_dit", "0"]
        if cfg.get("fp8"):
            cmd += ["--quant", "fp8", "--quant_dir", f"{W}/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors"]
        log(f"part {k + 1}/{len(parts)} ({(f1 - f0) / fps:.0f}s, emotion: {emo})")
        run(cmd, cwd=cfg["root"], env=cfg.get("env"), log=log)
        gen = sorted(work.glob(f"{name}*.mp4"), key=os.path.getmtime)
        if not gen:
            raise RuntimeError("InfiniteTalk finished without producing a video for part " + str(k))
        if gen[-1] != final:
            gen[-1].replace(final)
    return outs


# ------------------------------------------------------------------ assemble
def concat_parts(parts: List[str], out: str, ffmpeg: str):
    lst = Path(out).with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-an", "-c:v", "copy", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("concat failed: " + r.stderr[-400:])


def mux(video: str, audio48: str, out: str, ffmpeg: str, reencode: bool = False):
    v = ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p"] if reencode else ["-c:v", "copy"]
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", video, "-i", audio48, "-map", "0:v:0", "-map", "1:a:0", *v,
                        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("mux failed: " + r.stderr[-400:])


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(timeline: List[dict], path: str):
    lines, n = [], 0
    for it in timeline:
        if it["type"] == "speech":
            n += 1
            lines += [str(n), f"{_ts(it['t0'])} --> {_ts(it['t1'])}", it["text"], ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_report(blocks, emotions, timeline, path: str):
    rows = [dict(t0=round(i["t0"], 2), t1=round(i["t1"], 2), kind=i.get("kind", i["type"]), emotion=i.get("emotion", ""),
                 text=i.get("text", ""), why=i.get("why", ""), reasons=i.get("reasons", [])) for i in timeline]
    Path(path).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
