"""Turn a timeline + a bank of emotion clips into a continuous silent video (before lip sync).

Each emotion clip is 81 frames at 16 fps (about 5 s). To fill a longer stretch it is played forward and backward
(ping-pong) so there is never a jump, resampled to 25 fps with frame blending, and neighbouring emotions are cross-faded.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

CLIP_FPS = 16.0


@dataclass
class Run:
    label: str
    t0: float
    t1: float
    src0: float = 0.0   # time (s) at which this run's clip starts playing
    off: float = 0.0    # position inside the clip (s) where it starts: chosen so the pose matches the previous run


def plan_runs(timeline: List[dict], xf: float = 0.6, min_run: float = 1.2) -> List[Run]:
    """Merge neighbouring sentences with the same emotion into runs; short runs are absorbed into the previous run.
    The runs tile [0, end] without gaps (silence belongs to the run before it)."""
    speech = [it for it in timeline if it["type"] == "speech"]
    if not timeline:
        return []
    end = timeline[-1]["t1"]
    if not speech:
        return [Run("confident", 0.0, end, 0.0)]
    runs: List[Run] = []
    for it in speech:
        lab = it.get("emotion") or "confident"
        if runs and runs[-1].label == lab:
            runs[-1].t1 = it["t1"]
        else:
            runs.append(Run(lab, it["t0"], it["t1"]))
    merged: List[Run] = []
    for r in runs:
        if merged and (r.t1 - r.t0) < min_run:
            merged[-1].t1 = r.t1
        else:
            merged.append(r)
    for a, b in zip(merged, merged[1:]):
        a.t1 = b.t0
    merged[0].t0 = 0.0
    merged[-1].t1 = end
    for r in merged:
        r.src0 = max(0.0, r.t0 - xf) if r is not merged[0] else 0.0
    return merged


def needed_emotions(runs: List[Run]) -> List[str]:
    return list(dict.fromkeys(r.label for r in runs))


def pingpong(u: float, d: float) -> float:
    if d <= 0:
        return 0.0
    m = u % (2 * d)
    return m if m <= d else 2 * d - m


class ClipBank:
    """Loads clips resized to the output size. clips: {emotion: [path, path...]} (several variants rotate)."""

    def __init__(self, clips: Dict[str, List[str]], out_w: int, out_h: int):
        self.w, self.h = out_w, out_h
        self.frames: Dict[str, List[np.ndarray]] = {}
        for lab, paths in clips.items():
            self.frames[lab] = [self._load(p) for p in paths]

    def _load(self, path: str) -> np.ndarray:
        cap = cv2.VideoCapture(path)
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if (f.shape[1], f.shape[0]) != (self.w, self.h):
                f = cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA if f.shape[1] > self.w else cv2.INTER_CUBIC)
            fr.append(f)
        cap.release()
        if len(fr) < 8:
            raise RuntimeError(f"Clip is too short or unreadable: {path}")
        return np.stack(fr)

    def frame(self, label: str, variant: int, t_local: float) -> np.ndarray:
        arrs = self.frames[label]
        a = arrs[variant % len(arrs)]
        n = a.shape[0]
        c = pingpong(max(t_local, 0.0), (n - 1) / CLIP_FPS) * CLIP_FPS
        i = int(math.floor(c))
        fr = c - i
        if i >= n - 1:
            return a[n - 1]
        if fr < 0.02:
            return a[i]
        return cv2.addWeighted(a[i], 1 - fr, a[i + 1], fr, 0)


def variant_map(runs: List[Run]) -> Dict[int, int]:
    """Repeated emotions rotate through their variants so the same movement does not repeat back to back."""
    seen: Dict[str, int] = {}
    out: Dict[int, int] = {}
    for i, r in enumerate(runs):
        k = seen.get(r.label, 0)
        out[i] = k
        seen[r.label] = k + 1
    return out


def _thumb(f: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(f, (24, 40), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - g.mean()


def finalize_runs(runs: List[Run], bank: "ClipBank", xf: float = 0.6):
    """Make every join invisible: the next clip does not start at its first frame but at the frame whose pose
    (head, shoulders, hands) is closest to what the previous clip shows at that moment; then the cross-fade blends two
    nearly identical pictures."""
    var = variant_map(runs)
    for i in range(1, len(runs)):
        prev, nxt = runs[i - 1], runs[i]
        T = nxt.src0                                   # moment the cross-fade starts
        cur = _thumb(bank.frame(prev.label, var[i - 1], T - prev.src0 + prev.off))
        arr = bank.frames[nxt.label][var[i] % len(bank.frames[nxt.label])]
        n = arr.shape[0]
        cand = range(0, max(2, n - 1))          # ping-pong playback makes any start frame valid
        best = min(cand, key=lambda j: float(np.mean((_thumb(arr[j]) - cur) ** 2)))
        nxt.off = best / CLIP_FPS


def upscale(src: str, dst: str, w: int, h: int, ffmpeg: str = "ffmpeg", crf: int = 17):
    """Scale a finished part to the final size (Lanczos + gentle sharpening)."""
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-vf", f"scale={w}:{h}:flags=lanczos,unsharp=5:5:0.5:5:5:0.0",
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", dst], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg could not scale the video: " + r.stderr[-300:])


def fit_size(wan_size: str, res: int):
    """Output (w, h): short side = res, same aspect as the Wan clip, even numbers."""
    W, H = (int(v) for v in wan_size.split("*"))
    s = res / float(min(W, H))
    return max(2, int(round(W * s / 2)) * 2), max(2, int(round(H * s / 2)) * 2)


def render_range(runs: List[Run], bank: ClipBank, f0: int, f1: int, fps: int, out: str, ffmpeg: str = "ffmpeg", xf: float = 0.6,
                 crf: int = 16, log: Callable = print):
    """Write frames [f0, f1) of the silent video to `out` (mp4)."""
    p = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{bank.w}x{bank.h}",
                          "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                          "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    var_of = variant_map(runs)
    ri = 0
    for f in range(f0, f1):
        t = f / float(fps)
        while ri < len(runs) - 1 and t >= runs[ri].t1:
            ri += 1
        r = runs[ri]
        img = bank.frame(r.label, var_of[ri], t - r.src0 + r.off)
        if ri < len(runs) - 1 and t > r.t1 - xf:
            nx = runs[ri + 1]
            a = min(1.0, max(0.0, (t - (r.t1 - xf)) / xf))
            a = a * a * (3 - 2 * a)
            img = cv2.addWeighted(img, 1 - a, bank.frame(nx.label, var_of[ri + 1], t - nx.src0 + nx.off), a, 0)
        p.stdin.write(np.ascontiguousarray(img).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed while writing the silent video")
