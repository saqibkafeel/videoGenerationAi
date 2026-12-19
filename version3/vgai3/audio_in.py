"""Uploaded voice-over (mp3/wav/m4a/...) -> master wav + timeline with emotion per segment.

Emotion comes from two sources that are combined:
  * words: if a transcript exists (optional faster-whisper, or a text you paste), the v2 rule classifier reads it;
  * sound: loudness, pitch level, pitch movement and speaking pace of the segment relative to the rest of the audio.
Without a transcript the sound features alone decide (always works, offline).
The output timeline uses the same schema as Version 2 so the same renderer and motion code can use it.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

SR_OUT = 48000


def convert(src: str, dst_wav48: str, ffmpeg: str = "ffmpeg", loudnorm: bool = True, lufs: float = -16.0) -> str:
    """Any audio/video file -> 48 kHz mono 16-bit wav (optionally normalised to the target loudness)."""
    af = ["-af", f"highpass=f=60,loudnorm=I={lufs:g}:TP=-1.5:LRA=11"] if loudnorm else []
    r = subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar", str(SR_OUT), *af,
                        "-c:a", "pcm_s16le", dst_wav48], capture_output=True, text=True)
    if r.returncode != 0 or not Path(dst_wav48).is_file():
        raise RuntimeError("Could not read this audio file. Try mp3, wav or m4a. ffmpeg said: " + r.stderr[-300:])
    return dst_wav48


def split_segments(y: np.ndarray, sr: int, min_gap: float = 0.35, top_db: float = 32, min_seg: float = 0.6, max_seg: float = 14.0):
    """Speech segments [(t0, t1)] separated by pauses >= min_gap. Long segments are cut at their quietest point."""
    import librosa
    iv = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    segs: List[List[float]] = []
    for a, b in iv:
        t0, t1 = a / sr, b / sr
        if segs and t0 - segs[-1][1] < min_gap:
            segs[-1][1] = t1
        else:
            segs.append([t0, t1])
    out: List[List[float]] = []
    for t0, t1 in segs:
        if t1 - t0 < min_seg and out and t0 - out[-1][1] < 1.0:
            out[-1][1] = t1
            continue
        while t1 - t0 > max_seg:
            lo, hi = int((t0 + max_seg * 0.5) * sr), int((t0 + max_seg) * sr)
            win = 1024
            rms = [np.sqrt(np.mean(y[i:i + win] ** 2)) for i in range(lo, min(hi, len(y) - win), win // 2)]
            cut = (lo + (int(np.argmin(rms)) * (win // 2) if rms else (hi - lo))) / sr
            out.append([t0, cut])
            t0 = cut
        out.append([t0, t1])
    return [(a, b) for a, b in out if b - a > 0.15]


def _features(y: np.ndarray, sr: int, t0: float, t1: float):
    import librosa
    x = y[int(t0 * sr):int(t1 * sr)]
    if len(x) < sr // 4:
        return None
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    f0 = None
    try:
        f0, vf, _ = librosa.pyin(x, fmin=65, fmax=450, sr=sr, frame_length=2048)
        f0 = f0[~np.isnan(f0)] if f0 is not None else None
    except Exception:  # noqa: BLE001
        f0 = None
    if f0 is None or len(f0) < 5:
        pitch, pvar, rise = np.nan, np.nan, 0.0
    else:
        st = 12 * np.log2(f0 / 100.0)
        pitch, pvar = float(np.median(st)), float(np.std(st))
        k = max(3, len(st) // 5)
        rise = float(np.median(st[-k:]) - np.median(st[:-k]))
    onset = librosa.onset.onset_detect(y=x, sr=sr, units="time")
    pace = len(onset) / max(t1 - t0, 0.3)
    return dict(rms=20 * np.log10(rms), pitch=pitch, pvar=pvar, rise=rise, pace=pace)


def acoustic_emotions(y: np.ndarray, sr: int, segs) -> List[Dict]:
    """Pick one of the 10 teaching emotions per segment from how the voice sounds (relative to the speaker's own average)."""
    feats = [_features(y, sr, a, b) for a, b in segs]
    ok = [f for f in feats if f]

    def z(key):
        v = np.array([f[key] for f in ok if not np.isnan(f[key])], dtype=float)
        return (float(np.mean(v)), float(np.std(v) + 1e-6)) if len(v) else (0.0, 1.0)

    st = {k: z(k) for k in ("rms", "pitch", "pvar", "pace")}
    out = []
    for (a, b), f in zip(segs, feats):
        if not f:
            out.append(dict(label="confident", intensity=0.5, reasons=["too short to judge"]))
            continue
        g = lambda k: 0.0 if np.isnan(f[k]) else (f[k] - st[k][0]) / st[k][1]  # noqa: E731
        loud, high, vary, fast = g("rms"), g("pitch"), g("pvar"), g("pace")
        energy = 0.4 * loud + 0.3 * high + 0.3 * vary
        why = [f"loudness {loud:+.1f}", f"pitch {high:+.1f}", f"pitch movement {vary:+.1f}", f"pace {fast:+.1f}"]
        if f["rise"] > 2.0 and (b - a) < 9:
            lab = "curious"
        elif energy > 0.9 and high > 0.5:
            lab = "excited"
        elif energy > 0.5:
            lab = "happy" if vary > 0.3 else "emphatic"
        elif loud > 0.6 and vary < 0:
            lab = "serious"
        elif energy < -0.8:
            lab = "calm"
        elif energy < -0.35 and fast < 0:
            lab = "empathetic"
        elif vary > 0.7:
            lab = "encouraging"
        else:
            lab = "confident"
        out.append(dict(label=lab, intensity=float(np.clip(0.55 + 0.2 * abs(energy), 0.4, 0.95)), reasons=why))
    return out


def transcribe(wav: str, model_size: str = "small", log: Callable = print) -> Optional[List[dict]]:
    """Optional speech-to-text with faster-whisper. Returns [{t0,t1,text}] or None if it is not available."""
    try:
        from faster_whisper import WhisperModel
    except Exception:  # noqa: BLE001
        log("faster-whisper is not installed - using the sound of the voice only.")
        return None
    try:
        m = WhisperModel(model_size, device="cpu", compute_type="int8")
        segs, _ = m.transcribe(wav, vad_filter=True, beam_size=1)
        return [dict(t0=s.start, t1=s.end, text=s.text.strip()) for s in segs if s.text.strip()]
    except Exception as e:  # noqa: BLE001
        log(f"Transcription failed ({type(e).__name__}) - using the sound of the voice only.")
        return None


def build_timeline(wav48: str, transcript: Optional[List[dict]] = None, text_weight: float = 0.5, log: Callable = print) -> List[dict]:
    """Timeline (v2 schema: speech / silence items with t0, t1, emotion, intensity, text) for an uploaded voice-over."""
    import librosa
    from vgai.emotion import classify

    y, sr = librosa.load(wav48, sr=22050, mono=True)
    dur = len(y) / sr
    if dur < 0.5:
        raise ValueError("The audio is shorter than half a second.")
    segs = split_segments(y, sr)
    if not segs:
        raise ValueError("No speech found in this audio (it looks silent).")
    ac = acoustic_emotions(y, sr, segs)
    tl: List[dict] = []
    t = 0.0
    bid = 0
    for (a, b), e in zip(segs, ac):
        if a > t + 0.01:
            tl.append(dict(type="silence", t0=t, t1=a, block=bid, why="pause"))
        text = ""
        if transcript:
            text = " ".join(s["text"] for s in transcript if s["t1"] > a and s["t0"] < b and (min(b, s["t1"]) - max(a, s["t0"])) > 0.3 * (s["t1"] - s["t0"]))
        label, inten, reasons = e["label"], e["intensity"], list(e["reasons"])
        if text:
            te = classify(text)
            if te.label != "confident" and te.intensity * text_weight * 2 >= inten * (1 - text_weight) * 2 * 0.6:
                label, inten = te.label, max(inten, te.intensity)
                reasons = ["words: " + ", ".join(te.reasons[:3])] + reasons
        tl.append(dict(type="speech", t0=a, t1=b, block=bid, kind="sentence", text=text, spoken=text, emotion=label,
                       intensity=inten, reasons=reasons))
        bid += 1
        t = b
    if dur > t + 0.01:
        tl.append(dict(type="silence", t0=t, t1=dur, block=-1, why="end tail"))
    log(f"audio: {dur:.1f}s, {len(segs)} segments")
    return tl
