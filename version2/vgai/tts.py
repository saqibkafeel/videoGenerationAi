"""Offline text-to-speech with Kokoro v1.0 (ONNX, espeak-ng phonemes) + human pause planning + audio chain."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .emotion import Emotion
from .normalize import normalize_for_speech
from .script import Block
from .voices import VoiceSettings, lang_of

SR = 24000
REL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
MODEL_FILES = {"full": "kokoro-v1.0.onnx", "int8": "kokoro-v1.0.int8.onnx"}
VOICES_FILE = "voices-v1.0.bin"


def _u(text: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from text: same script -> same rhythm every run."""
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def _download(url: str, dst: Path, log: Callable = print):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last = None
    for attempt in range(4):
        try:
            log(f"downloading {dst.name} (attempt {attempt + 1}) ...")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
            tmp.replace(dst)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last}. Check that internet access is ON for this notebook.")


# ------------------------------------------------------------------ pause planning (pure, no model needed)
def plan_pauses(blocks: List[Block], emotions: Dict[int, Emotion], s: VoiceSettings) -> Dict[int, Tuple[float, float, str]]:
    """block id -> (silence_before, silence_after, why). Implements the 'real human' rhythm rules."""
    plan: Dict[int, Tuple[float, float, str]] = {}
    since, target = 0, 3
    first = True
    for i, b in enumerate(blocks):
        if b.kind in ("heading", "subheading"):
            before = 0.0 if first else s.heading_before
            after = s.heading_after if b.kind == "heading" else s.subheading_after
            plan[b.id] = (before, after, f"{b.kind}: {before:.2f}s before, {after:.2f}s after")
            since, target = 0, 3
        elif b.kind == "slide":
            plan[b.id] = (0.0, s.slide_pause, "slide break")
            since, target = 0, 3
        elif b.kind == "pause":
            plan[b.id] = (0.0, b.seconds, "explicit pause")
        else:
            since += 1
            e = emotions.get(b.id)
            lab = e.label if e else "confident"
            upper = lab in ("serious", "emphatic", "surprised", "empathetic", "calm")
            lower = lab in ("excited", "happy")
            u = _u(b.text)
            u = 0.65 + 0.35 * u if upper else (0.35 * u if lower else u)
            end = b.text.rstrip()[-1:] if b.text.strip() else "."
            if b.para_end or since >= target:
                lo, hi = sorted((s.pause_long_lo, s.pause_long_hi))
                p = lo + (hi - lo) * u
                why = "breath pause (end of paragraph)" if b.para_end else f"breath pause (every {target}rd/th sentence)"
                since, target = 0, (4 if target == 3 else 3)
                if end == "?":
                    p = max(p, s.pause_question)
            elif end == "?":
                p, why = s.pause_question, "question"
            elif end == "!":
                p, why = s.pause_exclaim, "exclamation"
            else:
                lo, hi = sorted((s.pause_normal_lo, s.pause_normal_hi))
                p, why = lo + (hi - lo) * u, "normal flow"
            plan[b.id] = (0.0, round(p, 3), why)
        first = first and b.kind in ("slide", "pause")
    return plan


def split_chunks(text: str, max_words: int, min_words: int) -> List[str]:
    """Speak whole sentences. Only sentences above max_words are split at commas, chunks >= min_words."""
    if len(text.split()) <= max_words or "," not in text:
        return [text]
    parts = [p.strip() for p in re.split(r"(?<=,)\s+", text) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        cur = f"{cur} {p}".strip()
        if len(cur.split()) >= min_words:
            chunks.append(cur)
            cur = ""
    if cur:
        if chunks and len(cur.split()) < min_words:
            chunks[-1] = f"{chunks[-1]} {cur}"
        else:
            chunks.append(cur)
    return chunks


def trim_silence(x: np.ndarray, thr_db: float, pad_s: float = 0.04) -> np.ndarray:
    thr = 10 ** (thr_db / 20.0)
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(pad_s * SR))
    b = min(len(x), idx[-1] + int(pad_s * SR))
    return x[a:b]


class TTS:
    def __init__(self, model_dir: str, cache_dir: Optional[str] = None, log: Callable = print):
        self.dir = Path(model_dir)
        self.cache = Path(cache_dir) if cache_dir else self.dir / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.k = None
        self.loaded_model = None

    def ensure_models(self, model: str = "full"):
        for fn in (MODEL_FILES[model], VOICES_FILE):
            p = self.dir / fn
            if not p.exists() or p.stat().st_size < 1_000_000:
                _download(f"{REL}/{fn}", p, self.log)

    def load(self, model: str = "full"):
        if self.k is not None and self.loaded_model == model:
            return
        self.ensure_models(model)
        from kokoro_onnx import Kokoro
        self.k = Kokoro(str(self.dir / MODEL_FILES[model]), str(self.dir / VOICES_FILE))
        self.loaded_model = model

    def voices(self) -> List[str]:
        self.load()
        return sorted(self.k.get_voices())

    def style(self, s: VoiceSettings):
        a = self.k.get_voice_style(s.voice_a)
        if s.voice_b and s.blend_a < 0.999 and s.voice_b != s.voice_a:
            b = self.k.get_voice_style(s.voice_b)
            return (s.blend_a * a + (1.0 - s.blend_a) * b).astype(np.float32)
        return a

    def _key(self, text: str, s: VoiceSettings) -> str:
        raw = json.dumps([text, s.voice_a, s.voice_b, round(s.blend_a, 3), round(s.speed, 3), s.model, s.trim_db])
        return hashlib.sha1(raw.encode()).hexdigest()

    def chunk_audio(self, text: str, s: VoiceSettings, style) -> np.ndarray:
        f = self.cache / (self._key(text, s) + ".npy")
        if f.exists():
            try:
                return np.load(f)
            except Exception:
                pass
        x, sr = self.k.create(text, voice=style, speed=float(s.speed), lang=lang_of(s.voice_a))
        assert sr == SR, sr
        x = trim_silence(np.asarray(x, dtype=np.float32), s.trim_db)
        np.save(f, x)
        return x

    def sentence_audio(self, text: str, s: VoiceSettings, style) -> np.ndarray:
        chunks = split_chunks(text, s.chunk_split_words, s.chunk_min_words)
        out = []
        for i, c in enumerate(chunks):
            if i:
                out.append(np.zeros(int(s.comma_gap * SR), np.float32))
            out.append(self.chunk_audio(c, s, style))
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def render(self, blocks: List[Block], emotions: Dict[int, Emotion], s: VoiceSettings,
               pron: Optional[Dict[str, str]] = None, progress: Optional[Callable] = None):
        """Return (audio float32 @24k, timeline). Timeline items carry block id, emotion and exact times."""
        self.load(s.model)
        style = self.style(s)
        plan = plan_pauses(blocks, emotions, s)
        english = lang_of(s.voice_a).startswith("en")
        pieces: List[np.ndarray] = []
        timeline: List[dict] = []
        t = 0.0
        todo = [b for b in blocks if b.kind in ("sentence", "heading", "subheading")]
        done = 0

        def silence(sec, **meta):
            nonlocal t
            n = int(round(sec * SR))
            if n <= 0:
                return
            pieces.append(np.zeros(n, np.float32))
            timeline.append(dict(type="silence", t0=t, t1=t + n / SR, **meta))
            t += n / SR

        for b in blocks:
            before, after, why = plan.get(b.id, (0.0, 0.0, ""))
            if b.kind in ("sentence", "heading", "subheading"):
                if before:
                    silence(before, block=b.id, why="before heading")
                spoken = normalize_for_speech(b.text, pron) if english else " ".join(b.text.split())
                if b.kind != "sentence" and spoken and spoken[-1] not in ".!?":
                    spoken += "."
                if not spoken.strip():
                    continue
                x = self.sentence_audio(spoken, s, style)
                is_q = spoken.rstrip().endswith("?")
                x = x * np.float32(s.base_gain * (s.question_gain if is_q else 1.0))
                pieces.append(x)
                e = emotions.get(b.id)
                timeline.append(dict(type="speech", t0=t, t1=t + len(x) / SR, block=b.id, kind=b.kind, text=b.text,
                                     spoken=spoken, emotion=(e.label if e else "confident"),
                                     intensity=(e.intensity if e else 0.5), reasons=(e.reasons if e else [])))
                t += len(x) / SR
                silence(after, block=b.id, why=why)
                done += 1
                if progress:
                    progress(done, len(todo), b.text)
            else:
                silence(after, block=b.id, why=why)
        silence(s.end_tail, block=-1, why="end tail")
        audio = np.concatenate(pieces) if pieces else np.zeros(SR, np.float32)
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if peak > 0.98:
            audio = audio * np.float32(0.98 / peak)
        return audio, timeline

    # ------------------------------------------------------------------ audio chain
    @staticmethod
    def chain_filters(s: VoiceSettings) -> str:
        return (f"highpass=f={s.highpass_hz:g},"
                f"acompressor=threshold=-20dB:ratio={s.comp_ratio:g}:attack=20:release=250:makeup=1,"
                f"equalizer=f=200:t=q:w=1:g={s.eq200_db:g},"
                f"equalizer=f=3500:t=q:w=1:g={s.eq3500_db:g}")

    def master(self, audio: np.ndarray, out_wav: str, s: VoiceSettings, ffmpeg: str = "ffmpeg") -> str:
        """highpass, compressor, EQ, then 2-pass loudnorm to the target LUFS. Output 48 kHz mono 16-bit wav."""
        import soundfile as sf
        raw = str(Path(out_wav).with_suffix(".raw.wav"))
        sf.write(raw, audio, SR, subtype="FLOAT")
        base = self.chain_filters(s)
        tgt = f"I={s.loudness_lufs:g}:TP=-1.5:LRA=11"
        p1 = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", raw, "-af", f"{base},loudnorm={tgt}:print_format=json",
                             "-f", "null", "-"], capture_output=True, text=True)
        m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.S)
        if m:
            j = json.loads(m[-1])
            ln = (f"loudnorm={tgt}:measured_I={j['input_i']}:measured_LRA={j['input_lra']}:measured_TP={j['input_tp']}:"
                  f"measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
        else:
            ln = f"loudnorm={tgt}"
        p2 = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", raw, "-af", f"{base},{ln}", "-ar", "48000", "-ac", "1",
                             "-c:a", "pcm_s16le", out_wav], capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError("audio mastering failed: " + p2.stderr[-500:])
        try:
            os.remove(raw)
        except OSError:
            pass
        return out_wav


DEMO_SCRIPT = """## Welcome to the lesson

Have you ever wondered why some habits stick while others fade away? Today we will look at three simple ideas, and you can use all of them tonight!

Small steps matter more than big promises. Start with five minutes a day, and let the habit grow on its own. Remember, consistency beats intensity every single time.
"""
