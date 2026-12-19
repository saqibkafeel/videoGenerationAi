"""Sentence-level emotion detection and the avatar behaviour each emotion maps to.

Default engine is a transparent rule/lexicon scorer: fast, runs anywhere, deterministic, and every
decision can be explained (``reasons``). An optional small transformer can be used on top.
Emotion never changes the *speech speed* (spec: constant speed), it drives:
  * pause choice (serious / emphatic sentences get the longer end of the pause range),
  * the avatar prompt (InfiniteTalk) and the procedural motion (lite engine).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Behaviour presets. energy 0..1 scales motion; nod/sway/zoom are relative amplitudes.
EMOTIONS: Dict[str, Dict] = {
    "confident":   dict(energy=0.62, nod=0.8, sway=0.7, zoom=0.5, blink=1.0,
                        prompt="speaks with calm confidence and a warm, friendly expression, natural eye contact, steady relaxed posture, small expressive hand gestures"),
    "excited":     dict(energy=0.95, nod=1.0, sway=1.0, zoom=0.9, blink=1.1,
                        prompt="speaks with high energy and a bright genuine smile, wide lively eyes, raised eyebrows, animated expressive hand gestures, upbeat body language"),
    "happy":       dict(energy=0.80, nod=0.9, sway=0.9, zoom=0.6, blink=1.0,
                        prompt="speaks cheerfully with a warm natural smile, relaxed bright eyes, open friendly hand gestures"),
    "serious":     dict(energy=0.45, nod=0.9, sway=0.3, zoom=0.7, blink=0.8,
                        prompt="speaks seriously and firmly, focused steady gaze, slightly furrowed brows, controlled deliberate hand gestures, upright posture"),
    "emphatic":    dict(energy=0.85, nod=1.3, sway=0.6, zoom=1.0, blink=0.8,
                        prompt="speaks with strong emphasis, direct intense eye contact, decisive head nods, firm hand gestures stressing key points"),
    "empathetic":  dict(energy=0.38, nod=0.7, sway=0.4, zoom=0.3, blink=1.0,
                        prompt="speaks with warmth and understanding, soft gentle expression, slightly tilted head, caring eyes, slow open-palm hand gestures"),
    "curious":     dict(energy=0.70, nod=0.6, sway=0.8, zoom=0.4, blink=1.0,
                        prompt="asks the question with interested curious eyes, slightly raised eyebrows, a small head tilt, inviting open hand gesture"),
    "surprised":   dict(energy=0.90, nod=0.5, sway=0.8, zoom=0.8, blink=0.7,
                        prompt="speaks with pleasant surprise, widened eyes, raised eyebrows, a quick expressive hand gesture"),
    "encouraging": dict(energy=0.75, nod=1.1, sway=0.8, zoom=0.6, blink=1.0,
                        prompt="speaks encouragingly with a warm smile, supportive nods, open welcoming hand gestures"),
    "calm":        dict(energy=0.32, nod=0.5, sway=0.3, zoom=0.2, blink=1.0,
                        prompt="speaks calmly and gently, relaxed soft expression, slow smooth movements, minimal gestures"),
}
ALIASES = {"neutral": "confident", "joy": "happy", "sad": "empathetic", "sadness": "empathetic", "fear": "serious",
           "anger": "serious", "disgust": "serious", "surprise": "surprised", "question": "curious", "welcoming": "confident",
           "intro": "confident", "warm": "empathetic", "energetic": "excited", "important": "emphatic", "firm": "serious"}

LEX: Dict[str, List[str]] = {
    "excited": ["amazing", "awesome", "fantastic", "incredible", "exciting", "excited", "love", "wonderful", "brilliant", "boost",
                "superpower", "game changer", "huge", "powerful", "fun", "thrilled", "can't wait", "best"],
    "happy": ["great", "good news", "congratulations", "congrats", "success", "win", "enjoy", "happy", "glad", "easy",
              "welcome", "delighted", "proud", "celebrate", "nice", "benefit", "reward"],
    "serious": ["warning", "danger", "careful", "mistake", "risk", "problem", "never", "avoid", "must", "critical", "failure",
                "lose", "loss", "wrong", "illegal", "security", "debt", "penalty", "unsafe", "serious", "beware", "costly"],
    "empathetic": ["struggle", "struggling", "difficult", "hard", "frustrating", "frustrated", "overwhelmed", "overwhelming", "stress", "worry",
                   "worried", "afraid", "fear", "sorry", "understand", "feel", "lonely", "tired", "anxious", "nervous", "don't worry", "it's okay"],
    "surprised": ["surprising", "suddenly", "shocking", "unexpected", "believe it", "wow", "whoa", "actually", "turns out", "twist",
                  "imagine", "unbelievable", "mind-blowing"],
    "emphatic": ["remember", "key", "crucial", "essential", "most important", "always", "never forget", "note that", "the rule",
                 "important", "vital", "top priority", "golden rule", "takeaway", "the secret", "only"],
    "encouraging": ["you can", "you will", "you'll", "let's", "together", "keep going", "practice", "step by step", "don't give up",
                    "you've got this", "start small", "believe in", "progress", "improve", "learn", "try"],
    "calm": ["relax", "breathe", "simple", "gently", "slowly", "take your time", "calm", "peaceful", "ease", "steady", "no rush"],
}
_QWORDS = re.compile(r"^(why|what|how|when|where|who|which|have you|do you|did you|can you|could you|would you|are you|is it|isn't|ever)\b", re.I)


@dataclass
class Emotion:
    label: str
    intensity: float
    reasons: List[str] = field(default_factory=list)
    source: str = "rules"


def canonical(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    l = label.lower().strip().replace(" ", "_")
    l = ALIASES.get(l, l)
    return l if l in EMOTIONS else None


def _count(text: str, words: List[str]):
    hits = []
    low = text.lower()
    for w in words:
        if re.search(rf"(?<![\w']){re.escape(w)}(?![\w])", low):
            hits.append(w)
    return hits


def classify(sentence: str, kind: str = "sentence", forced: Optional[str] = None) -> Emotion:
    f = canonical(forced)
    if f:
        return Emotion(f, 0.85, [f"tag [emotion: {forced}]"], "tag")
    if kind in ("heading", "subheading"):
        return Emotion("confident", 0.8, ["heading: welcoming, confident delivery"], "rules")
    s = sentence.strip()
    scores: Dict[str, float] = {}
    why: Dict[str, List[str]] = {}
    for emo, words in LEX.items():
        hits = _count(s, words)
        if hits:
            scores[emo] = len(hits) * 1.0
            why[emo] = hits
    if s.endswith("?") or _QWORDS.match(s):
        scores["curious"] = scores.get("curious", 0) + 1.6
        why.setdefault("curious", []).append("question")
    excl = s.count("!")
    if excl:
        if "excited" in scores or "happy" in scores:
            scores["excited"] = scores.get("excited", 0) + 1.2 * excl
        else:
            scores["emphatic"] = scores.get("emphatic", 0) + 1.0 * excl
        why.setdefault("excited" if "excited" in scores else "emphatic", []).append("exclamation")
    caps = [w for w in re.findall(r"\b[A-Z]{3,}\b", s) if w not in ("API", "USA", "PDF")]
    if caps:
        scores["emphatic"] = scores.get("emphatic", 0) + 0.8
        why.setdefault("emphatic", []).append("CAPS word")
    if not scores:
        return Emotion("confident", 0.55, ["no strong cue, default confident and energetic"], "rules")
    label = max(scores, key=lambda k: scores[k])
    top = scores[label]
    return Emotion(label, min(1.0, 0.55 + 0.15 * top), why.get(label, []), "rules")


_HF = None


def classify_transformer(sentences: List[str]) -> Optional[List[Emotion]]:
    """Optional: small English emotion model. Returns None if it cannot be loaded (caller falls back to rules)."""
    global _HF
    try:
        if _HF is None:
            from transformers import pipeline
            _HF = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=1, device=-1)
        out = []
        for s in sentences:
            r = _HF(s[:400])[0]
            r = r[0] if isinstance(r, list) else r
            lab = canonical(r["label"]) or "confident"
            out.append(Emotion(lab, float(r["score"]), [f"model:{r['label']}"], "model"))
        return out
    except Exception:
        return None


def analyze(blocks, backend: str = "rules"):
    """Attach an Emotion to every sentence/heading block. Returns {block_id: Emotion}."""
    res: Dict[int, Emotion] = {}
    model_out = None
    if backend == "transformers":
        sents = [b for b in blocks if b.kind == "sentence" and not b.emotion_tag]
        mo = classify_transformer([b.text for b in sents])
        if mo:
            model_out = {b.id: e for b, e in zip(sents, mo)}
    for b in blocks:
        if b.kind in ("sentence", "heading", "subheading"):
            e = classify(b.text, b.kind, b.emotion_tag)
            if model_out and b.id in model_out and e.source == "rules" and e.label == "confident":
                e = model_out[b.id] if model_out[b.id].label != "confident" else e   # model only breaks ties on "no cue"
            res[b.id] = e
    return res
