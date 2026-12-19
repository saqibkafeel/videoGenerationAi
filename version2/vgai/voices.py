"""Voice catalogue, per-voice recommended settings and the explanation of every setting."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, Optional, Tuple

LANG_BY_PREFIX = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br"}
LANG_NAME = {"en-us": "English (US)", "en-gb": "English (UK)", "es": "Spanish", "fr-fr": "French", "hi": "Hindi",
             "it": "Italian", "pt-br": "Portuguese (BR)"}

# (id, description). Only voices that exist in Kokoro v1.0. Notes are descriptive, not measured by ear.
VOICES: Dict[str, str] = {
    "af_heart": "US female - warm, friendly, most natural (best default for teaching)",
    "af_nicole": "US female - soft, calm, slightly breathy",
    "af_bella": "US female - expressive, bright",
    "af_sarah": "US female - clear, neutral",
    "af_sky": "US female - light, young",
    "af_nova": "US female - confident, modern",
    "af_river": "US female - relaxed",
    "af_alloy": "US female - even, professional",
    "af_aoede": "US female - melodic",
    "af_jessica": "US female - casual",
    "af_kore": "US female - steady",
    "am_adam": "US male - deep, authoritative",
    "am_michael": "US male - warm, natural",
    "am_eric": "US male - clear, friendly",
    "am_liam": "US male - youthful",
    "am_echo": "US male - calm",
    "am_onyx": "US male - low, serious",
    "am_fenrir": "US male - strong",
    "am_puck": "US male - playful",
    "bf_emma": "UK female - polished, clear",
    "bf_isabella": "UK female - warm",
    "bf_alice": "UK female - crisp",
    "bf_lily": "UK female - soft",
    "bm_george": "UK male - confident, classic",
    "bm_lewis": "UK male - calm",
    "bm_daniel": "UK male - friendly",
    "bm_fable": "UK male - storyteller",
    "hf_alpha": "Hindi female (not tuned)", "hf_beta": "Hindi female (not tuned)",
    "hm_omega": "Hindi male (not tuned)", "hm_psi": "Hindi male (not tuned)",
    "ef_dora": "Spanish female (not tuned)", "em_alex": "Spanish male (not tuned)",
    "ff_siwis": "French female (not tuned)",
    "if_sara": "Italian female (not tuned)", "im_nicola": "Italian male (not tuned)",
    "pf_dora": "Portuguese female (not tuned)", "pm_alex": "Portuguese male (not tuned)",
}


def lang_of(voice: str) -> str:
    return LANG_BY_PREFIX.get(voice[:1], "en-us")


@dataclass
class VoiceSettings:
    voice_a: str = "af_heart"
    voice_b: str = "af_nicole"        # "" = no blend
    blend_a: float = 0.72             # weight of voice A, B gets 1 - blend_a
    speed: float = 1.10               # constant for the whole script
    question_gain: float = 0.97
    base_gain: float = 1.00
    chunk_split_words: int = 26       # sentences longer than this are split at commas
    chunk_min_words: int = 12
    comma_gap: float = 0.12
    pause_normal_lo: float = 0.38
    pause_normal_hi: float = 0.50
    pause_question: float = 0.50
    pause_exclaim: float = 0.40
    pause_long_lo: float = 0.80       # every 3rd-4th sentence / end of paragraph
    pause_long_hi: float = 0.95
    heading_before: float = 0.15
    heading_after: float = 2.0
    subheading_after: float = 1.2
    slide_pause: float = 0.6
    end_tail: float = 0.8
    trim_db: float = -45.0
    highpass_hz: float = 70.0
    comp_ratio: float = 2.5
    eq200_db: float = 2.5
    eq3500_db: float = 1.5
    loudness_lufs: float = -16.0
    model: str = "full"               # full (310 MB) | int8 (88 MB, faster, slightly lower quality)
    emotion_backend: str = "rules"    # rules | transformers

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


# Starting points. "tuned" = your own spec; the others are sensible defaults, NOT tuned by ear.
PRESET_NOTES = {"af_heart": "Your tuned preset: af_heart 0.72 + af_nicole 0.28, speed 1.1."}


def recommended(voice: str) -> VoiceSettings:
    s = VoiceSettings()
    s.voice_a = voice
    if voice == "af_heart":
        return s                                   # exactly the spec you gave
    s.voice_b, s.blend_a = "", 1.0                 # single voice, no blending
    male = voice[1:2] == "m"
    s.speed = 1.0 if male else 1.05
    if voice[:1] in ("b",):
        s.speed = 1.0
    return s


def note_for(voice: str) -> str:
    if voice in PRESET_NOTES:
        return PRESET_NOTES[voice]
    return "Starting point (single voice, natural pace). Not tuned by ear - listen with the demo and adjust, then Save."


# key -> (label, min, max, step, what it does, effect of increasing, effect of decreasing)
PARAM_HELP: Dict[str, Tuple[str, float, float, float, str, str, str]] = {
    "blend_a": ("Voice A share", 0.0, 1.0, 0.01, "How much of voice A vs voice B is in the blended voice.",
                "More of voice A's character (its pitch and tone).", "More of voice B; at 0 you hear only voice B."),
    "speed": ("Speed", 0.7, 1.4, 0.01, "Speaking pace, constant for the whole script.",
              "Faster, more energetic; above ~1.2 words may blur.", "Slower, calmer, more careful; below ~0.9 can sound sleepy."),
    "question_gain": ("Question loudness", 0.8, 1.1, 0.01, "Volume multiplier for sentences ending in '?'.",
                      "Questions louder, more assertive.", "Questions softer, a gentler curious tone."),
    "base_gain": ("Statement loudness", 0.8, 1.2, 0.01, "Volume multiplier for all other sentences (final loudness is normalised anyway).",
                  "Statements stand out more versus questions.", "Statements quieter versus questions."),
    "chunk_split_words": ("Split long sentences above (words)", 15, 45, 1, "Sentences longer than this are spoken in comma-separated chunks.",
                          "Fewer splits, longer breath-less phrases (can sound rushed).", "More splits, easier to follow, more choppy."),
    "chunk_min_words": ("Min words per chunk", 6, 20, 1, "Smallest allowed chunk when a long sentence is split.",
                        "Chunks are longer, fewer cuts.", "Shorter chunks, more cuts."),
    "comma_gap": ("Comma gap (s)", 0.0, 0.4, 0.01, "Silence between chunks of one long sentence.",
                  "Clearer phrasing, slower flow.", "Smoother and faster, can sound run-on."),
    "pause_normal_lo": ("Normal pause min (s)", 0.1, 0.8, 0.01, "Shortest silence after an ordinary sentence.",
                        "More deliberate rhythm.", "Faster, conversational flow."),
    "pause_normal_hi": ("Normal pause max (s)", 0.1, 1.0, 0.01, "Longest silence after an ordinary sentence.",
                        "More varied, relaxed rhythm.", "More uniform, quicker."),
    "pause_question": ("Pause after question (s)", 0.1, 1.5, 0.01, "Silence after a question so the learner can think.",
                       "More thinking time.", "Question flows straight into the answer."),
    "pause_exclaim": ("Pause after '!' (s)", 0.1, 1.0, 0.01, "Silence after an exclamation.",
                      "Lets the excitement land.", "Keeps up the energy."),
    "pause_long_lo": ("Breath pause min (s)", 0.4, 1.5, 0.01, "Shortest silent pause every 3rd-4th sentence and at paragraph ends.",
                      "More 'thinking' space between ideas.", "Less separation between ideas."),
    "pause_long_hi": ("Breath pause max (s)", 0.4, 1.8, 0.01, "Longest of those pauses.",
                      "Longer, more dramatic gaps.", "Tighter delivery."),
    "heading_before": ("Before heading (s)", 0.0, 1.5, 0.05, "Extra silence before a heading is spoken.",
                       "Clearer new-section feeling.", "Heading follows the previous text immediately."),
    "heading_after": ("After heading (s)", 0.0, 5.0, 0.1, "Silence after a heading (you asked for ~2 s).",
                      "Longer breathing room after the title.", "Voice goes straight into the content."),
    "subheading_after": ("After sub-heading (s)", 0.0, 4.0, 0.1, "Silence after a ### sub-heading.",
                         "More space after sub-titles.", "Sub-topics flow on faster."),
    "slide_pause": ("Slide break (s)", 0.0, 3.0, 0.1, "Silence at a '---' slide break (the visual transition goes here).",
                    "Longer gap between slides.", "Slides change quickly."),
    "end_tail": ("End silence (s)", 0.0, 3.0, 0.1, "Silence added at the very end so the video does not stop abruptly.",
                 "Gentler ending.", "Ends right after the last word."),
    "trim_db": ("Silence trim level (dB)", -70.0, -25.0, 1.0, "Silence below this level is cut from every spoken chunk.",
                "(closer to 0) cuts more, can clip soft word endings.", "(more negative) keeps more natural tails and breaths."),
    "highpass_hz": ("High-pass (Hz)", 20.0, 150.0, 5.0, "Removes low rumble below this frequency.",
                    "Thinner voice, less rumble.", "Fuller, more rumble."),
    "comp_ratio": ("Compressor ratio", 1.0, 6.0, 0.1, "Evens out loud and quiet words.",
                   "More even and 'radio' like, less natural dynamics.", "More natural dynamics, volume varies more."),
    "eq200_db": ("Warmth @200 Hz (dB)", -6.0, 6.0, 0.1, "Boost or cut of the body of the voice.",
                 "Warmer, fuller, can get boomy.", "Thinner, cleaner."),
    "eq3500_db": ("Clarity @3.5 kHz (dB)", -6.0, 6.0, 0.1, "Boost or cut of the presence region that makes words intelligible.",
                  "Clearer consonants, can get harsh.", "Softer, duller."),
    "loudness_lufs": ("Loudness (LUFS)", -24.0, -12.0, 0.5, "Final programme loudness. -16 is the standard for online video.",
                      "(closer to 0) Louder.", "(more negative) Quieter."),
}
