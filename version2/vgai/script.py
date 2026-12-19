"""Parse a course voice-over script into blocks (headings, sub-headings, sentences, pauses).

Supported markup (all optional, plain text works too):

    # Course title            heading   (same pause as ##)
    ## Chapter heading        heading   -> extra silence before, long pause after
    ### Sub-heading           sub-heading -> shorter pause after
    ---                       slide break (short silence, transition goes here)
    [pause 1.5]               explicit silence in seconds
    [emotion: excited]        force an emotion for the following sentences ([emotion: auto] resets)

Without any '#' markers the parser guesses headings: a short line without final punctuation that is
surrounded by blank lines, a numbered title ("1. Intro", "Chapter 2"), or a short ALL-CAPS line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

ABBR = ["Dr", "Mr", "Mrs", "Ms", "Prof", "Sr", "Jr", "St", "vs", "Inc", "Ltd", "Co", "No", "Fig", "approx", "etc", "Mt", "Gen", "Col"]
_SENT_END = re.compile(r'(?<=[.!?])["\')\]”’]*\s+(?=["“‘(\[]?[A-Z0-9])')
_TAG_PAUSE = re.compile(r"^\[\s*pause\s*([0-9]*\.?[0-9]+)\s*s?\s*\]$", re.I)
_TAG_EMO = re.compile(r"^\[\s*emotion\s*:\s*([a-z_ -]+?)\s*\]$", re.I)
_NUMBERED = re.compile(r"^(chapter|lesson|module|part|section|step|unit)\s+\w+\b|^\d+(\.\d+)*[.)]\s+\S", re.I)


@dataclass
class Block:
    id: int
    kind: str                       # heading | subheading | sentence | slide | pause
    text: str = ""                  # text as written
    seconds: float = 0.0            # for kind == "pause"
    emotion_tag: Optional[str] = None
    para_end: bool = False          # last sentence of a paragraph
    para_index: int = 0
    line_no: int = 0
    warnings: List[str] = field(default_factory=list)


def _protect(text: str) -> str:
    for a in ABBR:
        text = re.sub(rf"\b{a}\.", f"{a}\u2024", text)
    text = re.sub(r"\b(e)\.(g)\.", "e\u2024g\u2024", text, flags=re.I)
    text = re.sub(r"\b(i)\.(e)\.", "i\u2024e\u2024", text, flags=re.I)
    text = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", text)          # decimals
    text = re.sub(r"\b([A-Z])\.(?=\s?[A-Z]\.)", "\\1\u2024", text)  # initials like U.S.
    return text


def _restore(text: str) -> str:
    return text.replace("\u2024", ".")


def split_sentences(paragraph: str) -> List[str]:
    p = _protect(" ".join(paragraph.split()))
    if not p:
        return []
    parts = _SENT_END.split(p)
    return [_restore(s).strip() for s in parts if s.strip()]


def _clean_heading(s: str) -> str:
    return re.sub(r"^#+\s*", "", s).strip().rstrip(":").strip()


def _looks_like_heading(line: str, prev_blank: bool, next_blank: bool) -> Optional[str]:
    t = line.strip()
    words = t.split()
    if not t or len(words) > 10:
        return None
    if _NUMBERED.match(t) and len(words) <= 10 and not t.endswith((".", "!", "?")) or (
            _NUMBERED.match(t) and len(words) <= 6):
        return "heading"
    if t.isupper() and len(words) <= 8 and any(c.isalpha() for c in t):
        return "heading"
    if prev_blank and next_blank and len(words) <= 8 and not t.endswith((".", "!", "?", ",", ";")):
        return "subheading" if t.endswith(":") else "heading"
    if t.endswith(":") and len(words) <= 6 and next_blank is False and prev_blank:
        return "subheading"
    return None


def parse_script(text: str) -> List[Block]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    explicit = any(re.match(r"^\s*#{1,3}\s+\S", l) for l in lines)
    blocks: List[Block] = []
    para: List[str] = []
    para_lines: List[int] = []
    para_idx = 0
    cur_emotion: Optional[str] = None

    def add(kind, **kw):
        b = Block(id=len(blocks), kind=kind, **kw)
        blocks.append(b)
        return b

    def flush():
        nonlocal para, para_lines, para_idx
        if not para:
            return
        sents = split_sentences(" ".join(para))
        start = len(blocks)
        for s in sents:
            add("sentence", text=s, emotion_tag=cur_emotion, para_index=para_idx, line_no=para_lines[0])
        if len(blocks) > start:
            blocks[-1].para_end = True
        para, para_lines = [], []
        para_idx += 1

    for i, raw in enumerate(lines):
        line = raw.strip()
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        if not line:
            flush()
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            flush()
            lvl = len(m.group(1))
            add("subheading" if lvl == 3 else "heading", text=_clean_heading(line), line_no=i + 1)
            continue
        if re.match(r"^(-{3,}|\*{3,}|_{3,})$", line):
            flush()
            add("slide", line_no=i + 1)
            continue
        m = _TAG_PAUSE.match(line)
        if m:
            flush()
            add("pause", seconds=float(m.group(1)), line_no=i + 1)
            continue
        m = _TAG_EMO.match(line)
        if m:
            flush()
            v = m.group(1).lower().replace(" ", "_").replace("-", "_")
            cur_emotion = None if v == "auto" else v
            continue
        if not explicit and not para:
            kind = _looks_like_heading(line, prev_blank, next_blank)
            if kind:
                add(kind, text=_clean_heading(line), line_no=i + 1)
                continue
        para.append(line)
        para_lines.append(i + 1)
    flush()
    return blocks


def lint(blocks: List[Block]) -> List[str]:
    """Human-readable warnings about things that read badly aloud."""
    out = []
    for b in blocks:
        if b.kind != "sentence":
            continue
        n = len(b.text.split())
        if n < 4:
            b.warnings.append("very short (<4 words) - fine only for rare emphasis")
        if n > 40:
            b.warnings.append(f"long sentence ({n} words) - consider splitting it")
        if ":" in b.text or ";" in b.text:
            b.warnings.append("contains ':' or ';' - will be read as a comma")
        if re.search(r"https?://|www\.", b.text):
            b.warnings.append("contains a link - will be replaced by 'the link in the resource section'")
        if re.search(r"\([^)]*\)", b.text):
            b.warnings.append("brackets - read inline, may sound flat")
        for w in b.warnings:
            out.append(f"line {b.line_no}: \"{b.text[:50]}...\" -> {w}")
    return out
