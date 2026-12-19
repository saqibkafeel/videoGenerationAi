"""Make written text safe to speak: numbers, money, dates, abbreviations, acronyms, links, symbols.

Goal: the speech engine never has to guess. Anything ambiguous can be overridden with the
pronunciation dictionary (word = how to say it).
"""
from __future__ import annotations

import re
from typing import Dict, Optional

try:
    from num2words import num2words
except Exception:  # pragma: no cover - installed by the notebook
    num2words = None

# acronyms that are spoken as words, not letter by letter
WORD_ACRONYMS = {"NASA", "NATO", "UNESCO", "UNICEF", "LASER", "RADAR", "SCUBA", "OPEC", "FIFA", "ASAP", "AIDS",
                 "COVID", "SIM", "RAM", "ROM", "GIF", "JPEG", "PIN", "LAN", "WAN", "SaaS", "SEO", "CAPTCHA", "ASCII",
                 "FAQ", "FAQS", "WIFI", "OK", "PDF"}
SPOKEN_ACRONYMS = {"PDF": "P D F", "FAQ": "F A Q", "OK": "okay", "WIFI": "Wi-Fi", "GIF": "jif", "SEO": "S E O",
                   "SQL": "sequel", "GUI": "gooey", "SaaS": "sass"}
ABBREVIATIONS = [
    (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"), (r"\bvs\.?(?=\s)", "versus"),
    (r"\betc\.", "and so on"), (r"\bapprox\.", "approximately"), (r"\bDr\.", "Doctor"), (r"\bMr\.", "Mister"),
    (r"\bMrs\.", "Missus"), (r"\bMs\.", "Miz"), (r"\bProf\.", "Professor"), (r"\bSt\.", "Saint"),
    (r"\bFig\.", "figure"), (r"\bNo\.\s*(?=\d)", "number "), (r"\bw/o\b", "without"), (r"\bw/\s", "with "),
    (r"\bU\.S\.A?\.?", "U S"), (r"\bU\.K\.", "U K"), (r"\ba\.m\.", "A M"), (r"\bp\.m\.", "P M"),
]
CURRENCY = {"$": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
            "€": ("euro", "euros", "cent", "cents"), "₹": ("rupee", "rupees", "paisa", "paise")}
MAGN = {"k": "thousand", "K": "thousand", "m": "million", "M": "million", "b": "billion", "B": "billion",
        "bn": "billion", "T": "trillion"}
SYMBOLS = [("&", " and "), ("+", " plus "), ("=", " equals "), ("≈", " is about "), ("→", " to "), ("×", " times "),
           ("÷", " divided by "), ("@", " at "), ("~", " about "), ("°C", " degrees Celsius"), ("°F", " degrees Fahrenheit"),
           ("°", " degrees"), ("…", "..."), ("—", ", "), ("–", " to "), ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')]


def _w(n, **kw) -> str:
    if num2words is None:
        return str(n)
    return num2words(n, **kw).replace(",", "").replace(" and ", " ")


def _int_words(s: str) -> str:
    return _w(int(s.replace(",", "")))


def _num_words(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return f"{_w(int(a or 0))} point " + " ".join(_w(int(d)) for d in b)
    return _w(int(s))


def _year_or_number(m: re.Match) -> str:
    s = m.group(0)
    n = int(s)
    if 1100 <= n <= 2099 and num2words is not None:
        return num2words(n, to="year").replace(",", "").replace(" and ", " ")
    return _w(n)


def _money(m: re.Match) -> str:
    sym, amount, mag = m.group(1), m.group(2).replace(",", ""), m.group(3)
    one, many, c1, cn = CURRENCY[sym]
    if mag:
        val = _num_words(amount)
        return f"{val} {MAGN[mag]} {many}"
    if "." in amount:
        whole, frac = amount.split(".", 1)
        whole_i, frac_i = int(whole or 0), int((frac + "0")[:2])
        out = f"{_w(whole_i)} {one if whole_i == 1 else many}"
        if frac_i:
            out += f" and {_w(frac_i)} {c1 if frac_i == 1 else cn}"
        return out
    v = int(amount)
    return f"{_w(v)} {one if v == 1 else many}"


def _time(m: re.Match) -> str:
    h, mi = int(m.group(1)), int(m.group(2))
    raw_ap = m.group(3) or ""
    ap = raw_ap.replace(".", "").upper()
    ap = f" {' '.join(ap)}" if ap else ""
    rest = m.string[m.end():]
    if raw_ap.endswith(".") and (not rest.strip() or re.match(r"\s+[A-Z]", rest)):
        ap += "."          # that dot was the end of the sentence
    if mi == 0:
        return f"{_w(h)} o'clock{ap}" if not ap else f"{_w(h)}{ap}"
    return f"{_w(h)} {'oh ' + _w(mi) if mi < 10 else _w(mi)}{ap}"


def _acronym(m: re.Match, pron: Dict[str, str]) -> str:
    w = m.group(0)
    plural = ""
    if w.endswith("s") and w[:-1].isupper() and len(w) > 2:
        w, plural = w[:-1], "s"
    if w in SPOKEN_ACRONYMS:
        return SPOKEN_ACRONYMS[w] + plural
    if w in WORD_ACRONYMS:
        return w.capitalize() + plural
    return " ".join(w) + ("'s" if plural else "")


def normalize_for_speech(text: str, pron: Optional[Dict[str, str]] = None, link_phrase: str = "the link in the resource section") -> str:
    t = text
    # --- markdown noise
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", t)
    t = re.sub(r"[*_`]{1,3}([^*_`]+)[*_`]{1,3}", r"\1", t)
    # --- user pronunciation dictionary first (whole words, case-insensitive)
    for k, v in (pron or {}).items():
        if k.strip():
            t = re.sub(rf"(?<![\w]){re.escape(k.strip())}(?![\w])", v.strip(), t, flags=re.I)
    # --- links, emails
    t = re.sub(r"https?://\S+|www\.\S+", link_phrase, t)
    t = re.sub(r"\b([\w.+-]+)@([\w-]+)\.(com|org|net|io|edu|co)\b", r"\1 at \2 dot \3", t)
    # --- times first (they may contain a.m. / p.m.), then symbols and abbreviations
    t = re.sub(r"\b(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?", _time, t, flags=re.I)
    for pat, rep in ABBREVIATIONS:
        t = re.sub(pat, rep, t, flags=re.I if pat.startswith(r"\b") and "A M" not in rep and "P M" not in rep else 0)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f"{_num_words(m.group(1))} percent", t)
    t = re.sub(r"([$£€₹])\s?(\d[\d,]*(?:\.\d+)?)(?:\s?(bn|[kKmMbBT])(?![\w]))?", _money, t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _w(int(m.group(1)), to="ordinal") if num2words else m.group(0), t)
    t = re.sub(r"(?<=\d)\s?[-–]\s?(?=\d)", " to ", t)
    t = re.sub(r"(?<![\w.])-(?=\d)", "minus ", t)
    for a, b in SYMBOLS:
        t = t.replace(a, b)
    t = re.sub(r"\b(\d{1,2})D\b", lambda m: f"{_int_words(m.group(1))} D", t)
    # --- numbers
    t = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", lambda m: _num_words(m.group(0)), t)
    t = re.sub(r"\b\d+\.\d+\b", lambda m: _num_words(m.group(0)), t)
    t = re.sub(r"\b\d{4}\b", _year_or_number, t)
    t = re.sub(r"\b\d+\b", lambda m: _int_words(m.group(0)), t)
    # --- acronyms (after numbers so "3D" etc. are not touched badly)
    t = re.sub(r"\b[A-Z]{2,5}s?\b(?!['’][a-z])", lambda m: _acronym(m, pron or {}) if m.group(0).rstrip("s").isupper() else m.group(0), t)
    # --- punctuation the speech engine should not see (spec: no colons / semicolons)
    t = t.replace(":", ",").replace(";", ",")
    t = re.sub(r"\s*\(\s*", ", ", t)
    t = re.sub(r"\s*\)\s*", ", ", t)
    t = re.sub(r"[\[\]{}<>|\\^]", " ", t)
    t = re.sub(r"\s*,\s*,+", ",", t)
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r",\s*([.!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t
