"""Fast unit tests (no models needed). Run: python tests/test_units.py   (needs: pip install num2words)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vgai.script import parse_script, split_sentences
from vgai.normalize import normalize_for_speech as N
from vgai.emotion import classify
from vgai.tts import plan_pauses, split_chunks
from vgai.voices import VoiceSettings, recommended
from vgai import emotion


def test_parse_markup():
    b = parse_script("# T\n\n## H\n\nOne two three four. Five six seven eight?\n\n### Sub\n\nNine ten eleven twelve.\n\n---\n\n[pause 1.5]\n\nLast one here ok.")
    kinds = [x.kind for x in b]
    assert kinds == ["heading", "heading", "sentence", "sentence", "subheading", "sentence", "slide", "pause", "sentence"], kinds
    assert b[3].para_end and not b[2].para_end and b[7].seconds == 1.5


def test_heading_guess():
    b = parse_script("Intro to Budgets\n\nBudgets help you plan. They keep you calm.\n\n1. Track spending\n\nWrite it down.")
    assert [x.kind for x in b] == ["heading", "sentence", "sentence", "heading", "sentence"]


def test_sentence_split_abbrev():
    assert split_sentences("Dr. Lee paid $3.50 for it. Then left.") == ["Dr. Lee paid $3.50 for it.", "Then left."]


def test_normalize():
    assert "five percent" in N("rate of 5%")
    assert "one thousand six hundred twenty-eight dollars and eighty-nine cents" in N("$1,628.89")
    assert "ten thirty A M" in N("at 10:30 a.m.")
    assert N("Call at 9:05 pm.").endswith("P M.")
    assert "A P I" in N("the API") and "sequel" in N("SQL")
    assert ":" not in N("Warning: be careful; really") and ";" not in N("a; b")
    assert "the link in the resource section" in N("see https://x.com/a")
    assert N("Kubernetes", {"Kubernetes": "koo-ber-net-eez"}) == "koo-ber-net-eez"
    assert "nineteen ninety-nine" in N("in 1999")


def test_emotion():
    assert classify("Why does this happen?").label == "curious"
    assert classify("Warning, never share your password.").label == "serious"
    assert classify("Don't worry, this is hard for everyone.").label == "empathetic"
    assert classify("Compound interest is interest on interest.").label == "confident"
    assert classify("anything", forced="excited").label == "excited"
    assert emotion.canonical("neutral") == "confident"


def test_pauses():
    s = VoiceSettings()
    b = parse_script("## Title\n\nOne two three four. Two two two two. Three three three three. Four four four four. Five five five five?\n\nSix six six six.")
    em = {x.id: classify(x.text, x.kind) for x in b if x.kind != "slide"}
    p = plan_pauses(b, em, s)
    assert p[0][1] == s.heading_after == 2.0
    assert 0.38 <= p[1][1] <= 0.50                      # normal sentence
    assert 0.80 <= p[3][1] <= 0.95                      # 3rd sentence -> breath pause
    assert p[5][1] >= s.pause_question                   # question
    assert p[6][1] >= 0.80                               # paragraph end
    assert plan_pauses(b, em, s) == p                    # deterministic


def test_chunks():
    short = "A short sentence, with a comma."
    assert split_chunks(short, 26, 12) == [short]
    long = ("This is a very long sentence about money, and savings, and the way that interest builds up slowly over many years, "
            "so patience wins in the end, and that is the whole idea behind compounding.")
    ch = split_chunks(long, 26, 12)
    assert len(ch) >= 2 and all(len(c.split()) >= 12 for c in ch), ch


def test_presets():
    h = recommended("af_heart")
    assert (h.voice_b, h.blend_a, h.speed) == ("af_nicole", 0.72, 1.1)
    m = recommended("am_adam")
    assert m.voice_b == "" and m.speed == 1.0


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1; print("ok", name)
    print(n, "tests passed")
