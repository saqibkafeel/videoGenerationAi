"""ipywidgets UI: Voice Studio (voice, presets, every setting explained, demo + preview players) and Script panel."""
from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from .emotion import analyze
from .normalize import normalize_for_speech
from .script import lint, parse_script
from .tts import DEMO_SCRIPT, TTS, plan_pauses
from .voices import LANG_NAME, PARAM_HELP, VOICES, VoiceSettings, lang_of, note_for, recommended

GROUPS = [
    ("Voice & speed", ["blend_a", "speed", "question_gain", "base_gain"]),
    ("Human pauses between sentences", ["pause_normal_lo", "pause_normal_hi", "pause_question", "pause_exclaim", "pause_long_lo", "pause_long_hi"]),
    ("Headings, slides and ending", ["heading_before", "heading_after", "subheading_after", "slide_pause", "end_tail"]),
    ("Long sentences & trimming", ["chunk_split_words", "chunk_min_words", "comma_gap", "trim_db"]),
    ("Audio mastering", ["highpass_hz", "comp_ratio", "eq200_db", "eq3500_db", "loudness_lufs"]),
]
INT_KEYS = {"chunk_split_words", "chunk_min_words"}
SAMPLE_WPS = 3.3    # spoken words per second at speed 1.1 (measured on one 55 s sample, so the estimate is approximate)


def parse_pron(text: str) -> Dict[str, str]:
    out = {}
    for line in (text or "").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def estimate_seconds(blocks, emotions, s: VoiceSettings) -> float:
    plan = plan_pauses(blocks, emotions, s)
    words = sum(len(normalize_for_speech(b.text).split()) for b in blocks if b.kind in ("sentence", "heading", "subheading"))
    pauses = sum(a + b for a, b, _ in plan.values())
    return words / (SAMPLE_WPS * s.speed / 1.1) + pauses + s.end_tail


def fmt_time(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m} min {s:02d} s"


class Studio:
    def __init__(self, tts: TTS, workdir: str, ffmpeg: str = "ffmpeg", sample_script: str = ""):
        import ipywidgets as w
        from IPython.display import Audio, clear_output, display
        self.w, self.Audio, self.clear_output, self.display = w, Audio, clear_output, display
        self.tts, self.workdir, self.ffmpeg = tts, Path(workdir), ffmpeg
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.saved: Optional[VoiceSettings] = None
        self._lock = False
        self.sw: Dict[str, object] = {}
        self._build_voice_panel()
        self._build_script_panel(sample_script)

    # ------------------------------------------------------------------ voice panel
    def _voice_options(self):
        en = [(f"{k} - {v}", k) for k, v in VOICES.items() if lang_of(k).startswith("en")]
        other = [(f"{k} - {v}", k) for k, v in VOICES.items() if not lang_of(k).startswith("en")]
        return en + other

    def _build_voice_panel(self):
        w = self.w
        lay = w.Layout(width="760px")
        sty = {"description_width": "230px"}
        self.voice_a = w.Dropdown(options=self._voice_options(), value="af_heart", description="Voice A", layout=lay, style=sty,
                                  description_tooltip="Main voice. Selecting it loads the recommended settings for that voice.")
        self.voice_b = w.Dropdown(options=[("(none - single voice)", "")] + self._voice_options(), value="af_nicole",
                                  description="Blend with voice B", layout=lay, style=sty,
                                  description_tooltip="Optional second voice mixed in. Blending two voices gives a more natural, less 'stock' timbre.")
        self.model = w.Dropdown(options=[("full model (best quality, 310 MB)", "full"), ("int8 (smaller, faster, slightly lower quality)", "int8")],
                                value="full", description="Speech model", layout=lay, style=sty)
        self.backend = w.Dropdown(options=[("rules (fast, explainable, works everywhere)", "rules"),
                                           ("rules + small AI model (downloads ~330 MB)", "transformers")], value="rules",
                                  description="Emotion detection", layout=lay, style=sty)
        self.note = w.HTML()
        for key, (label, lo, hi, step, what, up, down) in PARAM_HELP.items():
            cls = w.IntSlider if key in INT_KEYS else w.FloatSlider
            kw = dict(min=lo, max=hi, step=step, description=label, continuous_update=False, layout=w.Layout(width="560px"),
                      style=sty, description_tooltip=what)
            if key not in INT_KEYS:
                kw["readout_format"] = ".2f" if step < 0.1 else ".1f"
            sl = cls(value=getattr(VoiceSettings(), key), **kw)
            self.sw[key] = sl
        self.voice_a.observe(self._on_voice, names="value")
        self.voice_b.observe(lambda c: None, names="value")
        # sections
        sections, titles = [], []
        for title, keys in GROUPS:
            rows = []
            for k in keys:
                label, lo, hi, step, what, up, down = PARAM_HELP[k]
                helptxt = w.HTML(f"<div style='font-size:12px;color:#666;line-height:1.35;max-width:430px'>{html.escape(what)}"
                                 f"<br><b>&#9650;</b> {html.escape(up)}<br><b>&#9660;</b> {html.escape(down)}"
                                 f"<br><i>default: {getattr(VoiceSettings(), k)}</i></div>")
                rows.append(w.HBox([self.sw[k], helptxt], layout=w.Layout(align_items="center", margin="0 0 6px 0")))
            sections.append(w.VBox(rows))
            titles.append(title)
        self.acc = w.Accordion(children=sections)
        for i, t in enumerate(titles):
            self.acc.set_title(i, t)
        self.acc.selected_index = 0
        # buttons
        mk = lambda txt, style="": w.Button(description=txt, button_style=style, layout=w.Layout(width="auto", margin="2px"))
        self.b_demo = mk("\u25B6 Demo: recommended for this voice", "info")
        self.b_mine = mk("\u25B6 Demo with MY settings", "primary")
        self.b_script = mk("\u25B6 Preview my script (first lines) with MY settings", "primary")
        self.b_reset = mk("\u21BA Reset to recommended")
        self.b_save = mk("\U0001F4BE Use these settings for the video", "success")
        for b, f in ((self.b_demo, self._click_demo), (self.b_mine, self._click_mine), (self.b_script, self._click_script),
                     (self.b_reset, self._click_reset), (self.b_save, self._click_save)):
            b.on_click(f)
        self.out = w.Output()
        self.demo_text = w.Textarea(value=DEMO_SCRIPT, description="Demo text", rows=5, layout=w.Layout(width="760px"), style=sty)
        self.voice_box = w.VBox([self.voice_a, self.voice_b, self.model, self.backend, self.note, self.acc,
                                 w.HTML("<b>Listen before you decide</b> (the preview uses exactly the same processing as the final video):"),
                                 self.demo_text, w.HBox([self.b_demo, self.b_mine]), w.HBox([self.b_script, self.b_reset, self.b_save]), self.out])
        self._apply(recommended(self.voice_a.value))
        self.note.value = self._note_html(self.voice_a.value)

    def _note_html(self, v):
        return f"<div style='margin:4px 0 8px 235px;color:#2a6;font-size:13px'>&#9733; {html.escape(note_for(v))}</div>"

    def _on_voice(self, change):
        if self._lock:
            return
        self._apply(recommended(change["new"]))
        self.note.value = self._note_html(change["new"])

    def _apply(self, s: VoiceSettings):
        self._lock = True
        try:
            self.voice_a.value = s.voice_a
            self.voice_b.value = s.voice_b
            self.model.value = s.model
            self.backend.value = s.emotion_backend
            for k, sl in self.sw.items():
                sl.value = getattr(s, k)
        finally:
            self._lock = False

    def current(self) -> VoiceSettings:
        s = VoiceSettings()
        s.voice_a, s.voice_b, s.model, s.emotion_backend = self.voice_a.value, self.voice_b.value, self.model.value, self.backend.value
        for k, sl in self.sw.items():
            setattr(s, k, int(sl.value) if k in INT_KEYS else float(sl.value))
        return s

    def settings(self) -> VoiceSettings:
        """Saved settings if the user pressed 'Use these settings', otherwise what the sliders show now."""
        return self.saved or self.current()

    def load_settings(self, d: dict):
        self.saved = VoiceSettings.from_dict(d)
        self._apply(self.saved)

    # ------------------------------------------------------------------ playback
    def _busy(self, on: bool):
        for b in (self.b_demo, self.b_mine, self.b_script, self.b_reset, self.b_save):
            b.disabled = on

    def _play(self, s: VoiceSettings, text: str, title: str):
        import soundfile as sf
        self._busy(True)
        with self.out:
            self.clear_output(wait=True)
            print(f"Generating: {title} ... (first time loads the voice model, then about real-time speed)")
        try:
            blocks = parse_script(text)
            em = analyze(blocks, s.emotion_backend)
            t0 = time.time()
            audio, tl = self.tts.render(blocks, em, s, parse_pron(self.pron.value))
            wav = self.tts.master(audio, str(self.workdir / "preview.wav"), s, self.ffmpeg)
            data, sr = sf.read(wav, dtype="float32")
            with self.out:
                self.clear_output(wait=True)
                print(f"{title}: {len(data) / sr:.1f} s of audio (made in {time.time() - t0:.0f} s). Press play:")
                self.display(self.Audio(data=data, rate=sr, autoplay=False))
        except Exception as e:  # noqa: BLE001
            with self.out:
                self.clear_output(wait=True)
                print("Could not make the preview:", e)
        finally:
            self._busy(False)

    def _click_demo(self, _):
        self._play(recommended(self.voice_a.value), self.demo_text.value, "recommended settings for " + self.voice_a.value)

    def _click_mine(self, _):
        self._play(self.current(), self.demo_text.value, "your settings")

    def _click_script(self, _):
        blocks = parse_script(self.script.value)
        keep, words = [], 0
        for b in blocks:
            keep.append(b)
            if b.kind == "sentence":
                words += len(b.text.split())
            if words >= 60:
                break
        text = "\n".join(("## " + b.text) if b.kind == "heading" else ("### " + b.text) if b.kind == "subheading" else
                         ("---" if b.kind == "slide" else (f"[pause {b.seconds}]" if b.kind == "pause" else b.text)) + ("\n" if b.para_end else "")
                         for b in keep)
        self._play(self.current(), text or DEMO_SCRIPT, "the start of your script with your settings")

    def _click_reset(self, _):
        self._apply(recommended(self.voice_a.value))
        self.saved = None
        with self.out:
            self.clear_output()
            print("Reset to the recommended settings for", self.voice_a.value)

    def _click_save(self, _):
        self.saved = self.current()
        p = self.workdir / "voice_settings.json"
        p.write_text(json.dumps(self.saved.to_dict(), indent=1))
        with self.out:
            self.clear_output(wait=True)
            blend = f"{self.saved.voice_a} {self.saved.blend_a:.2f} + {self.saved.voice_b} {1 - self.saved.blend_a:.2f}" if self.saved.voice_b else self.saved.voice_a
            print(f"Saved. The video will use: {blend}, speed {self.saved.speed}, heading pause {self.saved.heading_after}s, "
                  f"loudness {self.saved.loudness_lufs} LUFS.\nSettings file (reuse it later with SETTINGS_JSON): {p}")

    # ------------------------------------------------------------------ script panel
    def _build_script_panel(self, sample: str):
        w = self.w
        self.script = w.Textarea(value=sample, rows=16, layout=w.Layout(width="95%"),
                                 placeholder="Paste the chapter voice-over here. Use ## for headings, ### for sub-headings, --- for slide breaks.")
        self.pron = w.Textarea(value="", rows=4, layout=w.Layout(width="95%"),
                               placeholder="Pronunciation fixes, one per line:\nKubernetes = koo-ber-net-eez\nSQL = sequel")
        self.up = w.FileUpload(accept=".txt,.md", multiple=False, description="Load .txt / .md")
        self.up.observe(self._on_upload, names="value")
        self.b_analyze = w.Button(description="\U0001F50D Analyze script (headings, emotions, pauses, time)", button_style="info",
                                  layout=w.Layout(width="auto"))
        self.b_analyze.on_click(self._click_analyze)
        self.report = w.Output()
        self.script_box = w.VBox([w.HTML("<b>1. Voice-over text</b> &nbsp; <small>(<code>## Heading</code>, <code>### Sub-heading</code>, "
                                         "<code>---</code> slide break, <code>[pause 1.5]</code>, <code>[emotion: excited]</code>; "
                                         "plain text works too, headings are guessed)</small>"),
                                  self.up, self.script, w.HTML("<b>2. Pronunciation dictionary</b> (optional)"), self.pron,
                                  self.b_analyze, self.report])

    def _on_upload(self, change):
        v = self.up.value
        try:
            item = list(v.values())[0] if isinstance(v, dict) else v[0]
            content = item["content"] if isinstance(item, dict) else item.content
            self.script.value = bytes(content).decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            with self.report:
                print("Could not read the file:", e)

    def analyze_html(self) -> str:
        s = self.settings()
        blocks = parse_script(self.script.value)
        em = analyze(blocks, s.emotion_backend)
        plan = plan_pauses(blocks, em, s)
        warns = lint(blocks)
        n_s = sum(b.kind == "sentence" for b in blocks)
        n_h = sum(b.kind == "heading" for b in blocks)
        n_sh = sum(b.kind == "subheading" for b in blocks)
        est = estimate_seconds(blocks, em, s)
        colors = {"heading": "#e8f0fe", "subheading": "#f1f6ff", "slide": "#fff4e0", "pause": "#fff4e0"}
        rows = []
        for b in blocks:
            e = em.get(b.id)
            pl = plan.get(b.id)
            txt = html.escape(b.text) if b.text else ("[slide break]" if b.kind == "slide" else f"[pause {b.seconds}s]")
            bg = colors.get(b.kind, "#fff")
            tag = {"heading": "<b>HEADING</b>", "subheading": "<b>sub-heading</b>"}.get(b.kind, b.kind)
            emo = f"{e.label} ({e.intensity:.2f})<br><small style='color:#777'>{html.escape(', '.join(e.reasons[:3]))}</small>" if e else ""
            pa = f"{pl[1]:.2f}s<br><small style='color:#777'>{html.escape(pl[2])}</small>" if pl else ""
            wrn = "<br>".join(f"&#9888; {html.escape(x)}" for x in b.warnings)
            rows.append(f"<tr style='background:{bg}'><td>{tag}</td><td>{txt}<div style='color:#b45309;font-size:12px'>{wrn}</div></td><td>{emo}</td><td>{pa}</td></tr>")
        head = (f"<div style='margin:6px 0'><b>{n_h}</b> headings, <b>{n_sh}</b> sub-headings, <b>{n_s}</b> sentences &mdash; estimated length "
                f"<b>{fmt_time(est)}</b>. Check that headings were recognised correctly; fix with <code>##</code> or <code>###</code> if not.</div>")
        table = ("<div style='max-height:460px;overflow:auto;border:1px solid #ddd'><table style='border-collapse:collapse;width:100%;font-size:13px'>"
                 "<tr style='position:sticky;top:0;background:#f5f5f5'><th align=left>Type</th><th align=left>Text</th><th align=left>Emotion</th>"
                 "<th align=left>Pause after</th></tr>" + "".join(rows) + "</table></div>")
        return head + table + (f"<div style='margin-top:6px;color:#b45309'>{len(warns)} reading warnings (shown in orange).</div>" if warns else "")

    def _click_analyze(self, _):
        with self.report:
            self.clear_output(wait=True)
            if not self.script.value.strip():
                print("Paste or upload the voice-over text first.")
                return
            self.display(self.w.HTML(self.analyze_html()))

    # ------------------------------------------------------------------ show
    def show_voice(self):
        self.display(self.voice_box)

    def show_script(self):
        self.display(self.script_box)
