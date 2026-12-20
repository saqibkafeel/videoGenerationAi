"""Small helpers used by the notebook cells (kept here so they are tested and the notebook stays short)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2

from . import analysis as an
from .character import CLIP_FRAMES, Character, Pack, resolve_gen_size
from .pipeline3 import clip_plan, run_wan


def find_files(exts, roots=("/kaggle/input", "/kaggle/working", "/content", ".")):
    import glob
    found = []
    for r in roots:
        for e in exts:
            found += glob.glob(f"{r}/**/*.{e}", recursive=True)
    bad = ("/videoGenerationAi", "/vgai", "sample_data", "/.", "/characters/", "/work/", "/parts/")
    return [f for f in found if not any(b in f for b in bad)]


def build_character(image_path: str, name: str, who: str, outfit: str, extra: str, use_caption: bool, behaviour: str, override: str,
                    mode: str, seed: int, steps: int, guide: float, pack: Pack, gen_quality: str = "auto", clip_seconds: int = 3,
                    gpu_gb: float = 0.0) -> Tuple[Character, Dict, str]:
    """Analyse the photo, compose the locked identity prompt, save a draft pack (so previews can use the reference)."""
    a = an.analyze_image(image_path, use_caption)
    if a.get("face") is None:
        raise ValueError("NO_FACE: no face found in the photo. Use a clear, front-facing photo with the whole face visible (no sunglasses).")
    identity = override.strip() or an.compose_identity_prompt(a, who, outfit, extra, a.get("caption", ""))
    ch = Character(name=name, identity=identity, behaviour=behaviour.strip() or an.DEFAULT_BEHAVIOUR, mode=mode, seed=seed,
                   size=resolve_gen_size(a["orientation"] == "portrait", gen_quality, gpu_gb), frame_num=CLIP_FRAMES.get(int(clip_seconds), 49),
                   steps=steps, guide_scale=guide)
    pack.save(ch, image_path, a)
    return ch, a, identity


def describe(a: Dict) -> str:
    rows = [("Photo", f"{a['width']}x{a['height']} ({a['orientation']})"),
            ("Framing", a.get("framing", "?")), ("Face position", a.get("face_position", "?")),
            ("Face size", f"{a.get('face_fraction_height', 0) * 100:.0f}% of image height"),
            ("Skin tone", a.get("skin", "?")), ("Hair colour", a.get("hair", "not separable from background")),
            ("Clothing colour", a.get("clothing", "?")), ("Background", f"{a.get('background_color', '?')} (detail {a.get('background_busy', 0):.0f})"),
            ("Lighting", an.lighting_phrase(a))]
    if a.get("caption"):
        rows.append(("AI caption", a["caption"]))
    return "\n".join(f"  {k:<16}{v}" for k, v in rows) + ("".join("\n  note: " + n for n in a.get("notes", [])))


def preview_clips(pack: Pack, ch: Character, count: int, workdir: str, cfg: dict, log: Callable = print):
    """Generate `count` candidate looks (different seeds, same prompt). Returns [(seed, path)]."""
    from .pipeline3 import emotion_phrase
    prompt = ch.clip_prompt(emotion_phrase("confident"))
    plan = []
    for k in range(count):
        seed = ch.seed + 7 * k
        plan.append(dict(label=f"look {k + 1} (seed {seed})", emotion="confident", variant=0, prompt=prompt, seed=seed,
                         out=str(Path(workdir) / f"preview_{ch.mode}_{seed}.mp4")))
    run_wan(cfg, ch, pack, plan, log)
    return [(c["seed"], c["out"]) for c in plan]


def lock(pack: Pack, ch: Character, seed: int, preview_path: Optional[str], analysis: Optional[Dict] = None) -> Character:
    """Freeze the chosen look: store the seed; reuse the preview as the 'confident' clip so it is not generated twice."""
    from .pipeline3 import emotion_phrase
    ch.seed = int(seed)
    pack.save(ch, None, analysis)
    if preview_path and os.path.exists(preview_path):
        pack.clips_dir.mkdir(parents=True, exist_ok=True)
        dst = pack.clip_path(ch, "confident", ch.clip_prompt(emotion_phrase("confident")), 0)
        if not dst.exists():
            shutil.copy(preview_path, dst)
    return ch
