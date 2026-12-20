"""The character lock: everything that defines how the teacher looks, saved in one folder (a "character pack").

Pack folder layout::

    <name>/reference.png    the uploaded photo (used by VACE reference mode and by Wav2Lip)
    <name>/analysis.json    measured facts about the photo
    <name>/character.json   locked identity prompt, behaviour prompt, seed, mode, size, sampler settings
    <name>/clips/           generated motion clips (one per emotion), reused by every later video

Every clip prompt is built the same way (identity block first, word for word), and every clip uses the same seed,
so the teacher keeps one look across clips and across videos. Changing the identity, seed, mode, size or sampler
changes the clip key, so old clips are never mixed with a new look.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .analysis import DEFAULT_BEHAVIOUR

SCHEMA = 1
EMOTION_NAMES = ["confident", "excited", "happy", "serious", "emphatic", "empathetic", "curious", "surprised", "encouraging", "calm"]


@dataclass
class Character:
    name: str = "teacher"
    identity: str = ""                 # who the person is (locked)
    behaviour: str = DEFAULT_BEHAVIOUR  # how the person acts (locked)
    mode: str = "reference"            # "reference" = VACE-1.3B uses the photo; "text" = T2V-1.3B uses words only
    seed: int = 2024                   # locked seed
    size: str = "480*832"              # "480*832" portrait or "832*480" landscape (the only sizes Wan 1.3B supports)
    steps: int = 30                    # sampling steps (quality vs time)
    guide_scale: float = 5.0           # how strongly the prompt is followed
    shift: float = 0.0                 # 0 = automatic (T2V 5.0, VACE 16.0)
    frame_num: int = 49                # 4n+1 frames at 16 fps: 33 = 2 s, 49 = 3 s, 65 = 4 s, 81 = 5 s (more frames = more GPU memory and time)
    extra_negative: str = ("blurry face, distorted face, extra fingers, deformed hands, mouth wide open without speaking, closed eyes, "
                           "looking away from the camera, text, subtitles, watermark")
    schema: int = SCHEMA
    created: float = field(default_factory=time.time)

    def eff_shift(self) -> float:
        return float(self.shift) if self.shift > 0 else (16.0 if self.mode == "reference" else 5.0)

    def clip_prompt(self, emotion_phrase: str) -> str:
        """Identity first and identical for every clip; only the emotion phrase changes."""
        who = self.identity.strip().rstrip(".")
        head = "The person from the reference image, " if self.mode == "reference" else ""
        beh = self.behaviour.strip()
        return f"{head}{who}. {beh} The person {emotion_phrase}.".replace("..", ".")

    def negative(self, base: str) -> str:
        return (base.rstrip("，, ") + ", " + self.extra_negative).strip(", ")


GEN_SIZES = {"standard": (480, 832), "low": (352, 624), "tiny": (256, 448)}   # (short, long) side that Wan generates; multiples of 16
CLIP_FRAMES = {2: 33, 3: 49, 4: 65, 5: 81}


def resolve_gen_size(portrait: bool, quality: str, gpu_gb: float) -> str:
    """Wan generation size as 'W*H'. 'auto' = standard on big GPUs (>=22 GB), low on a free T4."""
    q = quality if quality in GEN_SIZES else ("standard" if gpu_gb >= 22 else "low")
    short, long_ = GEN_SIZES[q]
    return f"{short}*{long_}" if portrait else f"{long_}*{short}"


def _h(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:10]


class Pack:
    def __init__(self, root: str):
        self.root = Path(root)

    # --------------------------------------------------------------- paths
    @property
    def reference(self) -> Path:
        return self.root / "reference.png"

    @property
    def clips_dir(self) -> Path:
        return self.root / "clips"

    def exists(self) -> bool:
        return (self.root / "character.json").is_file() and self.reference.is_file()

    # --------------------------------------------------------------- save / load
    def save(self, ch: Character, image_path: Optional[str] = None, analysis: Optional[Dict] = None):
        import cv2
        self.root.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(exist_ok=True)
        if image_path:
            img = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not read the image to save it into the character pack.")
            if max(img.shape[:2]) > 1600:
                s = 1600.0 / max(img.shape[:2])
                img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(self.reference), img)
        if analysis is not None:
            clean = {k: v for k, v in analysis.items() if isinstance(v, (str, int, float, list, tuple, type(None)))}
            (self.root / "analysis.json").write_text(json.dumps(clean, indent=1))
        (self.root / "character.json").write_text(json.dumps(asdict(ch), indent=1, ensure_ascii=False))

    def load(self) -> Character:
        p = self.root / "character.json"
        if not p.is_file():
            raise FileNotFoundError(f"No character saved in {self.root}")
        d = json.loads(p.read_text())
        known = {k: v for k, v in d.items() if k in Character.__dataclass_fields__}
        return Character(**known)

    def analysis(self) -> Dict:
        p = self.root / "analysis.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    # --------------------------------------------------------------- clip cache
    def clip_key(self, ch: Character, emotion: str, prompt: str, variant: int = 0) -> str:
        ref = file_md5(str(self.reference)) if (ch.mode == "reference" and self.reference.is_file()) else "-"
        return _h(json.dumps([prompt, ch.mode, ch.seed + 101 * variant, ch.size, ch.steps, ch.guide_scale, ch.eff_shift(),
                              ch.frame_num, ch.extra_negative, ref, emotion]))

    def clip_path(self, ch: Character, emotion: str, prompt: str, variant: int = 0) -> Path:
        return self.clips_dir / f"{emotion}_v{variant}_{self.clip_key(ch, emotion, prompt, variant)}.mp4"

    def cached(self) -> List[str]:
        return sorted(p.name for p in self.clips_dir.glob("*.mp4")) if self.clips_dir.is_dir() else []

    def drop_stale(self, ch: Character, prompts: Dict[str, str], variants: int = 1) -> int:
        keep = {self.clip_path(ch, e, p, v).name for e, p in prompts.items() for v in range(variants)}
        n = 0
        for p in self.cached():
            if p not in keep:
                (self.clips_dir / p).unlink()
                n += 1
        return n

    # --------------------------------------------------------------- zip export / import
    def export_zip(self, dst: str, include_clips: bool = True) -> str:
        dst = str(dst)
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
            for f in ("reference.png", "analysis.json", "character.json"):
                if (self.root / f).is_file():
                    z.write(self.root / f, f)
            if include_clips and self.clips_dir.is_dir():
                for p in self.clips_dir.glob("*.mp4"):
                    z.write(p, f"clips/{p.name}")
        return dst

    @staticmethod
    def import_zip(src: str, root: str) -> "Pack":
        root_p = Path(root)
        root_p.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            names = z.namelist()
            if "character.json" not in names or "reference.png" not in names:
                raise ValueError("This zip is not a character pack (character.json / reference.png missing).")
            for n in names:
                if n.startswith("/") or ".." in Path(n).parts:
                    raise ValueError("Unsafe path in zip: " + n)
                if n in ("reference.png", "analysis.json", "character.json") or (n.startswith("clips/") and n.endswith(".mp4")):
                    z.extract(n, root_p)
        (root_p / "clips").mkdir(exist_ok=True)
        pk = Pack(str(root_p))
        pk.load()
        return pk

    def copy_to(self, dst_dir: str) -> str:
        """Copy the whole pack (e.g. to Google Drive). Returns the destination folder."""
        dst = Path(dst_dir)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.root, dst)
        return str(dst)


def fit_reference(pack: Pack, size: str) -> str:
    """Crop (never stretch) the reference photo to exactly the Wan frame shape, centred on the face. Returns the png path.
    VACE would otherwise letter-box the photo with white bars, which can leak into the video as a white background."""
    import cv2
    from .analysis import find_face
    W, H = (int(v) for v in size.split("*"))
    dst = pack.root / f"reference_{W}x{H}.png"
    if dst.is_file() and dst.stat().st_mtime >= pack.reference.stat().st_mtime:
        return str(dst)
    img = cv2.imread(str(pack.reference), cv2.IMREAD_COLOR)
    ih, iw = img.shape[:2]
    target = W / float(H)
    if iw / float(ih) > target:      # too wide: crop width
        cw, ch_ = int(round(ih * target)), ih
    else:                            # too tall: crop height
        cw, ch_ = iw, int(round(iw / target))
    f = find_face(img)
    cx = (f[0] + f[2]) / 2 if f else iw / 2
    cy = (f[1] + f[3]) / 2 if f else ih / 2
    x0 = int(min(max(cx - cw / 2, 0), iw - cw))
    y0 = int(min(max(cy - ch_ * (0.40 if f else 0.5), 0), ih - ch_))
    crop = img[y0:y0 + ch_, x0:x0 + cw]
    crop = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC)
    cv2.imwrite(str(dst), crop)
    return str(dst)
