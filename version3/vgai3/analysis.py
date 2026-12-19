"""Deep analysis of the avatar photo -> detailed, reusable text prompt.

Two layers:
  1. Measured attributes (always works, offline): framing, face position, skin tone, hair / clothing / background colour,
     lighting. These are measured from pixels, not guessed.
  2. Optional caption (BLIP, ~1 GB download): a short description of the person and clothes.
Anything the photo cannot tell reliably (gender, age, hairstyle, glasses, jewellery) is NOT guessed: you type it into
the form fields and it goes into the prompt word for word.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import cv2
import numpy as np


# ------------------------------------------------------------------ colour words
def color_name(bgr) -> str:
    b, g, r = [float(x) for x in bgr]
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 45:
        return "black"
    if s < 38:
        return "white" if v > 215 else "light grey" if v > 150 else "grey" if v > 95 else "dark grey"
    light = "light " if v > 200 and s < 110 else ("dark " if v < 95 else "")
    if h < 8 or h >= 172:
        name = "red" if v >= 120 else "dark red"
        return name if not light else light + "red"
    if h < 22:
        return "brown" if (v < 170 or s > 150 and v < 200) else f"{light}orange"
    if h < 36:
        return "golden blonde" if (v > 150 and s < 200) else ("olive" if v < 130 else "yellow")
    if h < 85:
        return f"{light}green"
    if h < 100:
        return f"{light}teal"
    if h < 128:
        return "navy blue" if v < 110 else f"{light}blue"
    if h < 150:
        return f"{light}purple"
    return f"{light}pink"


def hair_name(bgr) -> str:
    b, g, r = [float(x) for x in bgr]
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 55:
        return "black"
    if s < 40:
        return "white" if v > 200 else "grey" if v > 110 else "dark grey"
    if h < 8 or h >= 172:
        return "auburn red"
    if h < 25:
        return "dark brown" if v < 100 else "chestnut brown" if v < 150 else "light brown"
    if h < 36:
        return "dark blonde" if v < 150 else "blonde"
    return color_name(bgr)


def skin_name(lab_l: float) -> str:
    if lab_l > 80:
        return "very fair"
    if lab_l > 68:
        return "fair"
    if lab_l > 56:
        return "light olive"
    if lab_l > 44:
        return "medium tan"
    if lab_l > 32:
        return "brown"
    return "deep brown"


# ------------------------------------------------------------------ measurement
def _median(img, y0, y1, x0, x1):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = max(0, int(y0)), min(h, int(y1)), max(0, int(x0)), min(w, int(x1))
    if y1 - y0 < 2 or x1 - x0 < 2:
        return None
    return np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0)


def find_face(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    mn = max(40, img_bgr.shape[1] // 12)
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        f = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name)).detectMultiScale(gray, 1.08, 5, minSize=(mn, mn))
        if len(f):
            x, y, w, h = max(f, key=lambda q: q[2] * q[3])
            return int(x), int(y), int(x + w), int(y + h)
    return None


def measure(img_bgr) -> Dict:
    """Return measured attributes. 'face' is None if no face was found."""
    H, W = img_bgr.shape[:2]
    face = find_face(img_bgr)
    out: Dict = dict(width=W, height=H, face=face, notes=[])
    out["orientation"] = "portrait" if H >= W * 1.1 else "landscape"
    out["wan_size"] = "480*832" if out["orientation"] == "portrait" else "832*480"
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    out["brightness"] = float(lab[..., 0].mean() / 255 * 100)
    out["contrast"] = float(lab[..., 0].std())
    out["warmth"] = float(img_bgr[..., 2].astype(np.float32).mean() - img_bgr[..., 0].astype(np.float32).mean())
    ring = np.concatenate([img_bgr[: int(H * 0.08)].reshape(-1, 3), img_bgr[:, : int(W * 0.08)].reshape(-1, 3),
                           img_bgr[:, int(W * 0.92):].reshape(-1, 3)])
    out["background_color"] = color_name(np.median(ring, axis=0))
    out["background_busy"] = float(ring.astype(np.float32).std(axis=0).mean())
    bg_med = np.median(ring, axis=0)
    if face is None:
        out["notes"].append("No face found: framing, skin, hair and clothing could not be measured.")
        return out
    x1, y1, x2, y2 = face
    fw, fh = x2 - x1, y2 - y1
    out["face_fraction_height"] = fh / H
    out["face_fraction_width"] = fw / W
    cheeks = [_median(img_bgr, y1 + 0.55 * fh, y1 + 0.72 * fh, x1 + 0.12 * fw, x1 + 0.30 * fw),
              _median(img_bgr, y1 + 0.55 * fh, y1 + 0.72 * fh, x1 + 0.70 * fw, x1 + 0.88 * fw)]
    cheeks = [c for c in cheeks if c is not None]
    if cheeks:
        sk = np.mean(cheeks, axis=0)
        out["skin"] = skin_name(float(cv2.cvtColor(np.uint8([[sk]]), cv2.COLOR_BGR2LAB)[0, 0, 0]) / 255 * 100)
    hair = _median(img_bgr, y1 - 0.20 * fh, y1 + 0.03 * fh, x1 + 0.25 * fw, x1 + 0.75 * fw)
    if hair is not None and np.linalg.norm(hair - bg_med) > 38:
        out["hair"] = hair_name(hair)
    else:
        out["notes"].append("Hair colour could not be separated from the background; describe the hair yourself.")
    cloth = _median(img_bgr, y2 + 0.18 * fh, y2 + 1.2 * fh, x1 + 0.1 * fw, x2 - 0.1 * fw)
    if cloth is not None and (y2 + 0.4 * fh) < H:
        out["clothing"] = color_name(cloth)
    frac = fh / H
    out["framing"] = ("close-up portrait, head and shoulders" if frac > 0.42 else
                      "medium shot from the chest up" if frac > 0.22 else "medium shot from the waist up with both hands visible")
    cx = (x1 + x2) / 2 / W
    out["face_position"] = "centered" if 0.38 < cx < 0.62 else ("slightly left of center" if cx <= 0.38 else "slightly right of center")
    return out


def caption(img_bgr) -> str:
    """Optional BLIP caption. Returns '' when the model cannot be loaded (no internet / not installed)."""
    try:
        from PIL import Image
        from transformers import BlipForConditionalGeneration, BlipProcessor
        name = "Salesforce/blip-image-captioning-base"
        proc, model = BlipProcessor.from_pretrained(name), BlipForConditionalGeneration.from_pretrained(name)
        im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        texts = []
        for prefix in ("a portrait photo of", "a person wearing"):
            inp = proc(im, prefix, return_tensors="pt")
            ids = model.generate(**inp, max_new_tokens=30)
            texts.append(proc.decode(ids[0], skip_special_tokens=True).strip())
        return "; ".join(dict.fromkeys(t for t in texts if t))
    except Exception as e:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------ prompt
DEFAULT_BEHAVIOUR = ("The person is speaking directly to the camera in a natural, expressive way, with clear lip movements, natural eye "
                     "blinking, subtle head movements and relaxed shoulders. Professional lighting, sharp focus, high quality. Full of "
                     "confidence, with warm facial expressions and natural hand gestures. Emotions follow what is being said. "
                     "A real, natural teacher full of energy.")


def lighting_phrase(a: Dict) -> str:
    br, ct, wm = a.get("brightness", 55), a.get("contrast", 40), a.get("warmth", 0)
    tone = "bright" if br > 60 else "soft, balanced" if br > 42 else "dim, moody"
    temp = "warm" if wm > 18 else "cool" if wm < -8 else "neutral"
    return f"{tone} {temp} professional lighting" + (" with gentle contrast" if ct < 55 else " with strong contrast")


def background_phrase(a: Dict) -> str:
    busy = a.get("background_busy", 20)
    kind = "plain, softly blurred" if busy < 22 else "softly blurred, slightly detailed" if busy < 45 else "detailed"
    return f"{kind} {a.get('background_color', 'neutral')} background"


def compose_identity_prompt(a: Dict, who: str = "", outfit: str = "", extra: str = "", cap: str = "") -> str:
    """The identity block. It is stored in the character and repeated word for word in every clip prompt."""
    parts = []
    parts.append(who.strip() if who.strip() else "a professional teacher")
    feats = []
    if a.get("hair"):
        feats.append(f"{a['hair']} hair")
    if a.get("skin"):
        feats.append(f"{a['skin']} skin tone")
    if feats:
        parts.append("with " + " and ".join(feats))
    if outfit.strip():
        parts.append("wearing " + outfit.strip())
    elif a.get("clothing"):
        parts.append(f"wearing {a['clothing']} clothing")
    s = " ".join(parts)
    if extra.strip():
        s += ". " + extra.strip().rstrip(".")
    s += f". {a.get('framing', 'medium shot').capitalize()}, {a.get('face_position', 'centered')} in the frame. "
    s += f"{background_phrase(a).capitalize()}, {lighting_phrase(a)}."
    return s


def analyze_image(path: str, use_caption: bool = False) -> Dict:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the image.")
    if max(img.shape[:2]) > 1600:
        s = 1600.0 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    a = measure(img)
    a["caption"] = caption(img) if use_caption else ""
    a["image_md5"] = __import__("hashlib").md5(open(path, "rb").read()).hexdigest()[:12]
    return a
