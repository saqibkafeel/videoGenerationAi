"""Lite avatar renderer (CPU friendly): Wav2Lip lip-sync + emotion-driven natural motion + eye blinks.

Run as a script, one *part* (a slice of the full video) per call so long videos can be resumed:

  python avatar_lite.py --repo WAV2LIP --checkpoint CK --image IMG --audio PART16K.wav --out PART.mp4 \
         --motion_json motion.json --frame_start 0 --n_frames 1500 --short_side 360

What it can do:   exact lip sync, nods on sentence starts, speech-energy driven micro motion, slow push-ins on
                  emphatic sentences, head tilt for questions / empathy, natural blinking.
What it cannot:   move hands or change the facial expression (needs the InfiniteTalk engine and a GPU).
"""
import argparse
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np


def smooth(x, win):
    if win <= 1:
        return x
    k = np.ones(win, np.float32) / win
    return np.convolve(np.pad(x, (win // 2, win - 1 - win // 2), mode="edge"), k, mode="valid")


def build_param_tracks(segs, n_total, fps):
    """Per-frame behaviour tracks from the emotion segments (absolute time)."""
    keys = ("energy", "nod", "sway", "zoom", "blink", "tilt")
    tr = {k: np.full(n_total, 0.6 if k != "blink" else 1.0, np.float32) for k in keys}
    onsets, ramp = [], np.zeros(n_total, np.float32)
    for sg in segs:
        a, b = int(sg["t0"] * fps), min(n_total, int(sg["t1"] * fps))
        if b <= a:
            continue
        for k in keys:
            tr[k][a:b] = sg.get(k, tr[k][a])
        onsets.append((sg["t0"], sg.get("nod", 0.8) * sg.get("energy", 0.6), sg.get("label", "")))
        ramp[a:b] = np.linspace(0, 1, b - a, dtype=np.float32) ** 0.8
    for k in keys:
        tr[k] = smooth(tr[k], int(0.6 * fps))
    return tr, onsets, smooth(ramp, int(0.3 * fps))


def blink_schedule(total_s, segs, rate_track, fps, seed):
    rng = np.random.RandomState(seed)
    times, t = [], rng.uniform(0.8, 2.0)
    while t < total_s:
        times.append(t)
        r = float(rate_track[min(len(rate_track) - 1, int(t * fps))]) or 1.0
        t += rng.uniform(2.3, 5.2) / max(0.5, r)
    for sg in segs:                       # people often blink as a new sentence starts
        if rng.rand() < 0.4:
            times.append(sg["t0"] + rng.uniform(0.0, 0.25))
    times.sort()
    out = []
    for x in times:                       # no blinks closer than 0.9 s
        if not out or x - out[-1] > 0.9:
            out.append(x)
    return out


def closure_at(t, blinks):
    for b in blinks:
        u = t - b
        if 0 <= u <= 0.24:
            if u < 0.07:
                return u / 0.07
            if u < 0.11:
                return 1.0
            return 1.0 - (u - 0.11) / 0.13
    return 0.0


def detect_face(img, device_cuda, cache):
    if cache and os.path.exists(cache):
        d = json.load(open(cache))
        return tuple(d["rect"]), d.get("eyes")
    rect = None
    try:
        import face_detection
        det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False,
                                           device="cuda" if device_cuda else "cpu")
        r = det.get_detections_for_batch(np.array([img]))[0]
        del det
        if r is not None and (r[2] - r[0]) >= 0.06 * img.shape[1] and (r[3] - r[1]) >= 0.06 * img.shape[0]:
            rect = tuple(int(v) for v in r)
            print("[lite2] face found with S3FD", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[lite2] S3FD unavailable ({type(e).__name__}); trying OpenCV detector", flush=True)
    if rect is None and hasattr(cv2, "CascadeClassifier"):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mn = max(40, img.shape[1] // 12)
        for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            f = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name)).detectMultiScale(
                gray, 1.08, 5, minSize=(mn, mn))
            if len(f):
                x, y, w, h = max(f, key=lambda q: q[2] * q[3])
                rect = (int(x), int(y), int(x + w), int(y + h))
                print("[lite2] face found with OpenCV", flush=True)
                break
    if rect is None:
        return None, None
    eyes = find_eyes(img, rect)
    if cache:
        json.dump({"rect": rect, "eyes": eyes}, open(cache, "w"))
    return rect, eyes


def find_eyes(img, rect):
    """Two eye ellipses (cx, cy, rx, ry) in image pixels. Haar eyes if plausible, else face geometry."""
    x1, y1, x2, y2 = rect
    w, h = x2 - x1, y2 - y1
    found = []
    try:
        gray = cv2.cvtColor(img[y1:y1 + int(h * 0.62), x1:x2], cv2.COLOR_BGR2GRAY)
        cas = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml"))
        for (ex, ey, ew, eh) in cas.detectMultiScale(gray, 1.1, 6, minSize=(max(8, w // 10), max(8, w // 10))):
            found.append((x1 + ex + ew / 2.0, y1 + ey + eh / 2.0, ew, eh))
    except Exception:  # noqa: BLE001
        pass
    left = [e for e in found if e[0] < x1 + 0.5 * w]
    right = [e for e in found if e[0] >= x1 + 0.5 * w]
    if left and right:
        l, r = max(left, key=lambda e: e[2]), max(right, key=lambda e: e[2])
        if abs(l[1] - r[1]) < 0.12 * h and 0.25 * w < (r[0] - l[0]) < 0.75 * w:
            # Haar boxes are generous; use a flatter, narrower ellipse around the centre
            return [[l[0], l[1], l[2] * 0.36, l[2] * 0.14], [r[0], r[1], r[2] * 0.36, r[2] * 0.14]]
    ry = 0.045 * h
    return [[x1 + 0.30 * w, y1 + 0.40 * h, 0.12 * w, ry], [x1 + 0.70 * w, y1 + 0.40 * h, 0.12 * w, ry]]


class BlinkRenderer:
    """Paints a soft eyelid over each eye. closure 0 = open, 1 = closed."""

    def __init__(self, frame, eyes, sx, sy):
        self.items = []
        H, W = frame.shape[:2]
        for (cx, cy, rx, ry) in eyes:
            cx, cy, rx, ry = cx * sx, cy * sy, max(2.5, rx * sx), max(1.8, ry * sy)

            def med(ya, yb, xa, xb):
                ya, yb = int(max(0, ya)), int(min(H, max(ya + 1, yb)))
                xa, xb = int(max(0, xa)), int(min(W, max(xa + 1, xb)))
                p = frame[ya:yb, xa:xb].reshape(-1, 3)
                return np.median(p, axis=0) if len(p) else None

            below = med(cy + ry * 1.5, cy + ry * 2.6, cx - rx * 0.7, cx + rx * 0.7)
            above = med(cy - ry * 2.3, cy - ry * 1.5, cx - rx * 0.7, cx + rx * 0.7)
            parts = [x for x in (below, above) if x is not None]
            skin = np.mean(parts, axis=0) if parts else np.array([150, 150, 190])
            self.items.append((cx, cy, rx, ry, (skin * 0.94).astype(np.float32)))   # lids sit slightly darker than cheeks

    def apply(self, frame, c):
        if c <= 0.02:
            return frame
        out = frame.astype(np.float32)
        H, W = frame.shape[:2]
        for (cx, cy, rx, ry, skin) in self.items:
            pad = int(rx * 0.5) + 3
            x0, x1 = int(max(0, cx - rx - pad)), int(min(W, cx + rx + pad + 1))
            y0, y1 = int(max(0, cy - ry - pad)), int(min(H, cy + ry + pad + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            inside = ((xx - cx) / (rx * 1.12)) ** 2 + ((yy - cy) / (ry * 1.25)) ** 2
            ell = (inside <= 1.0).astype(np.float32)
            top = cy - ry * 1.25
            edge = top + c * (2.9 * ry)                                   # lid edge moves down as the eye closes
            m = ell * (yy <= edge).astype(np.float32)
            sig = max(0.7, ry * 0.30)
            m = cv2.GaussianBlur(m, (0, 0), sigmaX=sig, sigmaY=sig)[..., None]
            # fabric of the lid: slightly darker towards the crease at the top
            shade = (1.0 - 0.10 * np.clip((cy - yy) / (ry + 1e-3), 0, 1))[..., None]
            lid = skin * shade
            region = out[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = region * (1 - m) + lid * m
            if c > 0.5:                                                   # lash line along the lid edge
                edge_l = np.minimum(edge, cy + ry * 0.55)
                line = np.exp(-((yy - edge_l) ** 2) / (2 * max(0.6, ry * 0.16) ** 2)) * ell * min(1.0, (c - 0.5) * 2.2)
                line = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 0.6)[..., None]
                out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - 0.6 * line) + (skin * 0.22) * 0.6 * line
        return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--audio", required=True, help="16 kHz mono wav of THIS part")
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion_json", default="")
    ap.add_argument("--frame_start", type=int, default=0, help="absolute index of this part's first frame")
    ap.add_argument("--n_frames", type=int, default=0, help="exact frame count of this part (0 = from audio)")
    ap.add_argument("--total_frames", type=int, default=0)
    ap.add_argument("--short_side", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--motion", type=int, default=1)
    ap.add_argument("--blink", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--face_cache", default="")
    ap.add_argument("--face_box", type=int, nargs=4, default=None)
    ap.add_argument("--chin_pad", type=float, default=0.10)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import librosa
    import torch
    import audio as w2l_audio
    from hparams import hparams as hp
    from models import Wav2Lip

    w2l_audio._build_mel_basis = lambda: librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels,
                                                             fmin=hp.fmin, fmax=hp.fmax)
    w2l_audio.load_wav = lambda path, sr: librosa.load(path, sr=sr)[0]

    device = "cpu"
    if args.device != "cpu" and torch.cuda.is_available():
        try:
            (torch.zeros(1, device="cuda") + 1).item()
            device = "cuda"
        except Exception:  # noqa: BLE001
            print("[lite2] GPU not usable with this PyTorch build, using CPU", flush=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"[lite2] device {device}", flush=True)

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit("Could not read the image.")
    if max(img.shape[:2]) > 1600:
        s = 1600.0 / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    H0, W0 = img.shape[:2]
    if args.face_box:
        rect, eyes = tuple(args.face_box), find_eyes(img, tuple(args.face_box))
    else:
        rect, eyes = detect_face(img, device == "cuda", args.face_cache)
    if rect is None:
        sys.exit("NO_FACE: could not find a face. Use a clear, front-facing portrait with the whole face visible.")
    x1, y1, x2, y2 = rect
    y2 = min(H0, y2 + int(args.chin_pad * (y2 - y1)))
    x1, y1, x2 = max(0, x1), max(0, y1), min(W0, x2)
    face96 = cv2.resize(img[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)

    scale = args.short_side / float(min(H0, W0))
    W = max(2, int(round(W0 * scale / 2.0)) * 2)
    H = max(2, int(round(H0 * scale / 2.0)) * 2)
    frame0 = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    sx, sy = W / float(W0), H / float(H0)
    bx1, bx2 = max(0, int(round(x1 * sx))), min(W, int(round(x2 * sx)))
    by1, by2 = max(0, int(round(y1 * sy))), min(H, int(round(y2 * sy)))
    bw, bh = bx2 - bx1, by2 - by1
    m = np.zeros((96, 96), np.float32)
    m[int(96 * 0.46):, int(96 * 0.10):96 - int(96 * 0.10)] = 1.0
    mask = cv2.resize(cv2.GaussianBlur(m, (0, 0), sigmaX=5), (bw, bh))[..., None]
    base_patch = frame0[by1:by2, bx1:bx2].astype(np.float32)
    blinker = BlinkRenderer(frame0, eyes, sx, sy) if (args.blink and eyes) else None

    # ---- audio -> mel chunks (exactly n_frames of them)
    wav = w2l_audio.load_wav(args.audio, 16000)
    n_frames = args.n_frames or int(math.ceil(len(wav) / 16000.0 * args.fps))
    wav = np.pad(wav, (0, max(0, 8000 - len(wav))))
    mel = w2l_audio.melspectrogram(wav)
    if np.isnan(mel).any():
        mel = w2l_audio.melspectrogram(wav + 1e-5 * np.random.randn(*wav.shape).astype(wav.dtype))
    mult, chunks = 80.0 / args.fps, []
    for i in range(n_frames):
        st = int(i * mult)
        st = min(st, mel.shape[1] - 16)
        chunks.append(mel[:, max(0, st):max(0, st) + 16])

    # ---- motion tracks
    total_frames = args.total_frames or (args.frame_start + n_frames)
    segs = json.load(open(args.motion_json)) if args.motion_json and os.path.exists(args.motion_json) else []
    tracks, onsets, ramp = build_param_tracks(segs, total_frames + args.fps, args.fps)
    blinks = blink_schedule(total_frames / args.fps, segs, tracks["blink"], args.fps, args.seed)
    # speech energy envelope of this part (drives micro-movement with the voice)
    hop = max(1, int(16000 / args.fps))
    rms = np.array([np.sqrt(np.mean(wav[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n_frames)], np.float32)
    env = np.clip(rms / (np.percentile(rms, 95) + 1e-6), 0, 1.3)
    env_fast, env_slow = smooth(env, 3), smooth(env, int(0.9 * args.fps))
    stress = env_fast - env_slow
    ph = np.random.RandomState(args.seed).uniform(0, 6.283, 6)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Wav2Lip()
    model.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
    model = model.to(device).eval()
    masked = face96.copy()
    masked[48:] = 0
    img_t = torch.from_numpy(np.concatenate((masked, face96), axis=2).astype(np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)

    enc = subprocess.Popen([args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out],
                           stdin=subprocess.PIPE)
    two_pi = 2 * math.pi
    done = 0
    with torch.inference_mode():
        for s0 in range(0, n_frames, args.batch):
            mb = np.stack(chunks[s0:s0 + args.batch])[:, None].astype(np.float32)
            pred = model(torch.from_numpy(mb).to(device), img_t.expand(len(mb), -1, -1, -1))
            pred = pred.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255.0
            for k in range(pred.shape[0]):
                f_loc = s0 + k
                f_abs = args.frame_start + f_loc
                t = f_abs / float(args.fps)
                p = cv2.resize(pred[k], (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                frame = frame0.copy()
                frame[by1:by2, bx1:bx2] = np.clip(base_patch * (1 - mask) + p * mask, 0, 255).astype(np.uint8)
                if blinker:
                    frame = blinker.apply(frame, closure_at(t, blinks))
                if args.motion:
                    en, nodk, sw, zm = (float(tracks[q][f_abs]) for q in ("energy", "nod", "sway", "zoom"))
                    # sentence-start nod (down then up, 0.4 s)
                    nod = 0.0
                    for (ot, amp, _lab) in onsets:
                        u = (t - ot) / 0.4
                        if 0 <= u <= 1:
                            nod += amp * math.sin(math.pi * u)
                    dy = H * (0.0035 * sw * math.sin(two_pi * t / 6.1 + ph[0]) + 0.010 * nod + 0.0045 * nodk * stress[f_loc])
                    dx = W * 0.0045 * sw * en * math.sin(two_pi * t / 5.3 + ph[1])
                    roll = (0.35 + 0.9 * en) * math.sin(two_pi * t / 7.4 + ph[2]) * sw + 0.4 * math.sin(two_pi * t / 3.3 + ph[3])
                    roll += float(tracks["tilt"][f_abs])
                    sc = 1.022 + 0.004 * math.sin(two_pi * t / 4.2 + ph[4]) + 0.016 * zm * en * float(ramp[f_abs])
                    M = cv2.getRotationMatrix2D((W / 2.0, H * 0.55), roll, sc)
                    M[0, 2] += dx
                    M[1, 2] += dy
                    frame = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                enc.stdin.write(frame.tobytes())
            done += pred.shape[0]
            print(f"[lite2] progress {done}/{n_frames}", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg encoding failed")
    print("[lite2] done ->", args.out, flush=True)


if __name__ == "__main__":
    main()
