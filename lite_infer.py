"""Lightweight single-image talking video (Wav2Lip based). Runs on CPU or any GPU.

Takes one portrait image + one 16 kHz mono wav and writes an H.264 mp4 (video only).
The notebook muxes the high-quality voice-over afterwards.
"""
import argparse
import math
import os
import subprocess
import sys

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="folder containing models/, audio.py, hparams.py, face_detection/")
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--audio", required=True, help="16 kHz mono wav")
ap.add_argument("--out", required=True)
ap.add_argument("--short_side", type=int, default=360, help="output height for landscape / width for portrait (144..720)")
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--motion", type=int, default=1, help="1 = add subtle natural head/camera motion")
ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
ap.add_argument("--min_frames", type=int, default=0, help="repeat the last frame until this many frames exist")
ap.add_argument("--crf", type=int, default=18)
ap.add_argument("--face_box", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"),
                help="manual face box in pixels of the (max 1600 px) image, skips detection")
ap.add_argument("--chin_pad", type=float, default=0.10, help="extra chin area, fraction of face height")
args = ap.parse_args()

sys.path.insert(0, args.repo)
import librosa  # noqa: E402

import audio as w2l_audio  # noqa: E402  (official Wav2Lip audio code)
from hparams import hparams as hp  # noqa: E402
from models import Wav2Lip  # noqa: E402


# --- compatibility fixes for current librosa versions (official code uses old call styles)
def _build_mel_basis():
    return librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels, fmin=hp.fmin, fmax=hp.fmax)


w2l_audio._build_mel_basis = _build_mel_basis
w2l_audio.load_wav = lambda path, sr: librosa.load(path, sr=sr)[0]

def _pick_device():
    if args.device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:  # some old GPUs are not supported by the newest PyTorch builds -> test a tiny op
            (torch.zeros(1, device="cuda") + 1).item()
            return "cuda"
        except Exception:  # noqa: BLE001
            print("[lite] GPU not usable with this PyTorch build, using CPU", flush=True)
    return "cpu"


device = _pick_device()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print(f"[lite] device: {device} | threads: {torch.get_num_threads()}", flush=True)


# ------------------------------------------------------------------ image + face
img_full = cv2.imread(args.image, cv2.IMREAD_COLOR)
if img_full is None:
    sys.exit("Could not read the image.")
H0, W0 = img_full.shape[:2]
if max(H0, W0) > 1600:  # keep face detection fast
    s = 1600.0 / max(H0, W0)
    img_full = cv2.resize(img_full, (int(W0 * s), int(H0 * s)), interpolation=cv2.INTER_AREA)
    H0, W0 = img_full.shape[:2]


def detect_face(img):
    """Return (x1, y1, x2, y2) or None. Tries the official S3FD detector, then OpenCV Haar."""
    try:
        import face_detection
        det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)
        r = det.get_detections_for_batch(np.array([img]))[0]
        del det
        if r is not None and (r[2] - r[0]) >= 0.06 * img.shape[1] and (r[3] - r[1]) >= 0.06 * img.shape[0]:
            print("[lite] face found with S3FD", flush=True)
            return tuple(int(v) for v in r)
    except Exception as e:  # noqa: BLE001
        print(f"[lite] S3FD unavailable ({type(e).__name__}); trying OpenCV detector", flush=True)
    if not hasattr(cv2, "CascadeClassifier"):  # OpenCV 5 removed the Haar detector
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name))
        faces = casc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(max(40, W0 // 12), max(40, W0 // 12)))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            print("[lite] face found with OpenCV", flush=True)
            return int(x), int(y), int(x + w), int(y + h)
    return None


rect = tuple(args.face_box) if args.face_box else detect_face(img_full)
if rect is None:
    sys.exit("NO_FACE: could not find a face. Use a clear, front-facing portrait with the whole face visible.")
x1, y1, x2, y2 = rect
fh = y2 - y1
y2 = min(H0, y2 + int(args.chin_pad * fh))
x1, y1 = max(0, x1), max(0, y1)
x2 = min(W0, x2)
print(f"[lite] face box: x {x1}-{x2}, y {y1}-{y2} of {W0}x{H0}", flush=True)

# model input crop comes from the sharp full image
face96 = cv2.resize(img_full[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)

# output frame: short side = requested resolution, even dimensions
scale = args.short_side / float(min(H0, W0))
W = max(2, int(round(W0 * scale / 2.0)) * 2)
H = max(2, int(round(H0 * scale / 2.0)) * 2)
frame0 = cv2.resize(img_full, (W, H), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
sx, sy = W / float(W0), H / float(H0)
bx1, bx2 = int(round(x1 * sx)), int(round(x2 * sx))
by1, by2 = int(round(y1 * sy)), int(round(y2 * sy))
bx1, by1 = max(0, bx1), max(0, by1)
bx2, by2 = min(W, bx2), min(H, by2)
bw, bh = bx2 - bx1, by2 - by1
print(f"[lite] output {W}x{H} @ {args.fps} fps", flush=True)

# soft mask: only the lower face (mouth + chin) is replaced, edges feathered
m = np.zeros((96, 96), np.float32)
m[int(96 * 0.46):, int(96 * 0.10):96 - int(96 * 0.10)] = 1.0
m = cv2.GaussianBlur(m, (0, 0), sigmaX=5)
mask = cv2.resize(m, (bw, bh), interpolation=cv2.INTER_LINEAR)[..., None]
base_patch = frame0[by1:by2, bx1:bx2].astype(np.float32)

# ------------------------------------------------------------------ audio -> mel chunks
wav = w2l_audio.load_wav(args.audio, 16000)
if len(wav) < 8000:
    wav = np.pad(wav, (0, 8000 - len(wav)))
mel = w2l_audio.melspectrogram(wav)
if np.isnan(mel).any():
    wav = wav + 1e-5 * np.random.randn(*wav.shape).astype(wav.dtype)
    mel = w2l_audio.melspectrogram(wav)
mel_step = 16
chunks, i, mult = [], 0, 80.0 / args.fps
while True:
    st = int(i * mult)
    if st + mel_step > mel.shape[1]:
        chunks.append(mel[:, mel.shape[1] - mel_step:])
        break
    chunks.append(mel[:, st:st + mel_step])
    i += 1
n_frames = len(chunks)
print(f"[lite] frames to render: {n_frames} ({n_frames / args.fps:.1f} s)", flush=True)

# ------------------------------------------------------------------ model
def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # older pickle layout -> needs full unpickling (file comes from the official release mirror)
        print("[lite] note: loading checkpoint with full unpickling", flush=True)
        return torch.load(path, map_location="cpu", weights_only=False)


ck = load_ckpt(args.checkpoint)
state = {k.replace("module.", ""): v for k, v in ck["state_dict"].items()}
model = Wav2Lip()
model.load_state_dict(state)
model = model.to(device).eval()

masked = face96.copy()
masked[48:] = 0
img_in = np.concatenate((masked, face96), axis=2).astype(np.float32) / 255.0  # 96x96x6
img_t = torch.from_numpy(img_in.transpose(2, 0, 1)).unsqueeze(0).to(device)

# ------------------------------------------------------------------ encode via ffmpeg pipe
cmd = [args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
       "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(args.crf),
       "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

two_pi = 2.0 * math.pi
done = 0
with torch.inference_mode():
    for s in range(0, n_frames, args.batch):
        mb = np.stack(chunks[s:s + args.batch])[:, None, :, :].astype(np.float32)  # B,1,80,16
        mel_t = torch.from_numpy(mb).to(device)
        pred = model(mel_t, img_t.expand(mel_t.shape[0], -1, -1, -1))
        pred = (pred.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255.0)  # B,96,96,3 (BGR order, like input)
        for k in range(pred.shape[0]):
            p = cv2.resize(pred[k], (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            blended = base_patch * (1.0 - mask) + p * mask
            frame = frame0.copy()
            frame[by1:by2, bx1:bx2] = np.clip(blended, 0, 255).astype(np.uint8)
            if args.motion:
                t = (s + k) / float(args.fps)
                sc = 1.018 + 0.010 * math.sin(two_pi * t / 6.5)
                ang = 0.30 * math.sin(two_pi * t / 8.0)
                M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, sc)
                M[0, 2] += 0.004 * W * math.sin(two_pi * t / 5.3)
                M[1, 2] += 0.003 * H * math.sin(two_pi * t / 7.1 + 1.0)
                frame = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            enc.stdin.write(frame.tobytes())
        done += pred.shape[0]
        print(f"[lite] progress {done}/{n_frames}", flush=True)

if args.min_frames > done and n_frames > 0:   # keep the picture running until the voice-over ends
    for extra in range(done, args.min_frames):
        enc.stdin.write(frame.tobytes())
enc.stdin.close()
if enc.wait() != 0:
    sys.exit("ffmpeg encoding failed")
print("[lite] done ->", args.out, flush=True)
