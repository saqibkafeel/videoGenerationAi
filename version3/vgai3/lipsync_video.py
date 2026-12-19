"""Lip sync for an existing video (the Wan clips): Wav2Lip is applied to the mouth area of every frame.

    python -m vgai3.lipsync_video --repo <Wav2Lip dir> --checkpoint <wav2lip_gan.pth> --video in.mp4 --audio part16k.wav --out out.mp4

The face box is found on every 3rd frame (Haar, optional S3FD from the Wav2Lip repo), gaps are interpolated and the
track is smoothed, so the mouth patch does not jitter. Only the lower face is replaced (soft edge); eyes, hair, hands
and background stay exactly as Wan made them.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

import cv2
import numpy as np


def _haar(gray_small):
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    mn = max(24, gray_small.shape[1] // 10)
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        f = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, name)).detectMultiScale(gray_small, 1.08, 5, minSize=(mn, mn))
        if len(f):
            return max(f, key=lambda q: q[2] * q[3])
    return None


def track_faces(video: str, step: int = 3, det_width: int = 480):
    """Return an array (n_frames, 4) of smoothed face boxes (x1,y1,x2,y2) in full-frame pixels."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes = {}
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            s = det_width / float(f.shape[1]) if f.shape[1] > det_width else 1.0
            g = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s) if s != 1.0 else f, cv2.COLOR_BGR2GRAY)
            d = _haar(g)
            if d is not None:
                x, y, w, h = d
                boxes[i] = np.array([x, y, x + w, y + h], np.float32) / s
        i += 1
    cap.release()
    n = i
    if n == 0:
        raise RuntimeError("Could not read the video.")
    if len(boxes) < max(2, 0.3 * (n / step)):
        raise RuntimeError("NO_FACE: the face could not be tracked in the generated clips.")
    ks = sorted(boxes)
    arr = np.stack([np.interp(np.arange(n), ks, [boxes[k][c] for k in ks]) for c in range(4)], axis=1)
    k = 9
    pad = np.pad(arr, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.median(pad[j:j + k], axis=0) for j in range(n)]), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True, help="16 kHz mono wav of THIS part (same length as the video)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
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
            print("[lipsync] GPU not usable, using CPU", flush=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"[lipsync] device {device}", flush=True)

    boxes, n_frames = track_faces(args.video)
    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    wav = w2l_audio.load_wav(args.audio, 16000)
    wav = np.pad(wav, (0, max(0, 8000 - len(wav))))
    mel = w2l_audio.melspectrogram(wav)
    if np.isnan(mel).any():
        mel = w2l_audio.melspectrogram(wav + 1e-5 * np.random.randn(*wav.shape).astype(wav.dtype))
    mult = 80.0 / args.fps

    def chunk(i):
        st = min(int(i * mult), mel.shape[1] - 16)
        st = max(0, st)
        return mel[:, st:st + 16]

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = Wav2Lip()
    model.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
    model = model.to(device).eval()

    m96 = np.zeros((96, 96), np.float32)
    m96[int(96 * 0.46):, int(96 * 0.10):96 - int(96 * 0.10)] = 1.0
    m96 = cv2.GaussianBlur(m96, (0, 0), sigmaX=5)

    enc = subprocess.Popen([args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(args.crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)

    def flush(frames, metas, mels):
        faces = np.stack([m["face96"] for m in metas])
        masked = faces.copy()
        masked[:, 48:] = 0
        img_t = torch.from_numpy(np.concatenate((masked, faces), axis=3).astype(np.float32).transpose(0, 3, 1, 2) / 255.0).to(device)
        mel_t = torch.from_numpy(np.stack(mels)[:, None].astype(np.float32)).to(device)
        with torch.inference_mode():
            pred = model(mel_t, img_t).clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        for fr, m, pr in zip(frames, metas, pred):
            x1, y1, x2, y2 = m["box"]
            bw, bh = x2 - x1, y2 - y1
            p = cv2.resize(pr, (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            mk = cv2.resize(m96, (bw, bh))[..., None]
            base = fr[y1:y2, x1:x2].astype(np.float32)
            fr[y1:y2, x1:x2] = np.clip(base * (1 - mk) + p * mk, 0, 255).astype(np.uint8)
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())

    frames, metas, mels = [], [], []
    for i in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        x1, y1, x2, y2 = boxes[i]
        y2 = y2 + args.chin_pad * (y2 - y1)
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        if x2 - x1 < 8 or y2 - y1 < 8:
            if frames:
                flush(frames, metas, mels)
                frames, metas, mels = [], [], []
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())
            continue
        face96 = cv2.resize(fr[y1:y2, x1:x2], (96, 96), interpolation=cv2.INTER_AREA)
        frames.append(fr)
        metas.append(dict(box=(x1, y1, x2, y2), face96=face96))
        mels.append(chunk(i))
        if len(frames) == args.batch:
            flush(frames, metas, mels)
            frames, metas, mels = [], [], []
    if frames:
        flush(frames, metas, mels)
    cap.release()
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed while writing the lip-synced video")
    print("[lipsync] done", flush=True)


if __name__ == "__main__":
    main()
