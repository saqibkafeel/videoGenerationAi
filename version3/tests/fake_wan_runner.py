"""TEST-ONLY stand-in for vgai3.wan_runner: writes fake 'Wan' clips (the face photo with gentle motion) so the whole notebook can be
exercised without a GPU or the real 17 GB model. It does NOT generate real video. Never used by the notebook unless
VGAI3_RUNNER_MODULE=fake_wan_runner is set."""
import hashlib
import json
import os
import subprocess
import sys

import cv2
import numpy as np


def main(job_path):
    job = json.load(open(job_path))
    W, H = (int(v) for v in job["size"].split("*"))
    face = cv2.imread(os.environ["FAKE_FACE"])
    ih, iw = face.shape[:2]
    s = max(W / iw, H / ih)
    face = cv2.resize(face, (int(iw * s) + 1, int(ih * s) + 1))[:H, :W]
    for i, c in enumerate(job["clips"]):
        print(f"[wan] CLIP {i + 1}/{len(job['clips'])}: {c['label']}", flush=True)
        tint = int(hashlib.md5(c["prompt"].encode()).hexdigest()[:2], 16) % 40 - 20
        tmp = c["out"] + ".part.mp4"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "16", "-i", "-",
                              "-c:v", "libx264", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        for k in range(job["frame_num"]):
            M = np.float32([[1, 0, 3 * np.sin(k / 9.0)], [0, 1, 2 * np.sin(k / 7.0)]])
            fr = cv2.warpAffine(face, M, (W, H), borderMode=cv2.BORDER_REFLECT)
            p.stdin.write(np.clip(fr.astype(np.int16) + tint, 0, 255).astype(np.uint8).tobytes())
        p.stdin.close()
        p.wait()
        os.replace(tmp, c["out"])
    print("[wan] all clips finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
