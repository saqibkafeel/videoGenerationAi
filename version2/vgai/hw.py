"""Detect platform + hardware and decide which avatar engine is realistic. Everything degrades to CPU."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def platform_name() -> str:
    try:
        import google.colab  # noqa: F401
        return "colab"
    except Exception:
        pass
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if os.path.isdir("/home/studio-lab-user"):
        return "studiolab"
    if any(k.startswith("LIGHTNING_") for k in os.environ):
        return "lightning"
    return "generic"


def gpu():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL).strip().splitlines()[0]
        name, mem = [x.strip() for x in out.split(",")]
        return name, float(mem) / 1024
    except Exception:
        return None, 0.0


def ram_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return 0.0


def pick_base(plat: str, need_gb: float):
    home = str(Path.home())
    cands = {"colab": ["/content"], "kaggle": ["/kaggle/temp", "/tmp"], "studiolab": ["/tmp", home],
             "lightning": [home, "/tmp"]}.get(plat, [home, "/tmp"])
    best, best_free = None, -1.0
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            probe = Path(c) / ".w"
            probe.write_text("x")
            probe.unlink()
            free = shutil.disk_usage(c).free / 1e9
        except Exception:
            continue
        if free >= need_gb:
            return str(Path(c) / "vgai2"), free
        if free > best_free:
            best, best_free = c, free
    best = best or "/tmp"
    return str(Path(best) / "vgai2"), max(best_free, 0.0)


def detect(quality: str, engine: str = "auto", infinitetalk_disk_gb: float = 100.0):
    plat = platform_name()
    gname, ggb = gpu()
    ram = ram_gb()
    base, free = pick_base(plat, 3)
    problems = []
    if ggb < 14.5:
        problems.append("no GPU with at least 15 GB memory")
    if ram < 12:
        problems.append(f"only {ram:.0f} GB RAM (12+ needed)")
    if free < infinitetalk_disk_gb:
        problems.append(f"only {free:.0f} GB free disk (~{infinitetalk_disk_gb:.0f} GB needed)")
    want_it = engine == "infinitetalk" or (engine == "auto" and quality in ("balanced", "best"))
    used = "infinitetalk" if (want_it and not problems) else "lite"
    notes = []
    if want_it and problems:
        if engine == "infinitetalk" and ggb == 0:
            notes.append("InfiniteTalk needs a GPU - using the lite engine on CPU instead.")
        else:
            notes.append("InfiniteTalk is not possible here (" + "; ".join(problems) + ") - using the lite engine.")
    elif want_it and engine == "infinitetalk" and problems:
        notes.append("Forced InfiniteTalk but: " + "; ".join(problems))
    return dict(platform=plat, gpu_name=gname, gpu_gb=ggb, ram_gb=ram, cpus=os.cpu_count() or 1, free_gb=free,
                base=base, engine=used, notes=notes, out_dir={"kaggle": "/kaggle/working", "colab": "/content"}.get(plat, str(Path.cwd())))
