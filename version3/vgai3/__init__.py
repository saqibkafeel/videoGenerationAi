"""Version 3: consistent AI teacher built on Wan2.1 (T2V-1.3B or VACE-1.3B) + Wav2Lip lip sync.

Re-uses the Version 2 package (``vgai``: script parser, speech normalizer, Kokoro voice, emotion rules, Voice Studio).
"""
import sys
from pathlib import Path

_V2 = Path(__file__).resolve().parents[2] / "version2"
if _V2.is_dir() and str(_V2) not in sys.path:
    sys.path.insert(0, str(_V2))
