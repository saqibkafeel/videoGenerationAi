"""End-to-end check of the lite pipeline (needs Kokoro model files + a Wav2Lip repo/checkpoint). Usage: python e2e_lite.py <scratch>"""
import sys, time, shutil, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vgai import script, emotion, tts, voices, pipeline
S = Path(sys.argv[1])
work = S / "e2e"; shutil.rmtree(work, ignore_errors=True); work.mkdir()
blocks = script.parse_script((Path(__file__).parent / "sample_course.md").read_text())
em = emotion.analyze(blocks)
s = voices.VoiceSettings()
T = tts.TTS(str(S / "kmodels"), str(S / "tts_cache"))
t0 = time.time(); audio, tl = T.render(blocks, em, s); print("speech synth", round(time.time() - t0), "s; audio", round(len(audio) / 24000, 1), "s")
wav48 = T.master(audio, str(work / "voice.wav"), s, "ffmpeg")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav48, "-ar", "16000", "-ac", "1", str(work / "voice16k.wav")], check=True)
cfg = dict(repo=str(S / "w2l"), checkpoint=str(S / "t/fake_wav2lip.pth"), image=str(S / "t/face.png"), workdir=str(work), res=144, fps=25,
           ffmpeg="ffmpeg", python=sys.executable, script=str(Path(__file__).resolve().parents[1] / "vgai/avatar_lite.py"), max_part_s=15)
t0 = time.time(); parts = pipeline.render_lite(cfg, tl, str(work / "voice16k.wav")); print("render", round(time.time() - t0), "s,", len(parts), "parts")
t0 = time.time(); parts2 = pipeline.render_lite(cfg, tl, str(work / "voice16k.wav")); print("second run (resume)", round(time.time() - t0, 1), "s")
pipeline.concat_parts(parts, str(work / "video_only.mp4"), "ffmpeg")
pipeline.mux(str(work / "video_only.mp4"), wav48, str(work / "final.mp4"), "ffmpeg")
pipeline.write_srt(tl, str(work / "final.srt")); pipeline.write_report(blocks, em, tl, str(work / "report.json"))
print("emotions:", sorted({x["emotion"] for x in tl if x["type"] == "speech"}))
