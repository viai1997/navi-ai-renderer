"""Synthetic reference speaker for voice2.py (Kokoro needs the system Python, Chatterbox needs 3.11)."""
import os, sys, urllib.request
import soundfile as sf
from kokoro_onnx import Kokoro
R = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
    if not os.path.exists(f): urllib.request.urlretrieve(R + f, f)
a, sr = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin").create(
    "Wait, look at this! Have you ever wondered how that works? Here's the surprising part. It is much smarter than it looks, and I'm going to show you exactly why.", voice=sys.argv[1], speed=1.05, lang="en-us")
sf.write("ref.wav", a, sr); print(len(a) / sr)
