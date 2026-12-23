"""Narration with Kokoro-82M (Apache-2.0), one WAV per line so captions and motion have exact timings.
usage: voice.py job.json out_dir"""
import json, os, sys, urllib.request
import soundfile as sf
from kokoro_onnx import Kokoro
job, out = json.load(open(sys.argv[1])), sys.argv[2]
os.makedirs(out, exist_ok=True)
R = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
    if not os.path.exists(f):
        urllib.request.urlretrieve(R + f, f)
k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
for v in sorted({job.get("voice", "af_heart"), "am_michael"}):
    for l in job["lines"]:
        a, sr = k.create(l["say"], voice=v, speed=1.0, lang="en-us")
        sf.write(f"{out}/{v}-{l['id']}.wav", a, sr)
        print(v, l["id"], round(len(a) / sr, 2), flush=True)
