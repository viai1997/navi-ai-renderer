"""Expressive narration with Chatterbox (MIT). The speaker is a synthetic Kokoro voice used as the reference clip
(no real person is cloned). Several takes per line; a take must transcribe back to the script, then the one with the
liveliest pitch wins. Word times go to <voice>-words.json for captions.
usage: voice2.py job.json out_dir ref_voice(default|am_michael|af_heart|...) exaggeration cfg takes name"""
import json, os, re, subprocess, sys, urllib.request, difflib
import numpy as np, soundfile as sf, torch, librosa
job, out, ref, ex, cfg, takes, name = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
os.makedirs(out, exist_ok=True)
rp = None
if ref != "default":
    from kokoro_onnx import Kokoro
    R = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
    for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        if not os.path.exists(f): urllib.request.urlretrieve(R + f, f)
    a, sr = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin").create(
        "Wait, look at this! Have you ever wondered how that works? Here's the surprising part. It is much smarter than it looks, and I'm going to show you exactly why.", voice=ref, speed=1.05, lang="en-us")
    rp = "ref.wav"; sf.write(rp, a, sr)
from chatterbox.tts import ChatterboxTTS
from faster_whisper import WhisperModel
tts = ChatterboxTTS.from_pretrained("cpu"); wh = WhisperModel("small.en", device="cpu", compute_type="int8")
norm = lambda s: re.sub(r"[^a-z' ]", "", s.lower()).split()
words, stats = {}, {}
for l in job["lines"]:
    best = None
    for k in range(takes):
        torch.manual_seed(100 + k * 17)
        w = tts.generate(l["say"], audio_prompt_path=rp, exaggeration=l.get("ex", ex), cfg_weight=cfg, temperature=.75).squeeze(0).numpy()
        w, _ = librosa.effects.trim(w, top_db=38, frame_length=1024, hop_length=256)
        w = np.concatenate([np.zeros(int(.03 * tts.sr), w.dtype), w, np.zeros(int(.08 * tts.sr), w.dtype)])
        sf.write("t.wav", w, tts.sr)
        ws = [x for s in wh.transcribe("t.wav", word_timestamps=True, beam_size=5)[0] for x in s.words]
        m = difflib.SequenceMatcher(None, norm(l["say"]), norm(" ".join(x.word for x in ws))).ratio()
        f0 = librosa.pyin(w, fmin=65, fmax=420, sr=tts.sr, frame_length=1024)[0]; f0 = f0[~np.isnan(f0)]
        st = float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0
        d = len(w) / tts.sr; score = (m > .93) * 10 + m * 5 + min(st, 5) * .5 - max(0, d / len(norm(l["say"])) - .48) * 6
        print(name, l["id"], "take", k, f"match {m:.2f} pitch-sd {st:.2f} dur {d:.2f}", flush=True)
        if best is None or score > best[0]:
            best = (score, w, [(x.word.strip(), round(x.start, 2), round(x.end, 2)) for x in ws], m, st)
    sf.write(f"{out}/{name}-{l['id']}.wav", best[1], tts.sr, subtype="PCM_16"); words[l["id"]] = best[2]; stats[l["id"]] = [round(best[3], 2), round(best[4], 2)]
json.dump({"words": words, "stats": stats}, open(f"{out}/{name}-words.json", "w"))
