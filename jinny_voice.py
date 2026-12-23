"""Free voice for Jinny (no ElevenLabs): cute, bright, synthetic girl voice, one clip per story beat.
Step 1 (system Python):  jinny_voice.py ref <kokoro voice> <semitones up>      -> ref.wav (synthetic speaker, no real person)
Step 2 (Python 3.11):    jinny_voice.py say job.json [max_beats]               -> voice_free.wav + voice_beats.json"""
import base64, difflib, json, os, re, subprocess, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EX = {"excited": .85, "amazed": .8, "gasps": .85, "laughs": .8, "playfully": .75, "curious": .65, "whispers": .4, "softly": .45}
GAP = .32


def ref(voice, up):
    import soundfile as sf
    from kokoro_onnx import Kokoro
    R = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
    for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        if not os.path.exists(f): urllib.request.urlretrieve(R + f, f)
    a, sr = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin").create(
        "Hee hee, hello friends! Do you know what I found today? Come here, come here! It is the most amazing little secret, and I can't wait to show you!", voice=voice, speed=1.0, lang="en-us")
    sf.write("ref0.wav", a, sr); k = 2 ** (float(up) / 12)
    # raise pitch and formants together (small, child-like), keep the speed
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "ref0.wav", "-af", f"asetrate={sr * k:.0f},aresample={sr},atempo={1 / k:.5f}", "ref.wav"], check=True)


def beats(cfg):
    import render_job as R
    g = lambda k: base64.b64decode(cfg[k + "_b64"]).decode() if cfg.get(k + "_b64") else cfg.get(k, "")
    try:
        plan = json.loads(re.sub(r"^```(json)?|```$", "", g("story").strip())); ok = not g("script") or R.plan_text_matches(plan, g("script"))
    except Exception:
        ok = False
    if not ok: plan = R.fallback_plan(g("topic"), g("script"))
    return [(b.get("text", ""), (b.get("tag") or "").lower()) for b in plan["beats"]]


def say(job, limit=999):
    import librosa, numpy as np, soundfile as sf, torch
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel
    tts = ChatterboxTTS.from_pretrained("cpu"); wh = WhisperModel("small.en", device="cpu", compute_type="int8"); sr = tts.sr
    norm = lambda s: re.sub(r"[^a-z' ]", " ", s.lower()).split()
    out, ends, stats, t = [], [], [], 0.0
    for i, (txt, tag) in enumerate(beats(json.load(open(job)))[:limit]):
        clean = re.sub(r"\s+", " ", re.sub(r"\[\w+\]", " ", txt)).strip()
        clean = re.sub(r"\b[A-Z]{2,}\b", lambda m: m[0] if m[0] in ("NASA", "UV", "DNA") else m[0].lower(), clean)
        clean = clean[:1].upper() + clean[1:]; best = None
        for k in range(4):
            if k > 1 and best[0] > 10: break
            torch.manual_seed(300 + 31 * k + i)
            w = tts.generate(clean, audio_prompt_path="ref.wav", exaggeration=EX.get(tag, .6), cfg_weight=.4, temperature=.7).squeeze(0).numpy()
            w, _ = librosa.effects.trim(w, top_db=36, frame_length=1024, hop_length=256); sf.write("t.wav", w, sr)
            got = " ".join(s.text for s in wh.transcribe("t.wav", beam_size=5)[0]); m = difflib.SequenceMatcher(None, norm(clean), norm(got)).ratio()
            f0 = librosa.pyin(w, fmin=120, fmax=750, sr=sr, frame_length=1024)[0]; f0 = f0[~np.isnan(f0)]
            st = float(np.std(12 * np.log2(f0 / np.median(f0)))) if len(f0) > 10 else 0; hz = float(np.median(f0)) if len(f0) else 0
            d = len(w) / sr; sc = (m > .9) * 10 + 5 * m + .4 * min(st, 5) - 6 * max(0, d / max(1, len(norm(clean))) - .5)
            if best is None or sc > best[0]: best = (sc, w, m, st, hz, got)
        _, w, m, st, hz, got = best; print(f"beat {i} [{tag}] match {m:.2f} pitch {hz:.0f} Hz sd {st:.1f} dur {len(w)/sr:.2f}" + ("" if m > .9 else f"  HEARD: {got}"), flush=True)
        w = w / max(1e-6, float(np.sqrt(np.mean(w ** 2)))) * .09; n = int(GAP * sr)
        out += [w, np.zeros(n, np.float32)]; t += (len(w) + n) / sr; ends.append(round(t, 3)); stats.append([round(m, 2), round(hz), round(st, 1)])
    a = np.concatenate(out); sf.write("voice_raw.wav", np.clip(a, -1, 1), sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "voice_raw.wav", "-af", "highpass=f=90,treble=g=2:f=5000,alimiter=limit=0.9,aresample=44100", "voice_free.wav"], check=True)
    json.dump({"ends": ends, "stats": stats}, open("voice_beats.json", "w")); print("voice", round(t, 1), "s")


if __name__ == "__main__":
    if sys.argv[1] == "ref": ref(*sys.argv[2:4])
    else: say(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 999)
