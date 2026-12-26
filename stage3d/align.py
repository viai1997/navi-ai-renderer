"""When is each word spoken?  Forced alignment of the script to the voice, offline and free (pocketsphinx, model inside the pip package).
python align.py script.txt voice.mp3 words.json"""
import json, re, subprocess, sys
import numpy as np


def script_words(text): return re.findall(r"[A-Za-z0-9'’]+", re.sub(r"\[\w+\]", " ", text))


def align(text, voice):
    from pocketsphinx import Decoder
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", voice, "-ar", "16000", "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout; total = len(raw) / 32000
    ws = script_words(text); d = Decoder(samprate=16000, bestpath=False, loglevel="FATAL"); low = [w.lower().replace("’", "'") for w in ws]; known = [i for i, w in enumerate(low) if d.lookup_word(w)]
    try:
        d.set_align_text(" ".join(low[i] for i in known)); d.start_utt(); d.process_raw(raw, full_utt=True); d.end_utt()
        seg = [(s.word, s.start_frame / 100, s.end_frame / 100 + .01) for s in d.seg() if not s.word.startswith(("<", "["))]; assert len(seg) == len(known)
        T = {i: (s[1], s[2]) for i, s in zip(known, seg)}; how = "aligned"
    except Exception as e:
        print("alignment failed, spreading words over the voice:", e); L = np.cumsum([0] + [len(w) + 2 for w in ws]); L = .15 + L / L[-1] * (total - .4); T = {i: (L[i], L[i + 1]) for i in range(len(ws))}; how = "estimated"
    out = []
    for i, w in enumerate(ws):              # words the dictionary does not know sit between their neighbours
        if i in T: out.append([w, *T[i]]); continue
        a = out[-1][2] if out else 0; nx = next((j for j in range(i, len(ws)) if j in T), None); b = T[nx][0] if nx else total; n = (nx or len(ws)) - i; out.append([w, a, a + (b - a) / n])
    return [[w, round(a, 3), round(b, 3)] for w, a, b in out], total, how


if __name__ == "__main__":
    w, total, how = align(open(sys.argv[1]).read(), sys.argv[2]); json.dump({"words": w, "total": round(total + .9, 3), "how": how}, open(sys.argv[3], "w")); print(how, len(w), "words", round(total, 2), "s")
