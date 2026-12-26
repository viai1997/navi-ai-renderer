"""When is each word spoken?  Forced alignment of the script to the voice, offline and free (pocketsphinx, model inside the pip package).
python align.py script.txt voice.mp3 words.json"""
import json, re, subprocess, sys
import numpy as np


def script_words(text): return re.findall(r"[A-Za-z0-9'’]+", re.sub(r"\[\w+\]", " ", text))


# A rough English pronunciation for words the dictionary does not know: good enough to hold their place in time.
SOUND = {"tion": "SH AH N", "sion": "ZH AH N", "ture": "CH ER", "igh": "AY", "tch": "CH", "ch": "CH", "sh": "SH", "th": "TH", "ph": "F", "wh": "W", "ck": "K", "ng": "NG", "qu": "K W", "ee": "IY", "ea": "IY", "oo": "UW", "ou": "AW", "ow": "OW", "ai": "EY", "ay": "EY",
         "oa": "OW", "oi": "OY", "oy": "OY", "au": "AO", "aw": "AO", "er": "ER", "ir": "ER", "ur": "ER", "ar": "AA R", "or": "AO R", "a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F", "g": "G", "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L", "m": "M",
         "n": "N", "o": "AA", "p": "P", "q": "K", "r": "R", "s": "S", "t": "T", "u": "AH", "v": "V", "w": "W", "x": "K S", "y": "IY", "z": "Z"}


def guess(w):
    w = re.sub(r"([b-df-hj-np-tv-z])\1", r"\1", re.sub(r"[^a-z]", "", w)); w = w[:-1] if len(w) > 3 and w.endswith("e") else w; out, i = [], 0
    while i < len(w):
        n = next(n for n in (4, 3, 2, 1) if w[i:i + n] in SOUND); out.append(SOUND[w[i:i + n]]); i += n
    return " ".join(out)


def align(text, voice):
    from pocketsphinx import Decoder
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", voice, "-ar", "16000", "-ac", "1", "-f", "s16le", "-"], capture_output=True, check=True).stdout; total = len(raw) / 32000
    ws = script_words(text); d = Decoder(samprate=16000, bestpath=False, loglevel="FATAL", beam=1e-120, wbeam=1e-90, pbeam=1e-120); low = [w.lower().replace("’", "'") for w in ws]      # a wide search: an expressive voice strays far from the model
    for w in dict.fromkeys(low):
        if not d.lookup_word(w) and guess(w): d.add_word(w, guess(w), True)
    known = [i for i, w in enumerate(low) if d.lookup_word(w)]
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
