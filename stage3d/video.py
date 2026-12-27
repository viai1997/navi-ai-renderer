"""Frames + captions + sound -> mp4.   python video.py plan.json words.json frames_dir out.mp4 [--script tagged.txt] [--voice v.mp3] [--music m.mp3]"""
import argparse, json, math, multiprocessing as mp, os, re, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from plan import norm, time_beats, when

W, H, K, BIG, FPS = 720, 1280, 1.0, 1.0, 24         # K = picture width / 720, BIG = caption size of the genre (see setup)
WHITE, YELLOW = (246, 248, 252), (255, 214, 84)
LABEL = {"orange": (255, 140, 74), "red": (255, 98, 88), "blue": (92, 190, 250), "green": (92, 224, 138), "teal": (52, 226, 190), "yellow": (255, 214, 84), "purple": (190, 150, 255), "white": (225, 230, 238)}
CREDIT = None
font = lambda n, s: ImageFont.truetype(os.path.join(HERE, "assets", n), s)


def captions(beats):
    """Short groups of 2 to 7 spoken words, cut at punctuation and pauses, with key words marked."""
    out = []
    for b in beats:
        toks = re.findall(r"\S+", b["text"]); ws = b["w"]; k = 0; T = []
        for tk in toks:
            n = len(re.findall(r"[A-Za-z0-9'’]+", tk))
            if n and k < len(ws): T.append([tk, ws[k][1], ws[min(k + n, len(ws)) - 1][2]]); k += n
            elif T: T[-1][0] += " " + tk
        key = [False] * len(T); nt = [norm(t[0]) for t in T]
        for ph in (b.get("keys") or [])[:6]:
            q = [norm(x) for x in str(ph).split()]
            for i in range(len(nt) - len(q) + 1):
                if q and nt[i:i + len(q)] == q: key[i:i + len(q)] = [True] * len(q); break
        grp = []; cur = []
        for i, t in enumerate(T):
            cur.append(i); L = sum(len(T[j][0]) + 1 for j in cur); stop = re.search(r"[.,!?;:…]$", t[0]); gap = T[i + 1][1] - t[2] if i + 1 < len(T) else 9
            nxt = len(T[i + 1][0]) if i + 1 < len(T) else 0; left = len(T) - 1 - i
            if left == 0 or (stop and len(cur) >= 2 and left > 1) or (stop and re.search(r"[.!?…]$", t[0])) or (gap > .28 and len(cur) >= 2 and left > 1) or L + nxt > (41 if left == 1 else 34) or (L > 20 and left > 2 and re.match(r"^(a|an|the|and|of|in|to|from|with|that|is|are|as|into|through|because|before)$", norm(T[i + 1][0])) and not re.match(r"^(a|an|the|of|to)$", norm(t[0]))): grp.append(cur); cur = []
        for g in grp: out.append(dict(t0=T[g[0]][1], t1=T[g[-1]][2], words=[(T[j][0], key[j]) for j in g]))
    for a, c in zip(out, out[1:]): a["t1"] = c["t0"] - .06 if c["t0"] - a["t1"] < .7 else a["t1"] + .35
    if out: out[-1]["t1"] += 1.2; out[0]["t0"] = 0
    return out


def lines_of(c, f):
    ws = c["words"]; full = f.getlength(" ".join(w for w, _ in ws))
    if full <= 470 * K or len(ws) < 3: return [ws]
    k = min(range(1, len(ws)), key=lambda i: max(f.getlength(" ".join(w for w, _ in ws[:i])), f.getlength(" ".join(w for w, _ in ws[i:])))); return [ws[:k], ws[k:]]


def cap_image(c):
    s = round(47 * K * BIG); hh = round(260 * K)
    while True:
        f = font("Inter_700Bold.ttf", s); L = lines_of(c, f)
        if max(f.getlength(" ".join(w for w, _ in l)) for l in L) <= 640 * K or s < 30 * K: break
        s -= 2
    im = Image.new("RGBA", (W, hh), (0, 0, 0, 0)); sh = Image.new("L", (W, hh), 0); d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh); lh = int(s * 1.37); y = hh / 2 - lh * len(L) / 2
    for l in L:
        x = (W - f.getlength(" ".join(w for w, _ in l))) / 2
        for w, k in l: d.text((x, y), w, font=f, fill=YELLOW if k else WHITE, anchor="la"); ds.text((x, y + 2 * K), w, font=f, fill=255, stroke_width=round(3 * K), anchor="la"); x += f.getlength(w + " ")
        y += lh
    a = np.asarray(sh.filter(ImageFilter.GaussianBlur(5 * K))).astype("f4") * .85 + np.asarray(sh.filter(ImageFilter.GaussianBlur(1.2 * K))).astype("f4") * .35
    return Image.alpha_composite(Image.merge("RGBA", [Image.new("L", (W, hh), v) for v in (2, 5, 12)] + [Image.fromarray(np.clip(a, 0, 255).astype("u1"))]), im)


def label_image(text, col):
    f = font("Inter_600SemiBold.ttf", round(23 * K)); t = str(text).upper()[:34]; g = 1.6 * K; w = sum(f.getlength(c) + g for c in t); im = Image.new("RGBA", (W, round(50 * K)), (0, 0, 0, 0)); sh = Image.new("L", (W, round(50 * K)), 0); d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh); x = (W - w) / 2
    for c in t: d.text((x, 10 * K), c, font=f, fill=col); ds.text((x, 11 * K), c, font=f, fill=230, stroke_width=round(3 * K)); x += f.getlength(c) + g
    return Image.alpha_composite(Image.merge("RGBA", [Image.new("L", (W, round(50 * K)), v) for v in (2, 5, 12)] + [sh.filter(ImageFilter.GaussianBlur(4 * K))]), im)


def credit_image(text):
    s = 17 * K; f = font("Inter_600SemiBold.ttf", round(s))
    while f.getlength(text) > 660 * K and s > 9 * K: s -= .5 * K; f = font("Inter_600SemiBold.ttf", round(s))
    im = Image.new("RGBA", (W, round(40 * K)), (0, 0, 0, 0)); d = ImageDraw.Draw(im); [d.text((W / 2 + a, 20 * K + b), text, font=f, fill=c, anchor="mm") for a, b, c in ((K, K, (0, 0, 0, 170)), (0, 0, (232, 236, 242, 235)))]; return im


def faded(im, a, dy=0):
    if a >= 1: return im
    r = im.copy(); r.putalpha(im.getchannel("A").point(lambda v: int(v * max(0, a)))); return r


def setup(w, big=1.0):
    """Captions, status line and progress bar are drawn at the size of the picture itself, so they stay sharp in full HD."""
    global W, H, K, BIG, DIM
    W, H, K, BIG = w, w * 16 // 9, w / 720, big; y, x = np.mgrid[0:H, 0:W] / K; DIM = (1 - .62 * np.exp(-((y - 1100) / 48) ** 2 - ((x - 360) / 210) ** 2))[..., None].astype("f4")     # a soft shade behind the status line


setup(720)


def _init(a, b, c, d): global CAPS, LABS, TOTAL, DIR; CAPS, LABS, TOTAL, DIR = a, b, c, d


def paint(i):
    t = (i + .5) / FPS; p = os.path.join(DIR, f"{i:05d}.jpg"); im = Image.open(p).convert("RGB"); im = im if im.size == (W, H) else im.resize((W, H), Image.LANCZOS)
    im = Image.fromarray((np.asarray(im) * DIM).astype("u1"))
    for t0, t1, q in CAPS:
        if t0 - .06 <= t < t1: a = min(1, (t - t0 + .10) / .14); im.paste(faded(q, a), (0, int((250 - 130 + 10 * (1 - a) ** 2) * K)), faded(q, a))
    for t0, t1, q in LABS:
        if t0 <= t < t1: a = min(1, (t - t0) / .3); z = faded(q, a); im.paste(z, (0, round(1066 * K)), z)
    if CREDIT and t > TOTAL - 4: z = faded(CREDIT, min(1, (t - TOTAL + 4) / .4)); im.paste(z, (0, round(1146 * K)), z)
    d = ImageDraw.Draw(im); q = lambda *v: tuple(round(a * K) for a in v); d.rectangle(q(290, 1131, 430, 1133), fill=(52, 64, 84)); d.rectangle(q(290, 1131, 290 + 140 * min(1, t / TOTAL), 1133), fill=YELLOW)
    return im.tobytes()


def sound(plan, beats, script, voice, music, total, base):
    """The story sound of soundscape.py, with effects placed on what happens in 3D as well as on the words."""
    import soundscape as X
    tags = [(m.group(1).lower(), len(re.findall(r"[A-Za-z0-9'’]+", re.sub(r"\[\w+\]", " ", script[:m.start()])))) for m in re.finditer(r"\[(\w+)\]", script)]; k = 0; bs = []; extra = []
    for b in beats:
        n = len(b["w"]); tg = next((t for t, i in tags if k <= i < k + max(1, n)), None); k += n; w0 = b["w"][0][1] if b["w"] else b["t0"]
        bs.append(dict(text=b["text"], tag=tg, t0=b["t0"], t1=b["t1"], props=[], caps=[(w0, b["t1"], " ".join(w[0] for w in b["w"]), [(w[1] - w0, w[2] - w0) for w in b["w"]])]))
    NAME = {"plume": ("rumble", .5), "open": ("grind", .55), "slide": ("grind", .4), "explode": ("swish", .5), "shake": ("rumble", .5), "beam": ("shimmer", .3), "field": ("shimmer", .4), "rings": ("shimmer", .25), "color": ("shimmer", .22)}
    FLOWS = {"gas": "bubbles", "bubbles": "bubbles", "water": "drip", "lava": "lava", "heat": "fire", "electric": "zap", "blood": "heart", "air": "air", "food": "bubbles"}
    for i, b in enumerate(beats):
        got = set()
        for a in b.get("do") or []:
            if not isinstance(a, dict): continue
            ty = a.get("type"); t = when(b, a.get("at"), .08); q = NAME.get(ty) if ty != "slide" or i == 0 or True else None
            if ty == "burst": q = ("lava", .55) if a.get("kind", "lava") == "lava" else (FLOWS.get(a.get("kind"), "swish"), .4)
            if ty in ("flow", "swarm") and a.get("kind") in FLOWS: q = (FLOWS[a["kind"]], .38)
            if ty == "plume" and a.get("kind") == "steam": q = ("hiss", .4)
            if q and q[0] not in got: got.add(q[0]); extra.append([t, q[0], q[1], .3 * (-1) ** len(extra), min(2.6, max(.6, b["t1"] - t)), i])
    import genres; gs = genres.pick(plan)["sound"]; spec = {"topic": plan.get("topic", ""), "sound3d": gs}
    ev, tm = X.cues({"topic": plan.get("topic", "")}, bs, 0.0, beats[-1]["w"][-1][2])
    for e in extra:
        if not any(x[1] == e[1] and abs(x[0] - e[0]) < 1.0 for x in ev): ev.append(e)
    ev.sort(key=lambda e: e[0]); cam = [b["t0"] for i, b in enumerate(beats) if i and (b.get("show") or b.get("hide"))]
    print("sound: main moment %.1f s;" % tm, " ".join(f"{e[0]:.1f}:{e[1]}" for e in ev), flush=True); fx, mu = base + ".fx.wav", None
    for e in ev: e[1] = gs["swap"].get(e[1], e[1])
    X.effects(spec, ev, cam, total, fx)
    if music: mu = base + ".music.wav"; X.music(music, tm, 0.0, beats[-1]["w"][-1][2], total, mu)
    return X.mix(voice, mu, fx, tm, 0.0, total, base)


def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ("plan", "words", "frames", "out")]; [p.add_argument("--" + x) for x in ("script", "voice", "music")]; p.add_argument("--first", type=int, default=0); p.add_argument("--last", type=int); a = p.parse_args()
    plan, w = json.load(open(a.plan)), json.load(open(a.words)); total = w["total"]; beats = time_beats([dict(b) for b in plan["beats"]], w["words"], total); n = int(total * FPS); last = a.last or n
    import genres; g = genres.pick(plan); setup(Image.open(os.path.join(a.frames, f"{a.first:05d}.jpg")).width, g["caption"])
    caps = [(c["t0"], c["t1"], cap_image(c)) for c in captions(beats)]; labs = [(b["t0"] + .05, b["t1"] + .05, label_image(b.get("label", ""), LABEL.get(b.get("label_color"), (150, 164, 184)))) for b in beats if b.get("label")]
    global CREDIT; import real; c = real.credits(plan); CREDIT = credit_image(c) if c else None
    mid = a.out + ".silent.mp4"; ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "21" if W < 1000 else "20", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-movflags", "+faststart", mid], stdin=subprocess.PIPE)
    with mp.get_context("fork").Pool(os.cpu_count(), _init, (caps, labs, total, a.frames)) as pool:
        for b in pool.imap(paint, range(a.first, last), 8): ff.stdin.write(b)
    ff.stdin.close(); assert ff.wait() == 0; audio = None
    if a.voice or a.music:
        script = open(a.script).read() if a.script else " ".join(b["text"] for b in beats); audio = sound(plan, beats, script, a.voice, a.music, total, a.out)
        cut = ["-ss", f"{a.first / FPS:.3f}"]; subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mid, *cut, "-i", audio, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{(last - a.first) / FPS:.3f}", "-movflags", "+faststart", a.out], check=True); os.remove(mid)
        for x in (".fx.wav", ".music.wav", ".mix.wav", ".mix.wav.raw.wav"):
            if os.path.exists(a.out + x): os.remove(a.out + x)
    else: os.replace(mid, a.out)
    print("video", a.out, round((last - a.first) / FPS, 1), "s", flush=True)


if __name__ == "__main__": main()
