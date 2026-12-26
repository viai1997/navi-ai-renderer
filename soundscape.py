"""Sound for the daily explainer: effects that follow the story, and music with a shape.

Everything is synthesised here with numpy, or cut from the music track that Make sends. No sound files, no licences,
no credits. Used when spec["sound"] == "story" (flyrender.py); other videos keep the older sfx.py mix.

cues(...)     beats + words -> [(time, name, volume, pan, length)], and the main moment of the story
effects(...)  the cues and a quiet background for the place -> stereo wav
music(...)    the track with an opening, a build, a drop and a hit on the main moment, and a clean ending
mix(...)      voice first: music and effects duck under it, then loudness is set for YouTube
"""
import json, math, re, subprocess
import numpy as np
import sfx

SR = 44100
LUFS, PEAK = -14.0, -1.5


# ------------------------------------------------------------------ building blocks
def _n(d): return max(1, int(SR * d))
def _t(d): return np.arange(_n(d)) / SR


def noise(d, lo, hi, seed=1):
    """Noise between two frequencies, about -1..1."""
    n = _n(d); f = np.fft.rfftfreq(n, 1 / SR)
    sp = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    sp *= 1 / (1 + (lo / np.maximum(f, 1)) ** 6) / (1 + (f / hi) ** 6)
    x = np.fft.irfft(sp, n)
    return x / (np.std(x) * 3 + 1e-9)


def shape(x, a=0.02, r=0.2):
    n = len(x); na, nr = min(n // 2, _n(a)), min(n // 2, _n(r)); e = np.ones(n)
    e[:na] = np.sin(np.linspace(0, np.pi / 2, na)) ** 2; e[n - nr:] = np.cos(np.linspace(0, np.pi / 2, nr)) ** 2
    return x * e


def wander(d, rate, seed, lo=0.4):
    """Slow random movement between lo and 1."""
    k = max(3, int(d * rate) + 2)
    return np.interp(np.linspace(0, k - 1, _n(d)), np.arange(k), np.random.default_rng(seed).uniform(lo, 1, k))


def sweep(f0, f1, d, curve=1.0):
    t = _t(d) / d
    return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t ** curve)) / SR)


def scatter(d, rate, make, seed):
    """Many small sounds at random times."""
    rnd = np.random.default_rng(seed); out = np.zeros(_n(d) + _n(0.6))
    for _ in range(max(1, int(d * rate))):
        s = make(rnd); o = int(rnd.uniform(0, max(0.01, d - 0.15)) * SR)
        out[o:o + len(s)] += s[: len(out) - o]
    return out[: _n(d)]


# ------------------------------------------------------------------ sounds: f(length) -> mono
def rumble(d):
    x = 0.8 * noise(d, 35, 110, 3) + 0.55 * noise(d, 110, 330, 4)      # the upper part is what a phone can play
    return shape(np.tanh(1.5 * x * wander(d, 5, 5)), 0.35, 0.6)


def bubbles(d):
    def one(r):
        f = r.uniform(170, 520); L = r.uniform(0.05, 0.13)
        return sweep(f, f * 1.9, L) * np.exp(-_t(L) * 22) * r.uniform(0.4, 1)
    return shape(scatter(d, 11, one, 6), 0.05, 0.2)


def lava(d): return 0.6 * bubbles(d) + shape(0.5 * noise(d, 90, 420, 7) * wander(d, 3, 8, 0.2), 0.2, 0.5)


def hiss(d):
    e = np.exp(-_t(d) / d * 2.2)
    return shape(noise(d, 2200, 9000, 9) * e * wander(d, 12, 10, 0.7), 0.05, 0.35)


def boom(d=2.4):
    t = _t(d)
    body = np.sin(2 * np.pi * np.cumsum(42 + 120 * np.exp(-t * 9)) / SR) * np.exp(-t * 2.6)
    crack = noise(d, 120, 5200, 11) * np.exp(-t * 11)
    tail = noise(d, 60, 700, 12) * np.exp(-t * 2.0) * 0.8
    return shape(np.tanh(1.7 * (body + 1.1 * crack + tail)), 0.002, 0.5)


def thud(d=0.9): return shape(boom(d) * np.exp(-_t(d) * 3.5), 0.002, 0.2)


def riser(d):
    """Tension that grows to the very end, then stops."""
    k = (_t(d) / d) ** 2.2
    trem = 0.75 + 0.25 * np.sin(2 * np.pi * np.cumsum(4 + 12 * _t(d) / d) / SR)
    x = 0.55 * noise(d, 400, 6000, 13) + 0.3 * sweep(110, 440, d, 1.6) + 0.18 * sweep(165, 660, d, 1.6)
    return shape(x * k * trem, 0.1, 0.03)


def wind(d):
    a, b = noise(d, 250, 700, 14), noise(d, 600, 1600, 15); w = wander(d, 1.2, 16, 0.05)
    return shape(a * (0.5 + 0.5 * w) + b * w ** 2, 0.4, 0.6)


def wave(d):
    t = _t(d) / d
    return shape(noise(d, 250, 5200, 17) * np.sin(np.pi * t ** 0.7) ** 2.2 * (0.6 + 0.4 * t), 0.3, 0.6)


def drip(d=0.5):
    out = np.zeros(_n(max(d, 0.5)))
    for k, f in enumerate((900, 1250, 1050)):
        s = sweep(f, f * 1.7, 0.09) * np.exp(-_t(0.09) * 38); o = _n(0.13 * k); out[o:o + len(s)] += s * (1 - 0.2 * k)
    return out


def rain(d): return shape(0.5 * noise(d, 1200, 8000, 18) + 0.6 * scatter(d, 60, lambda r: sweep(r.uniform(1500, 3500), 1200, 0.02) * r.uniform(0.1, 0.5), 19), 0.4, 0.6)


def fire(d):
    pop = lambda r: noise(0.018, 900, 6500, int(r.integers(1, 99))) * np.exp(-_t(0.018) * 260) * r.uniform(0.4, 1.6)
    return shape(0.3 * noise(d, 150, 900, 20) * wander(d, 6, 21) + scatter(d, 22, pop, 22), 0.15, 0.3)


def zap(d=0.45):
    t = _t(d); g = (np.random.default_rng(23).uniform(0, 1, int(d * 90) + 2) > 0.35)[(t * 90).astype(int)]
    return shape(np.sign(np.sin(2 * np.pi * 95 * t)) * 0.25 * g + noise(d, 1800, 9000, 24) * g * np.exp(-t * 5), 0.002, 0.08)


def ice(d=1.0):
    r = np.random.default_rng(25); out = np.zeros(_n(d) + _n(0.6))
    for k in range(8):
        f = r.choice([2093, 2349, 2794, 3136, 3520]); s = np.sin(2 * np.pi * f * _t(0.5)) * np.exp(-_t(0.5) * 9) * 0.3
        o = int(r.uniform(0, d * 0.7) * SR); out[o:o + len(s)] += s
    return shape(out[: _n(d)], 0.002, 0.2)


def shimmer(d=1.8):
    t = _t(d)
    x = sum(np.sin(2 * np.pi * f * t + 1.5 * np.sin(2 * np.pi * (0.6 + 0.2 * k) * t)) * 0.22 for k, f in enumerate((523.3, 784, 1174.7, 1568)))
    return shape(x, 0.5, 0.9)


def heart(d=1.6):
    out = np.zeros(_n(d))
    for t0 in np.arange(0, d - 0.35, 0.8):
        for dt, g in ((0, 1), (0.22, 0.7)):
            s = sweep(150, 55, 0.16) * np.exp(-_t(0.16) * 16) * g; o = _n(t0 + dt); out[o:o + len(s)] += s[: len(out) - o]
    return np.tanh(2.2 * out)


def buzz(d=0.9):
    t = _t(d); f = 215 + 18 * np.sin(2 * np.pi * 3.1 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return shape((np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph)) * 0.4 * wander(d, 6, 26, 0.5), 0.15, 0.3)


def birds(d):
    def one(r):
        f = r.uniform(2300, 3600); n = int(r.integers(2, 5))
        return np.concatenate([np.concatenate([sweep(f, f * r.uniform(1.1, 1.4), 0.06) * np.hanning(_n(0.06)), np.zeros(_n(0.05))]) for _ in range(n)]) * r.uniform(0.2, 0.7)
    return scatter(d, 0.7, one, 27)


def crickets(d):
    t = _t(d); return shape(np.sin(2 * np.pi * 4300 * t) * (np.sin(2 * np.pi * 26 * t) > 0) * (np.sin(2 * np.pi * 0.9 * t) > 0.1) * 0.35, 0.5, 0.5)


def swish(d=0.42):
    t = _t(d) / d; return shape(noise(d, 350, 3800, 28) * np.sin(np.pi * t) ** 2, 0.05, 0.1)


def grind(d): return shape(np.tanh(2 * noise(d, 70, 420, 29) * wander(d, 14, 30, 0.1)), 0.15, 0.3)


def air(d): return shape(noise(d, 150, 700, 31), 0.6, 0.8)


def drone(d):
    t = _t(d); return shape(sum(np.sin(2 * np.pi * f * t + p) for f, p in ((110, 0), (110.6, 1), (165, 2), (220.7, 3))) * 0.22, 1, 1)


# ---- sounds with the character of a genre (stage3d/genres.py)
def hum(d):                                       # machine room: a low electric tone with a slow beat
    t = _t(d); return shape(sum(a * np.sin(2 * np.pi * f * t + a) for f, a in ((55, .5), (110, .35), (110.7, .3), (220.4, .12), (329.6, .06))) + .10 * noise(d, 2500, 7000, 41) * wander(d, 6, 42, .2), .8, .8)


def servo(d=.42):                                 # a small motor turning the camera, with a click at the end
    t = _t(d) / d; f = 240 + 520 * np.sin(np.pi * t) ** 1.5; x = np.sin(2 * np.pi * np.cumsum(f) / SR); x = .35 * x + .18 * np.sign(x) * np.abs(x) ** .4 + .5 * noise(d, 900, 5200, 43); k = _n(.012); c = np.zeros_like(x); a = int(len(x) * .82); c[a:a + k] = np.random.default_rng(44).normal(size=k) * np.linspace(1, 0, k) ** 2
    return shape(x * np.sin(np.pi * t) ** 2 * .7 + 1.0 * c, .02, .05)


def glassy(d=1.4):                                # clean digital chime
    t = _t(d); return shape(sum(np.sin(2 * np.pi * f * t) * np.exp(-t * k) * a * (t > o) for f, k, a, o in ((1318.5, 4, .5, 0), (1975.5, 5, .35, .07), (2637, 6, .25, .14), (3951, 9, .12, .14))), .004, .3)


def ticks(d): return scatter(d, 13, lambda r: np.sin(2 * np.pi * r.choice([1800, 2400, 3200]) * _t(.016)) * np.exp(-_t(.016) * 330) * r.uniform(.3, .9), 45)


def whoomp(d=.7):                                 # a deep soft push of air
    t = _t(d) / d; return shape(np.sin(2 * np.pi * np.cumsum(120 - 70 * t) / SR) * np.sin(np.pi * t) ** 1.5 + .5 * noise(d, 60, 500, 46) * np.sin(np.pi * t) ** 2, .05, .2)


def pulse(d):                                     # a calm heartbeat far away, over warm noise
    out = .18 * noise(d, 60, 320, 47); b = heart(1.6); o = 0
    while o + len(b) < len(out): out[o:o + len(b)] += b * .8; o += _n(1.5)
    return shape(out, .5, .6)


def leaves(d=.6): return shape(noise(d, 1800, 8500, 48) * wander(d, 22, 49, .05) * np.sin(np.pi * _t(d) / d) ** 1.4, .05, .15)


SOUND = {f.__name__: f for f in (rumble, bubbles, lava, hiss, boom, thud, riser, wind, wave, drip, rain, fire, zap, ice, shimmer,
                                 heart, buzz, birds, crickets, swish, grind, air, drone, hum, servo, glassy, ticks, whoomp, pulse, leaves)}

# spoken word -> (sound, volume, seconds). First match wins; the sound lands on that word.
WORDS = [
    (r"erupt|burst|explo|blast|bang|crash|collid|impact|smash|big bang", "boom", .9, 2.4),
    (r"thunder|lightning|electric|energy|spark|zap|shock|static", "zap", .4, .45),
    (r"lava|magma|melt|boil|sticky", "lava", .6, 1.6),
    (r"gas(es)?$|steam|vapou?r|hiss|escape|breath|exhale|burp|fart|sneez", "hiss", .5, 1.2),
    (r"earthquake|plates?$|creep|mountain|stone|boulder|crack|shak", "grind", .55, 1.2),
    (r"fire|flame|burn|hotspot", "fire", .55, 1.3),
    (r"wind|blow|breeze|storm|tornado|hurricane", "wind", .6, 1.5),
    (r"ocean|sea$|seas$|waves?$|tide|shore|beach", "wave", .55, 1.7),
    (r"rain(s|drops?|ing)?$", "rain", .5, 1.4),
    (r"water|raindrop|droplet|river|drink|tear|sweat|spit|saliva|wet", "drip", .5, .5),
    (r"bubble|fizz|soda|stomach|belly|swallow", "bubbles", .6, 1.0),
    (r"ice|icy|snow|freez|frozen|frost|cold|cool|harden|crystal", "ice", .4, 1.0),
    (r"heart|blood|pulse", "heart", .7, 1.6),
    (r"bees?$|fly$|flies|wings?|insect|mosquito|buzz|humming", "buzz", .4, .9),
    (r"space|stars?$|planets?$|orbit|moon|galax|sun$|sunlight|rainbow|magic", "shimmer", .4, 1.6),
    (r"jump|bounc|hop$|hic$|hiccups?$|stretch|tickl", "boing", .5, .45),
]
BUILD = re.compile(r"^(build|grow|rises?$|rising|bigger|faster|stronger|louder|tighten|squeez|swell|pressure)")
NOT = re.compile(r"\b(not|never|no|isn't|don't|doesn't|without|if)\b", re.I)
PLACE = {"rain": ("rain", .5), "sunny": ("birds", .35), "night": ("crickets", .25), "space": ("drone", .5), "ocean": ("wave", .5),
         "underwater": ("bubbles", .4), "forest": ("birds", .5), "garden": ("birds", .45), "snow": ("wind", .45),
         "desert": ("wind", .4), "body": ("heart", .35), "indoor": ("air", .3)}
TOPIC_PLACE = [(r"volcan|earthquake|lava|magma|tectonic", ("rumble", .5)), (r"wind|tornado|hurricane|storm", ("wind", .45)),
               (r"ocean|wave|tide|sea\b", ("wave", .5)), (r"fire|flame", ("fire", .3))]


def words_of(b):
    """[(time, bare word)] of one beat, from the caption timing."""
    out = []
    for (c0, _, text, wt) in b["caps"]:
        out += [(c0 + a, re.sub(r"[^a-z']", "", w.lower())) for w, (a, _) in zip(text.split(), wt)]
    return out


def cues(spec, beats, lead, vdur):
    end, ev, big = lead + vdur, [], []
    for i, b in enumerate(beats):
        ws, used, last = words_of(b), set(), -9
        soft = b.get("tag") in ("softly", "whispers")
        for t, w in ws:
            hit = next(((n, v, d) for rx, n, v, d in WORDS if re.match("(?:" + rx + ")", w)), None)
            if not hit or hit[0] in used or (hit[0] != "boom" and (t - last < 1.0 or len(used) >= 3)):
                continue
            n, v, d = hit
            if n == "boom":
                before = " ".join(x for y, x in ws if y < t)
                if NOT.search(before) or soft:
                    n, d, v = "thud", .9, .4          # "not every eruption is a giant bang"
                else:
                    score = {"gasps": 3, "excited": 2, "amazed": 2}.get(b.get("tag"), 0) + (not re.search(re.escape(w) + r"[^.!?]*\?", b["text"].lower())) * 2 \
                        + (i > 1) - 2 * (t > lead + .85 * vdur) + .5 * any(p["type"] in ("beam", "highlight") for p in b["props"])
                    big.append((score, t, i))
            used.add(hit[0]); last = t
            ev.append([t, n, v * (.7 if soft else 1), .35 * (-1) ** len(ev), d, i])
    # ---- the main moment: the strongest burst, else the quiz answer, else the most excited line past the middle
    if big:
        score, tm, im = max(big)
    else:
        tm, im = None, None
        for i, b in enumerate(beats):
            q = next((p for p in b["props"] if p["type"] == "quiz"), None)
            if q: tm, im = b["t0"] + q["reveal"] * (b["t1"] - b["t0"]), i
        if tm is None:
            late = [i for i, b in enumerate(beats) if b["t0"] > lead + .35 * vdur and b.get("tag") in ("gasps", "amazed", "excited")]
            im = late[0] if late else int(len(beats) * .6); tm = beats[im]["t0"]
    for e in ev:
        if e[1] == "boom" and e[0] != tm: e[1], e[2], e[4] = "thud", .55, 1.0     # one real boom in a video
    if not big: ev.append([tm, "thud", .5, 0, .9, im])
    # ---- tension: into the main moment, and wherever something grows
    start = max(lead, tm - 4.2, beats[im - 1]["t0"] if im else lead)
    if tm - start > .8: ev.append([start, "riser", .6, 0, tm - start, im])
    for i, b in enumerate(beats):
        t = next((t for t, w in words_of(b) if BUILD.match(w)), None)
        if t and i not in (im, im - 1) and b["t1"] - t > 1.2 and sum(e[1] == "riser" for e in ev) < 4:
            ev.append([t, "riser", .3, 0, min(2.6, b["t1"] - t), i])
        for p in b["props"]:
            at = b["t0"] + p.get("in", 0) * (b["t1"] - b["t0"])
            if p["type"] == "quiz":
                step = (p["reveal"] - p["in"]) * (b["t1"] - b["t0"]) / 3
                ev += [[at + k * step, "tick" if k < 2 else "tock", .5, 0, 0, i] for k in range(3)]
                ev.append([b["t0"] + p["reveal"] * (b["t1"] - b["t0"]), "correct", .5, 0, 0, i])
            elif p["type"] == "label": ev.append([at, "pop", .3, 0, 0, i])
            elif p["type"] == "particles" and p.get("kind") in ("steam", "bubbles", "sparkles"):
                n = {"steam": "hiss", "bubbles": "bubbles", "sparkles": "sparkle"}[p["kind"]]
                if not any(e[1] == n and e[5] == i for e in ev):
                    ev.append([at, n, .35, .3, min(1.4, b["t1"] - at) if n != "sparkle" else 0, i])
    ev.append([end + .15, "chime", .55, 0, 0, len(beats) - 1])
    return sorted(ev, key=lambda e: e[0]), tm


def _get(name, d):
    return SOUND[name](max(d, .3)) if name in SOUND else sfx.get(name).astype(float)


def _put(out, s, t0, v, pan=0.0):
    o = max(0, int(t0 * SR)); s = s[: max(0, len(out) - o)]
    out[o:o + len(s), 0] += s * v * math.cos((pan + 1) * math.pi / 4) * 1.414
    out[o:o + len(s), 1] += s * v * math.sin((pan + 1) * math.pi / 4) * 1.414


def _save(path, x):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_f32le", path],
                   input=x.astype(np.float32).tobytes(), check=True)


def effects(spec, ev, camera, total, path):
    out = np.zeros((_n(total), 2)); own = spec.get("sound3d") or {}; mv = own.get("move") or ("swish", .22)
    for t, n, v, pan, d, _ in ev:
        s = _get(n, d); s = s / (max(np.max(np.abs(s)), (3 if n in ("boom", "riser") else 6) * np.sqrt(np.mean(s ** 2))) + 1e-9)  # long sounds sit lower
        _put(out, s, t, v, pan)
    for t in camera:                                   # camera moves: a soft swish, unless something louder is there
        if not any(abs(t - e[0]) < .35 and e[2] > .45 for e in ev): _put(out, _get(mv[0], .42 if mv[0] in ("swish", "servo") else .65), t, mv[1])
    place = next((p for rx, p in TOPIC_PLACE if re.search(rx, spec.get("topic", "").lower())), PLACE.get(spec.get("env3d"), ("air", .3))) if not own.get("bed") else own["bed"]
    L = 6.0; t = 0.0; k = 0
    while t < total:                                   # overlapping pieces, so that the background never clicks
        _put(out, _get(place[0], min(L, total - t + .5)), t, .10 * place[1], .3 * (-1) ** k); t += L - 1.2; k += 1
    fade = _n(.8); out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    _save(path, out)


# ------------------------------------------------------------------ music
def _load(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ar", str(SR), "-ac", "2", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).astype(float)


def _low(x, hz):
    sp = np.fft.rfft(x, axis=0); f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(sp / (1 + (f / hz) ** 4)[:, None], len(x), axis=0)


def music(src, tm, lead, vdur, total, path):
    """Gain points in dB. The track opens clear, sits back, builds for 5 s, drops out for a moment, hits, and ends clean."""
    x = _load(src); n = _n(total)
    on = np.nonzero(np.max(np.abs(x), axis=1) > .02)[0]; x = x[on[0]:on[-1] + 1] if len(on) else x
    xf = _n(1.5)
    while len(x) < n:                                  # join with a crossfade instead of a hard loop
        r = np.linspace(0, 1, xf)[:, None]; x = np.concatenate([x[:-xf], x[-xf:] * (1 - r) + x[:xf] * r, x[xf:]])
    x = x[:n]; x /= np.sqrt(np.mean(x ** 2)) + 1e-9; x *= 10 ** (-20 / 20)
    end = lead + vdur; b0 = max(lead + 1.5, tm - 5.0)
    pts = [(0, 2), (lead, 2), (lead + 1.2, 0), (b0, 0), (tm - .45, 4.5), (tm - .34, -40), (tm - .03, -40), (tm, 6), (tm + 1.6, 4.5),
           (tm + 4, 1), (max(tm + 4.1, end - 7), 1), (max(tm + 4.2, end - .2), 3), (max(tm + 4.3, end + .1), 5.5), (total - .9, 5), (total, -60)]
    pts = sorted(pts); t = np.arange(n) / SR
    g = 10 ** (np.interp(t, [p[0] for p in pts], [p[1] for p in pts]) / 20)
    dull = np.interp(t, [0, b0, tm - .5, tm, tm + .01], [0, 0, .9, .9, 0])[:, None]    # the build closes in, the hit opens up
    _save(path, (x * (1 - dull) + _low(x, 900) * dull) * g[:, None])


# ------------------------------------------------------------------ mix
def loudness(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", f"loudnorm=I={LUFS}:TP={PEAK}:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    j = json.loads(r[r.rindex("{"):r.rindex("}") + 1])
    return float(j["input_i"]), float(j["input_tp"])


def _level(x, f):
    """dB per frame of f samples."""
    m = np.mean(x ** 2, axis=1); m = m[: len(m) // f * f].reshape(-1, f)
    return 10 * np.log10(m.mean(1) + 1e-12)


def _hold(x, k, fn): return fn(np.lib.stride_tricks.sliding_window_view(np.pad(x, k, mode="edge"), 2 * k + 1), axis=1)


def under(bed, voice, margin, tm):
    """Turn the bed down wherever someone speaks, to `margin` dB below that phrase. The main moment may come closer."""
    f = _n(.05); v, b = _hold(_level(voice, f), 8, np.max), _hold(_level(bed, f), 1, np.max)
    t = np.arange(len(v)) * .05
    room = np.where((t >= tm - .05) & (t < tm + 1.5), 11 * np.exp(-np.maximum(0, t - tm) / .5), 0)
    g = np.where(v > -40, np.minimum(0, v - margin + room - b), 0)
    k = np.hanning(7); g = np.convolve(np.pad(_hold(g, 2, np.min), 3, mode="edge"), k / k.sum(), "valid")
    return bed * (10 ** (np.interp(np.arange(len(bed)) / f, np.arange(len(g)) + .5, g) / 20))[:, None]


def mix(voice, music_wav, fx_wav, tm, lead, total, base):
    """-> path of the finished stereo wav."""
    n = _n(total); out = base + ".mix.wav"
    fit = lambda x: np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0)))
    x, mu = fit(_load(fx_wav)), fit(_load(music_wav)) if music_wav else np.zeros((n, 2))
    if voice:
        v = _load(voice) * 10 ** ((-16 - loudness(voice)[0]) / 20)
        v = fit(np.concatenate([np.zeros((_n(lead), 2)), v]))
        x = v + under(x, v, 15, tm) + under(mu, v, 18, tm)
    else:
        x = x + mu
    _save(out + ".raw.wav", x)
    g = LUFS - loudness(out + ".raw.wav")[0]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", out + ".raw.wav", "-af",
                    f"volume={g:.2f}dB,aresample=176400,alimiter=limit={10 ** (PEAK / 20):.3f}:attack=3:release=60:level=false,aresample={SR}", out], check=True)
    return out


def build(spec, beats, camera, lead, vdur, total, base):
    ev, tm = cues(spec, beats, lead, vdur)
    print("sound: main moment %.1f s;" % tm, " ".join(f"{e[0]:.1f}:{e[1]}" for e in ev), flush=True)
    fx, mu = base + ".fx.wav", None
    effects(spec, ev, camera, total, fx)
    if spec.get("music"):
        mu = base + ".music.wav"; music(spec["music"], tm, lead, vdur, total, mu)
    return mix(spec.get("voice"), mu, fx, tm, lead, total, base)
