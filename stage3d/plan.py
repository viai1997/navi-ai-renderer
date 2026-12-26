"""The 3D story plan: timing, animation channels and the camera. Pure Python + numpy, no Blender.

A plan is plain data (JSON), never code, so a plan written by a language model cannot run anything on the renderer.
"""
import bisect, math, re
import numpy as np

LEAD, TAIL = 0.0, 0.9


def norm(w): return re.sub(r"[^a-z0-9]", "", w.lower())


def num(x, d=0.0):
    try:
        x = float(x); return x if math.isfinite(x) else d
    except Exception: return d


def vec(x, d=(0, 0, 0)):
    if isinstance(x, np.ndarray) and x.size == 3: return x.astype(float)
    if isinstance(x, (int, float, np.number)): return np.ones(3) * num(x)
    if isinstance(x, (list, tuple)) and len(x) >= 2:
        x = [num(q) for q in x[:3]]; return np.array(x + [0.0] * (3 - len(x)))
    return np.array(d, float)


def ease(a): a = np.clip(a, 0, 1); return a * a * a * (a * (a * 6 - 15) + 10)
def ease_out(a): a = np.clip(a, 0, 1); return 1 - (1 - a) ** 3
def ease_in(a): a = np.clip(a, 0, 1); return a ** 2.2
def back(a): a = np.clip(a, 0, 1); c = 1.25; return 1 + (c + 1) * (a - 1) ** 3 + c * (a - 1) ** 2
EASE = {"smooth": ease, "out": ease_out, "in": ease_in, "back": back, "linear": lambda a: np.clip(a, 0, 1)}


def time_beats(beats, words, total):
    """Give every beat its start, end and word times. words: [[word, start, end]...] in script order."""
    k = 0
    for i, b in enumerate(beats):
        n = len(re.findall(r"[A-Za-z0-9'’]+", b.get("text", ""))); b["w"] = words[k:k + n]; k += n
        b["t0"] = b["w"][0][1] if b["w"] else (beats[i - 1]["t1"] if i else 0)
        b["t1"] = b["w"][-1][2] if b["w"] else b["t0"] + 2
    for i, b in enumerate(beats):
        b["t0"] = 0.0 if i == 0 else max(0, b["t0"] - 0.18)
    for i, b in enumerate(beats): b["t1"] = beats[i + 1]["t0"] if i + 1 < len(beats) else total
    return beats


def when(b, at, d=0.0):
    """'at' is a spoken word of the beat, or a fraction 0..1 of it."""
    if isinstance(at, str) and at.strip():
        ws = [norm(w) for w in at.split()]
        for i in range(len(b["w"])):
            if all(i + j < len(b["w"]) and norm(b["w"][i + j][0]) == ws[j] for j in range(len(ws))): return b["w"][i][1]
        for w in b["w"]:
            if len(ws[0]) > 3 and norm(w[0]).startswith(ws[0][:4]): return w[1]
        return b["t0"] + d * (b["t1"] - b["t0"])
    if isinstance(at, (int, float)): return b["t0"] + min(1, max(0, num(at))) * (b["t1"] - b["t0"])
    return b["t0"] + d * (b["t1"] - b["t0"])


class Channels:
    """Values that move over time: (target, channel) -> list of (start, length, value, ease)."""
    def __init__(self): self.c = {}

    def add(self, tgt, ch, t, d, v, e="smooth"):
        self.c.setdefault((tgt, ch), []).append((t, max(1e-3, d), v, e)); self.c[(tgt, ch)].sort(key=lambda q: q[0])

    def get(self, tgt, ch, base, t):
        v = base
        for t0, d, x, e in self.c.get((tgt, ch), ()):
            if t <= t0: break
            v = v + (x - v) * EASE[e]((t - t0) / d)
        return v

    def has(self, tgt, ch): return (tgt, ch) in self.c


# ------------------------------------------------------------------ camera
FOV = math.radians(34)          # vertical
SAFE = (0.94, 0.30, 0.80)        # width share, top and bottom of the picture area (captions above, status line below)
CY = (SAFE[1] + SAFE[2]) / 2     # the camera looks at this height of the frame (lens shift)
ANGLES = {"front": (0, 14), "left": (-38, 18), "right": (38, 18), "top": (20, 62), "low": (15, -8), "high": (-25, 38), "side": (75, 12), "back": (180, 20)}


def look(az, el):
    a, e = math.radians(az), math.radians(el); f = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    r = np.array([math.cos(a), math.sin(a), 0]); return f, r, np.cross(f, r)          # towards camera, right, up


def fit(pts, az, el, zoom=1.0, aspect=9 / 16):
    """Aim point and distance that place these points inside the safe part of a portrait frame."""
    f, r, u = look(az, el); pts = np.asarray(pts, float); c = (pts.max(0) + pts.min(0)) / 2; hv = math.tan(FOV / 2); hw = hv * aspect * SAFE[0]; hh = hv * (SAFE[2] - SAFE[1])
    dist = 5.0
    for _ in range(12):
        q = pts - c; z = np.maximum(dist - q @ f, .05); x, y = q @ r / z, q @ u / z
        c = c + r * (x.max() + x.min()) / 2 * dist * .8 + u * (y.max() + y.min()) / 2 * dist * .8
        k = max((x.max() - x.min()) / 2 / hw, (y.max() - y.min()) / 2 / hh); dist = float(np.clip(dist * (.35 + .65 * k), .25, 80))
    return c, dist / max(.2, zoom)


class Camera:
    """One unbroken move: each beat has a shot, and the camera glides from shot to shot and keeps drifting."""
    def __init__(self): self.shots = []

    def add(self, t0, t1, c, dist, az, el, move, glide):
        if self.shots:                       # turn the short way round
            p = self.shots[-1]["az"]
            while az - p > 180: az -= 360
            while az - p < -180: az += 360
        self.shots.append(dict(t0=t0, t1=t1, c=np.array(c, float), ld=math.log(dist), az=az, el=el, move=move, glide=glide))

    def _shot(self, s, t):
        u = (t - s["t0"]) / max(.5, s["t1"] - s["t0"]); u = min(u, 1.6); D = max(.5, s["t1"] - s["t0"]); m = s["move"]
        az, el, ld = s["az"], s["el"], s["ld"]
        k = {"push": (3, 0, -.16), "pull": (3, 0, .16), "orbit": (min(8 * D, 42), 0, -.03), "orbit_left": (-min(8 * D, 42), 0, -.03),
             "rise": (3, 10, 0), "sink": (3, -9, -.04), "still": (1.2, 0, -.02)}.get(m, (min(4 * D, 16), 0, -.05))
        if el > 45: k = (max(-4, min(4, k[0])), k[1] * .5, k[2])          # from above, turning the picture makes people dizzy
        return np.r_[s["c"], ld + k[2] * (u - .4), az + k[0] * (u - .4), el + k[1] * (u - .4)]

    def at(self, t):
        q = self._shot(self.shots[0], t)
        for s in self.shots[1:]:
            if t <= s["t0"]: break
            q = q + (self._shot(s, t) - q) * ease((t - s["t0"]) / s["glide"])
        return q[:3], math.exp(q[3]), q[4], q[5]
