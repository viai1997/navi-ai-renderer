"""Turns a 3D story plan into objects, effects and a camera, all as numpy data. blend.py draws it; check.py inspects it."""
import copy, math
import numpy as np
import shapes as S
from plan import Channels, Camera, ANGLES, fit, look, when, vec, num, ease, ease_out, ease_in, back, EASE

I4 = np.eye(4)


def mat4(at=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    m = np.eye(4); m[:3, :3] = S.rot(rot) * np.maximum(1e-5, vec(scale, (1, 1, 1))); m[:3, 3] = at; return m


class Part:
    def __init__(self, name, mesh, material, color=None, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, fill=None, hidden=False, nofit=False, dynamic=None, pose=None):
        self.tex = self.gait = None              # a painted coat (picture, holes, roughness); its own movement (mode, seconds, stride, turns -> points)
        self.burst = self.follow = None; self.share, self.reveal = 1.0, False        # where it goes when the object explodes; the part whose turning or shaking it shares
        self.pose = pose                      # level (0..1) -> extra (move, turn, scale), for ready-made movements
        self.name, self.mesh, self.material, self.color = name, mesh, material, color
        self.at, self.rot, self.scale = vec(at), vec(rot), vec(scale, (1, 1, 1))
        self.fill, self.hidden, self.nofit, self.dynamic = fill, hidden, nofit, dynamic
        lo, hi = mesh["v"].min(0), mesh["v"].max(0); self.box = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2], 1] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


class Obj:
    def __init__(self, oid, parts, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, anchors=None):
        self.id, self.parts, self.anchors = oid, parts, anchors or {}
        self.at, self.rot, self.scale = vec(at), vec(rot), vec(scale, (1, 1, 1))


# ------------------------------------------------------------------ building objects from the plan
def shape_mesh(p, seed=0):
    k = str(p.get("shape", "ball")).lower(); r = abs(num(p.get("r"), 0)); size = p.get("size"); h = abs(num(p.get("h"), 0))
    sz = np.maximum(1e-3, np.abs(vec(size, (1, 1, 1)))) if size is not None else (np.array([2 * r, 2 * r, h or 2 * r]) if r else np.ones(3)); arc = 360 - min(300, max(0, num(p.get("cut"), 0)))
    if k in ("ball", "sphere", "ellipsoid"):
        if arc < 359:
            a = np.linspace(-math.pi / 2, math.pi / 2, 40); m = S.revolve(np.c_[np.cos(a), np.sin(a)], 72, arc); m["v"] = m["v"] * sz / 2; return m
        return S.ellipsoid(sz)
    if k in ("box", "cube"): return S.rounded_box(sz, num(p.get("round"), min(sz) * .12))
    if k in ("cylinder", "disc", "disk", "cone", "capsule", "dome", "lathe", "bowl", "shell"):
        R, H = sz[0] / 2, sz[2]; b = min(R, H) * .12
        if k == "cone": r2 = abs(num(p.get("r2"), 0)); prof = [(0, 0), (R, 0), (R, .001), (max(r2, 1e-3), H - 1e-3), (max(r2, 1e-3), H), (0, H)]
        elif k == "capsule": a = np.linspace(-math.pi / 2, 0, 12); g = np.linspace(0, math.pi / 2, 12); Z = max(0, H / 2 - R); prof = [(R * math.cos(x), R * math.sin(x) - Z) for x in a] + [(R * math.cos(x), R * math.sin(x) + Z) for x in g]
        elif k == "dome": a = np.linspace(0, math.pi / 2, 24); prof = [(0, 0)] + [(R * math.cos(x), H * math.sin(x)) for x in a]
        elif k in ("bowl", "shell"):
            a = np.linspace(-math.pi / 2, 0 if k == "bowl" else math.pi / 2, 30); w = 1 - max(.02, num(p.get("wall"), .1)); prof = [(R * math.cos(x), R * math.sin(x)) for x in a]
            prof += [(R * w * math.cos(x), R * w * math.sin(x)) for x in a[::-1]]
        elif k == "lathe":
            q = [(abs(num(a[0])), num(a[1])) for a in p.get("profile", []) if isinstance(a, (list, tuple)) and len(a) >= 2] or [(0, 0), (R, 0), (R, H), (0, H)]
            if p.get("smooth", True) and len(q) > 2: q = S.catmull([(a, 0, b) for a, b in q], 60)[:, [0, 2]].tolist()
            prof = ([(0, q[0][1])] if q[0][0] > 1e-3 else []) + [tuple(a) for a in q] + ([(0, q[-1][1])] if q[-1][0] > 1e-3 and not p.get("open") else [])
        else:
            a = np.linspace(0, math.pi / 2, 5); prof = [(0, 0)] + [(R - b + b * math.sin(x), b - b * math.cos(x)) for x in a] + [(R - b + b * math.cos(x), H - b + b * math.sin(x)) for x in a] + [(0, H)]
        m = S.revolve(prof, 80, arc); m["v"][:, 1] *= sz[1] / sz[0] if k != "lathe" else 1
        if k in ("cylinder", "disc", "disk", "cone") and not p.get("base"): m["v"][:, 2] -= H / 2
        return m
    if k in ("prism", "hexagon"):
        n = 6 if k == "hexagon" else int(np.clip(num(p.get("sides"), 6), 3, 12)); m = S.extrude([(math.cos(S.TAU * i / n + math.pi / n) * sz[0] / 2, math.sin(S.TAU * i / n + math.pi / n) * sz[1] / 2) for i in range(n)], sz[2], num(p.get("round"), .02)); m["v"] = m["v"][:, [0, 2, 1]]; m["f"] = [f[:, ::-1] for f in m["f"]]; m["s"] = S.height_s(m["v"]); return m
    if k in ("ring", "torus"):
        R = r or sz[0] / 2; w = num(p.get("wire"), R * .15); a = np.linspace(0, S.TAU, 97); return S.tube(np.c_[R * np.cos(a), R * np.sin(a), 0 * a], w, seg=18, smooth_path=False)
    if k in ("tube", "rod", "pipe", "wire", "arrow"):
        P = [vec(q) for q in (p.get("path") or [[0, 0, -.5], [0, 0, .5]]) if isinstance(q, (list, tuple))]; P = P if len(P) > 1 else [np.zeros(3), np.array([0, 0, 1.])]; w = r or .06
        if p.get("open"): return half_pipe(P, w)
        if k == "arrow":
            C = S.catmull(P, 60); L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); hd = min(.45, 4.5 * w / L)
            return S.tube(P, w, n=80, rad=lambda u: np.where(u < 1 - hd, w, np.maximum(2.6 * w * (1 - u) / hd, .001)))
        return S.tube(P, w, num(p.get("r2"), w) if "r2" in p else None)
    if k == "coil": return S.coil(num(p.get("r_in"), .3), r or sz[0] / 2, max(1, min(24, num(p.get("turns"), 8))), num(p.get("wire"), .04), h)
    if k in ("plate", "extrude", "flat"):
        o = [(num(a[0]), num(a[1])) for a in p.get("outline", []) if isinstance(a, (list, tuple)) and len(a) >= 2]
        o = o if len(o) > 2 else [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
        if p.get("smooth"): o = S.smooth_outline(o)
        return S.extrude(o, max(.01, num(p.get("depth"), .15)), num(p.get("round"), .03))
    if k == "blob":
        q = []
        for b in p.get("balls", []): q.append(("ball", vec(b.get("at")), np.maximum(.02, np.abs(vec(b.get("size"), (1, 1, 1)))) / 2 if "size" in b else max(.02, num(b.get("r"), .3))))
        for b in p.get("rods", []): q.append(("rod", vec(b.get("from")), vec(b.get("to")), max(.015, num(b.get("r"), .1)), max(.015, num(b.get("r2"), num(b.get("r"), .1)))))
        return S.blob(q or [("ball", (0, 0, 0), .5)], 76, max(.01, num(p.get("melt"), .1)), num(p.get("rough"), 0), seed)
    if k in ("lump", "rock", "cloud", "bush"): m = S.lumpy(seed, num(p.get("rough"), .28)); m["v"] = m["v"] * sz / 2; m["s"] = S.height_s(m["v"]); return m
    return S.ellipsoid(sz)


def half_pipe(P, w, wall=.16):
    """A pipe or tunnel sliced open towards the viewer, so that what is inside can be seen."""
    C = S.catmull(P, 90) - (0, w * .97, 0); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9; B = np.array([0, 1., 0]) - T * T[:, 1:2]; B /= np.linalg.norm(B, axis=1)[:, None] + 1e-9; N = np.cross(T, B); a = np.radians(np.linspace(-96, 96, 26)); q = np.r_[np.c_[np.cos(a), np.sin(a)], np.c_[np.cos(a[::-1]), np.sin(a[::-1])] * (1 - wall)]; k = len(q)
    v = (C[:, None] + w * (B[:, None] * q[None, :, :1] + N[:, None] * q[None, :, 1:])).reshape(-1, 3); E = np.array(S.earclip(q)); f = [S.grid_faces(len(C), k, wrap_v=True), E[:, ::-1], E + (len(C) - 1) * k]; return S.mesh(v, f, True, s=np.repeat(np.linspace(0, 1, len(C)), k), sharp=40)


def repeat_spots(rp, seed, at=(0, 0, 0)):
    """'repeat' puts copies of a part on a ring, a grid or at random. Returns [(offset, turn about z, scale)]."""
    if not isinstance(rp, dict): return [((0, 0, 0), 0, 1)]
    if "ring" in rp:
        n = int(np.clip(num(rp["ring"], 6), 1, 120)); r = num(rp.get("r"), 1); a0 = num(rp.get("start"), 0)
        return [((r * math.cos(math.radians(a0) + S.TAU * i / n), r * math.sin(math.radians(a0) + S.TAU * i / n), 0), 360 * i / n + a0, 1) for i in range(n)]
    if "grid" in rp:
        g = [int(np.clip(q, 1, 24)) for q in vec(rp["grid"], (3, 3, 1)) + (0, 0, 0)]; g = [max(1, q) for q in g]; gap = vec(rp.get("gap", 1), (1, 1, 1)); j = num(rp.get("jitter"), 0); R = np.random.default_rng(seed)
        a = np.abs(vec(at)); c0 = np.where(a < np.abs(gap) / 2, (np.array(g) - 1) / 2, 0)       # placed at the middle = grown both ways, placed at a corner = grown from there
        out = [(tuple((np.array([x, y, z]) - c0) * gap + R.uniform(-1, 1, 3) * j * gap), 0, 1) for x in range(g[0]) for y in range(g[1]) for z in range(g[2])]
        return out[:400]
    if "scatter" in rp:
        n = int(np.clip(num(rp["scatter"], 10), 1, 300)); b = vec(rp.get("box", 1), (1, 1, 1)); R = np.random.default_rng(seed)
        return [(tuple(R.uniform(-.5, .5, 3) * b), R.uniform(0, 360), R.uniform(.7, 1.25)) for _ in range(n)]
    return [((0, 0, 0), 0, 1)]


def merge(ms):
    v, f, s, k = [], [], [], 0
    for m in ms: v.append(m["v"]); f += [q + k for q in m["f"]]; s.append(m["s"]); k += len(m["v"])
    return {"v": np.concatenate(v), "f": f, "smooth": ms[0]["smooth"], "s": np.concatenate(s), "col": None, "sharp": ms[0]["sharp"]}


def generic(o, seed):
    parts = []
    for i, p in enumerate(o.get("parts") or [o]):
        if not isinstance(p, dict): continue
        m = shape_mesh(p, seed + i); at, r, sc = vec(p.get("at")), vec(p.get("rot")), p.get("scale", 1); rp = p.get("repeat"); name = str(p.get("name") or f"p{i}")
        if p is o: at, r, sc = np.zeros(3), np.zeros(3), 1
        if rp:
            ms = []
            for off, turn, k in repeat_spots(rp, seed + 31 * i, at):
                q = copy.copy(m); M = mat4(off, (0, 0, turn), k) @ mat4((0, 0, 0), r, sc); q["v"] = m["v"] @ M[:3, :3].T + M[:3, 3]; ms.append(q)
            m, r, sc = merge(ms), (0, 0, 0), 1
        f = p.get("fill"); f = None if f in (None, False) else (1.0 if f is True else num(f, 1))
        parts.append(Part(name, m, str(p.get("material", "plastic")).lower(), p.get("color"), at + .0011 * (i % 9) * np.array((.6, -1, .8)),     # never two faces in exactly one plane
                          r, sc, f, bool(p.get("hidden"))))
    return parts, {}


# ------------------------------------------------------------------ ready-made models
def k_block(o, seed):
    size = np.maximum(.2, vec(o.get("size", (4, 3, 2)), (4, 3, 2))); top = o.get("top", "grass"); top = top if top in S.TOPS else "rock"
    import looks_rgb as LR
    lay = [((LR.rgb(q[0]) if str(q[0]) not in S.TOPS else q[0]), max(.02, num(q[1], 1))) for q in (o.get("layers") or []) if isinstance(q, (list, tuple)) and len(q) >= 2]
    lay = lay or [("soil", .5), ((.24, .15, .09), 1), ((.17, .13, .12), 1.2), ((.12, .10, .105), 1.4)]
    fe = [f for f in (o.get("features") or []) if isinstance(f, dict)]; parts = []
    halves = ("back", "front") if o.get("cut") else (None,)
    for hf in halves:
        ms = S.block(size, lay, top, fe, hf, seed); q = _join(ms); ro = o.get("rest_on")
        if ro: ro = sorted((num(a[0]), num(a[-1])) for a in ro if isinstance(a, (list, tuple))); q["v"][:, 2] = np.maximum(q["v"][:, 2], np.interp(q["v"][:, 0], [a[0] for a in ro], [a[1] for a in ro]))
        parts.append(Part(hf or "ground", q, "vcol", nofit=hf == "front"))
    if o.get("water") is not None:
        z = num(o["water"]); m = S.rounded_box((size[0] * .998, size[1] * .998, max(.05, z + size[2] * .3)), .01); m["v"][:, 2] += (z - size[2] * .3) / 2
        if o.get("cut"): m["v"][:, 1] = np.maximum(m["v"][:, 1], 0)
        parts.append(Part("water", m, "water"))
    zt = float(S.feature_height(np.zeros((1, 1)), np.zeros((1, 1)), fe, seed)[0, 0])
    return parts, {"top": (0, 0, zt)}


def _join(ms):
    v, f, c, k = [], [], [], 0
    for m in ms: v.append(m["v"]); f += [q + k for q in m["f"]]; c.append(m["col"]); k += len(m["v"])
    v = np.concatenate(v); return S.mesh(v, f, True, col=np.concatenate(c), sharp=50)


def k_volcano(o, seed):
    sh = o.get("style") == "shield"; h, R, cr = (.85, 2.25, .07) if sh else (num(o.get("h"), 1.75), 1.85, .13); size = (4.4, 3.2, 2.7)
    fe = [{"type": "peak", "at": (0, 0), "h": h, "r": R, "crater": cr, "steep": 1.25 if sh else 1.5}]
    if sh: lay = [("basalt", .5), ((.085, .07, .07), .7), ((.12, .085, .075), .8), ((.07, .065, .075), 1.0)]; top = "basalt"
    else: lay = [((.17, .125, .10), .28), ((.085, .075, .075), .26), ((.21, .135, .09), .3), ((.11, .09, .085), .32), ((.25, .165, .105), .5), ((.155, .115, .10), .8), ((.095, .08, .085), 1.1)]; top = o.get("top", "mountain")
    parts = [Part(n, _join(S.block(size, lay, top, fe, n, seed, n=170)), "vcol", nofit=n == "front") for n in ("back", "front")]
    zc = -1.72; vent = float(S.feature_height(np.zeros((1, 1)), np.zeros((1, 1)), fe, seed)[0, 0]) + .02
    parts.append(Part("chamber", S.blob([("ball", (0, .02, zc), (.92, .42, .40)), ("ball", (-.55, .02, zc - .12), (.5, .34, .3)), ("ball", (.55, .02, zc + .06), (.55, .36, .3)), ("rod", (0, .02, zc + .2), (0.02, .02, zc + .75), .30, .12)], 84, .16, .02, seed), "lava", fill=1.0))
    path = [(0, .02, zc + .3), (.05, .02, zc + .85), (-.04, .02, (zc + vent) / 2 + .15), (.03, .02, vent - .55), (0, 0, vent)]
    parts.append(Part("conduit", S.tube(path, .12, n=90, seg=22, rad=lambda u: .12 - .035 * u + .05 * np.clip((u - .86) / .14, 0, 1) ** 2 + .012 * np.sin(u * 40)), "lava", fill=1.0))
    parts.append(Part("rivers", _rivers(fe, seed, R, cr), "lava", fill=0.0, nofit=True))
    if o.get("water") is not None: m = S.rounded_box((size[0] * 1.002, size[1] * 1.002, .5), .02); m["v"][:, 2] += num(o["water"], .12) - .25; parts.append(Part("water", m, "water", nofit=True))
    return parts, {"vent": (0, 0, vent), "chamber": (0, -.35, zc), "conduit": (0, -.1, (zc + vent) / 2), "path": path}


def _rivers(fe, seed, R, cr):
    rng = np.random.default_rng(seed + 5); ms = []
    H = lambda x, y: float(S.feature_height(np.array([[x]]), np.array([[y]]), fe, seed)[0, 0])
    for a0 in (-95, -62, -128, -20, 200, 60, 120):
        a = math.radians(a0 + rng.uniform(-8, 8)); r = np.linspace(cr * R * .55, R * rng.uniform(.62, .95), 46); w = np.cumsum(rng.normal(0, .022, 46)) * np.linspace(0, 1.6, 46)
        x, y = r * np.cos(a + w), r * np.sin(a + w); x, y = x, np.clip(y, -1.5, 1.5); z = np.array([H(i, j) for i, j in zip(x, y)]) + .035
        ms.append(S.tube(np.c_[x, y, z], .075, smooth_path=False, flat=.55, seg=12, rad=lambda u, q=rng.uniform(.05, .09): q * (.35 + .9 * u ** .6) * np.clip((1 - u) * 9, .25, 1)))
    return merge(ms)


def k_slab(o, seed):
    P = [(num(q[0]), num(q[-1])) for q in o.get("path", []) if isinstance(q, (list, tuple)) and len(q) >= 2]; P = P if len(P) > 1 else [(-3, 0), (0, 0), (3, 0)]
    import looks_rgb as LR
    kw = dict(thick=num(o.get("thick"), .35), depth=num(o.get("depth"), 2.4), seed=seed)
    if o.get("color"): kw["color"] = LR.rgb(o["color"])
    if o.get("top"): kw["top"] = S.TOPS[o["top"]][1] if o["top"] in S.TOPS else LR.rgb(o["top"])
    return [Part("slab", S.slab(P, **kw), "vcol", dynamic=("slide", lambda s: S.slab(P, slide=s, **kw)))], {}


def k_earth(o, seed):
    m = S.ellipsoid((2, 2, 2), 160, 96); v = m["v"]; lon = np.arctan2(v[:, 1], v[:, 0]); m["uv"] = np.c_[(lon / S.TAU + .5) % 1, np.arcsin(np.clip(v[:, 2], -1, 1)) / math.pi + .5]
    p = [Part("globe", m, "earth")]
    if o.get("cut", False):
        pass
    p.append(Part("air", S.ellipsoid((2.05, 2.05, 2.05), 96, 64), "air", nofit=True)); return p, {}


KINDS = {"block": k_block, "volcano": k_volcano, "slab": k_slab, "earth": k_earth}


def maker(kind):
    from library import LIB
    from devices import DEVICES
    import real
    k = str(kind or "").lower().strip()
    if k in ("trunk", "tree trunk"): return real.trunk
    if k in ("woodpecker skull", "woodpecker_skull"): return real.skull
    if k == "animal" or real.has(k): return lambda o, s: real.animal(o, s) if real.has(o.get("species") or o.get("kind")) else LIB["animal"](o, s)
    return KINDS.get(k) or LIB.get(k) or DEVICES.get(k) or generic


# ------------------------------------------------------------------ effects
class Fx:
    """points(t) -> pos (n,3), radius (n,), heat (n,)  |  mats(t) -> matrices for a few shared lumps  |  light(t) -> (pos, energy)"""
    kind, mesh, look, color, light = "points", None, "ball", (.8, .8, .8), None
    def life(self, t): return float(np.clip((t - self.t0) / .3, 0, 1) * np.clip((self.t1 + .5 - t) / .5, 0, 1))
    kill = 1e9                                   # when the set changes, nothing of the old one stays in the air
    def on(self, t): return self.t0 - .01 <= t <= min(self.t1 + self.tail, self.kill)
    def fade(self, t): return float(np.clip((self.kill - t) / .4, 0, 1))
    tail = .5


FLOW = {"heat": ("glow", (1, .22, .03), .035), "electric": ("glow", (1, .78, .15), .035), "light": ("glow", (1, .9, .55), .025), "gas": ("bubble", (.85, .93, 1), .05), "bubbles": ("bubble", (.85, .93, 1), .05),
        "water": ("water", (.10, .45, .95), .05), "blood": ("ball", (.75, .03, .04), .06), "food": ("ball", (.75, .45, .15), .07), "air": ("bubble", (.6, .85, 1), .035), "sound": ("glow", (.2, .8, .8), .03),
        "dots": ("ball", (.8, .8, .85), .045), "lava": ("lava", (1, .3, .05), .06), "cold": ("glow", (.15, .55, 1), .03), "signal": ("glow", (.15, .95, .75), .035), "smell": ("bubble", (.7, 1, .5), .04)}


class Flow(Fx):
    """Little things travelling along a path."""
    def __init__(s, t0, t1, path, kind="dots", color=None, count=26, size=1.0, speed=1.0, spread=.12, grow=0.0, seed=0, fr=None, trail=0):
        s.t0, s.t1 = t0, t1; s.look, s.color, r = FLOW.get(kind, FLOW["dots"]); s.color = color or s.color; s.trail = trail if s.look in ("glow", "ball") and kind not in ("blood", "food") else 0; s.C = S.catmull(path, 120); R = np.random.default_rng(seed)
        s.L = np.linalg.norm(np.diff(s.C, axis=0), axis=1).sum(); s.n = int(np.clip(count, 3, 220)); s.p = (np.arange(s.n) + R.uniform(0, .8, s.n)) / s.n; s.v = .55 * speed / max(.4, s.L) * R.uniform(.85, 1.15, s.n)
        a, q = R.uniform(0, S.TAU, s.n), spread * np.sqrt(R.uniform(0, 1, s.n)); T, N, B = S.frames(s.C); s.N, s.B, s.a, s.q = N, B, a, q; s.r = r * size * R.uniform(.6, 1.25, s.n); s.g = grow; s.fr = fr
        if s.trail: s.k = s.n; s.n = s.k * s.trail * 2; s.r = s.r * .34
    def points(s, t):
        if not s.trail: return s.spots(t, 0)
        m = 2 * s.trail; q = [s.spots(t, .0085 * i / max(.4, s.L)) for i in range(m)]        # a pulse of light: a bright head and a thinning tail
        return np.concatenate([a[0] for a in q]), np.concatenate([a[1] * (1 - i / m) ** .8 for i, a in enumerate(q)]), np.concatenate([a[2] for a in q])
    def spots(s, t, back):
        u = (s.p + s.v * (t - s.t0)) % 1 - back; u = np.where(u < 0, 0, u); x = u * 119; i = np.minimum(x.astype(int), 118); f = (x - i)[:, None]; P = s.C[i] * (1 - f) + s.C[i + 1] * f; a = s.a + .8 * t
        P = P + s.q[:, None] * (s.N[i] * np.cos(a)[:, None] + s.B[i] * np.sin(a)[:, None])
        if s.fr is not None: M = s.fr(t); P = P @ M[:3, :3].T + M[:3, 3]
        return P, s.r * np.clip(u * 8, 0, 1) * np.clip((1 - u) * 8, 0, 1) * (1 + s.g * u) * s.life(t), 1 - .5 * u


class Swarm(Fx):
    """Particles drifting inside a ball-shaped space: bubbles in magma, molecules, microbes."""
    def __init__(s, t0, t1, c, size, kind="dots", color=None, count=40, pr=1.0, rise=0.0, grow=0.0, seed=0, fr=None, speed=1.0):
        s.t0, s.t1 = t0, t1; s.look, s.color, r = FLOW.get(kind, FLOW["dots"]); s.color = color or s.color; R = np.random.default_rng(seed); s.n = int(np.clip(count, 3, 220))
        d = R.normal(size=(s.n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; s.P = d * R.uniform(0, 1, s.n)[:, None] ** .45 * .9; s.c, s.z = np.array(c, float), np.array(size, float); s.r = r * pr * R.uniform(.45, 1.35, s.n); s.f = R.uniform(.4, 1.1, (s.n, 3)) * speed; s.o = R.uniform(0, 6, (s.n, 3)); s.rise, s.g, s.fr = rise, grow, fr
    def points(s, t):
        w = t - s.t0; P = s.P + .10 * np.sin(s.o + s.f * 2.2 * w); g = np.ones(s.n)
        if s.rise: z = (P[:, 2] + 1 + s.rise * s.f[:, 0] * w) % 2; e = np.clip(z * 5, 0, 1) * np.clip((2 - z) * 5, 0, 1); lim = np.sqrt(np.clip(1 - (z - 1) ** 2, .02, 1)); P[:, 0] *= lim; P[:, 1] *= lim; P[:, 2] = z - 1; g = e
        P = s.c + P * s.z
        if s.fr is not None: M = s.fr(t); P = P @ M[:3, :3].T + M[:3, 3]
        return P, s.r * g * (1 + s.g * ease(w / max(.5, s.t1 - s.t0))) * s.life(t), np.ones(s.n)


class Fountain(Fx):
    """Blobs thrown out of a hole that fall back in arcs."""
    look, tail = "lava", 2.2
    def __init__(s, t0, t1, at, height=1.8, spread=.5, n=260, size=1.0, kind="lava", color=None, seed=0, light=True, fr=None):
        s.t0, s.t1, s.at = t0, t1, np.array(at, float); R = np.random.default_rng(seed); s.n = n; s.g = 3.2; v = math.sqrt(2 * s.g * max(.1, height)); a = R.uniform(0, S.TAU, n); q = R.uniform(0, 1, n) ** .7 * spread; q[: int(n * .4)] *= .28
        s.V = np.c_[np.cos(a) * q * v * .55, np.sin(a) * q * v * .55, v * R.uniform(.55, 1.0, n) * (1 - .25 * q)]; s.lf = 2 * s.V[:, 2] / s.g * 1.12; s.ph = R.uniform(0, 1, n); s.r = .030 * size * (.5 + 1.5 * R.uniform(0, 1, n) ** 2.5); s.fr = fr
        if kind != "lava": s.look, s.color, _ = FLOW.get(kind, FLOW["dots"]); s.color = color or s.color; light = False
        s.lit = light; s.streak = s.look == "lava"
        if s.streak: s.n = 3 * n; s.r = s.r * .82
    def points(s, t):
        if not s.streak: return s.spots(t, t)
        q = [s.spots(t, t - d) for d in (0, .020, .042)]                     # hot drops fly as short streaks, not as balls
        return np.concatenate([x[0] for x in q]), np.concatenate([x[1] * k for x, k in zip(q, (1, .8, .55))]), np.concatenate([x[2] - d for x, d in zip(q, (0, .06, .14))])
    def spots(s, now, t):
        k = np.floor((now - s.t0) / s.lf + s.ph); born = s.t0 + (k - s.ph) * s.lf; a = np.maximum(t - born, 0); ok = (born >= s.t0 - 1e-6) & (born <= s.t1)
        P = s.V * a[:, None]; P[:, 2] -= .5 * s.g * a * a; P = P + s.at; u = a / s.lf
        if s.fr is not None: M = s.fr(t); P = P @ M[:3, :3].T + M[:3, 3]
        return P, s.r * ok * np.clip(u * 12, 0, 1) * np.clip((1 - u) * 6, 0, 1) * (1.5 - .6 * u), np.clip(1.15 - 1.0 * u, 0, 1)
    def light(s, t):
        if not s.lit or not s.on(t): return None
        e = np.clip((t - s.t0) / .25, 0, 1) * np.clip((s.t1 + .8 - t) / .8, 0, 1) * (1 + .22 * math.sin(t * 17) + .15 * math.sin(t * 29.3)); P = s.at + (0, -.15, .35)
        if s.fr is not None: M = s.fr(t); P = M[:3, :3] @ P + M[:3, 3]
        return P, 85 * float(e)


class Plume(Fx):
    """Smoke, steam or ash that billows upwards and spreads."""
    kind, tail = "lumps", 5.0
    def __init__(s, t0, t1, at, height=2.6, width=1.0, color=(.16, .15, .155), rate=9.0, size=1.0, seed=0, lean=.25, speed=1.0, fr=None):
        s.t0, s.t1, s.at, s.h, s.w, s.color = t0, t1, np.array(at, float), height, width, color; s.life_s = 4.2 / speed; s.n = int(min(110, 1.7 * rate * s.life_s)); R = np.random.default_rng(seed)
        s.ph = np.arange(s.n) / s.n; s.a = R.uniform(0, S.TAU, s.n); s.q = R.uniform(.1, 1, s.n) ** .6; s.k = R.uniform(.75, 1.3, s.n) * size; s.ro = R.uniform(-1, 1, (s.n, 3)); s.m = R.integers(0, 4, s.n); s.lean = lean; s.fr = fr
    def mats(s, t):
        k = np.floor((t - s.t0) / s.life_s + s.ph); born = s.t0 + (k - s.ph) * s.life_s; a = t - born; ok = (born >= s.t0 - 1e-6) & (born <= s.t1) & (a >= 0); u = a / s.life_s; out = []; M0 = s.fr(t) if s.fr is not None else I4
        for i in range(s.n):
            if not ok[i]: out.append(None); continue
            w = u[i]; z = s.h * (1 - (1 - w) ** 2.1); sp = s.w * (.08 + .75 * w ** 1.25); r = s.k[i] * s.w * (.09 + .29 * w ** .8) * min(1, w * 9) * min(1, (1 - w) * 3.2)
            p = s.at + (math.cos(s.a[i] + .5 * w) * s.q[i] * sp * .8 + s.lean * w * w * s.h * .5, math.sin(s.a[i] + .5 * w) * s.q[i] * sp * .6, z)
            m = mat4(p, s.ro[i] * 70 * a[i] * .5 + s.ro[i] * 180, r); out.append(M0 @ m)
        return out


class Curves(Fx):
    """Glowing lines: magnetic field, light rays, sound rings, a path that draws itself."""
    kind, look = "mesh", "glow"
    def __init__(s, t0, t1, mesh, color=(.2, .75, 1), grow=.9, travel=False, fr=None, pulse=False): s.t0, s.t1, s.mesh, s.color, s.grow, s.fr, s.pulse = t0, t1, mesh, color, grow, fr, pulse
    def state(s, t): return (s.fr(t) if s.fr is not None else I4), 1.02 * float(ease_out((t - s.t0) / s.grow)), s.life(t)


class Rings(Fx):
    """Rings that spread out from a point: sound, ripples, radio."""
    kind = "rings"
    def __init__(s, t0, t1, at, r=1.6, color=(.2, .8, .85), axis="z", n=4, speed=1.0, fr=None, wire=.012): s.t0, s.t1, s.at, s.r, s.color, s.n, s.sp, s.fr = t0, t1, np.array(at, float), r, color, n, speed, fr; s.rot = {"x": (0, 90, 0), "y": (90, 0, 0)}.get(axis, (0, 0, 0)); a = np.linspace(0, S.TAU, 97); s.mesh = S.tube(np.c_[np.cos(a), np.sin(a), 0 * a], wire, seg=8, smooth_path=False)
    def mats(s, t):
        out = []; M0 = s.fr(t) if s.fr is not None else I4
        for i in range(s.n):
            u = ((t - s.t0) * .55 * s.sp - i / s.n); u = u % 1 if u >= 0 else -1; out.append((M0 @ mat4(s.at, s.rot, max(.02, s.r * u)), (1 - u) ** .8 * s.life(t)) if u >= 0 else None)
        return out


def field_lines(r=.9, n=12, up=1.0, wire=.011):
    """Loops of a dipole through a centre, like the field of a coil or bar magnet."""
    ms = []
    for i in range(n):
        a = S.TAU * i / n; 
        for sc in ((1.0, .62) if i % 2 == 0 else (1.0,)):
            th = np.linspace(.16, math.pi - .16, 70); R = 1.75 * r * sc * np.sin(th) ** 2; x, z = R * np.sin(th), R * np.cos(th) * 1.15 * up; ms.append(S.tube(np.c_[x * math.cos(a), x * math.sin(a), z], wire, seg=7, smooth_path=False))
    return merge(ms)


def arcs(a, b, height=.3, n=9, wire=.004, bulge=(0, -1, 0)):
    """A fan of field lines from one point to another, for example between two electrodes or two devices."""
    a, b, k = np.array(a, float), np.array(b, float), np.array(bulge, float); d = b - a; L = np.linalg.norm(d) + 1e-6; k = k - d * (k @ d) / L ** 2; k /= np.linalg.norm(k) + 1e-9; side = np.cross(d / L, k); ms = []; th = np.linspace(.06, math.pi - .06, 48)
    for i in range(n):
        q = (i + 1) / n; w = 0; c = (a + b) / 2; ms.append(S.tube(c - (d / 2)[None] * (np.cos(th) * (1 + .55 * q * np.sin(th)))[:, None] + k[None] * (height * q * np.sin(th))[:, None] + side[None] * (w * np.sin(th))[:, None], wire, seg=7, smooth_path=False))
    return merge(ms)


# ------------------------------------------------------------------ the whole story
DUR = {"move": 1.0, "turn": 1.0, "scale": .8, "glow": .6, "color": .9, "fill": 1.4, "open": 1.1, "close": 1.0, "slide": None, "explode": .9, "shake": None, "pulse": None, "spin": None, "set": 1.2}


class Model:
    def __init__(self, plan, words, total):
        from plan import time_beats
        import genres; self.g = genres.pick(plan); self.plan = plan; self.notes = []; self.total = total; self.beats = time_beats([dict(b) for b in plan["beats"] if isinstance(b, dict)], words, total); self.ch = Channels(); self.fx = []; self.objs = {}; self.spins = {}; self.shakes = []; self.pulses = []; self.knocks = []; import places; self.place = places.wanted(plan, self.g)
        dropped = set()
        for i, o in enumerate(plan.get("objects", [])):
            if not isinstance(o, dict) or not o.get("id"): self.notes.append(f"object {i} has no id"); continue
            if self.place and str(o.get("kind")).lower() == "block" and str(o["id"]) not in places.opened(plan): dropped.add(str(o["id"])); continue                 # real ground takes the place of the cut-off piece of land
            try: parts, an = maker(o.get("kind"))({"genre": self.g["name"], **o}, 7 * i + 1)
            except Exception as e: self.notes.append(f"object {o['id']}: {type(e).__name__} {e}"); continue
            if parts: self.objs[str(o["id"])] = Obj(str(o["id"]), parts, o.get("at", (0, 0, 0)), o.get("rot", (0, 0, 0)), o.get("scale", 1), an)
        if dropped:                          # nobody asks for them any more
            for b in self.beats:
                for k in ("show", "hide"):
                    q = b.get(k); q = q if isinstance(q, list) else [q] if q else []; b[k] = [x for x in q if str(x).split(".")[0] not in dropped]
                c = b.get("camera") if isinstance(b.get("camera"), dict) else {}; q = c.get("on") or []; q = q if isinstance(q, list) else [q]; b["camera"] = {**c, "on": [x for x in q if str(x).split(".")[0] not in dropped]}
        self._visibility(plan); self._actions(); self._camera()

    # -------- who is on stage when
    def _visibility(self, plan):
        seen, self.shown = set(), {}
        need = lambda b: [x for x in ([*(b.get("show") or [])] if isinstance(b.get("show"), list) else [b.get("show")]) if x]
        for i, b in enumerate(self.beats):
            sh = [str(x).split(".")[0] for x in need(b)]; cam = b.get("camera") if isinstance(b.get("camera"), dict) else {}
            on = cam.get("on") or []; on = [on] if isinstance(on, str) else on; use = [str(x).split(".")[0] for x in on]
            hd = b.get("hide") or []; hd = [hd] if isinstance(hd, str) else hd; hd = [str(x).split(".")[0] for x in hd]
            later = {str(q).split(".")[0] for a in (b.get("do") or []) if isinstance(a, dict) and a.get("type") == "show" and a.get("at") not in (None, 0) for q in (a["id"] if isinstance(a.get("id"), list) else [a.get("id")]) if "." not in str(q)}
            use = [x for x in use if x not in later or x in seen]         # an action brings it in on its own word
            for x in sh + use:
                if x in self.objs and x not in seen:
                    seen.add(x); t = b["t0"]; self.ch.add(x, "vis", *((t - (1 if i == 0 else .06), .02, 1.0, "linear") if self.place else (t - (1 if i == 0 else 0), .75, 1.0, "back" if i else "linear")))          # in the real world nothing grows out of thin air
                    self.shown.setdefault(x, []).append(i)
                elif x not in self.objs: self.notes.append(f"beat {i}: unknown object {x}")
            for x in hd:
                if x in self.objs and x not in sh: seen.discard(x); self.ch.add(x, "vis", *((b["t0"] - .06, .02, 0.0, "linear") if self.place else (b["t0"] - .3, .32, 0.0, "in")))       # the old set is gone when the new one grows
            b["cut"] = i > 0 and not (set(seen) & self.beats[i - 1]["stage"]); b["stage"] = set(seen)

    def part_of(self, o, name):
        """A part by its name; 'muscle' finds 'muscles', 'lens cap' finds 'lens', 'leaf' does not find 'leaves'."""
        k = lambda w: str(w).lower().replace("_", " ").rstrip("s"); a = k(name)
        return next((p for p in o.parts if k(p.name) == a), None) or next((p for p in o.parts if a and (k(p.name).startswith(a) or a.startswith(k(p.name)))), None)

    def frame_of(self, oid): return (lambda t, o=self.objs[oid]: self.obj_mat(o, t)) if oid in self.objs else None

    def point(self, ref, t):
        """'volcano.vent', 'phone' or [x,y,z] -> world point."""
        if isinstance(ref, (list, tuple)): return vec(ref)
        a = str(ref).split("."); o = self.objs.get(a[0])
        if not o: self.notes.append(f"unknown place {ref}"); return np.zeros(3)
        M = self.obj_mat(o, t)
        if len(a) > 1 and a[1] in o.anchors and a[1] != "path": return M[:3, :3] @ np.array(o.anchors[a[1]]) + M[:3, 3]
        hit = self.part_of(o, a[1]) if len(a) > 1 else None; P = [hit] if hit else [p for p in o.parts if not p.nofit] or o.parts; q = self.box([p for p in P], o, t, False); return (q.min(0) + q.max(0)) / 2

    # -------- what happens
    def _actions(self):
        for i, b in enumerate(self.beats):
            D = b["t1"] - b["t0"]
            for j, a in enumerate(b.get("do") or []):
                if not isinstance(a, dict): continue
                try: self._act(i, b, a, str(a.get("type") or a.get("do") or "").lower(), D, 100 * i + j)
                except Exception as e: self.notes.append(f"beat {i} action {j} ({a.get('type')}): {type(e).__name__} {e}")

    def _act(self, i, b, a, k, D, seed):
        t = when(b, a.get("at"), .08); ids = a.get("id") or a.get("on") or []; ids = ids if isinstance(ids, list) else [ids]; ids = [str(x) for x in ids]; n = int(np.clip(num(a.get("beats"), 1), 1, 30)); end = self.beats[min(len(self.beats) - 1, i + n - 1)]["t1"]
        d = num(a.get("secs"), 0) or DUR.get(k) or max(.6, b["t1"] - t); ch = self.ch; import looks_rgb as LR
        color = LR.rgb(a["color"]) if a.get("color") is not None else None
        bad = [x for x in ids if x.split(".")[0] not in self.objs]
        if bad: self.notes.append(f"beat {i} {k}: unknown {bad}"); ids = [x for x in ids if x not in bad]
        e = a.get("ease") if a.get("ease") in EASE else "smooth"
        for x in ids:
            o = self.objs[x.split(".")[0]]; pt = self.part_of(o, x.split(".")[1]) if "." in x else None
            if pt: x = f"{o.id}.{pt.name}"
            elif "." in x and x.split(".")[1] in o.anchors and k in ("pulse", "shake"): x = o.id
            if "." in x and pt is None: self.notes.append(f"beat {i} {k}: no part {x}"); continue
            base = pt or o
            if k == "move":
                v = vec(a["to"]) if a.get("to") is not None and not isinstance(a.get("to"), str) else (self.point(a["to"], t) if a.get("to") else ch.get(x, "at", base.at, t + 99) + vec(a.get("by"))); ch.add(x, "at", t, d, v, e)
            elif k == "turn":
                for q in ("to", "by"):       # one number means: turn on the spot
                    if isinstance(a.get(q), (int, float)) or (isinstance(a.get(q), list) and len(a[q]) == 1): a = {**a, q: [0, 0, num(a[q][0] if isinstance(a[q], list) else a[q])]}
                if pt and pt.pose: ch.add(x, "level", t, d, 1.0, e); continue      # a hair can only stand up
                ch.add(x, "rot", t, d, vec(a["to"]) if a.get("to") is not None else ch.get(x, "rot", base.rot, t + 99) + vec(a.get("by")), e)
            elif k == "scale": ch.add(x, "scale", t, d, base.scale * vec(a.get("to", 1), (1, 1, 1)), e)
            elif k == "spin": self.spins.setdefault(x, []).append((t, end, vec(a.get("axis", (0, 0, 1)), (0, 0, 1)), num(a.get("speed"), 40)))
            elif k == "glow": ch.add(x, "glow", t, d, np.r_[color or (1, .55, .12), np.clip(num(a.get("amount"), .7), 0, 1)], e)
            elif k == "color": ch.add(x, "tint", t, .01, np.array(color or (.5, .5, .5))); ch.add(x, "tintf", t, d, 1.0 if color else 0.0, e)
            elif k == "fill":
                for p in ([pt] if pt else o.parts):
                    if p.fill is None: p.fill = 1.0
                if a.get("from") is not None: ch.add(x, "fill", t - .02, .01, num(a["from"]))
                ch.add(x, "fill", t, d, num(a.get("to"), 1), e)
            elif k == "slide": ch.add(x, "slide", t, max(d, end - t), ch.get(x, "slide", 0.0, t + 99) + num(a.get("by"), 1), "linear" if e == "smooth" else e)
            elif k == "set": ch.add(x, "level", t, d, num(a.get("to"), 0), e)
            elif k in ("open", "close"): ch.add(o.id, "open", t, d, 1.0 if k == "open" else 0.0, "smooth")
            elif k == "explode": ch.add(o.id, "explode", t, d, num(a.get("by"), .6), e)
            elif k == "knock": rt = num(a.get("rate"), 2) or 2; self.knocks.append((x, t, t + num(a.get("count"), 1) / rt, vec(a.get("by", (-.4, 0, 0))), rt))
            elif k == "shake": self.shakes.append((x if pt else o.id, t, t + (num(a.get("secs"), 0) or 1.2), num(a.get("amount"), 1)))
            elif k == "pulse": self.pulses.append((x, t, end if not a.get("secs") else t + num(a["secs"]), num(a.get("amount"), .08), num(a.get("rate"), 1.6)))
            elif k in ("show", "hide"): ch.add(x, "vis", t, .7 if k == "show" else .45, 1.0 if k == "show" else 0.0, "back" if k == "show" else "in")
            elif k not in FX: self.notes.append(f"beat {i}: unknown action {k}")
        if k in FX:
            inn = str(a.get("in") or ""); fr = self.frame_of(inn) if inn in self.objs else None; P = lambda r: vec(r) if isinstance(r, (list, tuple)) else (np.linalg.inv(fr(t)) @ np.r_[self.point(r, t), 1])[:3] if fr else self.point(r, t)
            if i == 0 and k in ("burst", "plume") and num(a.get("at"), 1) == 0: t = -1.7        # the film opens in the middle of the action
            f = FX[k](self, a, t, end, P, fr, color, seed, ids); f.kill = next((q["t0"] + .04 for q in self.beats[i + 1:] if q.get("hide")), 1e9); self.fx.append(f)

    # -------- positions at a moment
    def obj_mat(self, o, t):
        at = self.ch.get(o.id, "at", o.at, t); r = self.ch.get(o.id, "rot", o.rot, t); v = float(self.ch.get(o.id, "vis", 0.0, t)); s = self.ch.get(o.id, "scale", o.scale, t) * max(0, v)
        for x, a, b, am in self.shakes:
            if x == o.id and a <= t <= b: q = am * .026 * min(1, (t - a) * 4) * min(1, (b - t) * 4); at = at + q * np.array([math.sin(t * 34), math.sin(t * 27 + 1), .7 * math.sin(t * 41 + 2)]); r = r + am * 2.2 * min(1, (t - a) * 4) * min(1, (b - t) * 4) * np.array([0, .4 * math.sin(t * 29), math.sin(t * 34)])
        return mat4(at + self._knock(o.id, t), self._spin(o.id, r, t), s * self._pulse(o.id, t))

    def _knock(self, x, t):
        """Draw back slowly, strike fast."""
        d = np.zeros(3)
        for y, a, b, by, rt in self.knocks:
            if y == x and a <= t < b: w = ((t - a) * rt) % 1; d = d + by * (math.sin(w / .7 * math.pi / 2) ** 2 if w < .7 else 1 - ((w - .7) / .3) ** 2)
        return d

    def _tremble(self, n, t):
        return sum((am * .045 * min(1, (t - a) * 4) * min(1, max(0, (b - t) * 4)) * np.array([math.sin(t * 17), .3 * math.sin(t * 23), .6 * math.sin(t * 14 + 2)]) for y, a, b, am in self.shakes if y == n and a <= t <= b), np.zeros(3))

    def _swing(self, x, t):
        return sum(1.3 * am * math.sin((t - a) * S.TAU * rt) * min(1, (t - a) * 3) * min(1, (b + .3 - t) * 3) for y, a, b, am, rt in self.pulses if y == x and a <= t <= b + .3)

    def _spin(self, x, r, t, own=None):
        for a, b, ax, sp in self.spins.get(x, ()):
            if own is not None: ax = np.array(own, float)
            w = max(0, min(t, b + .8) - a); g = min(w, .6); r = r + ax * sp * (w - g + g * g / 1.2 if w < .6 else w - .3)
        return r

    def _pulse(self, x, t):
        k = 1.0
        for y, a, b, am, rt in self.pulses:
            if y == x and a <= t <= b + .3: k += am * (.5 - .5 * math.cos((t - a) * S.TAU * rt)) * min(1, (b + .3 - t) * 3)
        return k

    def part_mat(self, o, p, t, M=None):
        M = self.obj_mat(o, t) if M is None else M; n = f"{o.id}.{p.name}"; at = self.ch.get(n, "at", p.at, t) + self._knock(n, t) + self._tremble(n, t); sc = self.ch.get(n, "scale", p.scale, t); v = float(self.ch.get(n, "vis", 0.0 if p.hidden else 1.0, t))
        extra = I4
        if p.pose: d, r, k = p.pose(float(self.ch.get(n, "level", self.ch.get(o.id, "level", 0.0, t), t))); extra = mat4(d, r, k)
        ex = float(self.ch.get(o.id, "explode", 0.0, t))
        if p.reveal and ex > 0 and not self.ch.has(n, "vis"): v = max(v, float(np.clip(ex * 4, 0, 1)))       # hidden layers appear when the device comes apart
        if ex: at = at + (p.at if p.burst is None else p.burst) * ex
        if p.name == "front":
            q = float(self.ch.get(o.id, "open", 0.0, t))
            if q > 0: sc = sc * np.array([1, max(1e-3, 1 - q), 1]); v *= float(q < .99)      # the front is sliced away down to the cut
        if p.follow == "cone":               # a membrane swings in and out, it does not swell
            return M @ mat4(at + np.array(getattr(p, "axis", (0, 0, 1))) * p.share * self._swing(f"{o.id}.cone", t)) @ mat4((0, 0, 0), p.rot, sc * max(0, v))
        lead = f"{o.id}.{p.follow}" if p.follow else n
        return M @ mat4(at) @ extra @ mat4((0, 0, 0), self._spin(lead, self.ch.get(lead, "rot", p.rot, t), t, (0, 1, 0) if p.follow else None), sc * max(0, v) * self._pulse(n, t))

    def box(self, parts, o, t, full=True):
        M = self.obj_mat(o, t); 
        if full and abs(np.linalg.det(M[:3, :3])) < 1e-6: M = mat4(self.ch.get(o.id, "at", o.at, t), self.ch.get(o.id, "rot", o.rot, t), self.ch.get(o.id, "scale", o.scale, t))
        elif not full and abs(np.linalg.det(M[:3, :3])) < 1e-6: M = mat4(self.ch.get(o.id, "at", o.at, t), self.ch.get(o.id, "rot", o.rot, t), self.ch.get(o.id, "scale", o.scale, t))
        return np.concatenate([(p.box @ self.part_mat(o, p, t, M).T)[:, :3] for p in parts])

    # -------- camera
    def _camera(self):
        self.cam = Camera(); prev = None
        for i, b in enumerate(self.beats):
            c = b.get("camera") if isinstance(b.get("camera"), dict) else {}; on = c.get("on") or []; on = [on] if isinstance(on, str) else list(on); on = [x for x in on if str(x).split(".")[0] in self.objs] or sorted(b["stage"]) or list(self.objs)[:1]
            az, el = ANGLES.get(c.get("angle"), (None, None)); az = num(c["turn"], 0) if c.get("turn") is not None else az; el = num(c["tilt"], 14) if c.get("tilt") is not None else el
            if az is None: az = prev[0] + (24 if i % 2 else -24) if prev else -22
            if el is None: el = 16
            if el > 45: az = float(np.clip((az + 180) % 360 - 180, -14, 14))         # seen from above, 'up' in the picture has to stay up
            tm = b["t0"] + .75 * (b["t1"] - b["t0"]); P = []
            for x in on:
                x = str(x); o = self.objs[x.split(".")[0]]; q = x.split(".")[1] if "." in x else None
                if q and q in o.anchors: p = self.point(x, tm); r = num(c.get("size"), .8); P.append(p + r * np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0]]))
                else: hit = self.part_of(o, q) if q else None; P.append(self.box([hit] if hit else [p for p in o.parts if not p.nofit and not (p.hidden and not self.ch.has(f"{o.id}.{p.name}", "vis"))] or o.parts, o, tm))
            if c.get("room"): r = vec(c["room"]); P = [np.concatenate(P)]; P.append(P[0] + r)       # leave space, for example above a vent
            ctr, dist = fit(np.concatenate(P), az, el, num(c.get("zoom"), 1) or 1); D = b["t1"] - b["t0"]
            self.cam.add(b["t0"] - (.05 if b["cut"] else 0), b["t1"], ctr, dist, az, np.clip(el, -30, 85), c.get("move"), .05 if b["cut"] else float(np.clip(num(c.get("glide"), 0) or min(1.5, .55 * D + .3), .3, 3))); prev = (az, el)


def _rgbk(c, d): return c if c is not None else d
def _path(m, a, P, t):
    if a.get("path") is not None:
        p = a["path"]
        if isinstance(p, str):
            q = p.split("."); o = m.objs.get(q[0]); return [np.array(x) for x in o.anchors["path"]] if o and "path" in o.anchors else [P(p), P(p) + (0, 0, 1)]
        return [P(x) for x in p]
    return [P(a.get("from", [0, 0, 0])), P(a.get("to", [0, 0, 1]))]


FX = {
    "flow": lambda m, a, t, e, P, fr, c, s, ids: Flow(t, e, _path(m, a, P, t), str(a.get("kind", "dots")), c, num(a.get("count"), 26), num(a.get("size"), 1), num(a.get("speed"), 1), num(a.get("spread"), .12) * (.35 if m.g["trail"] else 1), num(a.get("grow"), 0), s, fr, m.g["trail"]),
    "swarm": lambda m, a, t, e, P, fr, c, s, ids: Swarm(t, e, P(a.get("around", [0, 0, 0])), np.abs(vec(a.get("space", .8), (.8, .8, .8))), str(a.get("kind", "dots")), c, num(a.get("count"), 40), num(a.get("size"), 1), num(a.get("rise"), 0), num(a.get("grow"), 0), s, fr, num(a.get("speed"), 1)),
    "burst": lambda m, a, t, e, P, fr, c, s, ids: Fountain(t, t + (num(a.get("secs"), 0) or max(.3, e - t)), P(a.get("from", [0, 0, 0])), num(a.get("height"), 1.8), num(a.get("spread"), .5), int(np.clip(num(a.get("count"), 420), 10, 900)), num(a.get("size"), 1), str(a.get("kind", "lava")), c, s, True, fr),
    "plume": lambda m, a, t, e, P, fr, c, s, ids: Plume(t, t + (num(a.get("secs"), 0) or max(.3, e - t)), P(a.get("from", [0, 0, 0])), num(a.get("height"), 2.6), num(a.get("width"), 1), _rgbk(c, (.16, .15, .155) if a.get("kind") != "steam" else (.8, .84, .9)), num(a.get("rate"), 11), num(a.get("size"), 1), s, num(a.get("lean"), .25), num(a.get("speed"), 1), fr),
    "field": lambda m, a, t, e, P, fr, c, s, ids: Curves(t, e, _shift(field_lines(num(a.get("r"), .9), int(np.clip(num(a.get("lines"), 12), 4, 24)), wire=.011 if m.g["line"] == 1 else m.g["line"] * min(.013, .016 * num(a.get("r"), .9))), P(a.get("around", [0, 0, 0]))), _rgbk(c, m.g["field"]), 1.2, fr=fr),
    "beam": lambda m, a, t, e, P, fr, c, s, ids: Curves(t, e, S.tube(_path(m, a, P, t), num(a.get("r"), .03) * (m.g["line"] + 1) / 2, seg=10), _rgbk(c, (1, .85, .45)), num(a.get("secs"), .8), fr=fr),
    "rings": lambda m, a, t, e, P, fr, c, s, ids: Rings(t, e, P(a.get("from", [0, 0, 0])), num(a.get("r"), 1.6), _rgbk(c, (.15, .75, .85)), a.get("axis", "z"), int(np.clip(num(a.get("count"), 4), 1, 10)), num(a.get("speed"), 1), fr, .012 * m.g["line"]),
    "arcs": lambda m, a, t, e, P, fr, c, s, ids: Curves(t, e, arcs(P(a.get("from", [-.5, 0, 0])), P(a.get("to", [.5, 0, 0])), num(a.get("height"), .4), int(np.clip(num(a.get("lines"), 9), 1, 24)), num(a.get("r"), min(.009, .02 * float(np.linalg.norm(np.array(P(a.get("from", [-.5, 0, 0]))) - np.array(P(a.get("to", [.5, 0, 0]))))) + .0006)) * m.g["line"], vec(a.get("bulge"), (0, -1, 0))), _rgbk(c, m.g["field"]), num(a.get("secs"), .9), fr=fr),
}


def _shift(m, d): m["v"] = m["v"] + d; return m
