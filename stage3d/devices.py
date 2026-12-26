"""Ready-made technology models: phone, hand, circuit board, speaker, motor, gears, laptop, satellite, tower.
Same contract as library.py: maker(object from the plan, seed) -> (parts, anchors). 'burst' is where a part goes when the object explodes."""
import math
import numpy as np
import shapes as S
from library import F, ball, put, rod, tools

pi = math.pi
hexc = lambda h: tuple(((int(h[i:i + 2], 16) / 255 + .055) / 1.055) ** 2.4 if int(h[i:i + 2], 16) > 10 else int(h[i:i + 2], 16) / 255 / 12.92 for i in (1, 3, 5))


def rrect(w, h, r, n=10):
    P = []
    for cx, cz, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        P += [(cx + r * math.cos(math.radians(a0 + 90 * i / n)), cz + r * math.sin(math.radians(a0 + 90 * i / n))) for i in range(n + 1)]
    return P


def tinted(m, c):
    q = dict(m); q["col"] = np.tile(hexc(c) if isinstance(c, str) else c, (len(m["v"]), 1)).astype(float); return q


def joined(ms):
    v, f, s, c, k = [], [], [], [], 0
    for m in ms: v.append(m["v"]); f += [q + k for q in m["f"]]; s.append(m["s"]); c.append(m["col"]); k += len(m["v"])
    return {"v": np.concatenate(v), "f": f, "smooth": True, "s": np.concatenate(s), "col": np.concatenate(c), "sharp": 30}


def ring_plate(w, h, r, wall, depth, bevel=.02, n=12):
    """A phone frame: rounded rectangle tube with a flat, softly bevelled wall."""
    O, I = np.array(rrect(w, h, r, n)), np.array(rrect(w - 2 * wall, h - 2 * wall, max(.02, r - wall), n)); k = len(O); d = depth / 2; b = min(bevel, wall * .4, d * .5); dirn = (O - I) / np.linalg.norm(O - I, axis=1)[:, None]
    P = [(I, -d + b), (I + dirn * b, -d), (O - dirn * b, -d), (O, -d + b), (O, d - b), (O - dirn * b, d), (I + dirn * b, d), (I, d - b)]
    v = np.concatenate([np.c_[q[:, 0], np.full(k, y), q[:, 1]] for q, y in P]); i = np.arange(k); j = (i + 1) % k; f = [np.stack([a * k + i, a * k + j, ((a + 1) % 8) * k + j, ((a + 1) % 8) * k + i], 1) for a in range(8)]
    return S.mesh(v, f, True, sharp=30)


def turned(loop, arc=180.0, seg=120):
    """A closed outline (r, z) swept round z, with the cut faces filled: rings, cones, shells."""
    P = np.array(loop, float); P = P if 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0 else P[::-1]; k = len(P); n = max(8, int(seg * arc / 360)) + 1; a = np.radians(270 + (360 - arc) / 2) + np.linspace(0, math.radians(arc), n)
    v = np.stack([np.outer(np.cos(a), P[:, 0]), np.outer(np.sin(a), P[:, 0]), np.tile(P[:, 1], (n, 1))], 2).reshape(-1, 3); f = [S.grid_faces(n, k, wrap_v=True)]; T = np.array(S.earclip(P)); b = len(v); v = np.r_[v, v[:k], v[(n - 1) * k:n * k]]
    return S.mesh(v, f + [T + b, T[:, ::-1] + b + k], True, sharp=32)


def gear_mesh(r=.6, teeth=14, thick=.25, hole=.14, tooth=.12):
    n = teeth * 12; P = []; Q = []
    for i in range(n):
        a = S.TAU * i / n; u = (i % 12) / 12; h = 1 if .12 < u < .42 else 0 if u > .58 or u < 0 else .5 if u <= .12 else .5; P.append(((r + tooth * (h - .5)) * math.cos(a), (r + tooth * (h - .5)) * math.sin(a))); Q.append((hole * math.cos(a), hole * math.sin(a)))
    P, Q = np.array(P), np.array(Q); d = thick / 2; b = .02; R = [(Q, -d), (P * (1 - b / r), -d), (P, -d + b), (P, d - b), (P * (1 - b / r), d), (Q, d)]
    v = np.concatenate([np.c_[q, np.full(n, z)] for q, z in R]); i = np.arange(n); j = (i + 1) % n; f = [np.stack([a * n + i, a * n + j, ((a + 1) % 6) * n + j, ((a + 1) % 6) * n + i], 1)[:, ::-1] for a in range(6)]
    f = [q[:, ::-1] for q in f]; return S.mesh(v, f, True, sharp=30)


# ------------------------------------------------------------------ the phone, layer by layer
APPS = ["#3ddc84", "#ff5a5f", "#2f8cff", "#ffd23f", "#8e5cff", "#19c3b1", "#ff8a3c", "#f04fa0", "#53b5ff", "#7bd34f", "#ffffff", "#ff4d4d"]


def _screen(w, h, y=0.0, wall=("#0b3f8f", "#7a2fb5")):
    nx, nz = 2, 40; a = np.array([hexc(wall[0]), hexc(wall[1])]); o = np.array(rrect(w, h, .1)); m = S.extrude(o, .012, .002); t = np.clip((m["v"][:, 2] / h + .5) * .8 + .2 * (m["v"][:, 0] / w + .5), 0, 1)[:, None]
    m = dict(m); m["col"] = a[0] * t + a[1] * (1 - t); return m


def _icons(w, h, y):
    out = []; g = w / 4.6; k = 0
    for row in range(5):
        for c in range(4):
            if row == 4 and False: continue
            x = (c - 1.5) * g * 1.02; z = h / 2 - .55 - row * g * 1.18 if row < 4 else -h / 2 + .26
            out.append(tinted(put(S.extrude(rrect(g * .72, g * .72, g * .17, 5), .012, .003), (x, y, z)), APPS[(k * 5 + row) % len(APPS)])); k += 1
    out.append(tinted(put(S.extrude(rrect(w * .55, .045, .02, 4), .010, .002), (0, y, h / 2 - .22)), "#ffffff"))
    return joined(out)


def phone(o, s):
    Part, merge, _ = tools(); w, h = 1.5, 3.1; lines = lambda n, L, across: [((q - (n - 1) / 2) * L / (n - 1)) for q in range(n)]
    rows = [put(S.tube([(-w * .45, 0, 0), (w * .45, 0, 0)], .013, seg=8, n=3, smooth_path=False), (0, 0, z)) for z in lines(15, h * .9, 0)]; dia = lambda x, z: put(S.extrude([(-.036, 0), (0, -.036), (.036, 0), (0, .036)], .006, .001), (x, 0, z))
    X = lines(8, w * .82, 1); Z = lines(15, h * .9, 0); cols = [put(S.tube([(0, 0, -h * .45), (0, 0, h * .45)], .013, seg=8, n=3, smooth_path=False), (x, 0, 0)) for x in X]
    rows += [dia((X[i] + X[i + 1]) / 2, z) for i in range(7) for z in Z]; cols += [dia(x, (Z[i] + Z[i + 1]) / 2) for i in range(14) for x in X]
    B = lambda *a, **k: Part(*a, **k); P = []
    P.append(B("glass", S.extrude(rrect(w - .03, h - .03, .19), .035, .012), "clear", at=(0, -.115, 0)))
    P.append(B("columns", joined([tinted(q, "#ff9d3c") for q in cols]), "lit", at=(0, -.091, 0), hidden=not o.get("grid")))
    P.append(B("rows", joined([tinted(q, "#35d3ff") for q in rows]), "lit", at=(0, -.078, 0), hidden=not o.get("grid")))
    P.append(B("display", _screen(w - .10, h - .10), "lit", at=(0, -.062, 0)))
    P.append(B("icons", _icons(w - .10, h - .10, 0), "lit", at=(0, -.0705, 0)))
    P.append(B("panel", S.extrude(rrect(w - .07, h - .07, .17), .03, .006), "dark", "#0a0d13", at=(0, -.040, 0)))
    P.append(B("battery", merge([put(S.rounded_box((.92, .085, 1.55), .035), (-.12, 0, -.45))]), "plastic", "#2b3038", at=(0, .03, 0)))
    P.append(B("battery label", put(S.extrude(rrect(.6, .34, .03), .006, .001), (-.12, -.046, -.35)), "paper", "#dfe4ea", at=(0, .03, 0)))
    bd = [put(S.extrude(rrect(1.24, .74, .05), .025, .004), (0, .02, .93)), put(S.extrude(rrect(.2, 1.5, .03), .025, .004), (.5, .02, -.15))]
    P.append(B("board", merge(bd), "plastic", "#14603f", at=(0, .03, 0)))
    P.append(B("chip", merge([put(S.rounded_box((.36, .05, .36), .012), (-.32, -.022, .93))]), "dark", "#20262f", at=(0, .03, 0)))
    P.append(B("parts", merge([put(S.rounded_box((a, .04, b), .01), (x, -.02, z)) for x, z, a, b in ((.08, 1.08, .26, .2), (.08, .82, .26, .2), (.42, .8, .2, .3), (.5, .3, .12, .3), (.5, -.1, .12, .22), (.5, -.5, .12, .3), (-.32, .66, .3, .1))]), "steel", "#98a3b0", at=(0, .03, 0)))
    P.append(B("frame", ring_plate(w, h, .2, .045, .23), "steel", o.get("color", "#8e99a8"), at=(0, .0, 0)))
    P.append(B("back", S.extrude(rrect(w - .02, h - .02, .19), .03, .012), "ceramic", o.get("back", "#26405f"), at=(0, .105, 0)))
    cam = [put(S.revolve([(0, 0), (.15, 0), (.15, .05), (.12, .07), (0, .07)], 48), (x, .11, z), (-90, 0, 0)) for x, z in ((.45, 1.2), (.45, .82))]
    P.append(B("cameras", merge(cam), "dark", "#10151d", at=(0, .0, 0)))
    P.append(B("buttons", merge([put(S.rounded_box((.03, .06, .42), .012), (w / 2 + .005, 0, .55)), put(S.rounded_box((.03, .06, .22), .012), (w / 2 + .005, 0, .1))]), "steel", o.get("color", "#8e99a8")))
    Y = {"glass": -1.55, "columns": -1.05, "rows": -.80, "icons": -.30, "display": -.30, "panel": -.28, "battery": .25, "battery label": .25, "board": .25, "chip": .25, "parts": .25, "frame": .62, "buttons": .62, "back": 1.0, "cameras": 1.0}
    for p in P: p.burst = np.array([0, Y[p.name], 0.]); p.reveal = p.name in ("rows", "columns")
    return P, {"screen": (0, -.15, 0), "chip": (-.32, -.02, .93), "top": (0, 0, 1.55)}


# ------------------------------------------------------------------ a pointing hand; the fingertip is at the origin
def hand(o, s):
    Part, merge, _ = tools(); L = [rod((0, -.115, 0), (0, -.40, .02), .098, .112), rod((0, -.40, .02), (0, -.78, .05), .112, .122), rod((0, -.78, .05), (.02, -1.28, 0), .124, .150)]
    L += [ball((.20, -1.52, -.09), (.30, .36, .27)), ball((.14, -1.86, -.12), (.27, .38, .25))]                                                                                      # palm
    for i, (x, z) in enumerate(((.24, -.02), (.43, -.06), (.59, -.13))): r = .118 - .011 * i; L += [rod((x, -1.42, z), (x + .01, -1.04 + .05 * i, z - .02), r + .015, r), rod((x + .01, -1.04 + .05 * i, z - .02), (x, -1.08 + .04 * i, z - .29), r, r * .95), rod((x, -1.08 + .04 * i, z - .29), (x - .01, -1.36, z - .30), r * .95, r * .85)]
    L += [rod((-.04, -1.72, -.18), (-.10, -1.38, -.28), .135, .115), rod((-.10, -1.38, -.28), (.10, -1.13, -.36), .112, .088)]                                                          # thumb
    m = S.blob(L, 120, .055); q = np.linspace(0, 1, 9); nail = S.ellipsoid((.125, .19, .05), 40, 24)
    c = o.get("skin", "#c08a63"); arm = S.tube([(.13, -1.9, -.12), (.13, -2.35, -.12)], .23, .25, seg=40, n=20); cuff = S.tube([(.13, -2.22, -.12), (.13, -2.32, -.12), (.13, -3.1, -.12)], .30, .33, seg=44, n=40)
    return [Part("skin", merge([m, arm]), "hand", c), Part("nail", put(nail, (0, -.115, .083), (-9, 0, 0)), "hand", "#ecc4ac"), Part("sleeve", cuff, "fabric", o.get("sleeve", "#2f6fd6"))], {"tip": (0, 0, 0), "nail": (0, -.1, .1)}


# ------------------------------------------------------------------ electronics and machines
def board(o, s):
    Part, merge, _ = tools(); R = np.random.default_rng(3); base = S.rounded_box((3.2, 2.2, .1), .03); tr = []
    for i in range(26):
        x0 = -.42 + .84 * (i % 13) / 12; sg = 1 if i < 13 else -1; a = R.uniform(.25, .75); x1 = x0 + sg * 0 + (x0 * 2.4); tr.append(S.tube([(x0, sg * .42, .056), (x0, sg * (.42 + .16), .056), (x1, sg * (.42 + .16 + abs(x1 - x0) * .55), .056), (x1, sg * 1.02, .056)], .010, seg=6, n=30, smooth_path=False))
    chip = put(S.rounded_box((.84, .84, .14), .025), (0, 0, .12)); lid = put(S.rounded_box((.5, .5, .03), .01), (0, 0, .195)); pins = [put(S.rounded_box((.03, .12, .03), .006), (x, y, .075)) for x in np.linspace(-.37, .37, 13) for y in (-.45, .45)] + [put(S.rounded_box((.12, .03, .03), .006), (x, y, .075)) for y in np.linspace(-.37, .37, 13) for x in (-.45, .45)]
    caps = [put(S.revolve([(0, 0), (.11, 0), (.11, .26), (.09, .28), (0, .28)], 40), (x, y, .05)) for x, y in ((-1.3, .75), (-1.02, .75), (1.3, -.75), (1.3, -.45))]; small = [put(S.rounded_box((.16, .08, .06), .01), (x, y, .08)) for x, y in ((-1.2, .1), (-1.2, -.1), (-1.2, -.3), (1.15, .2), (1.15, .4), (1.15, 0), (.8, .85), (.55, .85), (-.6, -.85), (-.35, -.85))]; mem = [put(S.rounded_box((.34, .62, .1), .015), (x, -.62 if x < 0 else .55, .1)) for x in (-1.05, 1.3)]
    return [Part("board", base, "plastic", o.get("color", "#146045")), Part("traces", merge(tr), "copper", "#e8a94d"), Part("chip", chip, "dark", "#1a2029"), Part("lid", lid, "steel"), Part("pins", merge(pins), "steel"), Part("capacitors", merge(caps), "plastic", "#2b5fb5"), Part("resistors", merge(small), "ceramic", "#c9b48a"), Part("memory", merge(mem), "dark", "#22303a")], {"chip": (0, 0, .25), "left": (-1.6, 0, .1), "right": (1.6, 0, .1)}


def speaker(o, s):
    """Cut open towards the viewer: the magnet, the coil in its gap, and the cone that the coil pushes. Part 'cone' moves with pulse."""
    Part, merge, _ = tools(); A = F(o, "arc", 180); ro = lambda P: turned(P, A)
    back = S.revolve([(0, -1.02), (.78, -1.02), (.80, -1.0), (.80, -.88), (.30, -.88), (.30, -.32), (.28, -.30), (0, -.30)], 120, A); mag = ro([(.44, -.86), (.80, -.86), (.80, -.50), (.44, -.50)]); top = ro([(.40, -.48), (.80, -.48), (.80, -.36), (.40, -.36)])
    basket = ro([(.78, -.36), (.84, -.36), (1.36, .44), (1.52, .44), (1.52, .52), (1.32, .52), (.78, -.30)]); a = np.linspace(0, pi, 14); sur = ro([(1.33 + .12 * math.cos(pi - x), .47 + .12 * math.sin(x)) for x in a] + [(1.33 + .09 * math.cos(x), .47 + .09 * math.sin(x)) for x in a])
    cone = ro([(.35, -.24), (.38, -.24), (1.23, .46), (1.21, .49), (.36, -.19)]); cap = ro([(.40 * math.sin(x) + .004, -.14 + .24 * math.cos(x)) for x in np.linspace(pi / 2, 0, 16)] + [(.375 * math.sin(x) + .002, -.14 + .215 * math.cos(x)) for x in np.linspace(0, pi / 2, 16)]); form = ro([(.340, -.78), (.352, -.78), (.352, -.18), (.340, -.18)]); n = 16
    wind = [S.tube([(.372 * math.cos(q), .372 * math.sin(q), z) for q in np.linspace(math.radians(270 + (360 - A) / 2), math.radians(270 + (360 - A) / 2 + A), 60)], .0165, seg=8, smooth_path=False) for z in np.linspace(-.74, -.34, n)]
    P = [Part("back plate", back, "steel", "#aab4c0"), Part("magnet", mag, "plastic", "#c8383f"), Part("top plate", top, "steel", "#aab4c0"), Part("basket", basket, "plastic", "#5f7da6"), Part("surround", sur, "rubber", "#3a4250"), Part("cone", cone, "paper", o.get("color", "#d9d2c2")), Part("cap", cap, "plastic", "#4a86d8"), Part("former", form, "paper", "#caa46a"), Part("coil", merge(wind), "copper")]
    for p in P:
        if p.name in ("cone", "cap", "former", "coil"): p.follow = "cone"
        if p.name == "surround": p.follow = "cone"; p.share = .5
    for p, z in zip(P, (-1.1, -.75, -.4, 0, .9, 1.0, 1.35, .35, .35)): p.burst = np.array([0, 0, z])
    return P, {"coil": (0, -.38, -.5), "cone": (0, -.5, .2), "front": (0, 0, .7), "magnet": (0, -.7, -.7)}


def motor(o, s):
    """Seen along its shaft: two curved magnets round a turning rotor with copper windings. Axis y (towards the viewer)."""
    Part, merge, _ = tools(); arc = lambda r0, r1, a0, a1, d: S.extrude([(r1 * math.cos(a), r1 * math.sin(a)) for a in np.linspace(a0, a1, 30)] + [(r0 * math.cos(a), r0 * math.sin(a)) for a in np.linspace(a1, a0, 30)], d, .02); g = .32
    house_ = arc(1.36, 1.5, 0, pi, 1.2), arc(1.36, 1.5, pi, 2 * pi, 1.2); n = arc(1.04, 1.34, pi / 2 + g, 3 * pi / 2 - g, 1.1); st = arc(1.04, 1.34, -pi / 2 + g, pi / 2 - g, 1.1); core, wire = [], []
    core.append(put(S.revolve([(0, -.5), (.36, -.5), (.36, .5), (0, .5)], 60), (0, 0, 0), (90, 0, 0)))
    for k in range(3):
        a = pi / 2 + k * 2 * pi / 3; q = math.degrees(a) - 90; core += [put(S.rounded_box((.24, .98, .62), .02), (.60 * math.cos(a), 0, .60 * math.sin(a)), (0, -q, 0)), put(arc(.84, .97, pi / 2 - .82, pi / 2 + .82, 1.0), (0, 0, 0), (0, -q, 0))]
        for j in range(7): z = .42 + .058 * j; c = np.array([(x, y, z) for x, y in rrect(.40, 1.16, .1, 4)]); wire.append(put(S.tube(np.r_[c, c[:1]], .031, seg=8, smooth_path=False), (0, 0, 0), (0, -q, 0)))
    shaft = put(S.revolve([(0, -1.0), (.10, -1.0), (.10, 1.0), (0, 1.0)], 40), (0, 0, 0), (90, 0, 0)); com = [put(arc(.15, .23, a, a + 1.9, .22), (0, -.72, 0)) for a in (0, 2.094, 4.189)]; br = [put(S.rounded_box((.34, .14, .14), .02), (x, -.72, 0)) for x in (-.41, .41)]
    P = [Part("housing", merge(list(house_)), "steel", "#7d8794"), Part("north", n, "plastic", "#e0393e"), Part("south", st, "plastic", "#2f6fd6"), Part("rotor", merge(core), "iron", "#8b95a3"), Part("coil", merge(wire), "copper"), Part("shaft", merge([shaft] + com), "steel"), Part("brushes", merge(br), "dark", "#2b2f36")]
    for p in P:
        if p.name in ("rotor", "coil", "shaft"): p.follow = "rotor"
    for p, y in zip(P, (1.0, .4, .4, -.5, -.5, -1.2, -1.7)): p.burst = np.array([0, y, 0])
    P[0].burst = np.array([0, 1.3, 0]); return P, {"shaft": (0, -1.0, 0), "north": (-1.2, -.6, 0), "south": (1.2, -.6, 0), "coil": (0, -.6, .7), "brush": (-.41, -.8, 0)}


def gears(o, s):
    Part, merge, _ = tools(); f = lambda r, t: put(gear_mesh(r, t, .26, .12, .15), (0, 0, 0), (90, 0, 0)); ax = lambda x, z: put(S.revolve([(0, -.35), (.11, -.35), (.11, .35), (0, .35)], 40), (x, 0, z), (90, 0, 0))
    return [Part("big", f(.93, 20), "steel", "#c9a24a", at=(-.55, 0, 0)), Part("small", f(.465, 10), "steel", "#9aa6b5", at=(.845, 0, 0), rot=(0, 18, 0)), Part("axles", merge([ax(-.55, 0), ax(.845, 0)]), "iron")], {"mesh": (.38, -.2, 0)}


def laptop(o, s):
    Part, merge, _ = tools(); keys = [put(S.rounded_box((.155, .15, .03), .01), (-1.0 + .182 * c, .1 - .182 * r, .075)) for r in range(4) for c in range(12)] + [put(S.rounded_box((.9, .15, .03), .01), (0, -.63, .075))]; scr = _screen(2.3, 1.42, wall=("#12306e", "#0e8f8a")); tilt = (-12, 0, 0); hinge = (0, .82, .06)
    ln = [tinted(put(S.extrude(rrect(w, .05, .02, 3), .010, .002), (-.95 + w / 2, -.012, .45 - .13 * i)), c) for i, (w, c) in enumerate(((.9, "#ffd23f"), (1.4, "#ffffff"), (1.1, "#7fe3ff"), (1.6, "#ffffff"), (.7, "#ff8a5c"), (1.3, "#ffffff"), (1.0, "#9dff8a")))]
    up = lambda m, y=0: put(put(m, (0, y, .80)), hinge, tilt)
    return [Part("base", S.rounded_box((2.5, 1.75, .11), .04), "steel", "#a9b3bf"), Part("keys", merge(keys), "dark", "#1a1f27"), Part("touchpad", put(S.rounded_box((.8, .0 + .001 + .02, .02), .004), (0, -.76, .058)), "steel", "#8a95a3"), Part("lid", up(S.extrude(rrect(2.5, 1.6, .08), .06, .02)), "steel", "#a9b3bf"), Part("display", up(scr, -.034), "lit"), Part("lines", up(joined(ln), -.036), "lit")], {"screen": tuple(put({"v": np.zeros((1, 3))}, (0, 0, .8))["v"][0] + np.array(hinge)), "keys": (0, 0, .15)}


def satellite(o, s):
    Part, merge, _ = tools(); pan = [put(S.rounded_box((.62, .03, .86), .008), (sg * (.95 + .68 * i), 0, 0)) for sg in (-1, 1) for i in range(3)]; ln = [put(S.rounded_box((.60, .034, .012), .002), (sg * (.95 + .68 * i), 0, z)) for sg in (-1, 1) for i in range(3) for z in (-.29, -.145, 0, .145, .29)] + [put(S.rounded_box((.012, .034, .84), .002), (sg * (.95 + .68 * i) + q, 0, 0)) for sg in (-1, 1) for i in range(3) for q in (-.155, 0, .155)]
    a = np.linspace(0, 1, 24); dish = put(S.revolve([(.44 * x, .17 * x * x) for x in a] + [(.44 * x, .17 * x * x + .02) for x in a[::-1]], 60), (0, 0, -.50), (180, 0, 0))
    return [Part("body", S.rounded_box((.72, .62, .86), .04), "gold", "#e0a53a"), Part("panels", merge(pan), "screen", "#173a86"), Part("cells", merge(ln), "steel"), Part("arms", merge([S.tube([(-2.6, 0, 0), (2.6, 0, 0)], .028, n=3, smooth_path=False), S.tube([(0, 0, -.55), (0, 0, -.92)], .016), put(S.ellipsoid((.08, .08, .08)), (0, 0, -.93))]), "steel"), Part("dish", dish, "ceramic")], {"dish": (0, 0, -.95), "left": (-2.3, 0, 0), "right": (2.3, 0, 0)}


def tower(o, s):
    Part, merge, _ = tools(); H, r0, r1 = 3.0, .52, .10; leg = lambda k, z: np.array([(r0 + (r1 - r0) * z / H) * math.cos(pi / 4 + k * pi / 2), (r0 + (r1 - r0) * z / H) * math.sin(pi / 4 + k * pi / 2), z]); m = [S.tube([leg(k, 0), leg(k, H)], .032, .022, n=4, smooth_path=False) for k in range(4)]; Z = [0, .55, 1.05, 1.5, 1.9, 2.25, 2.55, 2.8, H]
    for a, b in zip(Z, Z[1:]):
        for k in range(4): m += [S.tube([leg(k, a), leg((k + 1) % 4, b)], .014, n=3, smooth_path=False), S.tube([leg((k + 1) % 4, a), leg(k, b)], .014, n=3, smooth_path=False), S.tube([leg(k, b), leg((k + 1) % 4, b)], .014, n=3, smooth_path=False)]
    ant = [put(S.rounded_box((.13, .06, .52), .02), (.27 * math.cos(q), .27 * math.sin(q), 2.72), (0, 0, math.degrees(q) + 90)) for q in (-pi / 2, pi / 6, 5 * pi / 6)]
    return [Part("tower", merge(m), "steel", "#c2cad4"), Part("antennas", merge(ant), "ceramic"), Part("mast", S.tube([(0, 0, H), (0, 0, 3.45)], .022, n=4), "steel"), Part("light", put(S.ellipsoid((.11, .11, .11)), (0, 0, 3.48)), "glow", "#ff4b3a"), Part("base", put(S.rounded_box((1.3, 1.3, .12), .03), (0, 0, -.06)), "rock", "#7f8791")], {"top": (0, 0, 3.0), "antenna": (0, -.3, 2.72)}


DEVICES = {"phone": phone, "smartphone": phone, "hand": hand, "finger": hand, "board": board, "circuit": board, "circuit board": board, "speaker": speaker, "motor": motor, "gears": gears, "laptop": laptop, "computer": laptop, "satellite": satellite, "tower": tower, "antenna": tower}
