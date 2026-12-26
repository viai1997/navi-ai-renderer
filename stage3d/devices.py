"""Ready-made technology models: phone, hand, circuit board, speaker, motor, gears, laptop, satellite, tower.
Same contract as library.py: maker(object from the plan, seed) -> (parts, anchors). 'burst' is where a part goes when the object explodes."""
import math
import numpy as np
import shapes as S
from library import F, ball, put, rod, tools

pi = math.pi
hexc = lambda h: tuple(((int(h[i:i + 2], 16) / 255 + .055) / 1.055) ** 2.4 if int(h[i:i + 2], 16) > 10 else int(h[i:i + 2], 16) / 255 / 12.92 for i in (1, 3, 5))


SLEEK = {"#5f7da6": "#121b28", "#c8383f": "#8d2a2e", "#d9d2c2": "#1b2533", "#4a86d8": "#101a28", "#3a4250": "#0a0e15", "#caa46a": "#3b2f22", "#aab4c0": "#8b97a8", "#e0393e": "#b22f34", "#2f6fd6": "#1d56b0", "#a9b3bf": "#6d7888", "#1a1f27": "#0d141e", "#c9a24a": "#c08a3a", "#9aa6b5": "#8b97a8", "#c2cad4": "#7e8a9b", "#7f8791": "#2a323e"}


def sleek(f):
    """In a technology film the same machine wears dark, precise colours."""
    def g(o, s):
        P, a = f(o, s)
        if o.get("genre") == "technology" and not o.get("color"):
            for p in P: p.color = SLEEK.get(p.color, p.color); p.material = "dark" if p.name == "cone" else p.material
        return P, a
    return g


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


def _screen(w, h, y=0.0, wall=("#0b3f8f", "#7a2fb5")):
    a = np.array([hexc(wall[0]), hexc(wall[1])]); m = dict(S.extrude(rrect(w, h, .19, 16), .012, .002)); t = np.clip((m["v"][:, 2] / h + .5) * .8 + .2 * (m["v"][:, 0] / w + .5), 0, 1)[:, None]; m["col"] = a[0] * t + a[1] * (1 - t); return m


# ------------------------------------------------------------------ hairline drawings on screens and chips
def ribbon(P, w=.008, closed=False, y=0.0):
    """A flat line of even width in the x-z plane, facing the viewer."""
    P = np.array(P, float); n = len(P); nx = np.roll(P, -1, 0) - P; pv = P - np.roll(P, 1, 0)
    if not closed: nx[-1] = pv[-1]; pv[0] = nx[0]
    u = lambda d: np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1)[:, None] + 1e-9); a, b = u(nx), u(pv); m = a + b; m /= np.maximum((m * a).sum(1), .5)[:, None]; m *= w / 2
    v = np.r_[P + m, P - m]; i = np.arange(n if closed else n - 1); j = (i + 1) % n; return S.mesh(np.c_[v[:, 0], np.full(2 * n, y), v[:, 1]], [np.stack([i, i + n, j + n, j], 1)], False)


arc2 = lambda r, a0=0, a1=360, c=(0, 0), n=None: [(c[0] + r * math.cos(math.radians(q)), c[1] + r * math.sin(math.radians(q))) for q in np.linspace(a0, a1, n or max(8, int(abs(a1 - a0) / 3)))]
circ = lambda r, w=.006, c=(0, 0): ribbon(arc2(r, 0, 360, c, 121)[:-1], w, True)
disc2 = lambda r, c=(0, 0): S.mesh(np.array([(c[0], 0, c[1])] + [(x, 0, z) for x, z in arc2(r, 0, 360, c, 49)[:-1]]), [np.array([(0, i + 1, (i + 1) % 48 + 1) for i in range(48)])], False)
box2 = lambda w, h, r=.02, t=.006, c=(0, 0): ribbon([(x + c[0], z + c[1]) for x, z in rrect(w, h, r, 6)], t, True)
fill2 = lambda w, h, r=.02, c=(0, 0): (lambda q: S.mesh(np.array([(c[0], 0, c[1])] + [(x + c[0], 0, z + c[1]) for x, z in q]), [np.array([(0, i + 1, (i + 1) % len(q) + 1) for i in range(len(q))])], False))(rrect(w, h, min(r, w / 2 - 1e-3, h / 2 - 1e-3), 5))
SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abfgcd"}
TEAL, WHITEU, COPPER, REDU, DIM = "#2ff0d0", "#e8f2ff", "#ff9348", "#ff5a4a", "#3a5a78"


def digits(t, h=.2, w=.012, c=(0, 0)):
    a = h * .52; g = h * .22; W_ = sum(g if q == ":" else a + g for q in t) - g; x = c[0] - W_ / 2; out = []; z = c[1]; e = w * .25
    L = {"a": ((0, 1), (1, 1)), "b": ((1, 1), (1, .5)), "c": ((1, .5), (1, 0)), "d": ((0, 0), (1, 0)), "e": ((0, .5), (0, 0)), "f": ((0, 1), (0, .5)), "g": ((0, .5), (1, .5))}
    for q in t:
        if q == ":": out += [disc2(w * .8, (x + g * .1, z + k * h * .2)) for k in (-1, 1)]; x += g; continue
        for s_ in SEG.get(q, "g"): (x0, y0), (x1, y1) = L[s_]; dx, dy = np.sign(x1 - x0) * e, np.sign(y1 - y0) * e; out.append(ribbon([(x + x0 * a + dx, z + (y0 - .5) * h + dy), (x + x1 * a - dx, z + (y1 - .5) * h - dy)], w))
        x += a + g
    return out


def interface(kind, accent=TEAL):
    """What a screen shows, as crisp thin lines. kinds: touch, battery, clock, wifi, signal, location, camera, lock, chat, play, sound, heart, photo, none."""
    A = lambda ms, c: [tinted(m, c) for m in ms]; k = kind
    if k == "battery": return A([ribbon(arc2(.46, 90, -200), .03)], accent) + A([circ(.50, .005), circ(.42, .004)], DIM) + A([box2(.34, .17, .035, .014, (-.01, -.02)), fill2(.17, .11, .02, (-.075, -.02)), fill2(.025, .07, .01, (.185, -.02))], accent) + A([ribbon([(.03, .29), (-.035, .19), (.03, .19), (-.03, .09)], .014)], WHITEU)
    if k == "clock": return A(digits("9:41", .30, .017, (0, .28)), WHITEU) + A([ribbon([(-.34, .02), (.34, .02)], .004)], DIM) + A([ribbon([(-.34, -.10 - .1 * i), (-.34 + w, -.10 - .1 * i)], .012) for i, w in enumerate((.68, .5, .6))], DIM) + A([circ(.16, .008, (0, -.68)), disc2(.03, (0, -.68))], accent)
    if k == "wifi": return A([ribbon(arc2(r, 45, 135, (0, -.28), 40), .030) for r in (.22, .40, .58)] + [disc2(.045, (0, -.24))], accent) + A([circ(.60, .004)], DIM)
    if k == "signal": return A([fill2(.09, .14 + .13 * i, .02, (-.30 + .15 * i, -.25 + (.14 + .13 * i) / 2)) for i in range(4)], accent) + A([box2(.09, .66, .02, .006, (.30, .08)), circ(.62, .004)], DIM)
    if k == "location": return A([ribbon([(x, -.9), (x * .4 + .1, .9)], .004) for x in (-.5, -.2, .15, .5)] + [ribbon([(-.62, z), (.62, z + .18)], .004) for z in (-.7, -.35, 0, .35, .65)], DIM) + A([ribbon(arc2(.17, -30, 210, (0, .16)) + [(0, -.16)], .020, True), disc2(.055, (0, .16))], accent) + A([circ(.10, .006, (0, -.2)), circ(.2, .004, (0, -.2))], accent)
    if k == "camera": return A([circ(.40, .012), circ(.34, .004)], WHITEU) + A([ribbon([(.34 * math.cos(q), .34 * math.sin(q)), (.17 * math.cos(q + 1.25), .17 * math.sin(q + 1.25))], .008) for q in np.arange(6) * pi / 3], accent) + A([box2(1.05, 1.5, .06, .004)], DIM)
    if k == "lock": return A([box2(.40, .32, .05, .018, (0, -.10)), ribbon([(-.12, .06), (-.12, .18)] + arc2(.12, 180, 0, (0, .18)) + [(.12, .18), (.12, .06)], .018), disc2(.03, (0, -.08)), ribbon([(0, -.09), (0, -.17)], .014)], accent) + A([circ(.46, .004)], DIM)
    if k == "chat": return A([box2(.62, .22, .08, .007, (-.18, .50)), box2(.5, .22, .08, .007, (-.24, -.12))], DIM) + A([fill2(.62, .22, .08, (.18, .19)), fill2(.44, .22, .08, (.27, -.43))], "#127f78") + A([ribbon([(-.42, .53), (.02, .53)], .012), ribbon([(-.42, .47), (-.12, .47)], .012), ribbon([(-.42, -.12), (-.1, -.12)], .012), ribbon([(-.06, .19), (.4, .19)], .012), ribbon([(.12, -.43), (.4, -.43)], .012)], WHITEU)
    if k == "play": return A([circ(.40, .012), ribbon([(-.10, .17), (.19, 0), (-.10, -.17)], .02, True)], accent) + A([ribbon([(-.5, -.66), (.5, -.66)], .010)], DIM) + A([ribbon([(-.5, -.66), (-.1, -.66)], .016), disc2(.03, (-.1, -.66))], WHITEU)
    if k == "sound": h = [.12, .3, .52, .24, .7, .95, .6, .34, .8, .5, .26, .4, .14]; return A([fill2(.034, .75 * q, .017, (-.48 + .08 * i, 0)) for i, q in enumerate(h)], accent) + A([ribbon([(-.56, 0), (.56, 0)], .003)], DIM)
    if k == "heart": t = np.linspace(0, 2 * pi, 80)[:-1]; return A([ribbon(np.c_[.022 * 16 * np.sin(t) ** 3, .022 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) + .1], .016, True)], REDU) + A([ribbon([(-.56, -.6), (-.2, -.6), (-.12, -.46), (-.03, -.82), (.05, -.38), (.12, -.6), (.56, -.6)], .010)], accent)
    if k == "photo": return A([box2(1.0, .72, .05, .010)], WHITEU) + A([ribbon([(-.46, -.28), (-.18, .10), (.04, -.14), (.18, .02), (.46, -.28)], .012), circ(.07, .010, (.26, .18))], accent)
    if k == "touch": return A([circ(.46, .004), circ(.30, .004)], DIM) + A([circ(.155, .012)], accent) + A([ribbon([(math.cos(q) * .38, math.sin(q) * .38), (math.cos(q) * .46, math.sin(q) * .46)], .008) for q in np.arange(4) * pi / 2], accent) + A([ribbon(arc2(.38, 20 + 90 * i, 70 + 90 * i), .004) for i in range(4)], WHITEU)
    return []


def bars(w, h): return [tinted(m, WHITEU) for m in digits("9:41", .072, .009, (-w / 2 + .22, h / 2 - .135))] + [tinted(m, WHITEU) for m in (box2(.105, .052, .014, .006, (w / 2 - .20, h / 2 - .135)), fill2(.07, .032, .006, (w / 2 - .212, h / 2 - .135)), fill2(.30, .012, .005, (0, -h / 2 + .06)))]


# ------------------------------------------------------------------ circuit boards
def wiring(w, h, chips, seed=3, lanes=9, pitch=.030, wire=.0075):
    """Bundles of parallel tracks that leave the chips, bend at 45 degrees and end in ringed holes."""
    R = np.random.default_rng(seed); T, V = [], []; X, Z = w / 2 - .04, h / 2 - .04
    for cx, cz, cw, ch in chips:
        for side in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            m = max(3, int(min(lanes, (ch if side[0] else cw) / pitch * .8))); L1, L2 = R.uniform(.05, .14), R.uniform(.08, .5) * (w if side[0] else h) * .5; tw = R.choice([-1, 1]); d45 = R.uniform(.06, .24)
            for i in range(m):
                o = (i - (m - 1) / 2) * pitch; k = o * tw; p0 = np.array([cx + side[0] * cw / 2 + side[1] * o, cz + side[1] * ch / 2 + side[0] * o]); s_ = np.array(side, float); q = np.array([side[1], side[0]], float) * tw
                p1 = p0 + s_ * (L1 - k * .41 + .15); p2 = p1 + (s_ + q) * d45; p3 = p2 + s_ * (L2 + .06 * (i % 3)); P = np.array([p0, p1, p2, p3])
                bad = [j for j in range(1, 4) if abs(P[j, 0]) > X or abs(P[j, 1]) > Z]
                if bad: P = P[:bad[0]]
                if len(P) < 2 or any(abs(P[-1, 0] - a) < c / 2 + .02 and abs(P[-1, 1] - b) < d / 2 + .02 for a, b, c, d in chips): continue
                T.append(ribbon(P, wire)); e = P[-1]; V.append(ribbon([(e[0] + .013 * math.cos(a), e[1] + .013 * math.sin(a)) for a in np.arange(12) * pi / 6], .010, True))
    return T, V


def chip_marks(cx, cz, cw, ch, c="#7f93ab"):
    u = min(cw, ch); return [tinted(m, c) for m in [box2(cw * .84, ch * .84, .012, .0045 * max(1, u / .5), (cx, cz)), disc2(u * .035, (cx - cw * .34, cz + ch * .34))] + [ribbon([(cx - cw * .22, cz + ch * (.10 - .13 * i)), (cx - cw * .22 + cw * q, cz + ch * (.10 - .13 * i))], u * .028) for i, q in enumerate((.44, .30, .37))]]


def passives(spots):
    """Tiny two-ended parts: dark or tan body between bright solder ends."""
    b, e = [], []
    for x, z, a, turn in spots:
        L, W_ = (.052 * a, .028 * a); s1, s2 = ((L, .022 * a, W_), (L * .26, .025 * a, W_ * 1.06)) if not turn else ((W_, .022 * a, L), (W_ * 1.06, .025 * a, L * .26)); b.append(put(S.rounded_box(s1, .002, 2), (x, 0, z)))
        for q in (-1, 1): e.append(put(S.rounded_box(s2, .003, 2), (x + (0 if turn else q * L * .42), 0, z + (q * L * .42 if turn else 0))))
    return b, e


def screws(P, r=.045):
    return [put(S.revolve([(0, 0), (r, 0), (r, .014), (r * .86, .022), (r * .50, .022), (r * .44, .006), (0, .006)], 36), (x, y, z), (90, 0, 0)) for x, y, z in P]


# ------------------------------------------------------------------ the phone, layer by layer
def phone(o, s):
    Part, merge, _ = tools(); w, h, D = 1.5, 3.1, .15; lines = lambda n, L: [((q - (n - 1) / 2) * L / (n - 1)) for q in range(n)]; B = Part; P = []; sw, sh = w - .085, h - .085
    X, Z = lines(8, w * .82), lines(15, h * .9); hx, hz = (X[1] - X[0]) / 2, (Z[1] - Z[0]) / 2; k = .84; dia = lambda x, z: ribbon([(x - hx * k, z), (x, z - hz * k), (x + hx * k, z), (x, z + hz * k)], .0062, True)      # real touch electrodes: chains of diamonds that never meet
    rows, cols = [], []
    for z in Z: rows += [dia(X[i] + hx, z) for i in range(7)] + [ribbon([(x - hx * (1 - k) - .003, z), (x + hx * (1 - k) + .003, z)], .009) for x in X] + [ribbon([(X[-1] + .02, z), (w / 2 - .05, z)], .0055)]
    for x in X: cols += [dia(x, Z[i] + hz) for i in range(14)] + [ribbon([(x, z - hz * (1 - k) - .003), (x, z + hz * (1 - k) + .003)], .009) for z in Z] + [ribbon([(x, Z[0] - .02), (x, -h / 2 + .035)], .0055)]
    solid = lambda x, z: S.mesh(np.array([(x - hx * k, 0, z), (x, 0, z - hz * k), (x + hx * k, 0, z), (x, 0, z + hz * k)]), [np.array([[0, 1, 2, 3]])], False); under = lambda ms, c: [tinted(put(m, (0, .0004, 0)), c) for m in ms]
    rf, cf = under([solid(X[i] + hx, z) for z in Z for i in range(7)], "#06202c"), under([solid(x, Z[i] + hz) for x in X for i in range(14)], "#24130a")
    accent = o.get("accent", TEAL); ui = str(o.get("screen", "clock")).lower()
    P.append(B("glass", S.extrude(rrect(w - .035, h - .035, .215, 16), .018, .006), "clear", "#dff1ff", at=(0, -.078, 0)))
    P.append(B("columns", joined([tinted(q, "#ff8a3c") for q in cols]), "lit", at=(0, -.0672, 0), hidden=not o.get("grid")))
    P.append(B("rows", joined([tinted(q, "#2fd8ff") for q in rows]), "lit", at=(0, -.0660, 0), hidden=not o.get("grid")))
    P.append(B("electrodes", joined(rf + cf), "lit", at=(0, -.0668, 0), hidden=not o.get("grid")))
    wall = _screen(sw, sh, wall=("#050a14", "#0a1626")); P.append(B("display", wall, "lit", at=(0, -.056, 0)))
    pic = [tinted(m, m["col"][0]) for m in interface(ui, accent)] if ui not in ("none", "off") else []; P.append(B("icons", joined(pic + bars(sw, sh)) if ui != "off" else joined([tinted(fill2(.01, .01), "#0a1626")]), "lit", at=(0, -.0634, 0)))
    P.append(B("notch", put(S.extrude(rrect(.34, .085, .042, 10), .003, .001), (0, 0, h / 2 - .145)), "rubber", "#020305", at=(0, -.0655, 0)))
    P.append(B("lens", merge([put(S.revolve([(0, 0), (.024, 0), (.024, .003), (.014, .005), (0, .005)], 30), (.11, 0, h / 2 - .145), (90, 0, 0))]), "screen", "#1c3550", at=(0, -.0665, 0)))
    P.append(B("panel", S.extrude(rrect(w - .06, h - .06, .20, 16), .020, .004), "dark", "#070b12", at=(0, -.040, 0)))
    fl = [ribbon([(-.3 + .012 * i, -h / 2 + .30), (-.3 + .012 * i, -h / 2 + .06)], .004) for i in range(14)]; P.append(B("ribbon", joined([tinted(q, "#b5702c") for q in fl]), "lit", at=(0, -.028, 0)))
    P.append(B("battery", merge([put(S.rounded_box((.86, .055, 1.62), .02), (-.17, 0, -.42))]), "plastic", "#0f1722", at=(0, .012, 0)))
    P.append(B("battery label", joined([tinted(q, "#8fa4bd") for q in [box2(.72, 1.46, .03, .005, (-.17, -.42)), ribbon([(-.45, .12), (.02, .12)], .014), ribbon([(-.45, .05), (-.12, .05)], .008), ribbon([(-.45, .0), (-.06, .0)], .008), circ(.045, .006, (.10, .09)), ribbon([(-.17, -.95), (-.17, -.60)], .006)]] + [tinted(ribbon([(-.17 + .10, -.72), (-.17 - .06, -.80), (-.17 + .06, -.80), (-.17 - .10, -.88)], .010), accent)]), "lit", at=(0, -.0165, 0)))
    ch = [(-.30, .98, .34, .34), (.12, 1.07, .22, .20), (.12, .80, .22, .20), (.52, -.55, .16, .24)]; tr, vi = wiring(1.30, .80, [(a, b - .93, c, d) for a, b, c, d in ch[:3]], 5, 8, .026, .0055); up = lambda ms: [put(m, (0, 0, .93)) for m in ms]
    P.append(B("board", merge([put(S.extrude(rrect(1.32, .82, .05), .018, .003), (0, .02, .93)), put(S.extrude(rrect(.24, 1.72, .03), .018, .003), (.53, .02, -.28))]), "dark", o.get("board", "#0a1c2a"), at=(0, .012, 0)))
    P.append(B("traces", joined([tinted(q, "#c9803a") for q in up(tr) + [ribbon([(.45 + .024 * i, .50), (.45 + .024 * i, -1.08 + .05 * (i % 3))], .0055) for i in range(7)]] + [tinted(q, "#f0b35c") for q in up(vi)]), "lit", at=(0, .0218, 0)))
    P.append(B("chip", merge([put(S.rounded_box((.34, .036, .34), .008), (-.30, 0, .98))]), "dark", "#111a26", at=(0, .006, 0))); P.append(B("chip marks", joined(chip_marks(-.30, .98, .34, .34)), "lit", at=(0, -.0128, 0)))
    P.append(B("parts", merge([put(S.rounded_box((c, .030, d), .006), (a, 0, b)) for a, b, c, d in ch[1:]]), "dark", "#141d2a", at=(0, .008, 0)))
    R = np.random.default_rng(4); sp = [(x, z, .8, t) for x, z, t in [(-.56, .80 + .055 * i, 0) for i in range(7)] + [(-.42 + .05 * i, .70, 1) for i in range(8)] + [(.32, .70 + .05 * i, 0) for i in range(10)] + [(.45, .40 - .06 * i, 0) for i in range(9)] + [(.60, .30 - .07 * i, 0) for i in range(7)]]; pb, pe = passives(sp)
    P.append(B("small parts", merge(pb), "rubber", "#2a2019", at=(0, .012, 0))); P.append(B("solder", merge(pe), "steel", "#cdd6e2", at=(0, .012, 0)))
    P.append(B("screws", merge(screws([(-.60, .012, 1.28), (.60, .012, 1.28), (-.60, .012, .57), (.62, .012, -1.10), (.45, .012, .55)], .032)), "steel", "#aab6c6"))
    P.append(B("frame", ring_plate(w, h, .23, .028, D, .012, 22), "metal", o.get("color", "#aab6c8"), at=(0, .0, 0)))
    P.append(B("bands", merge([put(S.rounded_box((.032, D * .8, .014), .002, 2), (x, 0, z)) for x in (-w / 2 + .013, w / 2 - .013) for z in (1.12, -1.12)]), "rubber", "#2b3442"))
    P.append(B("back", S.extrude(rrect(w - .035, h - .035, .215, 16), .016, .006), "dark", o.get("back", "#0d1420"), at=(0, .072, 0)))
    P.append(B("charging coil", put(S.coil(.17, .40, 11, .0085, 0, 8), (0, .055, -.42), (90, 0, 0)), "copper", "#e07a34"))
    cam = [put(S.revolve([(0, 0), (.15, 0), (.15, .035), (.135, .045), (.112, .045), (.108, .03), (0, .03)], 60), (x, .078, z), (-90, 0, 0)) for x, z in ((.42, 1.18), (.42, .80), (.10, .99))]
    P.append(B("cameras", merge(cam), "steel", "#5b6675")); P.append(B("camera glass", merge([put(S.ellipsoid((.19, .19, .03)), (x, .112, z), (-90, 0, 0)) for x, z in ((.42, 1.18), (.42, .80), (.10, .99))]), "screen", "#13253a"))
    P.append(B("buttons", merge([put(S.rounded_box((.016, .045, a), .007), (w / 2 + .005, 0, z)) for a, z in ((.40, .50),)] + [put(S.rounded_box((.016, .045, .22), .007), (-w / 2 - .005, 0, z)) for z in (.62, .34)]), "metal", o.get("color", "#aab6c8")))
    Y = {"glass": -1.572, "electrodes": -.8622, "columns": -.8628, "rows": -.864, "icons": -.29, "notch": -.29, "lens": -.29, "display": -.29, "panel": -.28, "ribbon": -.28, "battery": .25, "battery label": .25, "board": .25, "traces": .25, "chip": .25, "chip marks": .25, "parts": .25, "small parts": .25, "solder": .25, "screws": .25, "frame": .62, "bands": .62, "buttons": .62, "back": 1.05, "charging coil": 1.05, "cameras": 1.05, "camera glass": 1.05}
    for p in P: p.burst = np.array([0, Y[p.name], 0.]); p.reveal = p.name in ("rows", "columns", "electrodes")
    return P, {"screen": (0, -.09, 0), "chip": (-.30, -.02, .98), "top": (0, 0, 1.55), "crossing": (X[4], -.93, Z[9])}


# ------------------------------------------------------------------ a pointing hand; the fingertip is at the origin
def hand(o, s):
    Part, merge, _ = tools(); L = [rod((0, -.115, 0), (0, -.40, .02), .098, .112), rod((0, -.40, .02), (0, -.78, .05), .112, .122), rod((0, -.78, .05), (.02, -1.28, 0), .124, .150)]
    L += [ball((.20, -1.52, -.09), (.30, .36, .27)), ball((.14, -1.86, -.12), (.27, .38, .25))]                                                                                      # palm
    for i, (x, z) in enumerate(((.24, -.02), (.43, -.06), (.59, -.13))): r = .118 - .011 * i; L += [rod((x, -1.42, z), (x + .01, -1.04 + .05 * i, z - .02), r + .015, r), rod((x + .01, -1.04 + .05 * i, z - .02), (x, -1.08 + .04 * i, z - .29), r, r * .95), rod((x, -1.08 + .04 * i, z - .29), (x - .01, -1.36, z - .30), r * .95, r * .85)]
    L += [rod((-.04, -1.72, -.18), (-.10, -1.38, -.28), .135, .115), rod((-.10, -1.38, -.28), (.10, -1.13, -.36), .112, .088)]                                                          # thumb
    m = S.blob(L, 120, .055); q = np.linspace(0, 1, 9); nail = S.ellipsoid((.125, .19, .05), 40, 24)
    if o.get("style", "scan" if o.get("genre") == "technology" else "skin") == "scan":        # technology films: the finger as a precise scan, no clay
        q = np.r_[np.linspace(0, .17, 36), np.linspace(.18, 2.4, 130)]; rad = .098 + .020 * np.clip((q - .17) / .33, 0, 1) - .008 * np.exp(-((q - .62) / .07) ** 2) + .010 * np.exp(-((q - .74) / .12) ** 2) - .008 * np.exp(-((q - 1.30) / .08) ** 2) + .016 * np.exp(-((q - 1.46) / .16) ** 2) + .012 * np.clip((q - 1.5) / .8, 0, 1)
        rad[:36] = .098 * np.maximum(.015, 1 - (1 - q[:36] / .17) ** 2.1) ** .5; top = .012 * np.clip((q - .3) / .3, 0, 1); C = np.c_[0 * q, -q, top + .055 * np.sin(np.clip((q - .55) / 1.3, 0, 1) * pi) - .10 * np.clip((q - 1.2) / 1.2, 0, 1) ** 1.6]
        m = S.tube(C, .1, seg=80, smooth_path=False, flat=1.12, rad=lambda _: rad); L = lambda pts, w, c: tinted(put(ribbon(pts, w), (0, 0, 0)), c)
        def on_top(x, y): r = np.interp(-y, q, rad); return np.interp(-y, q, C[:, 2]) + math.sqrt(max(0, 1 - min(.98, abs(x) / r) ** 2)) * r * 1.12 + .003
        def wrap(P, w, c, closed=False): g = ribbon([(x, y) for x, y in P], w, closed); v = g["v"].copy(); g["v"] = np.array([(a, b, on_top(a, b)) for a, _, b in v]); return tinted(g, c)
        sk = 0; nl = [(x * (1 - .10 * (zz < 0)), -.150 + zz) for x, zz in rrect(.128, .185, .058, 10)]; lines = [wrap(nl, .0055, "#c9f6ff", True)] + [wrap([(x * f, -.150 + (zz + .150) * f) for x, zz in nl], .012, "#0b2734", True) for f in np.linspace(.92, .08, 8)] + [wrap([(x, -y0 - .010 * (1 - (x / .07) ** 2)) for x in np.linspace(-.07, .07, 15)], .0035, "#2f9fc4") for y0 in (.595, .625, .655, 1.27, 1.305, 1.34)]
        return [Part("skin", m, "holo", o.get("color", "#39cfff")), Part("nail", joined(lines), "lit")], {"tip": (0, 0, 0), "nail": (0, -.1, .1)}
    c = o.get("skin", "#c08a63"); arm = S.tube([(.13, -1.9, -.12), (.13, -2.35, -.12)], .23, .25, seg=40, n=20); cuff = S.tube([(.13, -2.22, -.12), (.13, -2.32, -.12), (.13, -3.1, -.12)], .30, .33, seg=44, n=40)
    return [Part("skin", merge([m, arm]), "hand", c), Part("nail", put(nail, (0, -.115, .083), (-9, 0, 0)), "hand", "#ecc4ac"), Part("sleeve", cuff, "fabric", o.get("sleeve", "#2f6fd6"))], {"tip": (0, 0, 0), "nail": (0, -.1, .1)}


# ------------------------------------------------------------------ electronics and machines
def board(o, s):
    """A detailed board lying flat: bundles of gold tracks, ringed holes, chips with marks, coils, capacitors, connectors."""
    Part, merge, _ = tools(); W_, H_ = 3.2, 2.2; flat = lambda ms, z: [put(m, (0, 0, z), (-90, 0, 0)) for m in ms]        # drawn upright like a screen, then laid down
    chips = [(0, 0, .80, .80), (-1.12, .52, .46, .62), (1.16, .48, .40, .40), (1.10, -.62, .56, .34), (-1.08, -.66, .34, .34)]; tr, vi = wiring(W_, H_, chips, 8, 14, .034, .0085); T = .05
    R = np.random.default_rng(2); sp = []
    for cx, cz, cw, ch in chips:
        for sx in (-1, 1):
            for i in range(int(ch / .11)): sp.append((cx + sx * (cw / 2 + .13 + .10 * (i % 2)), cz - ch / 2 + .08 + .11 * i, 1.25, 0))
    sp += [(-.55 + .075 * i, .86, 1.25, 1) for i in range(15)] + [(-.40 + .075 * i, -.88, 1.25, 1) for i in range(12)]; sp = [q for q in sp if abs(q[0]) < W_ / 2 - .08 and abs(q[1]) < H_ / 2 - .08 and not any(abs(q[0] - a) < c / 2 + .04 and abs(q[1] - b) < d / 2 + .04 for a, b, c, d in chips)]
    pb, pe = passives(sp); lay = lambda ms, z: [put(m, (0, 0, z), (-90, 0, 0)) for m in ms]
    body = [put(S.rounded_box((c, d, .085), .012), (a, b, T + .045)) for a, b, c, d in chips[1:]]; caps = [put(S.revolve([(0, 0), (.085, 0), (.085, .02), (.078, .026), (.085, .034), (.085, .20), (.077, .212), (0, .212)], 48), (x, y, T)) for x, y in ((-1.46, -.35), (-1.46, -.13), (.66, .80), (.86, .80))]
    ind = [put(S.coil(.055, .055, 7, .012, .10, 10), (x, y, T + .07)) for x, y in ((1.46, .05), (1.46, -.18))]; conn = [put(S.rounded_box((.52, .20, .13), .015), (-.20, -1.02, T + .06))]; pins = [put(S.rounded_box((.016, .22, .014), .003, 2), (-.42 + .034 * i, -1.10, T + .012)) for i in range(14)]
    fingers = [tinted(fill2(.036, .13, .004, (-1.35 + .052 * i, 1.02)), "#f2b34a") for i in range(16)]; bga = [put(S.rounded_box((.80, .80, .05), .010), (0, 0, T + .026)), ]; lid = put(S.rounded_box((.60, .60, .055), .016), (0, 0, T + .075))
    marks = [m for a, b, c, d in chips[1:] for m in lay(chip_marks(a, b, c, d), T + .0895)] + lay(chip_marks(0, 0, .58, .58, "#4a5a70"), T + .1040)
    return [Part("board", S.rounded_box((W_, H_, .10), .018), "dark", o.get("color", "#0a1d2b")), Part("traces", joined([tinted(m, "#c07a36") for m in lay(tr, T + .0012)] + [tinted(m, "#f2b75e") for m in lay(vi, T + .0018)] + lay(fingers, T + .0016)), "lit"),
            Part("chip", merge(bga), "dark", "#101a26"), Part("lid", lid, "steel", "#9aa6b6"), Part("marks", joined(marks), "lit"), Part("memory", merge(body), "dark", "#0e1621"), Part("capacitors", merge(caps), "steel", "#7d8b9d"), Part("resistors", merge([put(m, (0, 0, T + .014), (-90, 0, 0)) for m in pb]), "rubber", "#2c211a"), Part("solder", merge([put(m, (0, 0, T + .014), (-90, 0, 0)) for m in pe]), "steel", "#cfd8e4"),
            Part("coils", merge(ind), "copper", "#e07a34"), Part("connector", merge(conn), "rubber", "#0c1118"), Part("pins", merge(pins), "gold", "#e8b04a"), Part("screws", merge([put(m, (0, 0, 0)) for m in [put(S.revolve([(0, 0), (.07, 0), (.07, .02), (.06, .032), (.035, .032), (.03, .01), (0, .01)], 40), (x, y, T)) for x in (-1.48, 1.48) for y in (-.97, .97)]]), "steel", "#aeb9c8")], {"chip": (0, 0, .2), "left": (-1.6, 0, .1), "right": (1.6, 0, .1), "memory": (-1.12, .52, .15)}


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
    Part, merge, _ = tools(); keys = [put(S.rounded_box((.155, .15, .03), .01), (-1.0 + .182 * c, .1 - .182 * r, .075)) for r in range(4) for c in range(12)] + [put(S.rounded_box((.9, .15, .03), .01), (0, -.63, .075))]; tech = o.get("genre") == "technology"; scr = _screen(2.3, 1.42, wall=("#050a14", "#0b1a2c") if tech else ("#12306e", "#0e8f8a")); tilt = (-12, 0, 0); hinge = (0, .82, .06)
    ln = [tinted(put(S.extrude(rrect(w, .022 if o.get("genre") == "technology" else .05, .01, 3), .010, .002), (-.95 + w / 2, -.012, .45 - .13 * i)), c) for i, (w, c) in enumerate(((.9, "#ffd23f"), (1.4, "#ffffff"), (1.1, "#7fe3ff"), (1.6, "#ffffff"), (.7, "#ff8a5c"), (1.3, "#ffffff"), (1.0, "#9dff8a")))]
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


def headphones(o, s):
    """One ear cup, seen from the ear side and cut open, with half of the head band: cushion, driver, microphones, circuit."""
    Part, merge, _ = tools(); R90 = (90, 0, 0); y = lambda m, d: put(m, (0, d, 0), R90); A = F(o, "arc", 235); ro = lambda P, d=0: put(turned(P, A), (0, d, 0), (90, 0, 0)); full = lambda P, d=0: put(S.revolve(P, 110), (0, d, 0), R90)
    shell = full([(0, -.52), (.98, -.52), (1.16, -.44), (1.24, -.28), (1.24, .05), (1.20, .05), (1.20, -.26), (1.13, -.40), (.97, -.47), (0, -.47)]); trim = full([(1.22, -.06), (1.262, -.05), (1.262, .0), (1.22, .01)]); cush = ro([(.80 + .25 + .23 * math.cos(a), .30 + .22 * math.sin(a)) for a in np.linspace(0, 2 * pi, 37)[:-1]]); baffle = full([(.56, .02), (1.2, .02), (1.2, .06), (.56, .06)])
    ring_ = full([(.54, .0), (.62, .0), (.62, .10), (.54, .10)]); cone = full([(.02, -.02), (.18, -.05), (.52, .07), (.55, .07), (.55, .085), (.51, .085), (.18, -.03), (.02, .0)]); cap = full([(.20 * math.sin(a) + .001, -.05 + .07 * math.cos(a)) for a in np.linspace(pi / 2, 0, 16)]); mag = full([(0, -.36), (.40, -.36), (.40, -.18), (0, -.18)])
    coil = put(S.coil(.21, .21, 9, .011, .12, 10), (0, .12, 0), R90); mic = [y(S.revolve([(0, 0), (.075, 0), (.075, .05), (.06, .06), (0, .06)], 40), 0) for _ in (0, 1)]; mp = [(-.86, -.075, .28), (.86, -.075, .28)]; mics = merge([put(q, p) for q, p in zip(mic, mp)]); holes = joined([tinted(put(disc2(.010, (.032 * math.cos(a), .032 * math.sin(a))), (p[0], p[1] - .064, p[2])), "#0a0f16") for p in mp for a in np.arange(6) * pi / 3])
    pc = put(S.extrude([(.62 * math.cos(a), .62 * math.sin(a)) for a in np.linspace(math.radians(215), math.radians(325), 26)] + [(1.10 * math.cos(a), 1.10 * math.sin(a)) for a in np.linspace(math.radians(325), math.radians(215), 26)], .03, .004), (0, -.005, 0)); chip = put(S.rounded_box((.26, .05, .20), .01), (0, -.045, -.86)); tr, vi = wiring(1.7, .60, [(0, 0, .26, .20)], 6, 6, .026, .006); near = lambda ms: [put(m, (0, -.022, -.86)) for m in ms if (np.hypot(m["v"][:, 0], m["v"][:, 2] - .86) < 1.07).all() and (np.hypot(m["v"][:, 0], m["v"][:, 2] - .86) > .65).all()]
    grid = full([(0, .11), (.52, .11), (.52, .115), (0, .115)]); a = np.linspace(0, 1, 40); band = S.tube([(0, .22, 1.20), (0, .22, 1.62), (.10, .22, 2.02), (.52, .22, 2.46), (1.15, .22, 2.72), (1.9, .22, 2.80)], .10, .10, n=90, seg=20, flat=.42); fork = [S.tube([(-.80, .18, .95), (-.55, .24, 1.24), (0, .25, 1.36), (.55, .24, 1.24), (.80, .18, .95)], .035, n=60), put(S.rounded_box((.16, .12, .42), .02), (0, .22, 1.52))]
    P = [Part("shell", shell, "dark", o.get("color", "#0e1520")), Part("trim", trim, "metal", "#aab6c8"), Part("cushion", cush, "rubber", "#141b26"), Part("baffle", baffle, "dark", "#0c131d"), Part("ring", ring_, "metal", "#9aa6b8"), Part("cone", cone, "dark", "#1a2636"), Part("cap", cap, "metal", "#b4c0d2"), Part("magnet", mag, "steel", "#8b97a8"), Part("coil", coil, "copper"), Part("microphones", mics, "metal", "#c2ccda"), Part("holes", holes, "lit"),
         Part("board", pc, "dark", "#0a1d2b"), Part("traces", joined([tinted(m, "#c9803a") for m in near(tr)] + [tinted(m, "#f2b75e") for m in near(vi)] + [tinted(circ(.012, .006, (0, 0)), "#0a1d2b")]), "lit"), Part("chip", chip, "dark", "#111a26"), Part("chip marks", put_col(joined(chip_marks(0, 0, .26, .20)), (0, -.0715, -.86)), "lit"), Part("band", band, "dark", "#111a27"), Part("fork", merge(fork), "metal", "#9aa6b8")]
    for p, d in zip(P, (1.0, .8, -1.35, .15, -.35, -.55, -.85, .45, .12, -.2, -.2, -.1, -.1, -.1, -.1, 1.0, .9)): p.burst = np.array([0, d, 0.])
    for p in P:
        if p.name in ("cone", "cap", "coil"): p.follow = "cone"; p.axis = (0, -1, 0)
    return P, {"mic": (-.86, -.15, .28), "chip": (0, -.1, -.86), "ear": (0, -.7, 0), "driver": (0, -.15, 0)}


def put_col(m, at): q = put(m, at); return q


def charging_pad(o, s):
    """A round charging pad with its cover off: flat copper coil, screws, cable. 'coil2' is a second coil to lift above it."""
    Part, merge, _ = tools(); base = S.revolve([(0, -.10), (1.42, -.10), (1.48, -.085), (1.50, -.05), (1.50, .05), (1.485, .075), (1.45, .08), (1.44, .03), (0, .03)], 160); rim = S.tube([(1.38 * math.cos(a), 1.38 * math.sin(a), .034) for a in np.linspace(0, 2 * pi, 181)], .006, seg=8, smooth_path=False); coil = put(S.coil(.36, .92, 13, .021, 0, 12), (0, 0, .065)); co2 = put(S.coil(.36, .92, 13, .021, 0, 12), (0, 0, 1.0))
    scr = merge([put(S.revolve([(0, 0), (.055, 0), (.055, .018), (.046, .026), (.026, .026), (.022, .008), (0, .008)], 36), (1.16 * math.cos(a), 1.16 * math.sin(a), .03)) for a in np.arange(4) * pi / 2 + pi / 4]); cable = S.tube([(0, 1.46, 0), (0, 1.9, 0), (.15, 2.8, .1), (.5, 4.2, .3)], .045, n=80, seg=18); plug = put(S.rounded_box((.22, .34, .13), .02), (0, 1.60, 0))
    return [Part("base", base, "dark", o.get("color", "#0c121b")), Part("edge", S.revolve([(1.495, -.045), (1.508, -.04), (1.508, .04), (1.495, .045)], 160), "metal", "#b4c0d2"), Part("line", rim, "glow", "#2f9fd0"), Part("coil", coil, "copper", "#e07a34"), Part("coil2", co2, "copper", "#e07a34", hidden=not o.get("second")), Part("screws", scr, "metal", "#8b97a8"), Part("cable", cable, "dark", "#263140", nofit=True), Part("plug", plug, "rubber", "#0a0e15", nofit=True)], {"coil": (0, 0, .1), "above": (0, 0, 1.0)}


def cell_pack(o, s):
    """A lithium battery cell, cut open: copper and aluminium foils with separators, case and pole. Flow ions from 'minus' to 'plus'."""
    Part, merge, _ = tools(); A = 250; T = lambda r0, r1, z0, z1: turned([(r0, z0), (r1, z0), (r1, z1), (r0, z1)], A, 120); cu, al, se = [], [], []
    for i in range(6): r = .16 + .095 * i; h = 1.18 - .05 * (i % 2); cu.append(T(r, r + .016, -h, h)); se.append(T(r + .024, r + .034, -1.24, 1.24)); al.append(T(r + .044, r + .060, -h + .05, h - .05)); se.append(T(r + .070, r + .080, -1.24, 1.24))
    case = turned([(.775, -1.40), (.80, -1.40), (.80, 1.36), (.70, 1.42), (.69, 1.40), (.775, 1.34)], A, 120); bot = S.revolve([(0, -1.42), (.80, -1.42), (.80, -1.37), (0, -1.37)], 120); top = S.revolve([(0, 1.36), (.62, 1.36), (.62, 1.42), (.30, 1.43), (.28, 1.52), (0, 1.52)], 100); core = S.revolve([(0, -1.3), (.09, -1.3), (.09, 1.36), (0, 1.36)], 40)
    return [Part("case", case, "dark", o.get("color", "#101a28")), Part("bottom", bot, "metal", "#9aa6b8"), Part("copper foil", merge(cu), "copper", "#e07a34"), Part("aluminium foil", merge(al), "metal", "#c6d0de"), Part("separator", merge(se), "ceramic", "#2a3a4c"), Part("core", core, "metal", "#8b97a8"), Part("top", top, "metal", "#b4c0d2")], {"plus": (0, 0, 1.5), "minus": (0, 0, -1.4), "layers": (0, -.45, 0)}


def router(o, s):
    Part, merge, _ = tools(); body = put(S.rounded_box((2.4, 1.4, .26), .05), (0, 0, 0)); vents = joined([tinted(put(fill2(.50, .016, .006, (0, 0)), (x, y, .1315), (-90, 0, 0)), "#04070c") for x in (-.6, .0, .6) for y in np.linspace(-.3, .45, 11)]); ant = [put(S.rounded_box((.11, .05, 1.35), .02), (x, .62, .72), (-6, x * 7, 0)) for x in (-.95, -.32, .32, .95)]; hin = [put(S.rounded_box((.16, .14, .16), .03), (x, .64, .05)) for x in (-.95, -.32, .32, .95)]
    leds = [put(S.rounded_box((.045, .01, .018), .003), (-.45 + .15 * i, -.703, .02)) for i in range(6)]; return [Part("body", body, "dark", o.get("color", "#0c121b")), Part("trim", put(S.rounded_box((2.408, 1.408, .012), .004), (0, 0, -.03)), "metal", "#8b97a8"), Part("vents", vents, "lit"), Part("antennas", merge(ant), "dark", "#121b28"), Part("hinges", merge(hin), "metal", "#5b6675"), Part("lights", merge(leds), "glow", "#2ff0d0")], {"antenna": (.32, .55, 1.35), "front": (0, -.8, 0), "top": (0, .6, 1.5)}


def lens(o, s):
    """A camera lens cut open: glass elements in a metal barrel in front of the sensor. Light goes from 'front' to 'sensor' along -y -> +y."""
    Part, merge, _ = tools(); A = 235; tr_ = lambda P: put(put(turned(P, A), (0, 0, 0), (90, 0, 0)), (0, 0, 0), (0, 108, 0)); bar = tr_([(1.0, -1.2), (1.12, -1.2), (1.12, -.2), (1.18, -.2), (1.18, .5), (1.12, .5), (1.12, 1.25), (1.0, 1.25)]); rings = merge([put(S.revolve([(r, z), (r + .035, z + .004), (r + .035, z + .05), (r, z + .054)], 120), (0, 0, 0), (90, 0, 0)) for r, z in ((1.17, .42), (1.17, -.18), (1.11, 1.18))])
    def el(z, r, a, b, t): x = np.linspace(0, r, 24); up = [(q, z + t / 2 + a * (1 - (q / r) ** 2)) for q in x]; dn = [(q, z - t / 2 - b * (1 - (q / r) ** 2)) for q in x[::-1]]; return put(S.revolve(dn[::-1][:1] + dn[::-1] + up[::-1], 100), (0, 0, 0), (90, 0, 0))
    G_ = [el(.95, .95, .20, .02, .12), el(.45, .78, -.10, -.08, .24), el(-.05, .62, .10, .10, .10), el(-.55, .72, .16, .04, .10)]; q = S.rounded_box((1.15, .05, .86), .01); sen = put(q, (0, 1.42, 0)); chip = put(fill2(.96, .68, .01), (0, 1.392, 0)); iris = [put(S.extrude([(.34 * math.cos(a) + .0, .34 * math.sin(a)), (.98 * math.cos(a + .15), .98 * math.sin(a + .15)), (.98 * math.cos(a + 1.2), .98 * math.sin(a + 1.2)), (.34 * math.cos(a + 1.05), .34 * math.sin(a + 1.05))], .012, .002), (0, .22 + .004 * i, 0)) for i, a in enumerate(np.arange(6) * pi / 3)]
    return [Part("barrel", bar, "dark", o.get("color", "#0c121b")), Part("rings", rings, "metal", "#9aa6b8")] + [Part(f"glass{i+1}", g, "glass", "#bfe6ff") for i, g in enumerate(G_)] + [Part("iris", merge(iris), "dark", "#1a2432"), Part("sensor", sen, "dark", "#10202c"), Part("pixels", tinted(chip, "#15506a"), "lit")], {"front": (0, -1.6, 0), "sensor": (0, 1.35, 0), "iris": (0, .2, 0)}


DEVICES = {"phone": phone, "smartphone": phone, "hand": hand, "finger": hand, "board": board, "circuit": board, "circuit board": board, "speaker": speaker, "motor": motor, "gears": gears, "laptop": laptop, "computer": laptop, "satellite": satellite, "tower": tower, "antenna": tower, "headphones": headphones, "headphone": headphones, "earphone": headphones, "charging pad": charging_pad, "charger": charging_pad, "cell pack": cell_pack, "battery cell": cell_pack, "lithium battery": cell_pack, "router": router, "wifi router": router, "lens": lens, "camera lens": lens}
DEVICES = {k: sleek(f) for k, f in DEVICES.items()}
