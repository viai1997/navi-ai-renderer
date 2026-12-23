"""Cut-out animal rigs: one still picture becomes a jointed puppet.
Legs are 3-bone chains solved with inverse kinematics from planted paws, so feet never slide; the torso has a
flexing spine, neck, head, ears and a trailing tail. All angles in degrees, clockwise positive on screen.
Every rig faces right (mirror first when the art faces left)."""
import ctypes, math, os, subprocess, tempfile
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(tempfile.gettempdir(), f"navi_raster_{os.getuid()}.so")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(os.path.join(HERE, "raster.c")):
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", _so + f".{os.getpid()}", os.path.join(HERE, "raster.c"), "-lm"], check=True)
    os.replace(_so + f".{os.getpid()}", _so)
C = ctypes.CDLL(_so)
M = 260                                           # canvas margin around the picture

RIGS = {
 "fox": {
  "ground": 890, "cut": [(198, 560), (300, 552), (440, 600), (515, 612), (545, 585), (600, 592), (645, 552), (760, 560), (900, 1024), (150, 1024), (150, 745), (165, 700), (196, 640)],
  "pivot": (400, 480), "spine": None,
  "neck": ((560, 390), (.6, -.8), 150, .55), "head": ((655, 330), (.6, -.8), 110, .45),
  "ears": [((680, 225), (0, -1), 90, (600, 100, 742, 235)), ((770, 205), (0, -1), 90, (745, 90, 830, 212))],
  "tail": ((205, 440), (-.45, .89), 430, 212), "breathe": (380, 540, 150),
  "eye": ((768, 294), (24, 12), (96, 140, 226)),
  "legs": [
   {"n": "ff", "far": 1, "poly": [(552, 560), (640, 540), (628, 600), (632, 700), (650, 800), (720, 855), (724, 894), (632, 894), (603, 845), (596, 800), (558, 680)], "j": [(592, 500), (590, 615), (622, 800), (680, 885)], "bend": 1, "yr": (500, 580), "stub": ((596, 560), (44, 62), (48, 36, 62)), "n0": 640},
   {"n": "hf", "far": 1, "poly": [(296, 540), (440, 560), (424, 640), (392, 690), (362, 745), (416, 835), (446, 858), (442, 887), (368, 887), (362, 850), (306, 768), (303, 740), (326, 690), (320, 650), (300, 600)], "j": [(365, 520), (382, 630), (332, 748), (405, 878)], "bend": -1, "yr": (520, 600), "stub": ((365, 560), (66, 60), (48, 36, 62)), "n0": 365},
   {"n": "hn", "far": 0, "poly": [(200, 400), (285, 420), (302, 552), (285, 610), (240, 670), (214, 745), (224, 845), (254, 868), (254, 894), (176, 894), (176, 740), (203, 690), (201, 600)], "j": [(248, 455), (272, 590), (196, 738), (218, 884)], "bend": -1, "yr": (450, 590), "n0": 236},
   {"n": "fn", "far": 0, "poly": [(446, 470), (530, 470), (526, 560), (521, 615), (520, 730), (528, 830), (572, 868), (572, 906), (486, 906), (480, 842), (468, 830), (452, 690), (438, 612)], "j": [(486, 490), (482, 615), (500, 815), (530, 892)], "bend": 1, "yr": (490, 610), "n0": 520}]},
 "rabbit": {
  "ground": 918, "cut": [(0, 725), (60, 725), (100, 752), (165, 770), (240, 785), (300, 768), (425, 722), (450, 725), (500, 735), (545, 702), (580, 690), (720, 650), (720, 986), (0, 986)],
  "fill": [([(145, 473), (258, 473), (324, 530), (344, 600), (334, 664), (260, 690), (170, 752), (105, 742), (66, 690), (48, 600), (62, 520)], (380, 500))],
  "scut": ((52, 640), (46, 40)),
  "pivot": (400, 560), "spine": ((360, 520), (-1, .1), 210),
  "neck": ((560, 440), (.62, -.78), 130, .5), "head": ((610, 400), (.62, -.78), 110, .5),
  "ears": [((580, 265), (-.35, -.93), 150, (420, 0, 600, 265)), ((632, 235), (.1, -1), 150, (604, 0, 700, 240))],
  "tail": None, "breathe": (330, 560, 190), "eye": ((680, 304), (27, 24), (88, 130, 190)),
  "legs": [
   {"n": "ff", "far": 1, "copy": "fn", "shift": (56, -2)}, {"n": "hf", "far": 1, "copy": "hn", "shift": (70, -4)},
   {"n": "hn", "far": 0, "poly": [(145, 475), (255, 475), (320, 530), (340, 600), (330, 680), (264, 780), (224, 832), (265, 866), (340, 884), (347, 922), (184, 922), (163, 880), (156, 802), (98, 760), (60, 715), (38, 640), (43, 560), (80, 500)], "j": [(192, 590), (292, 712), (192, 872), (325, 908)], "bend": -1, "yr": (600, 790), "n0": 300},
   {"n": "fn", "far": 0, "poly": [(446, 600), (546, 600), (549, 700), (547, 850), (562, 880), (598, 884), (611, 897), (612, 914), (602, 924), (508, 924), (500, 860), (490, 800), (452, 730), (425, 680)], "j": [(512, 610), (492, 740), (525, 868), (575, 912)], "bend": 1, "yr": (620, 740), "n0": 560}]},
 "fox_sit": {                                     # art mirrored: x -> 1024 - x
  "ground": 965, "cut": None, "erase": [(0, 1024), (0, 700), (1024, 1024)][:0], "pivot": (560, 960), "spine": None,
  "neck": ((560, 470), (.6, -.8), 170, .5), "head": ((600, 420), (.6, -.8), 120, .5),
  "ears": [((625, 215), (.1, -1), 120, (565, 20, 700, 225)), ((830, 200), (.4, -.9), 110, (772, 30, 910, 215))],
  "tailtip": ((235, 900), (1, .25), 190, (150, 850, 420, 980)), "tail": None, "breathe": (420, 620, 150),
  "eye": ((724, 293), (34, 17), (66, 118, 226)), "legs": []}}


def rot(p, c, a):
    a = np.radians(a); s, k = np.sin(a), np.cos(a); d = np.asarray(p, float) - c
    return np.stack([c[0] + k * d[..., 0] - s * d[..., 1], c[1] + s * d[..., 0] + k * d[..., 1]], -1)


def ss(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def hold(t, seed, rate=1.0, move=.2):
    """natural 'look around': still, then a quick eased turn, then still"""
    q = t * rate + seed * 3.7; i = math.floor(q)
    r = lambda n: np.random.RandomState((n * 7919 + seed * 104729) % 2 ** 31).uniform(-1, 1)
    return r(i - 1) + (r(i) - r(i - 1)) * float(ss((q - i) / (move * rate)))


class Rig:
    def __init__(s, kind, im):
        s.k = kind; r = s.r = RIGS[kind]; h, w = im.shape[:2]; s.w, s.h = w, h
        s.cw, s.ch = w + 2 * M, h + 2 * M
        a = im[..., 3].copy(); a[int(r["ground"]) + 8:] = 0
        im = im.copy(); im[..., 3] = a
        body = im.copy()
        if r.get("fill"):
            for poly, src in r["fill"]:
                x, y = src; c = np.median(im[y - 25:y + 25, x - 25:x + 25, :3].reshape(-1, 3), 0)
                m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(poly)], 255); m = cv2.GaussianBlur(m, (0, 0), 3)[..., None] / 255.0
                body[..., :3] = body[..., :3] * (1 - m) + c * m
        if r.get("cut"):
            m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(r["cut"])], 255, cv2.LINE_AA); body[..., 3] = np.minimum(body[..., 3], 255 - m)
        if r.get("scut"):
            c, (rx, ry) = r["scut"]; lay = np.zeros_like(body); rnd = np.random.RandomState(2)
            for col, g in (((34, 26, 38), 7), ((236, 244, 250), 0)):
                for k in range(16):
                    an = 2 * math.pi * k / 16
                    cv2.circle(lay, (int(c[0] + rx * .62 * math.cos(an)), int(c[1] + ry * .62 * math.sin(an))), int(17 + rnd.randint(0, 5)) + g, col + (255,), -1, cv2.LINE_AA)
                cv2.ellipse(lay, c, (int(rx * .7) + g, int(ry * .7) + g), 0, 0, 360, col + (255,), -1, cv2.LINE_AA)
            al = body[..., 3:] / 255.0; out = lay * (1 - al) + body * al; out[..., 3] = np.maximum(lay[..., 3], body[..., 3]); body = out.astype(np.uint8)
        s.layers, by = [], {}
        for L in r["legs"]:
            if "copy" not in L:
                m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.int32(L["poly"])], 255, cv2.LINE_AA)
                tx = im.copy(); tx[..., 3] = np.minimum(tx[..., 3], m)
                if L.get("stub"):
                    c, ax, col = L["stub"]; st = np.zeros_like(tx); cv2.ellipse(st, c, ax, 0, 0, 360, col + (255,), -1, cv2.LINE_AA)
                    al = tx[..., 3:] / 255.0; o = st * (1 - al) + tx * al; o[..., 3] = np.maximum(st[..., 3], tx[..., 3]); tx = o.astype(np.uint8)
                by[L["n"]] = (L, tx)
        for L in r["legs"]:
            if "copy" in L:
                L0, tx = by[L["copy"]]; dx, dy = L["shift"]
                tx = cv2.warpAffine(tx, np.float64([[1, 0, dx], [0, 1, dy]]), (w, h)); tx[..., :3] = (tx[..., :3] * np.array([.66, .6, .6])).astype(np.uint8)
                L = {**L0, **L, "j": [(x + dx, y + dy) for x, y in L0["j"]], "n0": L0["n0"] + dx, "yr": L0["yr"]}
            else:
                tx = by[L["n"]][1]
            s.layers.append(s.mesh(tx, L))
        nf = sum(1 for L in s.layers if L["leg"]["far"])
        b = s.mesh(body, None)
        e, er, ec = r["eye"]; shut = body.copy()     # blink texture
        cv2.ellipse(shut, e, (er[0] + 5, er[1] + 5), 0, 0, 360, tuple(int(v) for v in ec) + (255,), -1, cv2.LINE_AA)
        cv2.ellipse(shut, (e[0], e[1] - 2), (er[0] + 2, int(er[1] * .75)), 0, 15, 165, (28, 20, 34, 255), 5, cv2.LINE_AA)
        b["shut"] = s.pm(shut); s.body = b; s.layers.insert(nf, b)

    @staticmethod
    def pm(tx):
        o = tx.copy(); o[..., :3] = (tx[..., :3].astype(np.uint16) * tx[..., 3:] // 255).astype(np.uint8); return np.ascontiguousarray(o)

    def mesh(s, tx, leg, step=16):
        gx, gy = np.arange(0, s.w + step, step), np.arange(0, s.h + step, step); n = len(gx)
        X, Y = np.meshgrid(gx, gy); V = np.stack([X.ravel(), Y.ravel()], -1).astype(np.float32); T = []
        for j in range(len(gy) - 1):
            for i in range(n - 1):
                if tx[max(0, gy[j] - 2):gy[j + 1] + 2, max(0, gx[i] - 2):gx[i + 1] + 2, 3].any():
                    q = j * n + i; T += [q, q + 1, q + n, q + 1, q + n + 1, q + n]
        d = {"tex": s.pm(tx), "V": V, "T": np.array(T, np.int32), "leg": leg}
        if leg:
            J = np.array(leg["j"], float); W = []
            for a, b in zip(J[:-1], J[1:]):
                u = np.clip(((V - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None]; W.append(1 / (np.hypot(*(V - a - u * (b - a)).T) + 6) ** 4)
            W = np.array(W); d["W"] = W / W.sum(0); y0, y1 = leg["yr"]; d["B"] = 1 - ss((V[:, 1] - y0) / (y1 - y0))
        return d

    # ---- torso: spine -> neck -> head -> ears, tail
    def torso(s, P, q):
        r = s.r; P0 = np.asarray(P, float); P = P0.copy()
        bx, by, br = r["breathe"]
        g = np.exp(-(((P0[..., 0] - bx) / br) ** 2 + ((P0[..., 1] - by) / (br * .8)) ** 2)); P[..., 1] += np.sign(P0[..., 1] - by + .01) * g * q["breath"] * 7
        ramp = lambda c, d, L: ss(((P0[..., 0] - c[0]) * d[0] + (P0[..., 1] - c[1]) * d[1]) / L)
        def bend(P, c, ang, w):
            a = np.radians(ang * w); dx, dy = P[..., 0] - c[0], P[..., 1] - c[1]
            return np.stack([c[0] + np.cos(a) * dx - np.sin(a) * dy, c[1] + np.sin(a) * dx + np.cos(a) * dy], -1)
        for e, ang in zip(r["ears"], q["ears"]):
            c, d, L, (x0, y0, x1, y1) = e
            box = ss((P0[..., 0] - x0 + 14) / 14) * ss((x1 + 14 - P0[..., 0]) / 14) * (P0[..., 1] < y1)
            P = bend(P, c, ang, ramp(c, d, L) * box)
        for part, ang in (("head", q["head"]), ("neck", q["neck"])):
            c, d, L, _ = r[part]; P = bend(P, c, ang, ramp(c, d, L))
        if r.get("tail"):
            c, d, L, xm = r["tail"]; m = ss((xm - P0[..., 0]) / 30)
            for k, ang in enumerate(q["tail"][::-1]):
                f = (2 - k) / 3; cc = (c[0] + d[0] * L * f, c[1] + d[1] * L * f); P = bend(P, cc, ang, ramp(cc, d, L * .3) * m)
        if r.get("tailtip"):
            c, d, L, (x0, y0, x1, y1) = r["tailtip"]; m = ss((P0[..., 1] - y0) / 30) * (P0[..., 0] < x1); P = bend(P, c, q["tail"][2], ramp(c, d, L) * m)
        if r.get("spine"):
            c, d, L = r["spine"]; P = bend(P, c, q["spine"], ramp(c, d, L))
        P = (P - r["pivot"]) * [q["stretch"], 1 / math.sqrt(q["stretch"])] + r["pivot"]
        return rot(P, r["pivot"], q["pitch"]) + [q["dx"], q["dy"]]

    def pose(s, q, paws, blink=False):
        """paws: {leg: (dx, lift, foot_pitch)} relative to rest paw position"""
        cv = np.zeros((s.ch, s.cw, 4), np.uint8)
        for L in s.layers:
            V = L["V"]; leg = L["leg"]
            if leg is None:
                D = s.torso(V, q); tex = L["shut"] if blink else L["tex"]
            else:
                tex = L["tex"]; J = [np.array(p, float) for p in leg["j"]]; dx, lift, fp = paws[leg["n"]]
                H = s.torso(J[0][None], q)[0]; T = J[3] + [dx, -lift]
                A = T + rot(J[2], J[3], fp) - J[3]
                l1, l2 = np.hypot(*(J[1] - J[0])), np.hypot(*(J[2] - J[1])); v = A - H; dd = np.hypot(*v)
                mx = (l1 + l2) * .998
                if dd > mx:                         # out of reach: heel comes up, paw stays put
                    A = H + v / dd * mx; dd = mx; v = A - H
                    e = A - T; A2 = T + e / (np.hypot(*e) + 1e-6) * np.hypot(*(J[2] - J[3])); A = A * .5 + A2 * .5; v = A - H; dd = min(np.hypot(*v), mx)
                dd = max(dd, abs(l1 - l2) + 2)
                al = math.acos(max(-1, min(1, (l1 * l1 + dd * dd - l2 * l2) / (2 * l1 * dd)))); ba = math.atan2(v[1], v[0]) + leg["bend"] * al
                K = H + l1 * np.array([math.cos(ba), math.sin(ba)]); N = [H, K, A, T]; D = np.zeros_like(V, float)
                for i in range(3):
                    a, b, a_, b_ = J[i], J[i + 1], N[i], N[i + 1]
                    an = math.degrees(math.atan2(*(b_ - a_)[::-1]) - math.atan2(*(b - a)[::-1]))
                    k = np.hypot(*(b_ - a_)) / np.hypot(*(b - a)); u = (b - a) / np.hypot(*(b - a))
                    VV = V + np.outer((V - a) @ u * (min(max(k, .8), 1.25) - 1), u)
                    D += L["W"][i][:, None] * (rot(VV, a, an) + (a_ - a))
                B = L["B"][:, None]; D = D * (1 - B) + s.torso(V, q) * B
            D = np.ascontiguousarray((D + M).astype(np.float32)); lay = np.zeros_like(cv); p = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
            C.mesh(p(tex, ctypes.c_uint8), s.w, s.h, p(V, ctypes.c_float), p(D, ctypes.c_float), p(L["T"], ctypes.c_int), len(L["T"]) // 3, p(lay, ctypes.c_uint8), s.cw, s.ch)
            ia = 255 - lay[..., 3]
            cv = cv2.add(cv2.multiply(cv, cv2.merge([ia] * 4), scale=1 / 255.0), lay)
        return cv


# ---------------------------------------------------------------------------- behaviour
BASE = {"neck": 0., "head": 0., "pitch": 0., "dy": 0., "dx": 0., "look": 1., "nose": 0., "dig": 0.}
MODES = {"idle": {}, "breathe": {}, "walk": {"look": .25, "neck": 4., "head": 3.}, "hop": {"look": 0.},
         "sniff": {"neck": 27., "head": 10., "pitch": 5., "dy": 12., "look": .35, "nose": 1.},
         "alert": {"neck": -7., "head": -5., "look": .15}, "puzzled": {"neck": -3., "head": 13., "look": .1},
         "nuzzle": {"neck": 21., "head": 12., "pitch": 3., "dy": 5., "look": .3, "nose": .8},
         "dig": {"neck": 21., "head": 8., "pitch": 9., "dy": 20., "look": .1, "nose": 0., "dig": 1.}}


def blend_modes(t, wins, dflt, tau=.38):
    cur = {**BASE, **MODES[dflt]}
    for a, b, m in sorted(wins, key=lambda q: q[0]):
        tg = {**BASE, **MODES[m]}; u = float(ss((t - a) / tau)); cur = {k: cur[k] + (tg[k] - cur[k]) * u for k in cur}
        if t > b and not any(abs(b - x[0]) < .06 for x in wins):
            tg = {**BASE, **MODES[dflt]}; u = float(ss((t - b) / tau)); cur = {k: cur[k] + (tg[k] - cur[k]) * u for k in cur}
    return cur


def planted(ph, duty, S):
    """paw x relative to the body while the body travels S per cycle; returns x, swing progress (or -1)"""
    ph %= 1.0
    if ph < duty:
        return S * (duty / 2 - ph), -1.0
    u = (ph - duty) / (1 - duty); e = u * u * (3 - 2 * u)
    return S * (-duty / 2 + (duty) * e), u


def animate(rig, t, c, dist, speed, gait, seed, rate=1.0):
    """c: blended mode parameters; dist: body travel in picture pixels; speed: picture px/s; gait: walk | hop"""
    r = rig.r; q = {k: 0.0 for k in ("spine", "pitch", "dx", "dy", "neck", "head", "breath")}; q["stretch"] = 1.0
    lk = c["look"]
    sniff = c["nose"] * (.55 + .45 * math.sin(2 * math.pi * .8 * t + seed)) * math.sin(2 * math.pi * 5.2 * t)
    q["neck"] = c["neck"] + lk * 5 * hold(t, seed, .8, .3) + sniff * 1.2; q["head"] = c["head"] + lk * 7 * hold(t, seed + 5, 1.0, .22) + sniff * 2.4
    q["pitch"], q["dy"] = c["pitch"], c["dy"]; q["breath"] = math.sin(2 * math.pi * .42 * rate * t + seed)
    fl = lambda n: 11 * max(0, hold(t, seed + n, 1.7, .1) - .72) / .28
    q["ears"] = [fl(11) - .3 * c["head"], -fl(17) - .3 * c["head"]]
    q["tail"] = [2.5 * math.sin(1.7 * t + seed), 3.5 * math.sin(1.7 * t + seed - .7), 5 * math.sin(1.7 * t + seed - 1.4)]
    paws = {L["leg"]["n"]: (0.0, 0.0, 0.0) for L in rig.layers if L["leg"]}
    if gait == "walk" and paws:
        S = 330.0; g = float(ss(speed / 130)); ph0 = dist / S; off = {"hn": 0, "fn": .22, "hf": .5, "ff": .72}
        for L in rig.layers:
            if L["leg"]:
                n = L["leg"]["n"]; x, u = planted(ph0 + off[n], .62, S); fr = n[0] == "f"; nx = L["leg"]["n0"] - L["leg"]["j"][3][0]
                if u >= 0:
                    li = (50 if fr else 40) * math.sin(math.pi * min(1, u * 1.08)) ** 1.0 * (1 - .25 * u); fp = 46 * math.sin(math.pi * min(1, u * 1.35)) ** 1 if u < .74 else -8 * math.sin(math.pi * (u - .74) / .26)
                else:
                    e = ((ph0 + off[n]) % 1) / .62; li = 0; fp = 24 * float(ss((e - .74) / .26))
                paws[n] = ((nx + x) * g, max(0, li) * g, (fp if fr else fp * .8) * g)
        w = 2 * math.pi * ph0
        q["dy"] += g * (9 + 6 * math.cos(2 * w + .6)); q["pitch"] += g * 1.1 * math.sin(2 * w); q["neck"] += g * 2.6 * math.sin(2 * w + 2.2); q["head"] -= g * 2.0 * math.sin(2 * w + 1.9)
        q["tail"] = [a + g * k * math.sin(w - p) for a, k, p in zip(q["tail"], (3, 5, 7), (0, .8, 1.6))]
    if gait == "hop" and paws:
        S = c.get("hopS", 380.0); p = (dist / S) % 1 if c.get("p") is None else c["p"]; g = c.get("g", 1.0)
        # one bound: hind push 0-.28, flight .28-.62, front catch .58-.86, hind gather lands ~.86
        def paw(on, off_, nx, lift, reach):
            """planted from phase `on` to `off_`(+1 cycle wrap), body-relative"""
            du = (off_ - on) % 1.0; k = (p - on) % 1.0; bx = lambda z: hop_q(z)
            base = nx + reach
            if k < du:
                return base - (bx(p) - bx(on) + (1 if p < on else 0)) * S, 0.0, k / du, True
            u = (k - du) / (1 - du); e = float(ss(u)); x0 = base - (bx(off_) - bx(on) + (1 if off_ < on else 0)) * S
            return x0 + (base - x0) * e, lift * math.sin(math.pi * u) ** .9, u, False
        for n in paws:
            L = next(l["leg"] for l in rig.layers if l["leg"] and l["leg"]["n"] == n); nx = L["n0"] - L["j"][3][0]; d = .04 if n[1] == "f" else 0
            if n[0] == "h":
                x, li, u, st = paw((.84 + d) % 1, (.26 + d) % 1, nx, 78, S * .13); fp = 58 * float(ss((u - .45) / .55)) if st else (58 * (1 - float(ss(u / .6))) - 14 * math.sin(math.pi * u))
            else:
                x, li, u, st = paw(.60 + d * 2, (.98 + d * 2) % 1, nx, 66, S * .27); fp = 30 * float(ss((u - .6) / .4)) if st else 62 * math.sin(math.pi * min(1, u * 1.25)) if u < .8 else 0
            paws[n] = (x * g, li * g, fp * g)
        air = math.sin(math.pi * min(1, max(0, (p - .2) / .46))); w = 2 * math.pi * p
        q["dy"] -= g * (62 * air ** 1.2 - 16 * math.exp(-((p - .06) / .09) ** 2) - 14 * math.exp(-((p - .74) / .08) ** 2))
        q["pitch"] += g * (-13 * math.exp(-((p - .27) / .13) ** 2) + 9 * math.exp(-((p - .6) / .13) ** 2)); q["spine"] = g * (-15 * air + 13 * math.exp(-((p - .86) / .14) ** 2) + 9 * math.exp(-((p + .02) / .12) ** 2))
        q["stretch"] = 1 + g * (.07 * air - .05 * math.exp(-((p - .88) / .13) ** 2) - .03 * math.exp(-(p / .1) ** 2))
        q["neck"] -= q["pitch"] * .55; q["ears"] = [e - g * 15 * math.sin(w - 1.0) - g * 6 for e in q["ears"]]
    if c["dig"] > .01 and paws:
        d = c["dig"]; f = 3.1 * rate; amp = 1.0 if rig.k == "fox" else .62
        for n, o in (("fn", 0.), ("ff", .5)):
            u = (t * f + o) % 1
            if u < .42:                              # reach up and forward
                e = float(ss(u / .42)); x, li, fp = -70 + 165 * e, 12 + 74 * math.sin(math.pi * e * .8), 50 - 62 * e
            else:                                    # drag down and back
                e = (u - .42) / .58; x, li, fp = 95 - 165 * e, 40 * (1 - e) ** 2 - 26 * math.sin(math.pi * e), -12 + 62 * e
            b = paws[n]; paws[n] = (b[0] + (x * amp - b[0]) * d, b[1] + (li * amp - b[1]) * d, b[2] + (fp - b[2]) * d)
        w = 2 * math.pi * f * t; q["dy"] += d * 5 * math.sin(2 * w); q["pitch"] += d * 1.6 * math.sin(w); q["dx"] += d * 6 * math.sin(2 * w + .5); q["neck"] += d * 2.5 * math.sin(2 * w + 1)
        q["tail"] = [a + d * k * math.sin(w * .5 - p) for a, k, p in zip(q["tail"], (3, 5, 8), (0, .7, 1.4))]
    b = (t + seed * .77) % 3.1; blink = b < .11 or (seed % 2 == 0 and 1.0 < b < 1.09)
    return rig.pose(q, paws, blink)


def hop_q(p):
    """body progress inside one bound: slow on the ground, fast in the air"""
    return p - .085 * math.sin(2 * math.pi * (p + .06)) + .085 * math.sin(2 * math.pi * .06)
