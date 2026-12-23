"""Science cut-aways for the milk film: a pot sliced open. draw(kind, u, t) -> 1080x1920 BGR frame.
u = progress of the shot 0..1, t = seconds inside the shot."""
import math, random
import numpy as np, cv2
import stage
W, H = 1080, 1920
X0, X1, TOP, BOT, LV = 170, 910, 500, 1090, 690      # inner pot walls, rim, floor, liquid level
INK = (34, 24, 30); S = 4; F = 1 << S
ss = lambda x: (lambda q: q * q * (3 - 2 * q))(max(0.0, min(1.0, x)))


def pm(im):
    o = im.copy(); o[..., :3] = (im[..., :3].astype(np.uint16) * im[..., 3:] // 255).astype(np.uint8); return o


def over(d, s, dx=0, dy=0, op=1.0):
    if dx or dy:
        s = cv2.warpAffine(s, np.float64([[1, 0, dx], [0, 1, dy]]), (W, H))
    if op < 1:
        s = cv2.convertScaleAbs(s, alpha=op)
    ia = cv2.merge([255 - s[..., 3]] * 3); d[:] = cv2.add(cv2.multiply(d, ia, scale=1 / 255.0), s[..., :3])


def circ(im, x, y, r, c, w=-1):
    if r > .4:
        cv2.circle(im, (int(x * F), int(y * F)), int(r * F), c, w, cv2.LINE_AA, S)


def bubble(im, x, y, r, coat=False, k=1.0):
    """steam bubble; coat = protein film around it"""
    if r < 1.5:
        return
    if coat:
        circ(im, x, y, r + 5, INK); circ(im, x, y, r + 2.5, (214, 120, 176)); circ(im, x, y, r - 2.5, (250, 244, 236))
    else:
        circ(im, x, y, r + 2, (150, 104, 60)); circ(im, x, y, r - 1.5, (252, 240, 222))
    circ(im, x - r * .32, y - r * .34, r * .24, (255, 255, 255))


def _bg(burner=True):
    b = '<rect width="1080" height="1920" fill="#f3c88b"/>'
    for i in range(-1, 8):
        for j in range(0, 9):
            x, y = i * 160 + (80 if j % 2 else 0), j * 160
            b += f'<path d="M {x+80} {y+6} L {x+154} {y+80} L {x+80} {y+154} L {x+6} {y+80} Z" fill="{"#eeb873" if (i+j)%2 else "#f7d6a2"}"/><circle cx="{x+80}" cy="{y+80}" r="20" fill="#d9824a" opacity=".5"/>'
    b += '<rect y="1240" width="1080" height="680" fill="#7a3f2c"/><rect y="1240" width="1080" height="26" fill="#5b2c20"/><rect y="1266" width="1080" height="12" fill="#97563c"/>'
    if not burner:
        return stage.svg(b, W, H)
    b += '<rect x="120" y="1192" width="840" height="70" rx="22" fill="#2b2730" stroke="#17141b" stroke-width="7"/><rect x="150" y="1205" width="780" height="12" rx="6" fill="#4a4552"/>'
    b += '<path d="M 230 1130 L 230 1196 M 850 1130 L 850 1196 M 400 1146 L 400 1196 M 680 1146 L 680 1196" stroke="#17141b" stroke-width="26" stroke-linecap="round"/><path d="M 190 1124 H 890" stroke="#17141b" stroke-width="22" stroke-linecap="round"/>'
    return stage.svg(b, W, H)


def _pot():
    """front of the sliced pot: only walls, floor, rim, handle"""
    b = f'<path d="M {X1+34} 590 H 1010 Q 1060 590 1060 622 Q 1060 652 1010 652 H {X1+34} Z" fill="#2f2a35" stroke="#1e1822" stroke-width="7"/>'
    d = f"M {X0-44} {TOP-14} Q {X0-52} {TOP+14} {X0-26} {TOP+22} V {BOT-40} Q {X0-26} {BOT+30} {X0+50} {BOT+30} H {X1-50} Q {X1+26} {BOT+30} {X1+26} {BOT-40} V {TOP+22} Q {X1+52} {TOP+14} {X1+44} {TOP-14} Q {X1+10} {TOP-20} {X1} {TOP+6} V {BOT-50} Q {X1} {BOT} {X1-56} {BOT} H {X0+56} Q {X0} {BOT} {X0} {BOT-50} V {TOP+6} Q {X0-10} {TOP-20} {X0-44} {TOP-14} Z"
    b += f'<path d="{d}" fill="#c3cad6" stroke="#1e1822" stroke-width="8" stroke-linejoin="round"/>'
    b += f'<path d="M {X0-14} {TOP+40} V {BOT-44} Q {X0-14} {BOT+16} {X0+50} {BOT+18} H {X1-60}" fill="none" stroke="#eef2f8" stroke-width="7" stroke-linecap="round"/>'
    return stage.svg(b, W, H)


def _spoon():
    b = '<g transform="rotate(-3 540 470)"><path d="M 60 456 Q 40 470 60 486 L 800 492 Q 850 530 930 522 Q 1020 510 1020 470 Q 1020 430 930 420 Q 850 414 800 450 Z" fill="#b9793f" stroke="#3b2214" stroke-width="8" stroke-linejoin="round"/><path d="M 84 466 L 800 470 M 880 452 Q 930 440 975 460" stroke="#dfa566" stroke-width="8" fill="none" stroke-linecap="round"/><path d="M 300 480 L 520 482 M 600 478 L 740 482" stroke="#94592b" stroke-width="5" stroke-linecap="round"/></g>'
    return stage.svg(b, W, H)


class Pot:
    def __init__(s):
        s.bg = cv2.cvtColor(stage.raster(_bg(), 1.0), cv2.COLOR_BGRA2BGR); s.pot = pm(stage.raster(_pot(), 1.0)); s.spoon = pm(stage.raster(_spoon(), 1.0))
        m = np.zeros((H, W), np.uint8); cv2.rectangle(m, (X0 - 2, 0), (X1 + 2, BOT - 52), 255, -1); cv2.rectangle(m, (X0 + 54, 0), (X1 - 54, BOT + 2), 255, -1)
        for x in (X0 + 54, X1 - 54): cv2.circle(m, (x, BOT - 54), 56, 255, -1, cv2.LINE_AA)
        s.inside = m.copy(); s.inside[:TOP - 6, X0 - 60:X1 + 60] = 255; s.back = m.copy(); s.back[:TOP + 6] = 0
        s.bg0 = cv2.cvtColor(stage.raster(_bg(False), 1.0), cv2.COLOR_BGRA2BGR)
        r = random.Random(4); s.fo = []                # foam: loose packing, bottom to top
        y = 0
        while y < 420:
            x = X0 + r.uniform(0, 40)
            while x < X1 + 10:
                q = r.uniform(17, 34); s.fo.append((x, y + r.uniform(-9, 9), q, r.random())); x += q * 1.55
            y += 34
        s.parts = [(r.random(), r.random(), r.random(), r.random()) for _ in range(120)]

    def flame(s, im, t, k=1.0):
        for i in range(17):
            x = 230 + i * 38.7; h = (44 + 16 * math.sin(t * 13 + i * 2.1) + 9 * math.sin(t * 23 + i)) * k
            for w, c, q in ((17, (190, 92, 20), 1.0), (11, (255, 176, 60), .72), (5, (255, 236, 190), .42)):
                p = np.array([[x - w, 1192], [x - w * .8, 1192 - h * q * .45], [x + 3 * math.sin(t * 9 + i), 1192 - h * q], [x + w * .8, 1192 - h * q * .45], [x + w, 1192]])
                if h > 4: cv2.fillPoly(im, [np.int32(p * F)], c, cv2.LINE_AA, S)

    def surf(s, x, t, amp, bulge=0.0, y=LV):
        q = (x - X0) / (X1 - X0); return y + amp * math.sin(x / 62 + t * 3.1) + amp * .6 * math.sin(x / 33 - t * 4.3) - bulge * math.sin(math.pi * min(1, max(0, q)))

    def liquid(s, im, t, col, dark, amp, bulge=0.0, y=LV, x0=X0, x1=X1):
        xs = np.arange(x0 - 4, x1 + 5, 6); top = [(x, s.surf(x, t, amp, bulge, y)) for x in xs]; lay = im.copy()
        cv2.fillPoly(lay, [np.int32(np.array(top + [(x1 + 4, BOT + 6), (x0 - 4, BOT + 6)]) * F)], col, cv2.LINE_AA, S)
        cv2.fillPoly(lay, [np.int32(np.array([(x, 940 + 14 * math.sin(x / 90 + t)) for x in xs] + [(x1 + 4, BOT + 6), (x0 - 4, BOT + 6)]) * F)], dark, cv2.LINE_AA, S)
        m = s.inside > 127; im[m] = lay[m]; return top

    def line(s, im, pts, c, w):
        cv2.polylines(im, [np.int32(np.array(pts) * F)], False, c, w, cv2.LINE_AA, S)

    def protein(s, im, x, y, a, k=1.0):
        p = [(x + (j - 4) * 6.4 * k * math.cos(a) - 7 * k * math.sin(j * 1.6) * math.sin(a), y + (j - 4) * 6.4 * k * math.sin(a) + 7 * k * math.sin(j * 1.6) * math.cos(a)) for j in range(9)]
        s.line(im, p, INK, int(11 * k)); s.line(im, p, (206, 96, 168), int(6 * k))

    def fat(s, im, x, y, r): circ(im, x, y, r + 3, INK); circ(im, x, y, r, (92, 206, 255)); circ(im, x - r * .3, y - r * .3, r * .3, (190, 240, 255))

    def sugar(s, im, x, y, a, r=11):
        p = np.array([(x + r * 1.4 * math.cos(a + j * math.pi / 2), y + r * 1.4 * math.sin(a + j * math.pi / 2)) for j in range(4)])
        cv2.fillPoly(im, [np.int32(p * F)], (196, 226, 140), cv2.LINE_AA, S); s.line(im, list(p) + [p[0]], INK, 3)

    def risers(s, im, t, n, top, x0=X0, x1=X1, coat=False, rate=1.0, pop=False, seed=0, rmax=25):
        for i in range(n):
            a, b, c, d = s.parts[(i + seed) % 120]; per = (1.15 + .8 * b) / rate; q = (t / per + c + i * .37) % 1; x = x0 + 40 + a * (x1 - x0 - 80) + 11 * math.sin(t * 4 + i)
            yt = top(x); y = BOT - 14 - (BOT - 14 - yt) * q ** 1.35; r = (5 + (rmax - 5) * (.4 + .6 * d)) * (.35 + .65 * q)
            if pop and q > .93:                       # burst ring
                e = (q - .93) / .07
                for j in range(7):
                    an = math.pi + j * math.pi / 6; s.line(im, [(x + (r + 4) * math.cos(an), yt + (r + 4) * math.sin(an)), (x + (r + 8 + 20 * e) * math.cos(an), yt + (r + 8 + 20 * e) * math.sin(an))], (150, 104, 60), 4)
                continue
            bubble(im, x, y, r, coat)

    def foam(s, im, t, base, h, x0=X0, x1=X1, spill=0.0, hole=None, clip=True):
        lay = im.copy(); hs = lambda x: h * (.86 + .14 * math.sin(math.pi * (x - x0) / (x1 - x0))) + 7 * math.sin(x / 47 + t * 2.4)
        for (x, y, r, z) in s.fo:
            if not (x0 - 4 < x < x1 + 8): continue
            lim = hs(x)
            if y > lim: continue
            k = min(1, (lim - y) / 26 + .25)
            if hole is not None:
                k *= ss((hole - (base - y)) / -30) if base - y < hole else 1
            if k > .1: bubble(lay, x + 3 * math.sin(t * 2 + z * 9), base - y + 3 * math.sin(t * 2.6 + z * 7), r * k, True)
        if clip:
            m = s.inside > 127; im[m] = lay[m]
        else:
            im[:] = lay

    def label(s, im, spr, x, y, u):
        from engine import back, over as ov
        if u <= 0: return
        k = max(.05, back(min(1, u / .22), 1.8)); q = cv2.resize(spr, None, fx=k, fy=k); ov(im, q, int(x - q.shape[1] / 2), int(y - q.shape[0] / 2))

    def tag(s, txt, size=50, box=(255, 206, 58)):
        from engine import text_sprite
        c = s.__dict__.setdefault("_t", {})
        if (txt, size, box) not in c: c[(txt, size, box)] = text_sprite(txt, size, (24, 18, 30), box=box)
        return c[(txt, size, box)]

    MILK, MILKD, WAT, WATD = (240, 248, 253), (222, 234, 245), (244, 214, 160), (232, 192, 128)

    def draw(s, kind, u, t, d):
        im = s.bg.copy(); r_ = 0
        if kind == "compare": return s.compare(u, t, d)
        hot = {"mix": 0, "skin": ss(t / .8), "steam": 1, "rise": 1, "spoon": 1, "fix": 1 - .72 * ss(t / 1.2)}[kind]
        s.flame(im, t, hot)
        im[s.back > 127] = (im[s.back > 127] * .55 + np.array([70, 62, 74]) * .45).astype(np.uint8)
        amp = {"mix": 4, "skin": 4, "steam": 4, "rise": 5, "spoon": 5, "fix": 7}[kind]
        bul = {"steam": 46 * ss((t - .7) / (d - .7)) + 5 * math.sin(t * 9)}.get(kind, 0)
        top = s.liquid(im, t, s.MILK, s.MILKD, amp, bul); sf = lambda x: s.surf(x, t, amp, bul); m = s.inside > 127; lay = im.copy()
        if kind in ("mix", "skin"):
            g = ss((u - .12) / .62) if kind == "skin" else 0
            for i, (a, b, c, e) in enumerate(s.parts[:66]):
                x = X0 + 45 + a * (X1 - X0 - 90) + 14 * math.sin(t * .9 + i); y = LV + 62 + b * (BOT - LV - 110) + 12 * math.sin(t * 1.1 + i * 2)
                k = i % 3; ap = 1.0 if kind == "skin" else ss((t - (.9 + .75 * k) * d / 4.2 - .3 * c) / .35)
                if ap <= 0: continue
                if k != 1 and g > 0:
                    q = ss((g * 1.5 - c * .5)); y = y + (sf(x) + 20 + 12 * e - y) * q
                if k == 0: s.fat(lay, x, y, (10 + 7 * c) * ap)
                elif k == 1: s.sugar(lay, x, y, t * .5 + i, 10 * ap)
                else: s.protein(lay, x, y, c * 3 + t * .4, ap)
        if kind in ("steam", "rise", "spoon", "fix"):
            s.risers(lay, t, {"steam": 26, "rise": 34, "spoon": 26, "fix": 12}[kind], lambda x: sf(x) + (34 if kind == "steam" else 6), coat=True, rate={"steam": .9, "rise": 1.3, "spoon": 1.1, "fix": .6}[kind], pop=kind == "fix")
        if kind == "steam":                            # crowd waiting under the lid
            for i, (a, b, c, e) in enumerate(s.parts[:46]):
                if t > .8 + c * (d - 1.3):
                    x = X0 + 26 + a * (X1 - X0 - 52); bubble(lay, x, sf(x) + 34 + b * 46 + 3 * math.sin(t * 8 + i), 12 + 13 * e, True)
        im[m] = lay[m]
        if kind in ("skin", "steam"):
            k = ss((u - .3) / .5) if kind == "skin" else 1
            pts = [p for p in ((x, y + 6) for x, y in top) if X0 + 2 < p[0] < X1 - 2]; n = max(2, int(len(pts) * k)); a = (len(pts) - n) // 2
            if k > .02:
                q = pts[a:a + n]; s.line(im, q, INK, 32); s.line(im, q, (150, 214, 250), 23); s.line(im, [(x, y - 5) for x, y in q], (205, 238, 255), 7)
        if kind == "fix":
            k = ss(t / .5); xs = 540 + 190 * math.sin(t * 3.4); yb = 960
            s.line(im, [(xs + 70, 250), (xs, yb)], INK, 40); s.line(im, [(xs + 70, 250), (xs, yb)], (63, 121, 185), 28); cv2.ellipse(im, (int(xs - 6), yb + 18), (58, 40), 0, 0, 360, INK, -1, cv2.LINE_AA); cv2.ellipse(im, (int(xs - 6), yb + 18), (50, 32), 0, 0, 360, (63, 121, 185), -1, cv2.LINE_AA)
            for i in range(9):                          # broken skin
                x = X0 + 60 + i * 78 + 24 * math.sin(t * 3 + i * 1.3); y = sf(x) + 4
                s.line(im, [(x - 20, y + 3 * math.sin(i)), (x + 20, y)], INK, 24); s.line(im, [(x - 20, y + 3 * math.sin(i)), (x + 20, y)], (150, 214, 250), 15)
            s.steam(im, t, k)
        if kind == "rise":
            g = ss(u / .72); h = 24 + 300 * g; s.foam(im, t, LV + 8, h)
        if kind == "spoon":
            h = 24 + 235 * ss(u / .45); s.foam(im, t, LV + 8, h, hole=525 if h > 150 else None)
        over(im, s.pot)
        if kind == "rise" and u > .5:                   # over the rim and down the sides, one unbroken stream
            v = ss((u - .5) / .45); r = random.Random(8)
            for x0, sg, L in ((X0 - 40, -1, 560), (X1 + 40, 1, 500)):
                n = int(L / 15)
                for i in range(n):
                    dx, q = r.uniform(-20, 20), r.uniform(15, 27); y = i * 15
                    if y > L * v: continue
                    a = min(1, (L * v - y) / 40 + .35); arch = max(0, 1 - y / 60) * 34
                    bubble(im, x0 - sg * arch + dx + 3 * math.sin(t * 3 + i), TOP - 30 + y + 4 * math.sin(t * 2 + i * 1.7), q * a, True)
        if kind == "spoon":
            e = ss(t / .35); over(im, s.spoon, 0, int(-420 * (1 - e)))
            if u > .4:
                for i in range(16):
                    ph = (t * 1.7 + s.parts[i][2]) % 1; x = 200 + i * 44; y = 524
                    if ph < .45:
                        for j in range(5):
                            an = math.pi * (.15 + .175 * j); s.line(im, [(x + (8 + 26 * ph) * math.cos(an), y + (8 + 26 * ph) * math.sin(an)), (x + (16 + 46 * ph) * math.cos(an), y + (16 + 46 * ph) * math.sin(an))], (60, 120, 255), 5)
        L = {"mix": [("FAT", 230, 400, 1.0), ("SUGAR", 500, 400, 1.75), ("PROTEIN", 830, 400, 2.5)], "skin": [("MALAI", 540, 590, .62 * d)], "steam": [("LID!", 540, 540, .72 * d)], "spoon": [("POP!", 850, 360, .5 * d)], "fix": [("STEAM ESCAPES", 540, 330, .62 * d)]}
        BX = {"FAT": (255, 206, 92), "SUGAR": (140, 226, 196), "PROTEIN": (232, 150, 214)}
        for (x_, px, py, t0) in L.get(kind, []): s.label(im, s.tag(x_, 54, BX.get(x_, (255, 206, 58))), px, py, t - t0 * (d / 4.2 if kind == "mix" else 1))
        return im

    def steam(s, im, t, k):
        lay = im.copy()
        for i in range(6):
            x0 = 260 + i * 112; p = [(x0 + 26 * math.sin(y / 52 + t * 3 + i), LV - 40 - y) for y in range(0, int(250 * k) + 8, 8)]
            s.line(lay, p, (255, 255, 255), 17)
        im[:] = cv2.addWeighted(lay, .55, im, .45, 0)

    def compare(s, u, t, d):
        """two small pots: water left, milk right"""
        out = s.bg0.copy()
        for side, cx in ((0, 280), (1, 800)):
            c = s.bg.copy(); s.flame(c, t); m = s.inside > 127; bk = s.back > 127; c[bk] = (c[bk] * .55 + np.array([70, 62, 74]) * .45).astype(np.uint8)
            if side == 0:
                s.liquid(c, t, s.WAT, s.WATD, 9); lay = c.copy(); s.risers(lay, t, 30, lambda x: s.surf(x, t, 9), pop=True, rate=1.1, rmax=34); sm = cv2.dilate(s.inside, np.ones((3, 3))) > 127; c[sm] = lay[sm]
            else:
                s.liquid(c, t, s.MILK, s.MILKD, 5); lay = c.copy(); s.risers(lay, t, 30, lambda x: s.surf(x, t, 5) + 8, coat=True, rate=1.1, seed=40, rmax=34); c[m] = lay[m]
                s.foam(c, t, LV + 8, 20 + 150 * ss((t - .42 * d) / (.5 * d)))
            over(c, s.pot); k = .53; M = np.float64([[k, 0, cx - 540 * k], [0, k, 820 - 850 * k]]); z = cv2.warpAffine(c, M, (W, H), flags=cv2.INTER_AREA)
            x0, x1 = (0, 536) if side == 0 else (544, 1080); y0, y1 = int(820 + (330 - 850) * k), int(820 + (1262 - 850) * k); out[y0:y1, x0:x1] = z[y0:y1, x0:x1]
            on = ss((t - (0 if side == 0 else .36 * d)) / .3)
            if on < 1: out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (.35 + .65 * on)).astype(np.uint8)
            s.label(out, s.tag("WATER" if side == 0 else "MILK", 58, (150, 214, 250) if side == 0 else (255, 250, 240)), cx, 440, t - (0.05 if side == 0 else .38 * d))
        cv2.rectangle(out, (536, y0), (543, y1), INK, -1); cv2.rectangle(out, (0, y0 - 8), (W, y0), INK, -1); cv2.rectangle(out, (0, y1), (W, y1 + 8), INK, -1)
        return out
