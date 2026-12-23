"""Hand-drawn (SVG) stage layers for the flat-vector lane. Layout 'burrow': meadow at dusk with a soil cut-away,
one nursery burrow (left) and a big warren (right). World 3200 x 2500, ground line y = 1100."""
import math, random, subprocess
import numpy as np, cv2

W, H, G = 3200, 2500, 1100
TUNNEL = "M 1500 1075 C 1475 1230, 1330 1330, 1180 1430 C 1090 1500, 1010 1560, 900 1570"
CH = (850, 1560, 330, 185)                      # nest chamber: cx, cy, rx, ry
WARREN = ["M 2150 1075 C 2160 1250 2230 1300 2330 1380", "M 2330 1380 C 2480 1420 2600 1380 2740 1330",
          "M 2740 1330 C 2830 1240 2860 1180 2870 1075", "M 2330 1380 C 2300 1520 2290 1600 2320 1720",
          "M 2740 1330 C 2780 1500 2770 1600 2720 1720", "M 2320 1720 C 2450 1800 2600 1800 2720 1720"]
WCH = [(2330, 1390, 150, 95), (2740, 1345, 150, 95), (2310, 1740, 165, 105), (2730, 1740, 165, 105)]


def svg(body, w=W, h=H, defs=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><defs>{defs}</defs>{body}</svg>'


def raster(s, scale):
    r = subprocess.run(["rsvg-convert", "-z", str(scale), "--unlimited"], input=s.encode(), capture_output=True, check=True)
    im = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    return im                                    # BGRA, straight alpha


def blob(cx, cy, rx, ry, rnd, n=9, j=0.16):
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        f = 1 + rnd.uniform(-j, j)
        pts.append((cx + rx * f * math.cos(a), cy + ry * f * math.sin(a)))
    d = ""
    for k in range(n):
        p0, p1 = pts[k], pts[(k + 1) % n]
        m = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        d += (f"M {m[0]:.0f} {m[1]:.0f} " if k == 0 else "")
        p2 = pts[(k + 2) % n]
        m2 = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        d += f"Q {p1[0]:.0f} {p1[1]:.0f} {m2[0]:.0f} {m2[1]:.0f} "
    return d + "Z"


def wavy(y, amp, rnd, step=160):
    d, x = f"M 0 {y} ", 0
    while x < W:
        d += f"Q {x + step / 2} {y + rnd.uniform(-amp, amp):.0f} {x + step} {y + rnd.uniform(-amp / 3, amp / 3):.0f} "
        x += step
    return d


def sky():
    rnd = random.Random(3)
    defs = ('<linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1d2350"/>'
            '<stop offset=".45" stop-color="#5a4483"/><stop offset=".72" stop-color="#d9777a"/>'
            '<stop offset="1" stop-color="#f7b87a"/></linearGradient>'
            '<radialGradient id="m"><stop offset="0" stop-color="#fff3cf" stop-opacity=".55"/><stop offset="1" stop-color="#fff3cf" stop-opacity="0"/></radialGradient>')
    b = '<rect width="1300" height="2000" fill="url(#g)"/>'
    for _ in range(70):
        b += f'<circle cx="{rnd.uniform(0, 1300):.0f}" cy="{rnd.uniform(0, 620):.0f}" r="{rnd.uniform(1.2, 3.4):.1f}" fill="#fff" opacity="{rnd.uniform(.35, .95):.2f}"/>'
    b += ('<circle cx="930" cy="250" r="230" fill="url(#m)"/><circle cx="930" cy="250" r="92" fill="#fff1c9"/>'
          '<circle cx="900" cy="225" r="17" fill="#ecd9a5"/><circle cx="955" cy="275" r="24" fill="#ecd9a5"/><circle cx="965" cy="215" r="10" fill="#ecd9a5"/>')
    return svg(b, 1300, 2000, defs)


def hills():
    rnd = random.Random(8)
    b = f'<path d="M 0 960 Q 400 760 820 930 T 1600 890 T 2400 930 T 3200 880 V 1300 H 0 Z" fill="#6d5688"/>'
    b += f'<path d="M 0 1030 Q 300 900 700 1000 T 1500 985 T 2300 1010 T 3200 970 V 1300 H 0 Z" fill="#4b5a7a"/>'
    for i in range(26):                          # distant tree line
        x, r = 60 + i * 125 + rnd.uniform(-30, 30), rnd.uniform(38, 74)
        b += f'<rect x="{x - 6}" y="960" width="12" height="90" fill="#2f3b52"/><path d="{blob(x, 955 - r * .3, r, r * 1.15, rnd)}" fill="{rnd.choice(["#35506a", "#3b5a6c", "#304a63"])}"/>'
    return svg(b)


def ground(plug=False):
    rnd = random.Random(21)
    cav = "".join(f'<path d="{p}" fill="none" stroke="COL" stroke-width="WID" stroke-linecap="round"/>' for p in [TUNNEL] + WARREN)
    for (cx, cy, rx, ry) in [CH] + WCH:
        cav += f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}GROWX" ry="{ry}GROWY" fill="COL"/>'

    def cavity(col, w, grow):
        s = cav.replace("COL", col).replace("WID", str(w))
        import re
        s = re.sub(r'rx="(\d+)GROWX"', lambda m: f'rx="{int(m[1]) + grow}"', s)
        return re.sub(r'ry="(\d+)GROWY"', lambda m: f'ry="{int(m[1]) + grow}"', s)
    clip = f'<clipPath id="under"><rect x="0" y="{G}" width="{W}" height="{H - G}"/></clipPath>'
    b = f'<rect x="0" y="{G}" width="{W}" height="{H - G}" fill="#8a5a3a"/>'
    b += f'<path d="{wavy(G + 130, 30, rnd)} V {G} H 0 Z" fill="#5b3a28"/>'
    b += f'<path d="{wavy(G + 640, 46, rnd)} V {H} H 0 Z" fill="#a0704a"/>'
    b += f'<path d="{wavy(G + 960, 40, rnd)} V {H} H 0 Z" fill="#b98a5e"/>'
    for _ in range(420):                         # specks
        x, y = rnd.uniform(0, W), rnd.uniform(G + 30, H)
        b += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{rnd.uniform(2, 6):.1f}" fill="{rnd.choice(["#6b432b", "#c79a6c", "#4d3122"])}" opacity=".55"/>'
    for _ in range(46):                          # stones
        x, y, r = rnd.uniform(0, W), rnd.uniform(G + 190, H - 40), rnd.uniform(16, 50)
        c = rnd.choice(["#9b948c", "#857d78", "#b0a596"])
        d = blob(x, y, r * 1.25, r * .85, rnd, 7)
        b += f'<path d="{d}" fill="{c}" stroke="#4a3427" stroke-width="5"/><ellipse cx="{x - r * .3:.0f}" cy="{y - r * .3:.0f}" rx="{r * .4:.0f}" ry="{r * .16:.0f}" fill="#fff" opacity=".25"/>'
    for _ in range(38):                          # roots
        x = rnd.uniform(0, W); y = G + 8; d = f"M {x:.0f} {y} "
        L = rnd.uniform(90, 300)
        for k in range(4):
            x += rnd.uniform(-34, 34); y += L / 4
            d += f"Q {x + rnd.uniform(-22, 22):.0f} {y - L / 8:.0f} {x:.0f} {y:.0f} "
        b += f'<path d="{d}" fill="none" stroke="#c9a579" stroke-width="{rnd.uniform(3, 7):.1f}" stroke-linecap="round" opacity=".8"/>'
    b += f'<g clip-path="url(#under)">{cavity("#3a2217", 196, 24)}{cavity("#6d452e", 178, 15)}{cavity("#2a1710", 156, 4)}</g>'
    # soft floor light in each chamber
    for (cx, cy, rx, ry) in [CH] + WCH:
        b += f'<ellipse cx="{cx}" cy="{cy + ry * .55:.0f}" rx="{rx * .78:.0f}" ry="{ry * .32:.0f}" fill="#4a2c1d"/>'
    # turf
    b += f'<path d="M 0 {G - 26} H {W} V {G + 34} ' + " ".join(f"Q {x - 20} {G + 34 + rnd.uniform(6, 30):.0f} {x - 40} {G + 34}" for x in range(W, 0, -40)) + ' Z" fill="#4f8a3c" stroke="#2c4f2a" stroke-width="5"/>'
    b += f'<rect x="0" y="{G - 26}" width="{W}" height="20" fill="#74b04e"/>'
    for x in (1500, 2150, 2870):                 # open mouths
        b += f'<ellipse cx="{x}" cy="{G - 4}" rx="98" ry="40" fill="#5b3a28"/><ellipse cx="{x}" cy="{G - 2}" rx="80" ry="30" fill="#2a1710"/><rect x="{x - 78}" y="{G}" width="156" height="62" fill="#2a1710"/>'
    return svg(b, defs=clip)


def grass(seed=5, x0=0, x1=W, skip=((1395, 1605), (2050, 2250), (2770, 2970)), h=(34, 78), n=520):
    rnd = random.Random(seed); b = ""
    for _ in range(n):
        x = rnd.uniform(x0, x1)
        if any(a < x < c for a, c in skip):
            continue
        L, lean = rnd.uniform(*h), rnd.uniform(-20, 20)
        b += f'<path d="M {x - 6:.0f} {G + 8} Q {x + lean * .3:.0f} {G - L * .6:.0f} {x + lean:.0f} {G - L:.0f} Q {x + lean * .5 + 5:.0f} {G - L * .5:.0f} {x + 7:.0f} {G + 8} Z" fill="{rnd.choice(["#3f7a35", "#5c9c44", "#79b653", "#356a31"])}"/>'
    for _ in range(int(n / 26)):
        x = rnd.uniform(x0, x1)
        if any(a < x < c for a, c in skip):
            continue
        y = G - rnd.uniform(40, 80); c = rnd.choice(["#f6e7f0", "#f4c95d", "#e58aa8"])
        b += f'<path d="M {x:.0f} {G} L {x:.0f} {y:.0f}" stroke="#3f7a35" stroke-width="4"/>'
        for k in range(5):
            a = k * 2 * math.pi / 5
            b += f'<circle cx="{x + 9 * math.cos(a):.0f}" cy="{y + 9 * math.sin(a):.0f}" r="7" fill="{c}"/>'
        b += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="#f2a33c"/>'
    return svg(b)


def plug():
    """Soil plug that closes the nursery burrow (own sprite, 360 x 330, mouth centre at 180,80)."""
    rnd = random.Random(4)
    b = f'<path d="M 86 84 Q 84 230 60 290 Q 130 320 212 262 Q 262 200 268 84 Q 240 22 178 20 Q 110 24 86 84 Z" fill="#7a4f33" stroke="#4a2e1e" stroke-width="6"/>'
    for _ in range(34):
        x, y = rnd.uniform(96, 248), rnd.uniform(52, 250)
        b += f'<path d="{blob(x, y, rnd.uniform(8, 20), rnd.uniform(6, 15), rnd, 6)}" fill="{rnd.choice(["#95653f", "#5f3c27", "#a87a50"])}"/>'
    return svg(b, 360, 330)


def grass_cap():
    s = grass(seed=9, x0=1385, x1=1615, skip=(), h=(26, 60), n=70)
    return s


LAYERS = {"hills": (hills, .45), "ground": (ground, 1.0), "grass": (grass, 1.0)}


# ------------------------------------------------------------------ hand-drawn props (AI models get these wrong)
def nest(front=False):
    rnd = random.Random(12 + front); b = ""
    if not front:
        b += '<ellipse cx="400" cy="190" rx="372" ry="118" fill="#8d6a35" stroke="#3b2715" stroke-width="7"/><ellipse cx="400" cy="172" rx="310" ry="84" fill="#5f4423"/>'
    else:
        b += '<path d="M 26 178 Q 60 330 400 336 Q 740 330 774 178 Q 640 268 400 268 Q 160 268 26 178 Z" fill="#a67f42" stroke="#3b2715" stroke-width="7"/>'
    for _ in range(190):
        a = rnd.uniform(.02, .98) * math.pi if front else rnd.uniform(1.0, 2.0) * math.pi
        r = rnd.uniform(.88, 1.04)
        x, y = 400 + 366 * r * math.cos(a), (200 if front else 186) + (116 if front else 108) * r * math.sin(a)
        L, t = rnd.uniform(50, 130), a + math.pi / 2 + rnd.uniform(-.35, .35)
        dx, dy = L * math.cos(t) / 2, L * math.sin(t) * .34 / 2
        b += f'<path d="M {x - dx:.0f} {y - dy:.0f} Q {x:.0f} {y + rnd.uniform(-12, 12):.0f} {x + dx:.0f} {y + dy:.0f}" stroke="{rnd.choice(["#d9b566", "#c39a4e", "#e8cc85", "#8d6a35", "#b48a45"])}" stroke-width="{rnd.uniform(4, 8):.1f}" stroke-linecap="round" fill="none"/>'
    for _ in range(20 if front else 26):          # belly fur
        a = rnd.uniform(.1, .9) * math.pi if front else rnd.uniform(0, 2) * math.pi
        x, y = 400 + (318 if front else 270) * math.cos(a), (196 if front else 180) + (82 if front else 60) * math.sin(a)
        b += f'<path d="{blob(x, y, rnd.uniform(24, 46), rnd.uniform(14, 24), rnd, 8, .2)}" fill="{rnd.choice(["#fbf5ea", "#efe4d3", "#ffffff"])}" stroke="#cdbda5" stroke-width="3"/>'
    return svg(b, 800, 350)


def kit(seed=0):
    """newborn rabbit: hairless, eyes closed, ears short and flat. faces right"""
    skin, sh, ln = [("#f3aeb0", "#dd8a92", "#7b3a48"), ("#eea3a8", "#d57f8a", "#7b3a48"), ("#f6b9b6", "#e0949a", "#7b3a48")][seed % 3]
    b = (f'<path d="M 40 170 Q 30 80 130 62 Q 215 50 262 92 Q 300 62 352 84 Q 408 112 398 156 Q 384 196 326 196 Q 180 214 88 204 Q 48 200 40 170 Z" fill="{skin}" stroke="{ln}" stroke-width="7"/>'
         f'<path d="M 52 172 Q 120 206 326 190 Q 380 188 394 154 Q 398 194 326 196 Q 180 214 88 204 Q 54 198 52 172 Z" fill="{sh}"/>'
         f'<path d="M 274 94 Q 232 66 206 88 Q 222 116 274 116 Z" fill="{sh}" stroke="{ln}" stroke-width="6"/>'
         f'<path d="M 322 128 Q 338 140 356 130" fill="none" stroke="{ln}" stroke-width="7" stroke-linecap="round"/>'
         f'<ellipse cx="397" cy="146" rx="9" ry="7" fill="#c85f74"/><path d="M 392 158 Q 380 170 366 164" fill="none" stroke="{ln}" stroke-width="5" stroke-linecap="round"/>'
         f'<path d="M 262 190 Q 276 222 312 210 Q 312 190 296 184" fill="{skin}" stroke="{ln}" stroke-width="6"/><path d="M 84 196 Q 92 228 138 216 Q 146 198 124 186" fill="{skin}" stroke="{ln}" stroke-width="6"/>')
    for k in range(3):
        b += f'<path d="M {120 + k * 34} 74 Q {112 + k * 34} 92 {118 + k * 34} 110" fill="none" stroke="{sh}" stroke-width="5" stroke-linecap="round"/>'
    return svg(b, 440, 240)


def leafy(seed=1, trunk=True):
    rnd = random.Random(seed); b = ""
    if trunk:
        b += '<path d="M 268 640 Q 290 500 282 380 L 350 380 Q 344 500 372 640 Z" fill="#5a3b2c" stroke="#2d1d17" stroke-width="7"/><path d="M 300 420 L 236 340 M 330 410 L 400 330" stroke="#5a3b2c" stroke-width="22" stroke-linecap="round"/>'
        C = [(180, 300, 130), (460, 300, 130), (320, 330, 150), (230, 180, 135), (410, 185, 135), (320, 110, 115)]
    else:
        C = [(150, 560, 110), (490, 560, 110), (320, 540, 140), (230, 480, 105), (410, 480, 105)]
    for pal, dy, k in (("#1f4a3c", 10, 1.05), ("#2f6b4a", 0, 1.0), ("#43885a", -26, .74), ("#5fa468", -48, .42)):
        for (x, y, r) in C:
            st = ' stroke="#17352d" stroke-width="7"' if k > 1.01 else ""
            b += f'<path d="{blob(x - (1 - k) * 34, y + dy, r * k, r * k * .82, rnd, 11, .09)}" fill="{pal}"{st}/>'
    return svg(b, 640, 650)


PROPS = {"nest_back": lambda: nest(False), "nest_front": lambda: nest(True), "kit0": lambda: kit(0), "kit1": lambda: kit(1),
         "kit2": lambda: kit(2), "tree": lambda: leafy(1), "tree2": lambda: leafy(7), "bush": lambda: leafy(3, False)}
