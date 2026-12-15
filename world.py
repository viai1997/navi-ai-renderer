"""World engine: Jinny flies (jet-pack) through an explainable world with a zooming camera.

A video = beats. Each beat has relative keyframes (u = 0..1 of the beat):
  cam:   [[u, cx, cy, zoom], ...]        world point at stage centre + zoom
  jinny: [[u, x, y, size], ...]          Jinny position (world) and size (world units; screen scale = size*zoom)
  props: [ {type, ..., in: u, out: u} ]  things drawn in the world (sun, cloud, rain, droplet, rays, rainbow ...)
World units ~= stage pixels at zoom 1. Stage = 1080 x PANEL_Y (captions panel below).
"""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vjinny import sparkle4
import askjinny as A
from askjinny import icon, nfont, VW
from render import ease, back_out, lerp

SW, SH = VW, A.PANEL_Y
XR = 1300 if SW < 1500 else 2200      # right edge for scattered background bits (wider on 16:9)
NAVY = (20, 36, 66)
RAINBOW = [(238, 64, 54), (255, 140, 40), (255, 214, 50), (70, 190, 90), (50, 140, 230), (75, 80, 190), (150, 80, 200)]
RB_NAMES = ["red", "orange", "yellow", "green", "blue", "indigo", "violet"]

# ------------------------------------------------------------------ fast local glow

def local_glow(frame, box, radius, drawfn):
    """Blur only the region around box (plus 3*radius), not the whole frame. drawfn(d, ox, oy) draws with offset."""
    pad = int(radius * 3) + 2
    x0, y0 = max(int(box[0]) - pad, -pad), max(int(box[1]) - pad, -pad)
    x1, y1 = min(int(box[2]) + pad, frame.width + pad), min(int(box[3]) + pad, frame.height + pad)
    if x1 <= x0 or y1 <= y0:
        return
    g = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    drawfn(ImageDraw.Draw(g), -x0, -y0)
    g = g.filter(ImageFilter.GaussianBlur(radius))
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(frame.width, x1), min(frame.height, y1)
    if cx1 > cx0 and cy1 > cy0:
        frame.alpha_composite(g.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0)), (cx0, cy0))

# ------------------------------------------------------------------ keyframes

def track(keys, u, default=None, cam=False):
    if not keys:
        return default
    if u <= keys[0][0]:
        return tuple(keys[0][1:])
    for a, b in zip(keys, keys[1:]):
        if a[0] <= u <= b[0]:
            f = ease((u - a[0]) / max(1e-6, b[0] - a[0]))
            if len(a) == 4 and a[3] > 0 and b[3] > 0:
                za, zb = a[3], b[3]
                z = za * (zb / za) ** f
                w = f
                if cam and abs(math.log(zb / za)) > 0.7:
                    # keep the zoom smooth on screen ("powers of ten")
                    w = 1 - za * (1 - f) / z if zb > za else zb * f / z
                return (lerp(a[1], b[1], w), lerp(a[2], b[2], w), z)
            return tuple(lerp(x, y, f) for x, y in zip(a[1:], b[1:]))
    return tuple(keys[-1][1:])


class Cam:
    def __init__(self, cx, cy, z):
        self.cx, self.cy, self.z = cx, cy, z

    def p(self, x, y):
        return ((x - self.cx) * self.z + SW / 2, (y - self.cy) * self.z + SH / 2)

    def s(self, v):
        return v * self.z

# ------------------------------------------------------------------ drawing helpers (sticker style)

def outlined_ellipse(d, box, fill, ow=6):
    x0, y0, x1, y1 = box
    d.ellipse([x0 - ow, y0 - ow, x1 + ow, y1 + ow], fill=NAVY)
    d.ellipse(box, fill=fill)


def poly_line(d, pts, col, w, outline=True):
    if len(pts) < 2:
        return
    if outline:
        d.line(pts, fill=NAVY, width=int(w + 8), joint="curve")
        for (x, y) in (pts[0], pts[-1]):
            d.ellipse([x - (w + 8) / 2, y - (w + 8) / 2, x + (w + 8) / 2, y + (w + 8) / 2], fill=NAVY)
    d.line(pts, fill=col, width=int(w), joint="curve")


def partial(pts, prog):
    """First `prog` fraction (by length) of a polyline."""
    if prog <= 0:
        return []
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    L = sum(seg) * min(1.0, prog)
    out = [pts[0]]
    for (a, b), s in zip(zip(pts, pts[1:]), seg):
        if L >= s:
            out.append(b); L -= s
        else:
            f = L / s if s else 0
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)); break
    return out


def arrow_head(d, a, b, col, size=22):
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    pts = [(b[0] + math.cos(ang) * size, b[1] + math.sin(ang) * size),
           (b[0] + math.cos(ang + 2.5) * size, b[1] + math.sin(ang + 2.5) * size),
           (b[0] + math.cos(ang - 2.5) * size, b[1] + math.sin(ang - 2.5) * size)]
    big = [(b[0] + (x - b[0]) * 1.35, b[1] + (y - b[1]) * 1.35) for x, y in pts]
    d.polygon(big, fill=NAVY)
    d.polygon(pts, fill=col)


def label(frame, x, y, text, pop=1.0, bg=(255, 255, 255), fg=NAVY, size=40):
    if pop <= 0.02:
        return
    f = nfont(size, 850)
    tw = f.getlength(text)
    w, h = int(tw + 56), int(size * 1.6)
    im = Image.new("RGBA", (w + 12, h + 12), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w + 11, h + 11], radius=(h + 12) // 2, fill=NAVY + (255,))
    d.rounded_rectangle([6, 6, w + 5, h + 5], radius=h // 2, fill=bg + (255,))
    d.text(((w + 12) / 2, (h + 12) / 2 + 1), text, font=f, fill=fg, anchor="mm")
    x = max(im.width / 2 + 12, min(VW - im.width / 2 - 12, x))
    A.paste_center(frame, im, x, y, pop)

# ------------------------------------------------------------------ optics (real refraction maths)

def _refract(d, n, eta):
    cosi = -np.dot(n, d)
    k = 1 - eta * eta * (1 - cosi * cosi)
    return eta * d + (eta * cosi - math.sqrt(max(0.0, k))) * n


def droplet_paths(cx, cy, R, b=0.86, ns=None, exit_len=60.0, in_len=60.0):
    """Primary-rainbow paths through a spherical drop for each colour.
    Light travels left->right (sun on the left). Returns list of [start, P1, P2, P3, end] per colour."""
    if ns is None:  # real indices ~1.331 (red) .. 1.343 (violet); spread x3 so kids can see the fan
        ns = [1.331 + (1.343 - 1.331) * 3.0 * i / 6 for i in range(7)]
    C = np.array([cx, cy], float)
    dirv = np.array([1.0, 0.0])
    P1 = np.array([cx - math.sqrt(R * R - (b * R) ** 2), cy - b * R])
    start = P1 - dirv * in_len
    out = []
    for n_c in ns:
        nrm = (P1 - C) / R
        t1 = _refract(dirv, nrm, 1 / n_c); t1 /= np.linalg.norm(t1)
        s = -2 * np.dot(P1 - C, t1); P2 = P1 + s * t1
        n2 = (P2 - C) / R
        r = t1 - 2 * np.dot(t1, n2) * n2
        s2 = -2 * np.dot(P2 - C, r); P3 = P2 + s2 * r
        n3 = -(P3 - C) / R
        t3 = _refract(r, n3, n_c); t3 /= np.linalg.norm(t3)
        end = P3 + t3 * exit_len
        out.append([tuple(start), tuple(P1), tuple(P2), tuple(P3), tuple(end)])
    return out


def deviation_deg(path):
    s, p1, p2, p3, e = path
    v = np.array(e) - np.array(p3)
    return math.degrees(math.atan2(v[1], -v[0]))   # angle below the reversed incoming direction

# ------------------------------------------------------------------ props

class World:
    def __init__(self, seed=4):
        self.rnd = random.Random(seed)
        r = self.rnd
        self.rain = [(r.uniform(0, 1), r.uniform(0, 1), r.uniform(0.7, 1.3)) for _ in range(160)]
        self.icon_cache = {}

    # --- background sky (screen space) ---
    def sky(self, frame, top, bot):
        y = np.linspace(0, 1, SH)[:, None, None]
        arr = np.array(top)[None, None] * (1 - y) + np.array(bot)[None, None] * y
        frame.paste(Image.fromarray(np.repeat(arr, SW, 1).astype(np.uint8), "RGB"), (0, 0))

    def draw(self, frame, cam, p, t, u, bt):
        d = ImageDraw.Draw(frame)
        typ = p["type"]
        a_in = p.get("in", 0.0)
        a_out = p.get("out", 9.0)
        if u < a_in or u > a_out:
            return
        pop = back_out((u - a_in) / max(0.02, p.get("pop", 0.08)), 1.6) if p.get("animate", True) else 1.0
        if typ == "hills":
            hc = [((52, 98, 96), 1150, 60), ((38, 78, 82), 1210, 40)] if p.get("dark") else \
                 [((140, 214, 120), 1150, 60), ((100, 190, 100), 1210, 40)]
            for i, (col, yb, amp) in enumerate(hc):
                pts = [cam.p(-3000, 4000)]
                for x in range(-3000, 4200, 60):
                    pts.append(cam.p(x, yb - amp * math.sin(x / 300 + i * 1.7)))
                pts.append(cam.p(4200, 4000))
                d.polygon(pts, fill=NAVY)
                d.polygon([(x, y + 7) for x, y in pts], fill=col)
        elif typ == "sun":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p.get("r", 90)) * min(1, pop)
            if R < 2:
                return
            local_glow(frame, (x - R * 2, y - R * 2, x + R * 2, y + R * 2), max(2, R * 0.5),
                       lambda gd, ox, oy: gd.ellipse([x - R * 2 + ox, y - R * 2 + oy, x + R * 2 + ox, y + R * 2 + oy],
                                                     fill=(255, 240, 150, 90)))
            d = ImageDraw.Draw(frame)
            for k in range(10):
                a = t * 0.4 + k * math.pi / 5
                pts = [(x + math.cos(a - 0.14) * R * 1.18, y + math.sin(a - 0.14) * R * 1.18),
                       (x + math.cos(a) * R * 1.62, y + math.sin(a) * R * 1.62),
                       (x + math.cos(a + 0.14) * R * 1.18, y + math.sin(a + 0.14) * R * 1.18)]
                d.polygon([(x + (px - x) * 1.04, y + (py - y) * 1.04) for px, py in pts], fill=NAVY)
                d.polygon(pts, fill=(255, 190, 40))
            outlined_ellipse(d, [x - R, y - R, x + R, y + R], (255, 214, 60), max(3, R * 0.06))
            # cute face
            e = R * 0.28
            d.arc([x - e * 1.6, y - e * 0.6, x - e * 0.4, y + e * 0.4], 200, 340, fill=NAVY, width=max(2, int(R * 0.06)))
            d.arc([x + e * 0.4, y - e * 0.6, x + e * 1.6, y + e * 0.4], 200, 340, fill=NAVY, width=max(2, int(R * 0.06)))
            d.arc([x - e, y + e * 0.2, x + e, y + e * 1.5], 20, 160, fill=NAVY, width=max(2, int(R * 0.06)))
            d.ellipse([x - e * 2.1, y + e * 0.5, x - e * 1.2, y + e * 1.0], fill=(255, 150, 120))
            d.ellipse([x + e * 1.2, y + e * 0.5, x + e * 2.1, y + e * 1.0], fill=(255, 150, 120))
        elif typ == "cloud":
            x, y = p["x"], p["y"]; s = p.get("s", 1.0) * min(1, pop)
            dark = p.get("dark", False)
            col = (176, 190, 214) if dark else (255, 255, 255)
            blobs = [(-150, 20, 70), (-70, -30, 95), (40, -50, 110), (140, 0, 80), (0, 40, 85)]
            for pass_ in (0, 1):
                for (dx, dy, r) in blobs:
                    cx_, cy_ = cam.p(x + dx * s, y + dy * s); rr = cam.s(r * s)
                    if pass_ == 0:
                        d.ellipse([cx_ - rr - 6, cy_ - rr - 6, cx_ + rr + 6, cy_ + rr + 6], fill=NAVY)
                    else:
                        d.ellipse([cx_ - rr, cy_ - rr, cx_ + rr, cy_ + rr], fill=col)
        elif typ == "rain":
            if cam.z > 6:
                return
            x0, x1, y0, y1 = p["box"]
            for (fx, fy, sp) in self.rain:
                yy = y0 + ((fy + t * 0.9 * sp) % 1.0) * (y1 - y0)
                xx = x0 + fx * (x1 - x0)
                a, b = cam.p(xx, yy), cam.p(xx - 4, yy + 26)
                d.line([a, b], fill=(90, 150, 220), width=max(2, int(cam.s(5))))
        elif typ == "droplet":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"]) * min(1, pop)
            if R < 1:
                return
            ow = max(2, min(9, R * 0.05))
            outlined_ellipse(d, [x - R, y - R, x + R, y + R], (150, 214, 250), ow)
            d.ellipse([x - R * 0.82, y - R * 0.82, x + R * 0.82, y + R * 0.82], fill=(176, 226, 252))
            d.ellipse([x - R * 0.62, y - R * 0.7, x - R * 0.18, y - R * 0.38], fill=(255, 255, 255))
        elif typ == "optics":
            prog = track(p["prog"], u, (0,))[0]
            paths = p["_paths"]
            w = p.get("w", 11)
            # white beam (shared until the split point)
            st = [cam.p(*paths[0][0]), cam.p(*paths[0][1])]
            L0 = math.dist(*st)
            total_c = [sum(math.dist(cam.p(*a), cam.p(*b)) for a, b in zip(pp[1:], pp[2:])) for pp in paths]
            total = L0 + max(total_c)
            done = prog * total
            wb = partial(st, done / max(1, L0))
            poly_line(d, wb, (255, 255, 255), w + 2)
            if len(wb) >= 2 and done < L0:
                arrow_head(d, wb[-2], wb[-1], (255, 255, 255))
            if done > L0:
                rem = (done - L0)
                for k, pp in enumerate(paths):
                    sp = [cam.p(*q) for q in pp[1:]]
                    seg = partial(sp, rem / max(1, total_c[k]))
                    poly_line(d, seg, RAINBOW[k], w * 0.8, outline=(k in (0, 6)))
                    if len(seg) >= 2 and rem < total_c[k]:
                        arrow_head(d, seg[-2], seg[-1], RAINBOW[k], 16)
                    elif len(seg) >= 2 and k in (0, 6):
                        arrow_head(d, seg[-2], seg[-1], RAINBOW[k], 16)
        elif typ == "prism":
            x, y = p["x"], p["y"]; s = p.get("s", 1.0)
            tri = [cam.p(x, y - 110 * s), cam.p(x - 110 * s, y + 80 * s), cam.p(x + 110 * s, y + 80 * s)]
            d.polygon([(a + (a - cam.p(x, y)[0]) * 0.08, b + (b - cam.p(x, y)[1]) * 0.08) for a, b in tri], fill=NAVY)
            d.polygon(tri, fill=(200, 236, 255))
            prog = track(p["prog"], u, (0,))[0]
            a = cam.p(x - 420 * s, y + 40 * s); m = cam.p(x - 45 * s, y - 5 * s)
            wb = partial([a, m], prog * 2)
            poly_line(d, wb, (255, 255, 255), 14)
            if prog > 0.5:
                f = (prog - 0.5) * 2
                for k in range(7):
                    e = cam.p(x + 430 * s, y - 120 * s + k * 42 * s)
                    seg = partial([m, cam.p(x + 60 * s, y + 10 * s + (k - 3) * 6 * s), e], f)
                    poly_line(d, seg, RAINBOW[k], 10, outline=(k in (0, 6)))
        elif typ == "rainbow":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"]); bw = cam.s(p.get("band", 26))
            prog = track(p.get("prog", [[0, 1]]), u, (1,))[0]
            nshow = track(p.get("bands", [[0, 7]]), u, (7,))[0]
            a0 = p.get("a0", 180); span = p.get("span", 180)
            a1 = a0 + span * prog
            if prog <= 0.01:
                return
            outer = R + bw * 3.5
            d.arc([x - outer - 5, y - outer - 5, x + outer + 5, y + outer + 5], a0, a1, fill=NAVY, width=int(bw * 7 + 10))
            for k in range(7):
                if k >= nshow:
                    col = (255, 255, 255)
                else:
                    col = RAINBOW[k]
                rr = R + bw * (3 - k)
                d.arc([x - rr - bw / 2, y - rr - bw / 2, x + rr + bw / 2, y + rr + bw / 2], a0, a1, fill=col, width=int(bw + 1))
        elif typ == "icon":
            x, y = cam.p(p["x"], p["y"]); size = cam.s(p.get("size", 150)) * min(1.2, pop)
            if size < 6 or size > 4000:
                return
            if p.get("pulse"):
                size *= 1 + 0.12 * max(0.0, math.sin(t * 7))
            if p.get("growk"):
                size *= track(p["growk"], u, (1,))[0]
                if size < 6:
                    return
            q = 40 if size < 400 else 120
            key = (p["name"], int(min(1400, size)) // q * q + q)
            if key not in self.icon_cache:
                if len(self.icon_cache) > 60:
                    self.icon_cache.clear()
                self.icon_cache[key] = icon(p["name"], key[1], max(5, min(12, key[1] // 40)))
            im = self.icon_cache[key]
            sc = size / key[1]
            spin = p.get("rot", 0) + (t * p.get("spin", 0))
            A.paste_center(frame, im, x, y + math.sin(t * 2 + x) * 4 * (0 if p.get("still") else 1), sc, spin)
        elif typ == "dashed":
            pts = [cam.p(*q) for q in p["pts"]]
            prog = track(p.get("prog", [[0, 1]]), u, (1,))[0]
            pp = partial(pts, prog)
            for a, b in zip(pp, pp[1:]):
                L = math.dist(a, b); n = int(L / 28)
                for k in range(n):
                    if k % 2 == 0:
                        f0, f1 = k / n, (k + 1) / n
                        d.line([(a[0] + (b[0] - a[0]) * f0, a[1] + (b[1] - a[1]) * f0),
                                (a[0] + (b[0] - a[0]) * f1, a[1] + (b[1] - a[1]) * f1)], fill=tuple(p.get("col", (255, 170, 40))), width=8)
            if len(pp) >= 2 and prog >= 1:
                arrow_head(d, pp[-2], pp[-1], tuple(p.get("col", (255, 170, 40))), 20)
        elif typ == "rays_to_eye":
            ex, ey = p["eye"]
            prog = track(p["prog"], u, (0,))[0]
            for k, (dx, dy, ci) in enumerate(p["drops"]):
                f = max(0, min(1, prog * len(p["drops"]) - k * 0.6))
                if f <= 0:
                    continue
                a, b = cam.p(dx, dy), cam.p(ex, ey)
                seg = partial([a, b], f)
                poly_line(d, seg, RAINBOW[ci], 7, outline=False)
                R = cam.s(16)
                outlined_ellipse(d, [a[0] - R, a[1] - R, a[0] + R, a[1] + R], (176, 226, 252), 4)
                d.ellipse([a[0] - R * 0.5, a[1] - R * 0.5, a[0] + R * 0.5, a[1] + R * 0.5], fill=RAINBOW[ci])
        elif typ == "angle":
            x, y = cam.p(p["x"], p["y"]); r = cam.s(p.get("r", 90))
            a0, a1 = p["a0"], p["a1"]
            d.arc([x - r, y - r, x + r, y + r], a0, a1, fill=NAVY, width=8)
            am = math.radians((a0 + a1) / 2)
            label(frame, x + math.cos(am) * (r + 70), y + math.sin(am) * (r + 70), p["text"], pop, (255, 236, 160))
        elif typ == "label":
            x, y = cam.p(p["x"], p["y"])
            label(frame, x, y + math.sin(t * 3 + x) * 4, p["text"], min(1.0, pop), tuple(p.get("bg", (255, 255, 255))),
                  tuple(p.get("fg", NAVY)), p.get("size", 40))
        elif typ == "circle_hint":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"])
            prog = track(p.get("prog", [[0, 1]]), u, (1,))[0]
            d.arc([x - R, y - R, x + R, y + R], 0, 360 * prog, fill=(255, 255, 255), width=6)
        else:
            self.draw_extra(frame, d, cam, p, t, u, pop)

    # ---------------------------------------------------------- extra primitives (library)
    def draw_extra(self, frame, d, cam, p, t, u, pop):
        typ = p["type"]
        rnd = random.Random(sum(map(ord, typ)))
        if typ == "stars":
            for k in range(140):
                x = rnd.uniform(-1500, 2600); y = rnd.uniform(-2500, 1500)
                sx, sy = cam.p(x, y)
                if -10 < sx < SW + 10 and -10 < sy < SH + 10:
                    a = 0.5 + 0.5 * math.sin(t * rnd.uniform(1, 3) + k)
                    r = rnd.choice([2, 3, 4]) * (0.6 + 0.6 * a)
                    d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 255, 230))
                    if r > 4:
                        sparkle4(d, sx, sy, r * 3, (255, 255, 230, 200))
        elif typ == "sea":
            for i, (col, yb) in enumerate([((70, 170, 230), 1100), ((40, 130, 210), 1170), ((25, 100, 180), 1250)]):
                pts = [cam.p(-3000, 5000)]
                for x in range(-3000, 4200, 50):
                    pts.append(cam.p(x, yb + 18 * math.sin(x / 70 + t * 2 + i * 2)))
                pts.append(cam.p(4200, 5000))
                d.polygon(pts, fill=NAVY)
                d.polygon([(x, y + 6) for x, y in pts], fill=col)
        elif typ == "floor":
            a, b = cam.p(-3000, 1150), cam.p(4200, 5000)
            d.rectangle([a[0], a[1] - 6, b[0], b[1]], fill=NAVY)
            d.rectangle([a[0], a[1], b[0], b[1]], fill=tuple(p.get("col", (236, 214, 176))))
            for x in range(-3000, 4200, 160):
                s0, s1 = cam.p(x, 1150), cam.p(x - 200, 1600)
                d.line([s0, s1], fill=(220, 196, 156), width=4)
        elif typ == "bubbles_bg":
            for k in range(40):
                x = rnd.uniform(-200, XR)
                y = 1300 - ((rnd.uniform(0, 1) + t * rnd.uniform(0.04, 0.1)) % 1.0) * 1500
                sx, sy = cam.p(x, y); r = cam.s(rnd.uniform(6, 18))
                d.ellipse([sx - r, sy - r, sx + r, sy + r], outline=(230, 250, 255), width=max(2, int(r * 0.2)))
        elif typ == "planet":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"]) * min(1, pop)
            if R < 2:
                return
            col = tuple(p.get("col", (90, 160, 230)))
            outlined_ellipse(d, [x - R, y - R, x + R, y + R], col, max(3, min(9, R * 0.04)))
            # continents that drift with the spin (kid-friendly 'it is turning' cue)
            if p.get("land", True):
                lr = random.Random(7)
                land = Image.new("RGBA", frame.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(land)
                for k in range(7):
                    ph = lr.uniform(0, 6.283) + t * p.get("spin", 0.25)
                    lat = lr.uniform(-0.6, 0.6)
                    cxl = x + math.sin(ph) * R * 0.8 * math.cos(lat * 1.2)
                    cyl = y + lat * R
                    vis = math.cos(ph)
                    if vis > -0.1:
                        rw, rh = R * lr.uniform(0.16, 0.3) * max(0.25, vis), R * lr.uniform(0.12, 0.22)
                        ld.ellipse([cxl - rw, cyl - rh, cxl + rw, cyl + rh], fill=(90, 190, 110, 255))
                m = Image.new("L", frame.size, 0)
                ImageDraw.Draw(m).ellipse([x - R * 0.97, y - R * 0.97, x + R * 0.97, y + R * 0.97], fill=255)
                land.putalpha(Image.fromarray(np.minimum(np.asarray(land.getchannel("A")), np.asarray(m)), "L"))
                frame.alpha_composite(land)
            if p.get("shade", True):
                lx, ly = p.get("light", (-1.0, 0.0))
                L = math.hypot(lx, ly) or 1
                lx, ly = lx / L, ly / L
                sh = Image.new("RGBA", frame.size, (0, 0, 0, 0))
                sd = ImageDraw.Draw(sh)
                ox, oy = x - lx * R * 0.8, y - ly * R * 0.8
                sd.ellipse([ox - R, oy - R, ox + R, oy + R], fill=(10, 20, 60, 140))
                m = Image.new("L", frame.size, 0)
                ImageDraw.Draw(m).ellipse([x - R, y - R, x + R, y + R], fill=255)
                sh.putalpha(Image.fromarray(np.minimum(np.asarray(sh.getchannel("A")), np.asarray(m)), "L"))
                frame.alpha_composite(sh)
            d = ImageDraw.Draw(frame)
            d.ellipse([x - R * 0.6, y - R * 0.65, x - R * 0.3, y - R * 0.42], fill=(255, 255, 255))
        elif typ == "spin":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"])
            a0 = (t * 120) % 360
            for k in range(2):
                s0 = a0 + k * 180
                d.arc([x - R - 5, y - R * 0.45 - 5, x + R + 5, y + R * 0.45 + 5], s0, s0 + 110, fill=NAVY, width=16)
                d.arc([x - R, y - R * 0.45, x + R, y + R * 0.45], s0, s0 + 110, fill=(255, 196, 46), width=9)
                e = math.radians(s0 + 110)
                ex, ey = x + math.cos(e) * R, y + math.sin(e) * R * 0.45
                tx, ty = -math.sin(e), math.cos(e) * 0.45
                arrow_head(d, (ex - tx * 10, ey - ty * 10), (ex, ey), (255, 196, 46), 20)
        elif typ == "particles":
            x0, y0 = p["x"], p["y"]; rad = p.get("r", 120)
            kind = p.get("kind", "dots"); flow = p.get("flow", "around")
            col = tuple(p.get("col", {"dots": (60, 150, 230), "steam": (255, 255, 255), "bubbles": (220, 245, 255),
                                      "sparkles": (255, 214, 60), "heat": (255, 140, 60)}.get(kind, (60, 150, 230))))
            n = p.get("n", 26)
            for k in range(n):
                ph = rnd.uniform(0, 1); ang = rnd.uniform(0, 6.283); rr = rnd.uniform(0.2, 1.0) * rad
                f = (ph + t * p.get("speed", 0.35)) % 1.0
                if flow == "up":
                    x, y = x0 + math.cos(ang) * rr, y0 + rad - f * rad * 2.2
                elif flow == "down":
                    x, y = x0 + math.cos(ang) * rr, y0 - rad + f * rad * 2.2
                elif flow == "in":
                    x, y = x0 + math.cos(ang) * rad * (1.3 - f), y0 + math.sin(ang) * rad * (1.3 - f)
                elif flow == "out":
                    x, y = x0 + math.cos(ang) * rad * (0.2 + f), y0 + math.sin(ang) * rad * (0.2 + f)
                elif flow == "right":
                    x, y = x0 - rad + f * rad * 2.2, y0 + math.sin(ang) * rr * 0.5
                else:  # jiggle around
                    x = x0 + math.cos(ang + t * 0.8) * rr + math.sin(t * 9 + k) * rad * 0.04
                    y = y0 + math.sin(ang + t * 0.8) * rr + math.cos(t * 8 + k) * rad * 0.04
                sx, sy = cam.p(x, y); r = cam.s(rad * 0.06) * min(1, pop)
                fade = math.sin(f * math.pi) if flow in ("up", "down", "in", "out", "right") else 1
                if r < 1:
                    continue
                if kind == "sparkles":
                    sparkle4(d, sx, sy, r * 1.6, col + (int(255 * fade),))
                elif kind == "bubbles":
                    d.ellipse([sx - r, sy - r, sx + r, sy + r], outline=NAVY, width=max(2, int(r * 0.25)))
                    d.ellipse([sx - r * 0.4, sy - r * 0.5, sx, sy - r * 0.1], fill=(255, 255, 255))
                elif kind == "steam":
                    d.ellipse([sx - r * 1.4, sy - r * 1.4, sx + r * 1.4, sy + r * 1.4], fill=col + (int(170 * fade),))
                else:
                    d.ellipse([sx - r - 3, sy - r - 3, sx + r + 3, sy + r + 3], fill=NAVY + (int(255 * fade),))
                    d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col + (int(255 * fade),))
        elif typ == "orbit":
            cx, cy = p["x"], p["y"]; R = p["r"]
            sx, sy = cam.p(cx, cy)
            d.ellipse([sx - cam.s(R), sy - cam.s(R) * p.get("tilt", 0.35), sx + cam.s(R), sy + cam.s(R) * p.get("tilt", 0.35)],
                      outline=(255, 255, 255, 160), width=4)
            ang = t * p.get("speed", 0.8) + p.get("phase", 0)
            bx, by = cx + math.cos(ang) * R, cy + math.sin(ang) * R * p.get("tilt", 0.35)
            q = dict(type="icon", name=p["body"], x=bx, y=by, size=p.get("size", 120), still=True)
            self.draw(frame, cam, q, t, 1.0, 0)
        elif typ == "highlight":
            x, y = cam.p(p["x"], p["y"]); R = cam.s(p["r"]) * (1 + 0.06 * math.sin(t * 6))
            local_glow(frame, (x - R, y - R, x + R, y + R), 8,
                       lambda gd, ox, oy: gd.ellipse([x - R + ox, y - R + oy, x + R + ox, y + R + oy],
                                                     outline=(255, 230, 90, 255), width=14))
            ImageDraw.Draw(frame).ellipse([x - R, y - R, x + R, y + R], outline=(255, 230, 90), width=6)
        elif typ == "beam":
            pts = [cam.p(*q) for q in p["pts"]]
            prog = track(p.get("prog", [[0, 1]]), u, (1,))[0]
            pp = partial(pts, prog)
            col = p.get("col", "white")
            if col == "rainbow":
                for k in range(7):
                    off = (k - 3) * 5
                    seg = [(x + off * 0.3, y + off) for x, y in pp]
                    poly_line(d, seg, RAINBOW[k], 6, outline=(k in (0, 6)))
            else:
                c = {"white": (255, 255, 255), "yellow": (255, 214, 60), "blue": (70, 160, 240), "red": (238, 64, 54),
                     "green": (70, 190, 90), "orange": (255, 140, 40)}.get(col, (255, 255, 255)) if isinstance(col, str) else tuple(col)
                poly_line(d, pp, c, p.get("w", 12))
                if len(pp) >= 2:
                    arrow_head(d, pp[-2], pp[-1], c, 20)
            # moving dots along the beam
            if prog >= 1 and p.get("flow_dots", True):
                L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
                for k in range(5):
                    f = (t * 0.5 + k / 5) % 1.0
                    q = partial(pts, max(f, 1e-3))[-1]
                    d.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(255, 255, 255))
        elif typ == "trees":
            for k in range(-6, 16):
                x = k * 150 + rnd.uniform(-30, 30); s = rnd.uniform(0.75, 1.25)
                base = 1150 - 20 * math.sin(x / 300)
                tx, ty = cam.p(x, base); tw, th = cam.s(26 * s), cam.s(120 * s)
                d.rectangle([tx - tw / 2 - 5, ty - th - 5, tx + tw / 2 + 5, ty], fill=NAVY)
                d.rectangle([tx - tw / 2, ty - th, tx + tw / 2, ty], fill=(140, 92, 58))
                g = (60 + int(rnd.uniform(0, 40)), 150 + int(rnd.uniform(0, 40)), 80)
                for (dx, dy, r) in ((-40, -150, 62), (40, -150, 62), (0, -205, 72)):
                    cx_, cy_ = cam.p(x + dx * s, base + dy * s); rr = cam.s(r * s)
                    d.ellipse([cx_ - rr - 6, cy_ - rr - 6, cx_ + rr + 6, cy_ + rr + 6], fill=NAVY)
                for (dx, dy, r) in ((-40, -150, 62), (40, -150, 62), (0, -205, 72)):
                    cx_, cy_ = cam.p(x + dx * s, base + dy * s); rr = cam.s(r * s)
                    d.ellipse([cx_ - rr, cy_ - rr, cx_ + rr, cy_ + rr], fill=g)
        elif typ == "soil":
            y0 = p.get("y", 820)
            a, b = cam.p(-3000, y0), cam.p(4200, 5000)
            d.rectangle([a[0], a[1] - 8, b[0], b[1]], fill=NAVY)
            d.rectangle([a[0], a[1], b[0], b[1]], fill=(150, 102, 62))
            m1 = cam.p(0, y0 + 200)[1]
            d.rectangle([a[0], m1, b[0], b[1]], fill=(126, 84, 52))
            m2 = cam.p(0, y0 + 360)[1]
            d.rectangle([a[0], m2, b[0], b[1]], fill=(104, 70, 46))
            g0 = cam.p(0, y0 - 26)[1]
            d.rectangle([a[0], g0 - 6, b[0], a[1]], fill=NAVY)
            d.rectangle([a[0], g0, b[0], a[1]], fill=(110, 200, 100))
            for k in range(60):
                x = rnd.uniform(-200, XR); y = rnd.uniform(y0 + 40, y0 + 520); r = rnd.uniform(5, 14)
                sx, sy = cam.p(x, y); rr = cam.s(r)
                d.ellipse([sx - rr, sy - rr * 0.7, sx + rr, sy + rr * 0.7], fill=(176, 160, 140))
        elif typ == "snow_ground":
            for i, (col, yb, amp) in enumerate([((236, 244, 255), 1150, 50), ((214, 230, 248), 1215, 34)]):
                pts = [cam.p(-3000, 4000)]
                for x in range(-3000, 4200, 60):
                    pts.append(cam.p(x, yb - amp * math.sin(x / 280 + i * 1.3)))
                pts.append(cam.p(4200, 4000))
                d.polygon(pts, fill=NAVY)
                d.polygon([(x, y + 7) for x, y in pts], fill=col)
        elif typ == "snowfall":
            for k in range(90):
                x0 = rnd.uniform(-100, XR - 120); ph = rnd.uniform(0, 1); sp = rnd.uniform(0.05, 0.12)
                y = -100 + ((ph + t * sp) % 1.0) * 1350
                x = x0 + 30 * math.sin(t * 1.3 + k)
                sx, sy = cam.p(x, y); r = cam.s(rnd.uniform(4, 9))
                d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 255, 255))
        elif typ == "dunes":
            for i, (col, yb, amp) in enumerate([((246, 210, 130), 1120, 70), ((232, 186, 104), 1200, 46)]):
                pts = [cam.p(-3000, 4000)]
                for x in range(-3000, 4200, 60):
                    pts.append(cam.p(x, yb - amp * math.sin(x / 360 + i * 2.1)))
                pts.append(cam.p(4200, 4000))
                d.polygon(pts, fill=NAVY)
                d.polygon([(x, y + 7) for x, y in pts], fill=col)
        elif typ == "body_bg":
            for k in range(34):
                x0 = rnd.uniform(-200, XR); y = rnd.uniform(-100, 1400); sp = rnd.uniform(20, 50)
                x = (x0 + t * sp) % (XR + 200) - 200
                sx, sy = cam.p(x, y); r = cam.s(rnd.uniform(18, 34))
                ang = rnd.uniform(0, 3.14)
                d.ellipse([sx - r, sy - r * 0.62, sx + r, sy + r * 0.62], fill=(214, 60, 70))
                d.ellipse([sx - r * 0.45, sy - r * 0.25, sx + r * 0.45, sy + r * 0.25], fill=(178, 40, 54))
        elif typ == "cycle":
            pts = p["pts"]; n = len(pts)
            prog = track(p.get("prog", [[0, 1]]), u, (1,))[0]
            cx = sum(q[0] for q in pts) / n; cy = sum(q[1] for q in pts) / n
            segs = []
            for i in range(n):
                a, b = pts[i], pts[(i + 1) % n]
                ra, rb = p["r"][i], p["r"][(i + 1) % n]
                L = math.dist(a, b) or 1
                ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
                a2 = (a[0] + ux * ra, a[1] + uy * ra); b2 = (b[0] - ux * rb, b[1] - uy * rb)
                mx, my = (a2[0] + b2[0]) / 2, (a2[1] + b2[1]) / 2
                ox, oy = mx - cx, my - cy; ol = math.hypot(ox, oy) or 1
                bulge = 0.18 * math.dist(a2, b2)
                c = (mx + ox / ol * bulge, my + oy / ol * bulge)
                seg = [((1 - s) ** 2 * a2[0] + 2 * (1 - s) * s * c[0] + s * s * b2[0],
                        (1 - s) ** 2 * a2[1] + 2 * (1 - s) * s * c[1] + s * s * b2[1]) for s in [j / 16 for j in range(17)]]
                segs.append([cam.p(*q) for q in seg])
            tot = prog * n
            col = tuple(p.get("col", (255, 170, 40)))
            for i, sp in enumerate(segs):
                f = max(0.0, min(1.0, tot - i))
                if f <= 0:
                    break
                pp = partial(sp, f)
                poly_line(d, pp, col, 10)
                if len(pp) >= 2:
                    arrow_head(d, pp[-2], pp[-1], col, 22)
            if p.get("label") and prog > 0.6:
                label(frame, *cam.p(cx, cy), p["label"], min(1.0, (prog - 0.6) / 0.2), (255, 236, 160))
        elif typ == "travel":
            pts = [cam.p(*q) for q in p["pts"]]
            for a, b in zip(pts, pts[1:]):
                L = math.dist(a, b); n = max(1, int(L / 30))
                for k in range(0, n, 2):
                    f0, f1 = k / n, min(1, (k + 1) / n)
                    d.line([(a[0] + (b[0] - a[0]) * f0, a[1] + (b[1] - a[1]) * f0),
                            (a[0] + (b[0] - a[0]) * f1, a[1] + (b[1] - a[1]) * f1)], fill=(255, 255, 255), width=5)
            span = max(0.1, 0.97 - p.get("in", 0))
            f = max(0.0, min(1.0, (u - p.get("in", 0)) / span))
            f = ease(f)
            seg = partial(p["pts"], max(f, 1e-3))
            bx, by = seg[-1]
            q = dict(type="icon", name=p["body"], x=bx, y=by, size=p.get("size", 110), still=True, animate=False)
            self.draw(frame, cam, q, t, 1.0, 0)
        elif typ == "quiz":
            # countdown ring at a world point, then a check on the answer object
            x, y = cam.p(p["x"], p["y"])
            k = int(max(0, (u - p.get("in", 0)) / max(0.05, (p.get("reveal", 0.8) - p.get("in", 0)) / 3)))
            if u < p.get("reveal", 0.8):
                n = 3 - min(2, k)
                r = 64
                d.ellipse([x - r - 7, y - r - 7, x + r + 7, y + r + 7], fill=NAVY)
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255))
                fr = ((u - p.get("in", 0)) / max(0.05, (p.get("reveal", 0.8) - p.get("in", 0)) / 3)) % 1.0
                d.arc([x - r + 7, y - r + 7, x + r - 7, y + r - 7], -90, -90 + 360 * (1 - fr), fill=(255, 150, 50), width=12)
                d.text((x, y), str(n), font=nfont(84, 900), fill=NAVY, anchor="mm")
            else:
                ax, ay = cam.p(p["ax"], p["ay"])
                pb = back_out((u - p.get("reveal", 0.8)) / 0.08, 2.6)
                im = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
                dd = ImageDraw.Draw(im)
                dd.ellipse([0, 0, 119, 119], fill=NAVY + (255,)); dd.ellipse([7, 7, 112, 112], fill=(46, 190, 110, 255))
                dd.line([(32, 62), (52, 82), (88, 40)], fill=(255, 255, 255), width=14, joint="curve")
                A.paste_center(frame, im, ax, ay, pb)

# ------------------------------------------------------------------ jet-pack

def jetpack_layer(t, thrust, W, H, HX, HY):
    """Two cute boosters behind Jinny's body with animated flames. Same canvas as Jinny sprite."""
    S = 2
    im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    bx, by = HX, HY + 178
    for side in (-1, 1):
        x = bx + side * 74
        top, bot = by - 46, by + 30
        d.rounded_rectangle([(x - 26) * S, (top - 6) * S, (x + 26) * S, (bot + 6) * S], radius=22 * S, fill=NAVY + (255,))
        d.rounded_rectangle([(x - 20) * S, top * S, (x + 20) * S, bot * S], radius=18 * S, fill=(255, 150, 60, 255))
        d.rounded_rectangle([(x - 20) * S, (top + 10) * S, (x + 20) * S, (top + 22) * S], radius=4 * S, fill=(255, 220, 90, 255))
        d.polygon([((x - 16) * S, bot * S), ((x + 16) * S, bot * S), ((x + 22) * S, (bot + 16) * S),
                   ((x - 22) * S, (bot + 16) * S)], fill=NAVY + (255,))
        d.polygon([((x - 12) * S, (bot + 2) * S), ((x + 12) * S, (bot + 2) * S), ((x + 17) * S, (bot + 13) * S),
                   ((x - 17) * S, (bot + 13) * S)], fill=(190, 200, 220, 255))
        # flame
        L = (34 + 46 * thrust) * (1 + 0.18 * math.sin(t * 40 + side))
        fy = bot + 16
        for (wf, lf, col) in ((17, 1.0, (255, 120, 40)), (11, 0.72, (255, 200, 60)), (6, 0.45, (255, 250, 210))):
            pts = [((x - wf) * S, fy * S)]
            for k in range(9):
                f = k / 8
                pts.append(((x + wf * (1 - f) * math.cos(f * 1.4) + math.sin(t * 30 + f * 6) * 2) * S, (fy + L * lf * f) * S))
            pts.append((x * S, (fy + L * lf) * S))
            for k in range(8, -1, -1):
                f = k / 8
                pts.append(((x - wf * (1 - f) * math.cos(f * 1.4) + math.sin(t * 30 + f * 6) * 2) * S, (fy + L * lf * f) * S))
            d.polygon(pts, fill=col + (255,))
    bb = im.getbbox()
    out = Image.new("RGBA", im.size, (0, 0, 0, 0))
    if bb:   # blur only the boosters' area (same result, far fewer pixels)
        pad = 32 * S
        bx0, by0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
        bx1, by1 = min(im.width, bb[2] + pad), min(im.height, bb[3] + pad)
        out.alpha_composite(im.crop((bx0, by0, bx1, by1)).filter(ImageFilter.GaussianBlur(10 * S)), (bx0, by0))
    out.alpha_composite(im)
    return out.resize((W, H), Image.LANCZOS)
