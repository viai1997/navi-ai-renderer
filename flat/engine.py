"""Flat-vector puppet renderer (vertical 1080x1920). Everything is a pure function of time, so frames can be
rendered in any order and split across processes.

usage: engine.py job.json assets_dir out.mp4 [--still t1,t2,... prefix]
assets_dir holds  <art id>.png  (cut-out sprites) and  <voice>-<line id>.wav
Times in the timeline are  "l3"  (start of line 3),  "l3+0.4"  (seconds),  "l3%50"  (half way),  "end"."""
import json, math, os, re, subprocess, sys, wave
import multiprocessing as mp
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stage, rig as RG

cv2.setNumThreads(1)
VW, VH, FPS, SS = 1080, 1920, 30, 1.5
FONT = os.environ.get("FLAT_FONT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "caption.ttf"))
WHITE, YEL, INK = (255, 255, 255), (255, 206, 58), (24, 18, 30)


def premul(im):
    a = im[..., 3:].astype(np.uint16)
    out = im.copy(); out[..., :3] = (im[..., :3].astype(np.uint16) * a + 127) // 255
    return out


def over(dst, src, x=0, y=0, op=1.0):
    """premultiplied BGRA src over BGR dst (in place)"""
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x0 >= x1 or y0 >= y1 or op <= 0.003:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    if op < 0.997:
        s = cv2.convertScaleAbs(s, alpha=op)
    ia = cv2.cvtColor(255 - s[..., 3], cv2.COLOR_GRAY2BGR)
    d = dst[y0:y1, x0:x1]
    dst[y0:y1, x0:x1] = cv2.add(cv2.multiply(d, ia, scale=1 / 255.0), s[..., :3])


def ease(u):
    u = max(0.0, min(1.0, u)); return u * u * (3 - 2 * u)


def back(u, s=1.9):
    u = max(0.0, min(1.0, u)) - 1; return 1 + (s + 1) * u ** 3 + s * u ** 2


class Clock:
    def __init__(s, job, adir):
        s.lines, t = {}, job.get("lead", 0.25)
        for l in job["lines"]:
            p = os.path.join(adir, f"{job['voice']}-{l['id']}.wav")
            w = wave.open(p); d = w.getnframes() / w.getframerate()
            s.lines[l["id"]] = (t, d, p, l); t += d + l.get("gap", job.get("gap", 0.22))
        s.end = t + job.get("tail", 0.9)

    def __call__(s, v):
        if isinstance(v, (int, float)):
            return float(v)
        m = re.match(r"^(end|l\w*?)(?:([+-][\d.]+)|%([\d.]+))?$", v)
        t0, d = (s.end, 0) if m[1] == "end" else s.lines[m[1]][:2]
        return t0 + (float(m[2]) if m[2] else 0) + (d * float(m[3]) / 100 if m[3] else 0)


def text_sprite(txt, size, col=WHITE, stroke=9, pad=14, box=None):
    f = ImageFont.truetype(FONT, size)
    l, t, r, b = f.getbbox(txt, stroke_width=stroke)
    pw = pad if box is None else pad + 22
    im = Image.new("RGBA", (r - l + 2 * pw, b - t + 2 * pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if box:
        d.rounded_rectangle([3, 3, im.width - 4, im.height - 4], radius=26, fill=box + (255,), outline=INK + (255,), width=6)
        d.text((pw - l, pad - t), txt, font=f, fill=col)
    else:
        d.text((pw - l, pad - t + 7), txt, font=f, fill=INK + (150,), stroke_width=stroke, stroke_fill=INK + (150,))
        d.text((pw - l, pad - t), txt, font=f, fill=col, stroke_width=stroke, stroke_fill=INK)
    return premul(cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA))


def cards(line, t0, d, wt_=None):
    """caption cards: 2 short rows, white then yellow, timed by letters spoken"""
    words = line.get("cap", line["say"]).split()
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(" ".join(cur)) >= 17 or len(cur) >= 5 or w[-1] in ".?!,":
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    merged = []
    for c in out:                               # never leave a one-word crumb
        if merged and len(c) == 1 and len(" ".join(merged[-1] + c)) < 27:
            merged[-1] = merged[-1] + c
        else:
            merged.append(c)
    wt = [sum(len(w) + 1 + (5 if w[-1] in ".?!" else 3 if w[-1] == "," else 0) for w in c) for c in merged]
    res, t = [], t0
    if wt_ and len(wt_) == len(words):            # exact word times from the voice step
        st, i = [], 0
        for c in merged:
            st.append(t0 + max(0, wt_[i][1] - .05)); i += len(c)
        st[0] = t0; lens = [b - a for a, b in zip(st, st[1:] + [t0 + d])]
    else:
        lens = [d * w / sum(wt) for w in wt]
    for c, n in zip(merged, lens):
        c = [x.strip(".,").upper() for x in c]
        if len(" ".join(c)) <= 11 or len(c) == 1:
            rows = [" ".join(c)]
        else:
            k = min(range(1, len(c)), key=lambda i: abs(len(" ".join(c[:i])) - len(" ".join(c[i:]))))
            rows = [" ".join(c[:k]), " ".join(c[k:])]
        res.append((t, t + n, rows)); t += n
    return res


def bez(path, n=60):
    v = [float(x) for x in re.findall(r"-?[\d.]+", path)]
    p = [(v[i], v[i + 1]) for i in range(0, len(v), 2)]; pts = []
    for s in range(0, len(p) - 1, 3):
        a, b, c, e = p[s:s + 4]
        for k in range(n):
            u = k / n; q = 1 - u
            pts.append(tuple(q ** 3 * a[i] + 3 * q * q * u * b[i] + 3 * q * u * u * c[i] + u ** 3 * e[i] for i in (0, 1)))
    pts.append(p[-1]); P = np.array(pts)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    return P, L / L[-1], L[-1]


PATHS = {"tunnel": bez(stage.TUNNEL)}


def on_path(name, u):
    P, L, _ = PATHS[name]
    f = lambda q: np.array([np.interp(q, L, P[:, i]) for i in (0, 1)])
    p, a, b = f(u), f(max(0, u - .04)), f(min(1, u + .04))
    d = (b - a) / (np.hypot(*(b - a)) + 1e-6)
    return p, d


class Track:
    """keys: list of dicts with 't' and any of x y s rot op u cx cy z ...; missing values carry over"""
    def __init__(s, keys, clk):
        s.k, cur = [], {}
        for k in keys:
            cur = {**cur, **k}; s.k.append({**cur, "t": clk(k["t"]), "e": k.get("e", "smooth")})
        s.k.sort(key=lambda q: q["t"])

    def at(s, t):
        ks = s.k
        if t <= ks[0]["t"]:
            return ks[0]
        if t >= ks[-1]["t"]:
            return ks[-1]
        i = max(j for j in range(len(ks)) if ks[j]["t"] <= t)
        a, b = ks[i], ks[i + 1]
        if b["e"] == "cut":
            return a
        u = (t - a["t"]) / max(1e-6, b["t"] - a["t"])
        u = {"smooth": ease(u), "lin": u, "back": back(u)}[b["e"]]
        out = dict(a)
        for q, v in a.items():
            if q not in ("t",) and isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(b.get(q), (int, float)):
                out[q] = v + (b[q] - v) * u
        return out


class Film:
    def __init__(s, job, adir):
        s.job, s.adir = job, adir
        s.clk = Clock(job, adir); s.dur = s.clk.end
        s.sky = cv2.cvtColor(stage.raster(stage.sky(), 1.0), cv2.COLOR_BGRA2BGR)
        s.hills = premul(stage.raster(stage.hills(), 1.0))
        s.ground = premul(stage.raster(stage.ground(), SS))
        s.grass = premul(stage.raster(stage.grass(), SS))[: int(1130 * SS)]
        s.spr = {"plug": premul(stage.raster(stage.plug(), 2))}
        s.cap = premul(stage.raster(stage.grass_cap(), SS))[int(1000 * SS):int(1130 * SS), int(1380 * SS):int(1620 * SS)]
        s.act = []
        for a in job["actors"]:
            a = dict(a); a["tr"] = Track(a["keys"], s.clk)
            a["on"] = [(s.clk(x), s.clk(y)) for x, y in a.get("on", [[0, "end"]])]
            a["modes"] = [(s.clk(x), s.clk(y), m) for x, y, m in a.get("modes", [])]
            if a.get("text"):
                a["img"] = "txt:" + a["text"]
                s.spr[a["img"]] = text_sprite(a["text"], a.get("size", 64), tuple(a.get("col", INK)), box=tuple(a.get("box", YEL)))
            elif a["img"] not in s.spr and not a.get("rig"):
                if a["img"] in stage.PROPS:       # hand-drawn vector prop
                    im = stage.raster(stage.PROPS[a["img"]](), 1.6)
                    ys_, xs_ = np.where(im[..., 3] > 8); im = im[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
                else:                             # AI cut-out: drop faint halo and floor shadow, trim
                    pick = job.get("pick", {}).get(a["img"], a["img"])
                    im = cv2.imread(os.path.join(adir, pick + ".png"), cv2.IMREAD_UNCHANGED)
                    al = im[..., 3].astype(np.float32); al = np.clip((al - 90) * 255 / 165, 0, 255).astype(np.uint8)
                    n_, lab, st_, _ = cv2.connectedComponentsWithStats((al > 0).astype(np.uint8))
                    keep = 1 + int(np.argmax(st_[1:, 4])); al[lab != keep] = 0; im[..., 3] = al
                    x_, y_, w_, h_ = st_[keep][:4]; im = im[y_:y_ + h_, x_:x_ + w_]
                if a.get("mirror") or a["img"] in job.get("mirror", []):
                    im = im[:, ::-1].copy()
                k = 900 / max(im.shape[:2])
                im = cv2.copyMakeBorder(cv2.resize(premul(im), None, fx=k, fy=k, interpolation=cv2.INTER_AREA), 40, 40, 60, 60, cv2.BORDER_CONSTANT)
                s.spr[a["img"]] = im
            if a.get("rig"):
                key = "rig:" + a["img"]
                if key not in s.spr:
                    im = cv2.imread(os.path.join(adir, job.get("pick", {}).get(a["img"], a["img"]) + ".png"), cv2.IMREAD_UNCHANGED)
                    al = np.clip((im[..., 3].astype(np.float32) - 90) * 255 / 165, 0, 255).astype(np.uint8)
                    _, lab, st_, _ = cv2.connectedComponentsWithStats((al > 0).astype(np.uint8)); al[lab != 1 + int(np.argmax(st_[1:, 4]))] = 0; im[..., 3] = al
                    if a["img"] in job.get("mirror", []):
                        im = im[:, ::-1].copy()
                    s.spr[key] = RG.Rig(a["rig"], im)
                a["R"] = s.spr[key]; a["seed"] = len(s.act) + 1
            s.act.append(a)
        s.cam = Track(job["camera"], s.clk)
        s.fx = [{**f, "a": s.clk(f["from"]), "b": s.clk(f["to"])} for f in job.get("fx", [])]
        s.skyt = Track(job.get("sky", [{"t": 0, "y": 0}]), s.clk)
        s.caps = []; wj = os.path.join(adir, job["voice"] + "-words.json")
        WT = json.load(open(wj))["words"] if os.path.exists(wj) else {}
        for (t0, d, _, l) in s.clk.lines.values():
            for (a, b, rows) in cards(l, t0, d, WT.get(l['id'])):
                sp = []
                for r, c in zip(rows, (WHITE, YEL) if len(rows) > 1 else (YEL,)):
                    size = 112
                    while size > 60 and ImageFont.truetype(FONT, size).getlength(r) > 930:
                        size -= 4
                    sp.append(text_sprite(r, size, c))
                s.caps.append((a, b, sp))

    # ---- puppet warp: legs swing, head nods, tail sways, chest breathes
    def puppet(s, im, mode, t, a):
        h, w = im.shape[:2]
        ys, xs = np.mgrid[0:h:16, 0:w:16].astype(np.float32)
        u, v = xs / w, ys / h
        dx, dy = np.zeros_like(xs), np.zeros_like(ys)
        f = a.get("rate", 1.0)
        if mode in ("walk", "dig"):
            leg = np.clip((v - .52) / .48, 0, 1)
            sp = 2 * math.pi * (1.7 if mode == "walk" else 4.2) * f
            amp = (.055 if mode == "walk" else .05) * w
            grp = np.where(u > .5, 1.0, -1.0) if mode == "walk" else (u > .5).astype(np.float32)
            blend = np.sin(u * 2 * math.pi * 3) * .55
            dx += amp * leg * np.sin(sp * t + grp * 1.2 + blend)
        if mode in ("sniff", "dig", "walk"):
            hd = np.clip((u - .62) / .38, 0, 1) ** 1.3
            k = {"sniff": .035, "dig": .03, "walk": .012}[mode]
            dy += k * h * hd * np.sin(2 * math.pi * (2.6 if mode != "walk" else 1.7) * f * t)
        if mode in ("sniff", "walk", "idle", "dig"):
            tl = np.clip((.3 - u) / .3, 0, 1) ** 1.4
            dy += .03 * h * tl * np.sin(2 * math.pi * .7 * t + 1)
        if mode in ("breathe", "idle", "sniff"):
            br = np.exp(-((u - .5) / .3) ** 2) * np.clip(1 - v, 0, 1)
            dy += .022 * h * br * np.sin(2 * math.pi * .55 * f * t)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ox = cv2.resize(dx, (w, h), interpolation=cv2.INTER_LINEAR); oy = cv2.resize(dy, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.remap(im, gx - ox, gy - oy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def camera(s, t):
        c = s.cam.at(t); z = c["z"]; sh = 0
        for f in s.fx:
            if f["type"] == "shake" and f["a"] <= t <= f["b"]:
                sh = f.get("amp", 7)
        cx = c["cx"] + sh * math.sin(t * 47) + 5 * math.sin(t * .6)
        cy = c["cy"] + sh * math.cos(t * 39) + 4 * math.sin(t * .47 + 1)
        cx = min(max(cx, VW / 2 / z), stage.W - VW / 2 / z); cy = min(max(cy, VH / 2 / z - 500), stage.H - VH / 2 / z)
        return cx, cy, z

    def draw(s, fr, im, x, y, w, rot=0, flip=False, op=1.0, anchor="bottom", sq=1.0, cam=None, py=40):
        """world position (x, y), world width w; anchor = feet or centre"""
        cx, cy, z = cam
        h0, w0 = im.shape[:2]
        k = w * z / (w0 - 120 if anchor == "bottom" else w0)
        ax, ay = w0 / 2, (h0 - py) if anchor == "bottom" else h0 / 2
        X, Y = (x - cx) * z + VW / 2, (y - cy) * z + VH / 2
        c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        kx, ky = k * (-1 if flip else 1) / math.sqrt(sq), k * sq
        M = np.array([[c * kx, -sn * ky, 0], [sn * kx, c * ky, 0]], np.float64)
        M[:, 2] = np.array([X, Y]) - M[:, :2] @ [ax, ay]
        cr = (M[:, :2] @ np.array([[0, w0, 0, w0], [0, 0, h0, h0]])) + M[:, 2:]
        x0, y0 = max(0, int(cr[0].min()) - 1), max(0, int(cr[1].min()) - 1)
        x1, y1 = min(VW, int(cr[0].max()) + 2), min(VH, int(cr[1].max()) + 2)
        if x0 >= x1 or y0 >= y1:
            return
        M[:, 2] -= [x0, y0]
        if k < .5:                                # avoid shimmer when shrinking a lot
            im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); M[:, :2] *= 2
        over(fr, cv2.warpAffine(im, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR), x0, y0, op)

    def layer(s, fr, im, scale, cam, par=1.0, y0=0, shear=0.0):
        cx, cy, z = cam
        cx = stage.W / 2 + (cx - stage.W / 2) * par
        k = z / scale
        M = np.array([[k, shear * k, VW / 2 - cx * z - shear * z * stage.G], [0, k, VH / 2 - (cy - y0) * z]], np.float64)
        over(fr, cv2.warpAffine(im, M, (VW, VH), flags=cv2.INTER_LINEAR))

    def rigged(s, fr, a, t, cam, t0):
        R = a["R"]; k = a["tr"].at(t); w = k["w"]; bw = {"fox": 900, "rabbit": 860, "fox_sit": 880}[a["rig"]]; sc = w / bw
        md = RG.blend_modes(t, a["modes"], a.get("mode", "idle")); path = a.get("path"); flip = bool(k.get("flip"))
        var = "u" if path else "x"; PL = PATHS[path][2] if path else 1.0
        ks = a["tr"].k; trav = lambda q: sum(abs(v2 - v1) for v1, v2 in zip(q, q[1:])) * PL
        pos = lambda tt: a["tr"].at(tt).get(var, 0)
        done = trav([z.get(var, 0) for z in ks if z["t"] <= t] + [pos(t)]); tot = trav([z.get(var, 0) for z in ks])
        sp = abs(pos(t + .04) - pos(t - .04)) * PL / .08 / sc; cur = pos(t); gait = None
        if a.get("gait") == "walk":
            gait = "walk"; img = RG.animate(R, t, md, done / sc, sp, "walk", a["seed"], a.get("rate", 1))
        elif a.get("gait") == "hop" and tot > 1:
            N = max(1, round(tot / (a.get("stride", 380) * sc))); S = tot / N; c = done / S; p = c - math.floor(c)
            md.update(p=p, hopS=S / sc, g=float(RG.ss(min(c, N - c) / .12)))
            fwd = (RG.hop_q(p) - p) * S / PL; dr = 1 if pos(min(t + .05, ks[-1]["t"])) >= pos(max(t - .05, ks[0]["t"])) else -1
            cur += dr * fwd; img = RG.animate(R, t, md, 0, sp, "hop", a["seed"], a.get("rate", 1))
        else:
            img = RG.animate(R, t, md, 0, 0, None, a["seed"], a.get("rate", 1))
        rot = 0.0; x, y = cur, k.get("y", stage.G + 6)
        if path:
            u = max(0.0, min(1.0, cur)); q, d = on_path(path, u); ang = math.degrees(math.atan2(d[1], d[0]))
            rot = max(-44, min(44, (ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang))); r_ = math.radians(rot)
            x, y = q[0] - math.sin(r_) * 68, q[1] + math.cos(r_) * 68
        cx, cy, z = cam; kk = sc * z; ax, ay = R.w / 2 + RG.M, R.r["ground"] + RG.M; im = img
        while kk < .5:
            im = cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); kk *= 2; ax /= 2; ay /= 2
        c_, s_ = math.cos(math.radians(rot)), math.sin(math.radians(rot)); f = -1 if flip else 1
        A = np.array([[c_ * kk * f, -s_ * kk, 0], [s_ * kk * f, c_ * kk, 0]], np.float64)
        A[:, 2] = np.array([(x - cx) * z + VW / 2, (y - cy) * z + VH / 2]) - A[:, :2] @ [ax, ay]
        h0, w0 = im.shape[:2]; cr = A[:, :2] @ np.array([[0, w0, 0, w0], [0, 0, h0, h0]]) + A[:, 2:]
        x0, y0, x1, y1 = max(0, int(cr[0].min())), max(0, int(cr[1].min())), min(VW, int(cr[0].max()) + 1), min(VH, int(cr[1].max()) + 1)
        if x0 < x1 and y0 < y1:
            A[:, 2] -= [x0, y0]; over(fr, cv2.warpAffine(im, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR), x0, y0)

    def actor(s, fr, a, t, cam):
        on = [q for q in a["on"] if q[0] <= t < q[1]]
        if not on:
            return
        t0, t1 = on[0]
        if a.get("rig"):
            return s.rigged(fr, a, t, cam, t0)
        k = a["tr"].at(t); w = k.get("w", 300); op = k.get("op", 1.0); rot = k.get("rot", 0.0); flip = k.get("flip", False)
        x, y, im, sq = k.get("x", 0), k.get("y", stage.G + 6), s.spr.get(a["img"]), 1.0
        if a.get("pop", True):
            w *= max(.02, back((t - t0) / .28)) if t0 > 0.05 else 1
            op *= min(1, (t1 - t) / .15) if t1 < s.dur - .05 else 1
        md = next((m for (p, q, m) in a["modes"] if p <= t < q), a.get("mode"))
        if a.get("path"):
            p, d = on_path(a["path"], k["u"])
            ang = math.degrees(math.atan2(d[1], d[0]))        # path runs down-left
            fl = bool(flip)
            rot = max(-42, min(42, (ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang)))
            n = np.array([d[1], -d[0]]) if d[1] * 0 - d[0] > 0 else np.array([-d[1], d[0]])
            r_ = math.radians(rot); x, y = p[0] - math.sin(r_) * 66, p[1] + math.cos(r_) * 66
            flip = fl
        if md == "walk":
            y -= abs(math.sin(2 * math.pi * 1.7 * a.get("rate", 1) * t)) * w * .018
        if md == "hop":
            f = (t * 2.6 * a.get("rate", 1)) % 1; hgt = 4 * f * (1 - f)
            y -= hgt * w * .16; rot += (-9 if not flip else 9) * math.cos(math.pi * f); sq = .94 + .1 * hgt
        if md == "sway":
            rot += .9 * math.sin(t * 1.1 + x * .01) + .5 * math.sin(t * 2.3 + x)
        if md == "squirm":
            sd = int(x) % 97; rot += 3.5 * RG.hold(t, sd, 1.1, .35); y += 3 * RG.hold(t, sd + 9, 1.3, .4); md = "breathe"
        if md == "float":
            y += 7 * math.sin(t * 2.3)
        if md == "pulse":
            w *= 1 + .05 * math.sin(t * 7)
        if md in ("walk", "sniff", "dig", "idle", "breathe"):
            im = s.puppet(im, md, t, a)
        s.draw(fr, im, x, y, w, rot, flip, op, "centre" if a.get("text") or a.get("anchor") == "centre" else "bottom", sq, cam)
        if a["img"] == "plug" and k.get("cap", 1):
            pass

    def effects(s, fr, t, cam, when):
        cx, cy, z = cam
        P = lambda x, y: ((x - cx) * z + VW / 2, (y - cy) * z + VH / 2)
        ov = None
        for f in s.fx:
            if f.get("layer", "front") != when or not (f["a"] <= t <= f["b"]):
                continue
            tt, n = t - f["a"], f.get("n", 26)
            fade = min(1, tt / .3, (f["b"] - t) / .3 + .001)
            if f["type"] == "dirt":               # clods thrown up and behind
                for i in range(n):
                    r = np.random.RandomState(i * 7 + 3).rand(6); per = .55 + r[0] * .35; ph = (tt / per + r[1])
                    if ph < 1 and tt < per * (1 - r[1]) * .2:
                        continue
                    q = (ph % 1) * per
                    vx, vy = f.get("dir", -1) * (160 + 420 * r[2]), -(520 + 520 * r[3])
                    wy = f["y"] + vy * q + 1500 * q * q
                    if wy > stage.G + 4:
                        continue
                    x, y = P(f["x"] + (r[4] - .5) * 70 + vx * q, wy)
                    rr = (5 + 12 * r[5]) * z
                    cv2.circle(fr, (int(x), int(y)), int(rr + 2), (24, 34, 52), -1, cv2.LINE_AA)
                    cv2.circle(fr, (int(x), int(y)), int(rr), [(51, 79, 122), (63, 101, 149), (39, 60, 95)][i % 3], -1, cv2.LINE_AA)
            elif f["type"] == "fall":             # grass and fur drifting into the nest
                for i in range(n):
                    r = np.random.RandomState(i * 5 + 1).rand(6); q = (tt * (.35 + .25 * r[0]) + r[1]) % 1
                    x = f["x"] + (r[2] - .5) * f.get("w", 300) + 22 * math.sin(tt * 3 + i); y = f["y"] - f.get("h", 230) * (1 - q)
                    X, Y = P(x, y); a_ = tt * 2 * (r[3] - .5) + r[4] * 6; L = (16 + 16 * r[5]) * z
                    e = (int(X + L * math.cos(a_)), int(Y + L * math.sin(a_) * .6)); o = min(1, q * 6, (1 - q) * 6) * fade
                    if o < .3:
                        continue
                    if i % 2:
                        cv2.line(fr, (int(X), int(Y)), e, (96, 190, 222), max(2, int(5 * z)), cv2.LINE_AA)
                    else:
                        cv2.circle(fr, (int(X), int(Y)), int(10 * z), (232, 240, 246), -1, cv2.LINE_AA)
            elif f["type"] == "scent":            # wavy smell lines along points
                ov = fr.copy() if ov is None else ov
                pts = np.array(f["pts"], float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
                for j in range(3):
                    poly = []
                    for q in np.linspace(0, min(1, tt / 1.1) * L[-1], 70):
                        x, y = np.interp(q, L, pts[:, 0]), np.interp(q, L, pts[:, 1])
                        poly.append(P(x + (j - 1) * 34 + 13 * math.sin(q / 26 - tt * 5 + j), y + 6 * math.cos(q / 30 + j)))
                    cv2.polylines(ov, [np.int32(np.array(poly) * 8)], False, (150, 226, 178), max(3, int(9 * z)), cv2.LINE_AA, 3)
                fr[:] = cv2.addWeighted(ov, .62 * fade, fr, 1 - .62 * fade, 0); ov = None
            elif f["type"] == "fireflies":
                for i in range(n):
                    r = np.random.RandomState(i * 11 + 5).rand(6); x = f["x"] + (r[0] - .5) * f["w"] + 60 * math.sin(tt * (.3 + .4 * r[1]) + i); y = f["y"] - r[2] * f.get("h", 330) + 34 * math.sin(tt * (.5 + .5 * r[3]) + 2 * i)
                    o = max(0, math.sin(tt * (1.1 + r[4]) + i * 1.7)) ** 2
                    if o > .06:
                        X, Y = P(x, y)
                        for R_, c_ in ((13, .16), (7, .35), (3, 1.0)):
                            g_ = int(R_ * z) + 1; x0, y0 = int(X) - g_, int(Y) - g_
                            if 0 <= x0 < VW - 2 * g_ - 1 and 0 <= y0 < VH - 2 * g_ - 1:
                                q_ = fr[y0:y0 + 2 * g_ + 1, x0:x0 + 2 * g_ + 1]; c2 = q_.copy(); cv2.circle(c2, (g_, g_), g_, (120, 240, 255), -1, cv2.LINE_AA); q_[:] = cv2.addWeighted(c2, c_ * o, q_, 1 - c_ * o, 0)
            elif f["type"] == "ring":
                q = (tt * 1.1) % 1; x, y = P(f["x"], f["y"])
                for w_, c in ((int(18 * (1 - q)) + 6, (30, 18, 24)), (int(12 * (1 - q)) + 3, (58, 206, 255))):
                    cv2.circle(fr, (int(x), int(y)), int((f.get("r", 120) * (.75 + .5 * q)) * z), c, w_, cv2.LINE_AA)
            elif f["type"] == "pit":              # hole the fox digs, grows downward
                q = ease(tt / f.get("grow", 2.2)); dep, wd = f.get("depth", 230) * q, f.get("w", 210) * (.45 + .55 * q)
                ang = np.linspace(0, math.pi, 30)
                for g, c in ((20, (23, 34, 58)), (0, (16, 23, 42))):
                    poly = [P(f["x"] + (wd / 2 + g) * math.cos(a_), stage.G - 24 + (dep + g) * math.sin(a_) ** .8) for a_ in ang]
                    cv2.fillPoly(fr, [np.int32(poly)], c, cv2.LINE_AA)
            elif f["type"] == "dim":              # darken everything except a spotlight
                X, Y = P(f["x"], f["y"]); r = f["r"] * z
                yy, xx = np.ogrid[0:VH:8, 0:VW:8]
                m = np.clip((np.sqrt((xx - X) ** 2 + ((yy - Y) * 1.25) ** 2) - r) / (r * .5), 0, 1).astype(np.float32) * .5 * fade
                m = cv2.resize(1 - m, (VW, VH)); fr[:] = cv2.multiply(fr, cv2.merge([m] * 3), dtype=cv2.CV_8U)

    def frame(s, t):
        cam = s.camera(t); cx, cy, z = cam
        so = s.skyt.at(t)["y"]
        k = max(1.0, z * .55 + .45); 
        M = np.array([[k, 0, VW / 2 - (650 + (cx - 1600) * .06) * k], [0, k, -(so + (cy - 1200) * .12 + 90) * k]], np.float64)
        fr = cv2.warpAffine(s.sky, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        s.layer(fr, s.hills, 1.0, cam, .6)
        for a in s.act:
            if a.get("z") == "behind":
                s.actor(fr, a, t, cam)
        s.layer(fr, s.ground, SS, cam)
        s.effects(fr, t, cam, "under")
        for a in s.act:
            if a.get("z") == "under":
                s.actor(fr, a, t, cam)
        for a in s.act:
            if a.get("z", "top") == "top":
                s.actor(fr, a, t, cam)
        s.layer(fr, s.grass, SS, cam, shear=-.07 * math.sin(t * 1.25) - .035 * math.sin(t * 2.9 + 1))
        for a in s.act:                           # grass regrown over the plug
            if a["img"] == "plug" and any(p + .35 <= t < q for p, q in a["on"]):
                s.layer(fr, s.cap, SS, (cx - 1380, cy - 1000, z))
        s.effects(fr, t, cam, "front")
        for a in s.act:
            if a.get("z") == "ui":
                s.actor(fr, a, t, cam)
        for (a, b, sp) in s.caps:
            if a <= t < b + (.12 if b > s.dur - 2 else 0):
                q = back((t - a + .05) / .16, 1.6); y = s.job.get("cap_y", 330)
                for r in sp:
                    k = .72 + .28 * q
                    im = cv2.resize(r, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
                    over(fr, im, (VW - im.shape[1]) // 2, y + (r.shape[0] - im.shape[0]) // 2); y += r.shape[0] - 26
        return fr


F = None


def seg(args):
    a, b, p = args
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", p], stdin=subprocess.PIPE)
    for i in range(a, b):
        ff.stdin.write(F.frame(i / FPS).tobytes())
    ff.stdin.close(); assert ff.wait() == 0
    return p


def audio(job, film, music, out):
    import sfx
    tot = film.dur; args, fl, mix = [], "", ""
    for i, (t0, d, p, l) in enumerate(film.clk.lines.values()):
        args += ["-i", p]; fl += f"[{i}:a]aresample=48000,adelay={int(t0 * 1000)}:all=1[v{i}];"; mix += f"[v{i}]"
    n = len(film.clk.lines)
    fl += f"{mix}amix=inputs={n}:normalize=0,apad,atrim=0:{tot:.3f},loudnorm=I=-15:TP=-1.5:LRA=9,aresample=48000,asplit=2[vo][key];"
    sfx.render_track([(film.clk(t), nm, g) for t, nm, g in job.get("sfx", [])], tot, "sfx.wav")
    args += ["-i", "sfx.wav"]; fl += f"[{n}:a]aresample=48000,apad,atrim=0:{tot:.3f}[fx];"
    if music and os.path.exists(music):
        args += ["-stream_loop", "-1", "-i", music]
        fl += (f"[{n + 1}:a]aresample=48000,atrim=0:{tot:.3f},loudnorm=I=-27:TP=-6,aresample=48000,afade=t=in:d=0.4,afade=t=out:st={tot - 1.2:.2f}:d=1.2[m0];"
               "[m0][key]sidechaincompress=threshold=0.04:ratio=4:attack=30:release=350[m];[vo][fx][m]amix=inputs=3:normalize=0,alimiter=limit=0.95[o]")
    else:
        fl += "[key]anullsink;[vo][fx]amix=inputs=2:normalize=0,alimiter=limit=0.95[o]"
    subprocess.run(["ffmpeg", "-y", "-v", "error"] + args + ["-filter_complex", fl, "-map", "[o]", "-ar", "48000", "-ac", "2", out], check=True)


if __name__ == "__main__":
    job = json.load(open(sys.argv[1])); F = Film(job, sys.argv[2])
    if "--still" in sys.argv:
        i = sys.argv.index("--still")
        for q in sys.argv[i + 1].split(","):
            t = F.clk(q) if q[0] in "le" else float(q)
            cv2.imwrite(f"{sys.argv[i + 2]}{q.replace('%', 'p')}.jpg", F.frame(t))
        print("duration", round(F.dur, 2)); sys.exit()
    n, c = int(F.dur * FPS), os.cpu_count() or 2
    m = c * 2; cut = [n * k // m for k in range(m + 1)]
    with mp.get_context("fork").Pool(c) as pool:
        parts = pool.map(seg, [(cut[k], cut[k + 1], f"seg{k:02d}.mp4") for k in range(m)], chunksize=1)
    open("segs.txt", "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    audio(job, F, os.environ.get("FLAT_MUSIC", ""), "mix.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "segs.txt", "-i", "mix.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", sys.argv[3]], check=True)
    print("rendered", sys.argv[3], round(F.dur, 2), "s")
