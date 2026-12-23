"""Multiplane depth camera: every object is its own card at a real distance (metres) in front of a real lens.
Position on screen, slide (parallax), focus blur and haze all come from that distance:
  screen = f*X/Z  |  blur = f^2/(N(s-f)) * |Z-s|/Z  |  haze = 1-exp(-3.912*Z/visibility)
Light: low sun behind-left -> warm rim on every card, beams between the cards, soft contact shadows. 1080x1920."""
import math, random
import numpy as np, cv2
W, H, FPS = 1080, 1920, 24
SW, SH = 18.66, 24.89          # Super 35 turned upright (mm)
cv2.setNumThreads(1)


def premul(im):
    a = im[..., 3:].astype(np.uint16); o = im.copy(); o[..., :3] = (im[..., :3] * a + 127) // 255; return o


def over(dst, src, x, y):
    h, w = src.shape[:2]; x0, y0, x1, y1 = max(0, x), max(0, y), min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0: return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]; d = dst[y0:y1, x0:x1]
    inv = cv2.cvtColor(255 - s[..., 3], cv2.COLOR_GRAY2BGR)
    dst[y0:y1, x0:x1] = cv2.add(cv2.multiply(d, inv, scale=1 / 255.), s[..., :3])


def ease(u): u = min(1., max(0., u)); return u * u * (3 - 2 * u)


def smoother(u): u = min(1., max(0., u)); return u * u * u * (u * (6 * u - 15) + 10)


class Lens:
    def __init__(s, focal=35., N=1.8): s.f, s.N = focal, N; s.k = focal / SH * H          # px per (m/m)
    def blur_px(s, z, focus):
        f = s.f; return f * f / (s.N * (focus * 1000 - f)) * abs(z - focus) / z / SH * H     # circle-of-confusion diameter


def rim(im, k=.9, col=(120, 205, 255), n=5):
    """warm edge light from the upper left/back. im: straight BGRA"""
    a = im[..., 3]; h = im.shape[0]; n = max(2, int(h * n / 1000)); M = np.float32([[1, 0, n], [0, 1, n * 1.3]])
    sh = cv2.warpAffine(a, M, (a.shape[1], a.shape[0])); e = cv2.subtract(a, sh); e = cv2.GaussianBlur(e, (0, 0), max(.8, n * .45)); e = cv2.min(e, a)
    w = (e.astype(np.float32) / 255 * k)[..., None]; o = im.copy(); o[..., :3] = np.clip(im[..., :3] * (1 - w * .5) + np.float32(col) * w, 0, 255); return o


def tone(im, gain=1., sat=1., tint=(1, 1, 1), shade=0.):
    """gain/saturation/tint; shade darkens towards the bottom (light falls off below the canopy)"""
    c = im[..., :3].astype(np.float32); g = c @ np.float32([.114, .587, .299]); c = (g[..., None] + (c - g[..., None]) * sat) * gain * np.float32(tint)
    if shade: c *= np.linspace(1, 1 - shade, im.shape[0], dtype=np.float32)[:, None, None]
    o = im.copy(); o[..., :3] = np.clip(c, 0, 255); return o


class Card:
    """img: straight BGRA (or list of frames, 24 fps); h: height in metres; x: metres right; y: metres of its foot above ground"""
    def __init__(s, img, z, x=0, y=0, h=1., flip=False, sway=0., phase=0., shadow=0., gain=1., keep=False, fps=24, start=0., vx=0., anchor=1., vz=0., rack=None):
        s.fr = img if isinstance(img, list) else [img]
        if flip: s.fr = [f[:, ::-1] for f in s.fr]
        s.z, s.x, s.y, s.h, s.sway, s.ph, s.sh, s.gain, s.keep, s.fps, s.start, s.vx, s.anchor = z, x, y, h, sway, phase, shadow, gain, keep, fps, start, vx, anchor
        s.cache, s.vz = {}, vz

    def tex(s, i, br, haze, hz):
        """blurred + hazed + premultiplied texture, br = blur radius in texture px"""
        q = round(br * 2) / 2; key = (i, q, round(haze * 50))
        if key in s.cache: return s.cache[key]
        im = s.fr[i]; p = int(q * 2.2) + 3; im = premul(cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT))
        if q >= .6:
            im = cv2.GaussianBlur(im, (0, 0), q * .55) if q < 5 else disc(im, q)
        a = im[..., 3:].astype(np.float32) / 255; c = im[..., :3].astype(np.float32) * s.gain; c = c * (1 - haze) + np.float32(hz) * a * haze
        o = im.copy(); o[..., :3] = np.clip(c, 0, 255)
        if len(s.cache) > 6: s.cache.pop(next(iter(s.cache)))
        s.cache[key] = (o, p); return s.cache[key]


def disc(im, r):
    """lens-shaped (disc) blur, done small for speed"""
    k = max(1, int(r / 5)); h, w = im.shape[:2]; sm = cv2.resize(im, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA) if k > 1 else im
    rr = max(1, int(round(r / k))); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)).astype(np.float32); ker /= ker.sum()
    sm = cv2.GaussianBlur(cv2.filter2D(sm, -1, ker), (0, 0), .8); return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else sm


class Scene:
    """sky: BGR backdrop. ground: BGR tile. cards: any order. cam(t)-> dict(x,y,z,focus,pitch) with y = eye height (m)"""
    def __init__(s, sky, ground, cards, cam, lens, vis=70., haze_col=(178, 206, 214), sun=(.2, .16), ground_w=6., rays=.55, motes=90, seed=3, sky_scale=1.25, beams_z=9.):
        s.sky, s.ground, s.cam, s.lens, s.vis, s.hz, s.sun, s.gw, s.rays, s.bz = sky, ground, cam, lens, vis, haze_col, sun, ground_w, rays, beams_z
        s.cards = list(cards); s.sks = sky_scale
        r = random.Random(seed); s.motes = [(r.uniform(-2.2, 2.2), r.uniform(.1, 3.4), r.uniform(1.2, 9), r.uniform(0, 6.28), r.uniform(.5, 1.2)) for _ in range(motes)]
        s.rng = np.random.default_rng(1); g = s.rng.normal(0, 1, (H + 64, W + 64)).astype(np.float32); s.grain = cv2.GaussianBlur(g, (0, 0), .7) * 1.5
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); d = np.sqrt(((xx - W / 2) / (W * .78)) ** 2 + ((yy - H * .47) / (H * .66)) ** 2)
        s.vig = cv2.merge([(1 - .5 * np.clip(d - .45, 0, 1) ** 1.6)] * 3)
        s.beam = s.make_beams(seed); x = np.arange(256) / 255.
        c = x + .16 * np.sin((x - .5) * 2 * np.pi) / 2 * 1.0                                        # gentle film S-curve
        s.lut = np.stack([np.clip((c + (.022 * (1 - x) ** 2 - .012 * x ** 2)) * 255, 0, 255), np.clip((c + .004) * 255, 0, 255), np.clip((c - .018 * (1 - x) ** 2 + .015 * x) * 255, 0, 255)], -1).astype(np.uint8)[None]

    def make_beams(s, seed):
        """soft sun shafts fanning from the sun, quarter size, two sets that drift against each other"""
        w, h = W // 4, H // 4; r = random.Random(seed); sx, sy = s.sun[0] * w, s.sun[1] * h - h * .25; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = np.arctan2(xx - sx, yy - sy); dist = np.hypot(xx - sx, yy - sy) / h; out = []
        for k in range(2):
            a = np.zeros_like(ang)
            for _ in range(9): c, wd = r.uniform(-.35, .95), r.uniform(.012, .055); a += r.uniform(.4, 1) * np.exp(-((ang - c) / wd) ** 2)
            out.append(np.clip(a, 0, 1.2) * np.clip(1.35 - dist, 0, 1) * np.clip(dist * 3, 0, 1))
        return out

    def draw_ground(s, im, c, hy):
        """a true flat ground plane, blurred and hazed row by row"""
        k = s.lens.k; y0 = int(max(0, hy + 2)); ys = np.arange(y0, H, dtype=np.float32); z = k * c["y"] / np.maximum(ys - hy, .5); xs = np.arange(W, dtype=np.float32) - W / 2
        gh, gw = s.ground.shape[:2]; ppm = gw / s.gw; X = (xs[None] * z[:, None] / k + c["x"]) * ppm; Z = np.repeat((z + c["z"])[:, None], W, 1) * ppm
        g = cv2.remap(s.ground, np.mod(X, gw - 1).astype(np.float32), np.mod(-Z, gh - 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # far rows would shimmer: mix to a pre-averaged ground; near/far focus blur in 3 bands
        zz = np.clip((z - 5) / 9, 0, 1)[:, None, None]; g = g.astype(np.float32); m = s.ground.reshape(-1, 3).mean(0); 
        br = np.array([s.lens.blur_px(float(q), c["focus"]) / 2 for q in np.maximum(z, .3)])
        b1, b2 = cv2.GaussianBlur(g, (0, 0), 3.2), cv2.GaussianBlur(cv2.GaussianBlur(g, (0, 0), 9), (0, 0), 9); u1 = np.clip(br / 6, 0, 1)[:, None, None]; u2 = np.clip((br - 6) / 14, 0, 1)[:, None, None]
        g = (g * (1 - u1) + b1 * u1) * (1 - u2) + b2 * u2; g = g * (1 - zz * .8) + m * zz * .8
        hz = (1 - np.exp(-3.912 * z / s.vis))[:, None, None]; g = g * (1 - hz) + np.float32(s.hz) * hz
        light = .72 + .5 * np.exp(-((z - 6) / 3.5) ** 2); g *= light[:, None, None]
        im[y0:] = np.clip(g, 0, 255)

    def frame(s, t):
        c = s.cam(t); k = s.lens.k; hy = H * .5 + k * math.tan(c.get("pitch", 0)); sw = c.get("sway", 0)
        # backdrop: effectively infinite, moves only a hair
        sc = s.sks * max(W / s.sky.shape[1], H * .72 / s.sky.shape[0]); M = np.float32([[sc, 0, W / 2 - s.sky.shape[1] * sc / 2 - c["x"] * k / 220], [0, sc, hy - s.sky.shape[0] * sc * .80]])
        im = cv2.warpAffine(s.sky, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); b = s.lens.blur_px(200, c["focus"]) / 2
        im = cv2.resize(cv2.GaussianBlur(cv2.resize(im, (W // 2, H // 2)), (0, 0), max(.6, b * .35)), (W, H))
        if s.ground is not None: s.draw_ground(im, c, hy)
        beamed = False
        for q in sorted(s.cards, key=lambda q: -(q.z + q.vz * t)):
            z = q.z + q.vz * t - c["z"]
            if z < .35: continue
            if z < s.bz and not beamed: s.beams(im, t); beamed = True
            i = min(len(q.fr) - 1, max(0, int((t - q.start) * q.fps))) if len(q.fr) > 1 else 0; th, tw = q.fr[i].shape[:2]; px = k / z * q.h / th   # screen px per texture px
            x = W / 2 + k * (q.x + q.vx * t - c["x"]) / z; y = hy + k * (c["y"] - q.y) / z; r = s.lens.blur_px(z, c["focus"]) / 2
            if q.sh: s.shadow(im, x, y, k / z * q.h * tw / th, q.sh)
            tx, p = q.tex(i, r / px if not q.keep else r / px, 1 - math.exp(-3.912 * z / s.vis), s.hz); shear = q.sway * math.sin(t * 1.5 + q.ph) + q.sway * .4 * math.sin(t * 3.7 + q.ph * 2)
            x0, y0 = x - tw * px / 2 - p * px, y - th * px - p * px; w, h = tx.shape[1] * px, tx.shape[0] * px; ex = abs(shear) * h + 2
            ax0, ay0, ax1, ay1 = int(max(0, x0 - ex)), int(max(0, y0)), int(min(W, x0 + w + ex + 1)), int(min(H, y0 + h + 1))
            if ax1 <= ax0 or ay1 <= ay0: continue
            piv = (th + p) * q.anchor; M = np.float32([[px, -shear * px, x0 - ax0 + shear * piv * px], [0, px, y0 - ay0]])
            if px < .55:
                kk = px * 1.0; tx = cv2.resize(tx, None, fx=kk, fy=kk, interpolation=cv2.INTER_AREA); M[:, :2] /= kk
            o = cv2.warpAffine(tx, M, (ax1 - ax0, ay1 - ay0), flags=cv2.INTER_LINEAR if px < 1.3 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT); over(im, o, ax0, ay0)
        if not beamed: s.beams(im, t)
        s.dust(im, t, c, hy); return s.grade(im, t)

    def shadow(s, im, x, y, w, k):
        rw, rh = int(w * .33), max(4, int(w * .055)); x0, y0 = int(x - rw * 1.3), int(y - rh * 1.9); x1, y1 = int(x + rw * 1.5), int(y + rh * 2.1); m = np.zeros((max(1, y1 - y0) // 4 + 1, (x1 - x0) // 4 + 1), np.float32)
        cv2.ellipse(m, (int((x + rw * .1 - x0) / 4), int((y - rh * .35 - y0) / 4)), (rw // 4, max(1, rh // 4)), 0, 0, 360, 1, -1, cv2.LINE_AA); m = cv2.resize(cv2.GaussianBlur(m, (0, 0), max(1, rh / 9)), (x1 - x0, y1 - y0))
        a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if a1 > a0 and b1 > b0: r = im[b0:b1, a0:a1]; r[:] = (r * (1 - k * m[b0 - y0:b1 - y0, a0 - x0:a1 - x0, None] * np.float32([.75, .85, .95]))).astype(np.uint8)

    def beams(s, im, t):
        if not s.rays: return
        a = s.beam[0] * (.75 + .25 * math.sin(t * .5)) + s.beam[1] * (.75 + .25 * math.sin(t * .37 + 2)); a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 1.5), (W, H))
        add = np.clip(a[..., None] * s.rays * np.float32([70, 135, 165]), 0, 255).astype(np.uint8); inv = 255 - im; cv2.add(im, cv2.multiply(inv, add, scale=1 / 255.), im)

    def dust(s, im, t, c, hy):
        k = s.lens.k; L = np.zeros((H // 2, W // 2, 3), np.uint8)
        for x, y, z, ph, b in s.motes:
            zz = z - c["z"]
            if zz < .6: continue
            X = W / 2 + k * (x + .12 * math.sin(t * .5 + ph) + .03 * t - c["x"]) / zz; Y = hy + k * (c["y"] - y - .1 * math.sin(t * .4 + ph * 2)) / zz; r = max(1.6, s.lens.blur_px(zz, c["focus"]) / 2 + 1.2)
            v = b * (.55 + .45 * math.sin(t * 1.3 + ph)) * min(1, 5 / r) * 150
            if 0 < X < W and 0 < Y < H: cv2.circle(L, (int(X * 8), int(Y * 8)), int(r * 8), (v * .55, v * .86, v), -1, cv2.LINE_AA, 4)
        L = cv2.resize(cv2.GaussianBlur(L, (0, 0), 1.1), (W, H)); cv2.add(im, L, im)

    def grade(s, im, t):
        sm = cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA); hi = cv2.subtract(sm, (178, 178, 178, 0)); bl = cv2.addWeighted(cv2.GaussianBlur(hi, (0, 0), 6), .45, cv2.GaussianBlur(hi, (0, 0), 28), .5, 0)
        bl = cv2.multiply(bl, (.8, .92, 1.08, 0)); im = cv2.add(im, cv2.resize(bl, (W, H)))
        im = cv2.LUT(im, s.lut); f = cv2.multiply(im.astype(np.float32), s.vig); i = int(t * FPS); ox, oy = (i * 37) % 64, (i * 23) % 64; g = s.grain[oy:oy + H, ox:ox + W]; f += cv2.merge([g, g, g]) * 1.9
        return np.clip(f, 0, 255).astype(np.uint8)
