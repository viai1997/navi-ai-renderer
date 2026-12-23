"""Two linked shots in the sliced painted forest: A walk towards us, B fanning ears. usage: forest.py <slices dir> <elephant dir> <shot> t0,t1.. | out.mp4"""
import sys, os, glob, math, subprocess, cv2, numpy as np
import multiplane as M
R = os.path.dirname(os.path.abspath(__file__))
Z = [46, 21, 11.5, 6.8, 3.9]; EYE = .92


def plate(sl, name, lens, zs=Z, flip=False, side=2160, bottom=2040, vig=True, dx=0, sat=1.0):
    """layers of one painting as cards at their own distances, lined up exactly as painted when the camera is at rest"""
    k = lens.k; hy = M.H * .5; out = []
    for i, z in enumerate(zs):
        im = cv2.imread(f"{sl}/{name}-L{i}.png", -1); im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA) if im.shape[2] == 3 else im
        if i == 0: im[..., 3] = 255
        im = M.tone(im, 1.0, sat); im = M.tone(im, (.80, .84, .86, .9, .92)[i], .92, (1.06, 1.0, .96))
        b = im.copy(); sm = cv2.GaussianBlur(im[..., :3], (0, 0), 1.2); b[..., :3] = cv2.addWeighted(im[..., :3], 1.5, sm, -.5, 0)
        out.append(M.Card(b, z, x=dx / k * z, y=EYE - (bottom - hy) / k * z, h=side / k * z, flip=flip))
    return out


def crop(sl, name, layer, box, feather=60, sides="tr"):
    """a bush or trunk lifted out of a painting, soft on the cut sides, to use as an own foreground card"""
    im = cv2.imread(f"{sl}/{name}-L{layer}.png", -1); H, W = im.shape[:2]; x0, y0, x1, y1 = [int(v * W) for v in box]; im = im[y0:y1, x0:x1].copy(); h, w = im.shape[:2]; a = im[..., 3].astype(np.float32)
    rx, ry = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    if "r" in sides: a *= np.clip((w - rx) / feather, 0, 1)[None]
    if "l" in sides: a *= np.clip(rx / feather, 0, 1)[None]
    if "t" in sides: a *= np.clip(ry / feather, 0, 1)[:, None]
    im[..., 3] = a; return im


def tuft(seed, n=46, w=640, h=300, pal=((38, 92, 66), (52, 128, 92), (70, 168, 132), (96, 206, 182))):
    """a clump of painted grass blades (BGR greens, lit tips), transparent around it"""
    import random
    r = random.Random(seed); im = np.zeros((h, w, 4), np.uint8); L = []
    for i in range(n):
        x = w / 2 + r.gauss(0, w * .17); q = 1 - abs(x - w / 2) / (w * .5); H = h * r.uniform(.35, .95) * (.45 + .55 * q); b = (x - w / 2) * r.uniform(.2, .75) + r.uniform(-30, 30); L.append((H, x, b, r.uniform(5, 10), r.random()))
    for j, (H, x, b, wd, c) in enumerate(sorted(L, reverse=True)):
        t = np.linspace(0, 1, 14); cx = x + b * t ** 1.9; cy = h - 4 - H * t; ww = wd * (1 - t) ** .75
        p = np.concatenate([np.stack([cx - ww, cy], 1), np.stack([cx + ww, cy], 1)[::-1]]); k = min(3, int(j / n * 4)); col = np.array(pal[k], float) * (.85 + .3 * c)
        cv2.fillPoly(im, [np.int32(p * 16)], (*np.clip(col, 0, 255).tolist(), 255), cv2.LINE_AA, 4)
        g = np.stack([cx + ww * .35, cy], 1)[6:]; cv2.polylines(im, [np.int32(g * 16)], False, (*np.clip(col * 1.35 + 14, 0, 255).tolist(), 255), 2, cv2.LINE_AA, 4)
    y = np.arange(h); im[..., 3] = (im[..., 3] * np.clip((h - y) / (h * .16), 0, 1)[:, None]).astype(np.uint8)
    im[..., :3] = np.where(im[..., 3:] > 0, im[..., :3], np.uint8(pal[1])); return im


def lit(f, amb=(1.02, 1.0, .95), gain=.98):
    """put the subject into the forest light: cool-green shade, warm sun edge from behind-left, darker feet"""
    f = M.tone(f, gain, 1.02, amb, .28); h, w = f.shape[:2]; g = np.linspace(1.10, .86, w, dtype=np.float32)[None, :, None] * np.float32([.97, 1, 1.03]); f[..., :3] = np.clip(f[..., :3] * g, 0, 255)
    return M.rim(M.rim(f, .55, (90, 190, 255), 16), .95, (165, 228, 255), 5)


def subject(d, key, fallback):
    fs = sorted(glob.glob(f"{d}/{key}/*.png"))   # one frame per picture, already cut out
    return [lit(cv2.imread(f, -1)) for f in fs] if fs else [lit(cv2.imread(fallback, -1))]


def shots(sl, el):
    fb = lambda n: f"{el}/{n}.png"
    def A():
        L = M.Lens(32, 1.8); c = plate(sl, "mid-3", L, side=2330, bottom=2210); w = subject(el, "walk", fb("walk")); T = 5.0
        c.append(M.Card(w, 5.45, x=.02, y=0, h=1.12, shadow=.8))
        bush = crop(sl, "mid-3", 4, (0, .60, .36, 1)); bush2 = crop(sl, "mid-2", 4, (0, .62, .40, 1)); tr = crop(sl, "mid-4", 4, (0, 0, .14, .74), 40, "r")
        c += [M.Card(M.tone(tuft(i), g), z, x=x, y=-.03, h=h, sway=.05, phase=i) for i, (z, x, h, g) in enumerate([(5.33, -.34, .13, .8), (5.3, .22, .09, .8), (5.0, -.52, .13, .85), (4.8, .50, .13, .9), (4.4, -.36, .12, .95), (5.36, .02, .06, .8), (5.38, .42, .12, .8)])]
        c += [M.Card(M.tone(bush, .62), 2.1, x=-.80, y=-.35, h=.95, sway=.012),
              M.Card(M.tone(bush2, .5), 1.45, x=.62, y=-.28, h=.72, flip=True, sway=.018, phase=1), M.Card(M.tone(bush, .34), 1.0, x=-.40, y=-.12, h=.62, sway=.022, phase=2)]
        def cam(t):   # through the leaves and along the path to him: 1.75 m of travel along Z
            u = M.smoother(t / T); z = -.35 + 1.75 * u; d = 5.45 - z; return dict(x=-.34 + .35 * u, y=EYE - .14 + .10 * u, z=z, focus=1.45 + (d - 1.45) * M.ease((t - .15) / 1.0), pitch=.012 * (1 - u))
        return M.Scene(np.full((64, 64, 3), 200, np.uint8), None, c, cam, L, vis=330, sun=(.18, .10), rays=.3), T
    def B():
        L = M.Lens(50, 1.6); zs = [46, 21, 12, 7.6, 5.3]; c = plate(sl, "mid-1", L, zs, flip=True, side=2700, bottom=2330); e = subject(el, "ears", fb("ears")); T = 5.0
        c.append(M.Card(e, 4.95, x=-.0, y=.05, h=1.12, shadow=.8))
        bush = crop(sl, "mid-3", 4, (0, .60, .36, 1)); bush2 = crop(sl, "mid-1", 4, (.70, .62, 1, 1), 60, "tl"); tr = crop(sl, "mid-4", 4, (0, 0, .14, .74), 40, "r")
        c += [M.Card(M.tone(tuft(i + 20), g), z, x=x, y=0, h=h, sway=.05, phase=i) for i, (z, x, h, g) in enumerate([(4.82, -.40, .15, .8), (4.8, -.27, .10, .75), (4.8, .40, .14, .75), (4.76, .24, .08, .8), (4.74, -.02, .07, .75)])]
        c += [M.Card(M.tone(bush2, .75), 2.7, x=.52, y=.05, h=.52, sway=.012), M.Card(M.tone(bush, .6), 2.1, x=-.55, y=.14, h=.60, sway=.016, phase=1),
              M.Card(M.tone(bush, .36), 1.2, x=.36, y=.34, h=.42, flip=True, sway=.022, phase=2), M.Card(M.tone(tr, .3), 1.15, x=-.52, y=-.2, h=2.6)]
        def cam(t): u = M.smoother(t / T); return dict(x=-.13 + .24 * u, y=EYE + .02, z=-.15 + .38 * u, focus=4.95 + .15 - .38 * u, pitch=.0)
        return M.Scene(np.full((64, 64, 3), 200, np.uint8), None, c, cam, L, vis=330, sun=(.75, .08), rays=.26, seed=5, motes=45), T
    return {"A": A, "B": B}


if __name__ == "__main__":
    sl, el, sh, arg = sys.argv[1:5]; S, T = shots(sl, el)[sh]()
    if arg.endswith(".mp4"):
        n0, n1 = (int(v) for v in sys.argv[5:7]) if len(sys.argv) > 6 else (0, int(T * M.FPS))
        p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{M.W}x{M.H}", "-r", str(M.FPS), "-i", "-", "-c:v", "libx264", "-crf", "15", "-preset", "medium", "-pix_fmt", "yuv420p", arg], stdin=subprocess.PIPE)
        for i in range(n0, n1): p.stdin.write(S.frame(i / M.FPS).tobytes())
        p.stdin.close(); p.wait()
    else:
        F = [S.frame(float(t)) for t in arg.split(",")]; cv2.imwrite(sys.argv[5], np.hstack([cv2.resize(f, (540, 960), interpolation=cv2.INTER_AREA) for f in F]))
