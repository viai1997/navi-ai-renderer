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


def lit(f, amb=(1.02, 1.0, .95), gain=.98):
    """put the subject into the forest light: cool-green shade, warm sun edge from behind-left, darker feet"""
    f = M.tone(f, gain, 1.02, amb, .28); h, w = f.shape[:2]; g = np.linspace(1.10, .86, w, dtype=np.float32)[None, :, None] * np.float32([.97, 1, 1.03]); f[..., :3] = np.clip(f[..., :3] * g, 0, 255)
    return M.rim(M.rim(f, .55, (90, 190, 255), 16), .95, (165, 228, 255), 5)


def subject(d, key, fallback):
    fs = sorted(glob.glob(f"{d}/{key}/*.png"))
    return [lit(cv2.imread(f, -1)) for f in fs] if fs else [lit(cv2.imread(fallback, -1))]


def shots(sl, el):
    fb = lambda n: f"{el}/{n}.png"
    def A():
        L = M.Lens(32, 1.8); c = plate(sl, "mid-3", L); w = subject(el, "walk", fb("walk")); T = 5.0
        c.append(M.Card(w, 5.5, x=-.02, y=0, h=1.12, shadow=.62, vz=-.36))
        bush = crop(sl, "mid-3", 4, (0, .60, .36, 1)); bush2 = crop(sl, "mid-2", 4, (0, .62, .40, 1)); tr = crop(sl, "mid-4", 4, (0, 0, .14, .74), 40, "r")
        c += [M.Card(M.tone(tr, .42, .9), 1.75, x=-.86, y=-.25, h=2.7), M.Card(M.tone(bush, .62), 2.1, x=-.80, y=-.35, h=.95, sway=.012),
              M.Card(M.tone(bush2, .5), 1.45, x=.62, y=-.28, h=.72, flip=True, sway=.018, phase=1), M.Card(M.tone(bush, .34), 1.0, x=-.40, y=-.12, h=.62, sway=.022, phase=2)]
        def cam(t): u = M.smoother(t / T); return dict(x=-.30 + .34 * u, y=EYE - .16 + .18 * u, z=-.30 + .52 * u, focus=5.5 - .36 * t + .30 - .52 * u if t > .9 else 1.35 + (5.2 - 1.35) * M.ease(t / .9), pitch=.012 * (1 - u))
        return M.Scene(np.full((64, 64, 3), 200, np.uint8), None, c, cam, L, vis=330, sun=(.18, .10), rays=.3), T
    def B():
        L = M.Lens(50, 1.6); zs = [46, 21, 12, 7.2, 4.6]; c = plate(sl, "mid-1", L, zs, flip=True, side=2700, bottom=2330); e = subject(el, "ears", fb("ears")); T = 5.0
        c.append(M.Card(e, 3.95, x=-.02, y=.22, h=1.12, shadow=.6))
        bush = crop(sl, "mid-3", 4, (0, .60, .36, 1)); bush2 = crop(sl, "mid-1", 4, (.70, .62, 1, 1), 60, "tl"); tr = crop(sl, "mid-4", 4, (0, 0, .14, .74), 40, "r")
        c += [M.Card(M.tone(bush2, .75), 2.7, x=.52, y=.05, h=.52, sway=.012), M.Card(M.tone(bush, .6), 2.1, x=-.55, y=.14, h=.60, sway=.016, phase=1),
              M.Card(M.tone(bush, .36), 1.2, x=.36, y=.34, h=.42, flip=True, sway=.022, phase=2), M.Card(M.tone(tr, .3), 1.15, x=-.52, y=-.2, h=2.6)]
        def cam(t): u = M.smoother(t / T); return dict(x=-.17 + .30 * u, y=EYE + .02, z=-.15 + .38 * u, focus=3.95 + .15 - .38 * u, pitch=.0)
        return M.Scene(np.full((64, 64, 3), 200, np.uint8), None, c, cam, L, vis=330, sun=(.75, .08), rays=.26, seed=5), T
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
