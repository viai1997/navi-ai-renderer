"""Hand repairs on baked animals: python tools_fix_animals.py (run once after tools_bake_animals.py)"""
import numpy as np, os
from PIL import Image, ImageFilter
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "animals")


def load(k): z = np.load(os.path.join(D, k + ".npz")); return {a: z[a] for a in z.files}
def store(k, z): np.savez_compressed(os.path.join(D, k + ".npz"), **z)


def shark():
    """Take out the black outline shells."""
    z = load("shark"); q = ~np.isin(z["m"], (1, 2, 4)); z.update(f=z["f"][q], uv=z["uv"][q], m=z["m"][q]); store("shark", z)


def jaguar():
    """The file has plain white eyeballs: paint an amber iris with a dark pupil, looking ahead."""
    z = load("jaguar"); V = z["v"][0] * float(z["q"]); F = z["f"]; q = np.flatnonzero(z["m"] == 2); u = np.unique(F[q]); P = V[u]; a, b = P[P[:, 1].argmin()], P[P[:, 1].argmax()]
    for _ in range(9): s = ((P - a) ** 2).sum(1) < ((P - b) ** 2).sum(1); a, b = P[s].mean(0), P[~s].mean(0)
    mouth = V[np.unique(F[z["m"] == 3])].mean(0); lat = (b - a) / np.linalg.norm(b - a); fw = mouth - (a + b) / 2; fw[2] = 0; fw -= lat * (fw @ lat); fw /= np.linalg.norm(fw); side = dict(zip(u, s)); uv = z["uv"].copy(); T = F[q]; first = np.array([side[t] for t in T[:, 0]])
    for c, l, pick in ((a, -lat, first), (b, lat, ~first)):
        g = fw * .72 + l * .70 + np.array([0, 0, .05]); g /= np.linalg.norm(g); e1 = np.cross((0, 0, 1), g); e1 /= np.linalg.norm(e1); e2 = np.cross(g, e1); d = V[T[pick]] - c; d /= np.linalg.norm(d, axis=2, keepdims=True); t = np.arccos(np.clip(d @ g, -1, 1)) / np.pi; w = np.arctan2(d @ e2, d @ e1); uv[q[pick]] = np.stack([.5 + .49 * t * np.cos(w), .5 + .49 * t * np.sin(w)], 2)
    z["uv"] = uv; store("jaguar", z); n = 512; y, x = np.mgrid[:n, :n] / n - .5; r = np.hypot(x, y) / .49 * 180; w = np.arctan2(y, x); R = np.random.default_rng(1); s = np.interp(w, np.linspace(-np.pi, np.pi, 160), R.uniform(.82, 1.1, 160)); I = np.array([.80, .56, .17])[None, None] * (s * np.interp(r, [15, 30, 62, 70], [1.15, 1, .75, .25]))[..., None]; im = np.where((r < 16)[..., None], .012, np.where((r < 70)[..., None], I, np.array([.10, .07, .05])))
    Image.fromarray((np.clip(im, 0, 1) * 255).astype("u1")).filter(ImageFilter.GaussianBlur(1.5)).save(os.path.join(D, "jaguar_2.jpg"), quality=92)


if __name__ == "__main__": jaguar(); shark()
