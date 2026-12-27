"""Sculpts a woodpecker's skull with a window over the brain (needs scikit-image): python tools_bake_skull.py -> assets/animals/woodpecker_skull.npz
Drawn after the textbook anatomy: round braincase, big eye socket, spongy bone at the forehead, long straight beak, and a tongue bone that loops round the back and over the top."""
import numpy as np, os
from skimage.measure import marching_cubes
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "animals", "woodpecker_skull.npz")
R = np.random.default_rng(3); W = R.normal(size=(40, 3)); W /= np.linalg.norm(W, axis=1)[:, None]; PH = R.uniform(0, 6.28, 40)


def grid(lo, hi, h): a = [np.arange(l, u + h, h, dtype="f4") for l, u in zip(lo, hi)]; return np.meshgrid(*a, indexing="ij")
def ell(P, c, r, tilt=0.0):
    x, y, z = P[0] - c[0], P[1] - c[1], P[2] - c[2]; ca, sa = np.cos(tilt), np.sin(tilt); x, z = ca * x + sa * z, -sa * x + ca * z; q = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2); g = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2) + 1e-6; return q * (q - 1) / g
def cap(P, a, b, ra, rb, fy=1.0):
    a, b = np.array(a), np.array(b); d = b - a; t = np.clip(((P[0] - a[0]) * d[0] + (P[1] - a[1]) * d[1] + (P[2] - a[2]) * d[2]) / (d @ d), 0, 1); return np.sqrt((P[0] - a[0] - t * d[0]) ** 2 + ((P[1] - a[1] - t * d[1]) * fy) ** 2 + (P[2] - a[2] - t * d[2]) ** 2) - (ra + (rb - ra) * t)
def su(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)          # soft join
def ss(a, b, k): return -su(-a, b, k)                                                                             # a without b, soft edge
def rough(P, f, n=14): return sum(np.sin(f * (P[0] * w[0] + P[1] * w[1] + P[2] * w[2]) * (.7 + .6 * i / n) + p) for i, (w, p) in enumerate(zip(W[:n], PH))) / n
def mesh(d, lo, h, smooth=0): v, f, _, _ = marching_cubes(d, 0.0); return v.astype("f4") * h + np.array(lo, "f4"), f[:, ::-1].astype("i4")


def outer(P):
    d = su(ell(P, (0, 0, .02), (.66, .50, .56), -.12), ell(P, (.42, 0, -.02), (.42, .30, .38), -.15), .16)                    # braincase, forehead
    return su(d, ell(P, (-.28, 0, -.26), (.34, .36, .28)), .12)
def cavity(P): return su(ell(P, (-.07, 0, .06), (.50, .395, .425), -.18), ell(P, (-.32, 0, -.16), (.25, .26, .24)), .1)
def brain(P):
    P = [p / .93 + q for p, q in zip(P, (.005, 0, -.004))]
    a = np.abs(P[1]); Q = (P[0], a, P[2]); d = su(ell(Q, (.06, .165, .11), (.36, .185, .30), -.22), ell(Q, (-.10, .24, -.09), (.17, .13, .13)), .05); c = ell(P, (-.33, 0, .02), (.17, .17, .24), .35) + .010 * np.sin(62 * (P[2] + .35 * P[0])); d = np.minimum(d, np.maximum(d, c - .0)); d = su(d, c, .025); return su(d, cap(P, (-.26, 0, -.12), (-.40, 0, -.36), .12, .085), .06)
def eye(P): return np.minimum(ell(P, (.50, -.40, -.05), (.205, .30, .20)), ell(P, (.50, .40, -.05), (.205, .30, .20)))
def window(P): return np.maximum(su(ell(P, (-.18, -.5, .06), (.42, .60, .39), -.15), ell(P, (.36, -.5, .30), (.30, .56, .115), -.42), .06), P[1] + .02)
def holes(P, f): return np.sin(f * P[0] + 1.3 * np.sin(.6 * f * P[2])) * np.cos(f * P[1]) + np.sin(f * P[1] + 1.1 * np.sin(.5 * f * P[0])) * np.cos(f * P[2]) + np.sin(f * P[2]) * np.cos(f * P[0])


z = {}
def put(n, v, f): z[n + "_v"], z[n + "_f"] = v, f; print(n, len(v), len(f), v.min(0).round(2), v.max(0).round(2), flush=True)


h = .011; lo = (-.85, -.62, -.78); P = grid(lo, (1.05, .62, .72), h); o = outer(P); c = cavity(P); T = o + .006 * rough(P, 26)
shell = np.maximum(T, -(c - .0)); layer = np.maximum(o + .035, -(c - .030)); bone = ss(shell, layer * 1.0, .004)                      # two hard tables, hollow in between
face = su(cap(P, (.62, 0, .02), (1.0, 0, -.05), .17, .115, .95), cap(P, (.70, 0, -.10), (1.0, 0, -.08), .10, .085), .05); bone = su(bone, np.maximum(face, -(c - .02)), .05)
Q = (P[0], np.abs(P[1]), P[2]); bone = su(bone, cap(Q, (-.14, .37, -.42), (.92, .12, -.17), .022, .022), .03); bone = su(bone, cap(Q, (-.17, .30, -.30), (-.13, .33, -.52), .075, .05), .05)                  # cheek bar, jaw hinge
bone = ss(bone, eye(P), .02); bone = ss(bone, cap(P, (.86, -.3, .05), (.95, -.3, .035), .035, .02), .01); bone = ss(bone, window(P), .008); bone = ss(bone, ell(P, (-.50, 0, -.42), (.13, .11, .10)), .01)
from scipy.ndimage import gaussian_filter; put("skull", *mesh(gaussian_filter(bone, .8), lo, h))
jaw = cap(Q, (-.16, .30, -.58), (.45, .20, -.53), .055, .055); jaw = su(jaw, cap(Q, (.45, .20, -.53), (1.0, .045, -.30), .055, .05), .05); put("jaw", *mesh(jaw, lo, h))
h = .0085; lo = (-.80, -.60, -.70); P = grid(lo, (.80, .60, .66), h); o, c = outer(P), cavity(P); g = holes(P, 58); s = np.maximum(np.maximum(o + .030, -(c - .024)), (np.abs(g) - .62) * .012); s = np.maximum(s, -eye(P)); s = np.maximum(s, -window(P)); s = np.maximum(s, P[1] - .10); put("sponge", *mesh(s, lo, h))
h = .010; lo = (-.62, -.48, -.55); P = grid(lo, (.52, .48, .52), h); b = brain(P); put("brain", *mesh(b, lo, h)); from scipy.ndimage import gaussian_filter as gf; put("fluid", *mesh(np.maximum(gf(b, 5) - .034, cavity(P) + .004), lo, h))
# beak: a straight chisel, ridge on top, two halves
n, m = 150, 72; t = np.linspace(0, 1, n); a = np.linspace(0, 2 * np.pi, m, endpoint=False)
def horn(x0, z0, z1, w0, h0, up, tip):
    X = x0 + (tip - x0) * t; w = w0 * (1 - t) ** .85 + .010; H = h0 * (1 - t) ** .75 + .012; mid = z0 + (z1 - z0) * t; c, s = np.cos(a), np.sin(a); k = np.where(s * up > 0, 1, .22); V = np.stack([np.repeat(X[:, None], m, 1), w[:, None] * np.sign(c) * np.abs(c) ** .9, mid[:, None] + H[:, None] * s * k * (1 + .10 * (np.abs(c) < .25) * (s * up > 0))], 2).reshape(-1, 3); i = np.arange(n - 1)[:, None] * m; j = np.arange(m); q = np.stack([i + j, i + (j + 1) % m, i + m + (j + 1) % m, i + m + j], 2).reshape(-1, 4); f = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]; V = np.r_[V, [[X[0], 0, mid[0]], [X[-1] + .012, 0, mid[-1]]]]; e = (n - 1) * m; f = np.r_[f, np.c_[(j + 1) % m, j, np.full(m, n * m)], np.c_[e + j, e + (j + 1) % m, np.full(m, n * m + 1)]]; return V.astype("f4"), f.astype("i4")
put("beak", *horn(.80, -.075, -.185, .150, .165, 1, 2.35)); put("lower", *horn(.86, -.265, -.200, .115, .085, -1, 2.28))
np.savez_compressed(OUT, **{k: (v.astype("f2") if k.endswith("_v") else v) for k, v in z.items()}); print(os.path.getsize(OUT) // 1024, "KB")
