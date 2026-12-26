"""Real strands for coats and lawns: numpy only, blend.py turns them into Blender curves."""
import numpy as np
import shapes as S

K = 5          # points per strand


def _triangles(m):
    T = [f if f.shape[1] == 3 else np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]] for f in m["f"]]; return np.concatenate(T)


def strands(m, n, length, comb=(-1, 0, -.45), lie=1.5, radius=.0045, color=None, keep=None, curl=0.0, seed=0, clump=.35):
    """n strands spread evenly over a mesh -> points (n*K,3), radii, colours. m['fur'] (per vertex, 0..1) makes them shorter."""
    R = np.random.default_rng(seed); T = _triangles(m); v = m["v"]; a, b, c = v[T[:, 0]], v[T[:, 1]], v[T[:, 2]]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1) + 1e-12; N = N / A[:, None]
    if keep is not None: A = A * keep(N, (a + b + c) / 3, T)
    if A.sum() <= 1e-9: return None
    if np.mean(np.einsum("ij,ij->i", N, (a + b + c) / 3 - v.mean(0))) < 0: N = -N
    VN = np.zeros_like(v); [np.add.at(VN, T[:, i], N * A[:, None]) for i in range(3)]; VN /= np.linalg.norm(VN, axis=1)[:, None] + 1e-12
    i = R.choice(len(T), n, p=A / A.sum()); u = np.sqrt(R.uniform(0, 1, n)); w = R.uniform(0, 1, n); B = np.c_[1 - u, u * (1 - w), u * w]; mix = lambda q: np.einsum("ij,ijk->ik", B, q[T[i]]); P = mix(v); Q = mix(VN); Q /= np.linalg.norm(Q, axis=1)[:, None] + 1e-9
    L = length * R.uniform(.65, 1.2, n) * (np.einsum("ij,ij->i", B, m["fur"][T[i]]) if m.get("fur") is not None else 1); g = np.array(comb, float); t = g - Q * (Q @ g)[:, None]
    wob = np.stack([S.noise(P * 7 / max(1e-3, np.ptp(v[:, 0])) * 2.2, 2, seed + k) for k in range(3)], 1); D = Q * .55 + lie * .55 * t + clump * wob + R.normal(0, .10, (n, 3)); D /= np.linalg.norm(D, axis=1)[:, None]
    s = np.linspace(0, 1, K)[None, :, None]; pts = P[:, None] - Q[:, None] * length * .06 + (Q * .35 + D * .65)[:, None] * L[:, None, None] * s + (D - Q * .4 + np.array((0, 0, -.25)))[:, None] * L[:, None, None] * .45 * s ** 2
    if curl: th = s * 9 + R.uniform(0, 6, n)[:, None, None]; pts = pts + curl * L[:, None, None] * s * np.concatenate([np.cos(th), np.sin(th), 0 * th], 2)
    col = mix(m["col"]) if m.get("col") is not None else np.tile(np.array(color or (.5, .4, .3)), (n, 1)); col = col * .88 + .12 * col.mean(1, keepdims=True) * np.array((1.25, 1.0, .75)); tone = R.uniform(.72, 1.28, n)[:, None] * (1 + .25 * wob[:, :1]); shade = np.linspace(.62, 1.18, K)[None, :, None]
    return pts.reshape(-1, 3), np.repeat(radius * R.uniform(.7, 1.2, n)[:, None], K, 1).ravel() * np.tile(np.linspace(1, .18, K), n), np.clip((col * tone)[:, None] * shade, 0, 1).reshape(-1, 3)


def for_part(o, p, g):
    """The coat that belongs on a part in this genre, or None."""
    m = p.mesh; name = p.name; size = float(np.ptp(m["v"], axis=0).max())
    if p.material in ("vfur", "fur") and not p.pose and not name.startswith("hair") and g.get("fur", True):
        f = getattr(p, "coat", None) or {}; L = f.get("length", .040 * size); n = int(f.get("n", 52000 if p.material == "vfur" else 14000)); import looks_rgb as LR
        return strands(m, n, L, f.get("comb", (-1, 0, -.45)), f.get("lie", 1.5), f.get("radius", .0042 * max(.5, size / 2)), LR.rgb(p.color) if p.color else (.55, .28, .07), None, f.get("curl", 0), 3)
    if g["name"] == "nature" and p.material == "vcol" and m.get("col") is not None and name in ("ground", "back", "front"):
        c = m["col"]; green = (c[:, 1] > c[:, 0] * 1.15) & (c[:, 1] > c[:, 2] * 1.3)
        if green.mean() < .02: return None
        keep = lambda N, C, T: (np.abs(N[:, 2]) > .55) * green[T].all(1); q = strands({**m, "col": c * np.array((1.15, 1.25, .8))}, 46000, .13 if size > 2 else .06 * size, (.25, 0, .6), .3, .0062, None, keep, 0, 5, .55); return q
    return None
