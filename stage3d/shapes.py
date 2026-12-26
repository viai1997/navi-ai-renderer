"""Numpy geometry for the 3D explainer kit. No Blender in here, so plans can be checked without it.

Every shape returns a dict: v (n,3), f (list of index arrays: quads or triangles), smooth, s (n,) = 0..1 'how far along',
used by the fill animation (height for solids, length for tubes), and sometimes col (n,3) vertex colours.
"""
import math
import numpy as np

TAU = 2 * math.pi


def rot(r):
    """Euler xyz in degrees -> 3x3 (same order as Blender XYZ)."""
    a, b, c = [math.radians(float(x)) for x in r]
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    X = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]); Y = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Z = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
    return Z @ Y @ X


# ------------------------------------------------------------------ smooth random fields
_P = np.random.default_rng(11).permutation(512)
_G = np.random.default_rng(12).normal(size=(512, 3)); _G /= np.linalg.norm(_G, axis=1)[:, None]


def noise(p, octaves=4, seed=0, gain=0.5):
    """Gradient noise, about -1..1, for points (n,3) or (n,2)."""
    p = np.asarray(p, float)
    if p.shape[1] == 2: p = np.c_[p, np.zeros(len(p))]
    out, amp, tot = np.zeros(len(p)), 1.0, 0.0
    p = p + seed * 17.31
    for _ in range(octaves):
        i = np.floor(p).astype(int); f = p - i; u = f * f * f * (f * (f * 6 - 15) + 10); r = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    h = _P[(_P[(_P[(i[:, 0] + dx) & 511] + i[:, 1] + dy) & 511] + i[:, 2] + dz) & 511]
                    g = (_G[h] * (f - (dx, dy, dz))).sum(1)
                    w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                    r = r + g * w
        out += amp * r * 1.7; tot += amp; amp *= gain; p = p * 2.03 + 5.1
    return out / tot


def height_s(v, axis=2):
    z = v[:, axis]; return (z - z.min()) / max(1e-6, z.max() - z.min())


def mesh(v, f, smooth=True, s=None, col=None, sharp=None):
    v = np.asarray(v, float)
    return {"v": v, "f": f, "smooth": smooth, "s": height_s(v) if s is None else np.asarray(s, float), "col": col, "sharp": sharp}


def grid_faces(nu, nv, wrap_u=False, wrap_v=False, flip=False):
    iu = np.arange(nu if wrap_u else nu - 1); iv = np.arange(nv if wrap_v else nv - 1)
    U, V = np.meshgrid(iu, iv, indexing="ij"); U, V = U.ravel(), V.ravel(); U1, V1 = (U + 1) % nu, (V + 1) % nv
    q = np.stack([U * nv + V, U1 * nv + V, U1 * nv + V1, U * nv + V1], 1)
    return q[:, ::-1] if flip else q


# ------------------------------------------------------------------ basic solids
def revolve(profile, seg=72, arc=360.0, smooth=True):
    """profile [(r,z)...] from bottom to top, turned round z. arc < 360 leaves a wedge open and closes it with flat faces."""
    P = np.array(profile, float); P[:, 0] = np.maximum(P[:, 0], 0)
    full = arc >= 359.9; n = seg if full else max(8, int(seg * arc / 360)) + 1
    a = np.arange(n) / seg * TAU if full else np.linspace(0, math.radians(arc), n)
    a = a + (math.radians(270 + (360 - arc) / 2) if not full else 0)
    v = np.stack([np.outer(np.cos(a), P[:, 0]), np.outer(np.sin(a), P[:, 0]), np.tile(P[:, 1], (n, 1))], 2).reshape(-1, 3)
    f = [grid_faces(n, len(P), wrap_u=full)]
    if not full:
        k = len(P)
        for j, flip in ((0, False), (n - 1, True)):
            base = len(v); cap = np.array([[P[i, 0] * math.cos(a[j]), P[i, 0] * math.sin(a[j]), P[i, 1]] for i in range(k)])
            ax = np.c_[np.zeros(k), np.zeros(k), P[:, 1]]; v = np.r_[v, cap, ax]
            q = np.array([[base + i, base + i + 1, base + k + i + 1, base + k + i] for i in range(k - 1)]); f.append(q if flip else q[:, ::-1])
    return mesh(v, f, smooth, sharp=35)


def rounded_box(size, r=0.08, n=5):
    sx, sy, sz = [max(1e-3, abs(float(x))) / 2 for x in size]; r = min(r, sx * .98, sy * .98, sz * .98)
    vs, fs, k = [], [], 0
    m = 2 * n + 2; g = np.r_[np.linspace(-1, 0, n + 1), np.linspace(0, 1, n + 1)]
    for ax in range(3):
        for sg in (-1, 1):
            A, B = np.meshgrid(g, g, indexing="ij"); p = np.zeros((m * m, 3)); p[:, ax] = sg
            p[:, (ax + 1) % 3] = np.tan(A.ravel() * math.pi / 4); p[:, (ax + 2) % 3] = np.tan(B.ravel() * math.pi / 4)
            d = p / np.linalg.norm(p, axis=1)[:, None]
            c = np.zeros_like(p); h = np.array([sx - r, sy - r, sz - r])
            c[:, ax] = sg * h[ax]
            sa = np.r_[-np.ones(n + 1), np.ones(n + 1)]; SA, SB = np.meshgrid(sa, sa, indexing="ij")
            c[:, (ax + 1) % 3] = SA.ravel() * h[(ax + 1) % 3]; c[:, (ax + 2) % 3] = SB.ravel() * h[(ax + 2) % 3]
            vs.append(c + d * r); fs.append(grid_faces(m, m, flip=sg < 0) + k); k += m * m
    return mesh(np.concatenate(vs), fs, True, sharp=40)


def ellipsoid(size, seg=64, rings=40):
    a = np.linspace(-math.pi / 2, math.pi / 2, rings)
    m = revolve(np.c_[np.cos(a), np.sin(a)], seg); m["v"] = m["v"] * (np.array(size, float) / 2); m["sharp"] = None
    return m


def catmull(P, n):
    P = np.array(P, float)
    if len(P) < 3:
        t = np.linspace(0, 1, n)[:, None]; return P[0] * (1 - t) + P[-1] * t
    Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]
    u = np.linspace(0, len(P) - 1 - 1e-9, n); i = u.astype(int); t = (u - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    C = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]          # even spacing along the curve
    w = np.linspace(0, L[-1], n); return np.stack([np.interp(w, L, C[:, k]) for k in range(3)], 1)


def frames(C):
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    n0 = np.cross(T[0], [0, 0, 1.0]);
    if np.linalg.norm(n0) < 1e-3: n0 = np.cross(T[0], [0, 1.0, 0])
    N = [n0 / np.linalg.norm(n0)]
    for t in T[1:]:
        n = N[-1] - t * (N[-1] @ t); N.append(n / (np.linalg.norm(n) + 1e-9))
    N = np.array(N); return T, N, np.cross(T, N)


def tube(path, r=0.05, r2=None, n=None, seg=14, smooth_path=True, closed=False, flat=1.0, rad=None):
    P = np.array(path, float)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    n = n or int(np.clip(L / max(r, .01) * 1.5, 12, 900 if len(P) > 60 else 160))
    C = catmull(P, n) if smooth_path else P; n = len(C)
    T, N, B = frames(C); a = np.arange(seg) / seg * TAU; u = np.linspace(0, 1, n)
    R = rad(u) if rad else r + ((r if r2 is None else r2) - r) * u
    v = C[:, None] + R[:, None, None] * (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None] * flat)
    v = np.r_[v.reshape(-1, 3), C[:1] - T[:1] * R[0] * .35, C[-1:] + T[-1:] * R[-1] * .35]
    f = [grid_faces(n, seg, wrap_v=True)]; b, e = n * seg, n * seg + 1; i = np.arange(seg); j = (i + 1) % seg
    f += [np.stack([j, i, np.full(seg, b)], 1), np.stack([i, j, np.full(seg, e)], 1) + np.array([(n - 1) * seg, (n - 1) * seg, 0])]
    return mesh(v, f, True, s=np.r_[np.repeat(u, seg), 0, 1])


def coil(r0, r1, turns, wire=0.05, height=0.0, seg=10):
    a = np.linspace(0, turns * TAU, int(turns * 56)); u = a / a[-1]; r = r0 + (r1 - r0) * u
    P = np.c_[r * np.cos(a), r * np.sin(a), height * (u - .5)]
    return tube(P, wire, seg=seg, smooth_path=False)


def extrude(outline, depth, bevel=0.03):
    """Flat outline [(x,z)...] given real thickness in y, with a small bevel. Triangulated by ear clipping."""
    P = np.array(outline, float)
    if np.allclose(P[0], P[-1]): P = P[:-1]
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if area < 0: P = P[::-1]
    n = len(P); e = np.roll(P, -1, 0) - P; nn = np.c_[e[:, 1], -e[:, 0]]; nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-9
    m = nn + np.roll(nn, 1, 0); m /= np.maximum((m * nn).sum(1), .35)[:, None]
    b = min(bevel, depth * .45); I = P - m * b; h = depth / 2
    rings = [(I, -h), (P, -h + b), (P, h - b), (I, h)]
    v = np.concatenate([np.c_[r[:, 0], np.full(n, y), r[:, 1]] for r, y in rings]); f = []; i = np.arange(n); j = (i + 1) % n
    for k in range(3): f.append(np.stack([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i], 1))
    T = np.array(earclip(I)); f += [T, T[:, ::-1] + 3 * n]
    return mesh(v, f, True, sharp=30)


def earclip(P):
    idx, out = list(range(len(P))), []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 4000:
        guard += 1; done = False
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(P[a], P[b], P[c]) <= 1e-12: continue
            if any(cr(P[a], P[b], P[q]) >= 0 and cr(P[b], P[c], P[q]) >= 0 and cr(P[c], P[a], P[q]) >= 0 for q in idx if q not in (a, b, c)): continue
            out.append([a, b, c]); idx.pop(k); done = True; break
        if not done: idx.pop(0)
    out.append(idx[:3]); return out


def smooth_outline(P, n=90):
    P = np.array(P, float); Q = np.r_[P[-2:], P, P[:2]]; C = catmull(np.c_[Q, np.zeros(len(Q))], n * 3)
    d0 = np.argmin(np.linalg.norm(C[: n] - np.r_[P[0], 0], axis=1)); d1 = 2 * n + np.argmin(np.linalg.norm(C[2 * n:] - np.r_[P[0], 0], axis=1))
    return C[d0:d1:max(1, (d1 - d0) // n), :2]


# ------------------------------------------------------------------ organic shapes: smooth union on a voxel grid
def blob(parts, res=64, k=0.12, rough=0.0, seed=0):
    """parts: [("ball", centre, radii) | ("rod", a, b, ra, rb)] melted into one smooth surface (surface nets)."""
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for p in parts:
        if p[0] == "ball": c, r = np.array(p[1], float), np.ones(3) * np.array(p[2], float); lo = np.minimum(lo, c - r); hi = np.maximum(hi, c + r)
        else:
            for c, r in ((p[1], p[3]), (p[2], p[4])): lo = np.minimum(lo, np.array(c, float) - r); hi = np.maximum(hi, np.array(c, float) + r)
    h = (hi - lo).max() / res; lo = lo - 3.5 * h; n = np.ceil((hi + 3.5 * h - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]; X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    D = None
    for p in parts:
        if p[0] == "ball":
            r = np.ones(3) * np.array(p[2], float); q = (X - np.array(p[1], float)) / r; l = np.linalg.norm(q, axis=-1)
            d = (l - 1) * np.maximum(l * r.min() / (np.linalg.norm(q / r, axis=-1) * r.min() + 1e-6) * 1.0, 1e-3) if r.min() < r.max() else (l - 1) * r[0]
        else:
            a, b = np.array(p[1], float), np.array(p[2], float); ab = b - a; t = np.clip(((X - a) @ ab) / (ab @ ab + 1e-9), 0, 1)
            d = np.linalg.norm(X - a - t[..., None] * ab, axis=-1) - (p[3] + (p[4] - p[3]) * t)
        if D is None: D = d
        else: w = np.clip(.5 + .5 * (D - d) / k, 0, 1); D = D * (1 - w) + d * w - k * w * (1 - w)
    if rough: D = D + rough * noise(X.reshape(-1, 3) * 3, 3, seed).reshape(D.shape)
    return surface_nets(D, lo, h)


def surface_nets(D, lo, h):
    S = D < 0; c = np.zeros(np.array(D.shape) - 1, int); cs = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    sl = lambda A, o: A[o[0]:A.shape[0] - 1 + o[0], o[1]:A.shape[1] - 1 + o[1], o[2]:A.shape[2] - 1 + o[2]]
    for o in cs: c += sl(S, o)
    M = (c > 0) & (c < 8); ids = -np.ones(M.shape, int); ids[M] = np.arange(M.sum()); cell = np.argwhere(M)
    acc, cnt = np.zeros((len(cell), 3)), np.zeros(len(cell)); val = [sl(D, o)[M] for o in cs]
    for a in range(8):
        for b in range(a + 1, 8):
            df = np.subtract(cs[b], cs[a])
            if np.abs(df).sum() != 1: continue
            va, vb = val[a], val[b]; x = (va < 0) != (vb < 0); t = va[x] / (va[x] - vb[x])
            acc[x] += np.array(cs[a]) + t[:, None] * df; cnt[x] += 1
    v = lo + h * (cell + acc / cnt[:, None]); F = []
    for ax in range(3):
        o = [0, 0, 0]; o[ax] = 1; a = S[: S.shape[0] - o[0], : S.shape[1] - o[1], : S.shape[2] - o[2]]; b = S[o[0]:, o[1]:, o[2]:]
        for flip, E in ((False, a & ~b), (True, ~a & b)):
            e = np.argwhere(E); u, w = (ax + 1) % 3, (ax + 2) % 3; e = e[(e[:, u] > 0) & (e[:, w] > 0)]
            if not len(e): continue
            q = []
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                g = e.copy(); g[:, u] -= du; g[:, w] -= dw; q.append(ids[g[:, 0], g[:, 1], g[:, 2]])
            q = np.stack(q, 1); F.append(q[:, ::-1] if flip else q)
    m = mesh(v, F, True); return m


def lumpy(seed=0, amount=0.28, freq=1.7, res=26):
    """A cauliflower ball for smoke, clouds, bushes and rocks."""
    m = ellipsoid((2, 2, 2), 96, 64); d = m["v"] / np.linalg.norm(m["v"], axis=1)[:, None]
    n = 1 - np.abs(noise(d * freq, 3, seed)) * 1.6; m["v"] = d * (1 - amount + amount * 1.5 * n)[:, None]; return m


# ------------------------------------------------------------------ blocks of ground, cut open
TOPS = {  # low, high, steep colours (linear-ish rgb)
    "grass": ((.075, .17, .04), (.14, .25, .06), (.20, .15, .10)), "rock": ((.13, .115, .11), (.21, .19, .18), (.09, .08, .078)),
    "sand": ((.55, .38, .19), (.72, .53, .30), (.45, .30, .16)), "snow": ((.72, .80, .90), (.92, .95, 1.0), (.35, .38, .44)),
    "soil": ((.13, .075, .04), (.20, .12, .065), (.10, .06, .035)), "ash": ((.07, .065, .068), (.13, .12, .125), (.045, .042, .045)),
    "seabed": ((.05, .10, .15), (.12, .19, .24), (.05, .07, .10)), "mountain": ((.075, .17, .04), (.14, .25, .06), (.12, .10, .092)), "basalt": ((.05, .053, .06), (.095, .10, .11), (.035, .037, .042))}


def feature_height(X, Y, feats, seed=0):
    H = np.zeros_like(X); steep = np.zeros_like(X)
    for i, f in enumerate(feats):
        x, y = f.get("at", (0, 0))[:2]; h, r = float(f.get("h", .5)), max(.05, float(f.get("r", 1))); d = np.hypot(X - x, Y - y); t = f.get("type", "hill")
        if t == "peak":
            ang = np.arctan2(Y - y, X - x); u = np.clip(1 - d / r, 0, 1); rc = float(f.get("crater", .16)) * r
            gul = noise(np.c_[np.cos(ang).ravel() * 3.2, np.sin(ang).ravel() * 3.2, (d / r).ravel() * 1.2], 3, seed + i).reshape(X.shape)
            z = h * u ** float(f.get("steep", 1.45)) * (1 + .16 * gul * np.clip(3 * u, 0, 1) * np.clip((d - rc) / r * 5, 0, 1))
            rim = h * max(0, 1 - rc / r) ** float(f.get("steep", 1.45))
            if rc > 0: z = np.where(d < rc, rim - .35 * rc * (1 - (d / rc) ** 2) * 1.6, z)
        elif t == "hole": z = -h * np.clip(1 - (d / r) ** 2, 0, 1) ** 2
        elif t == "dunes": z = h * (.5 + .5 * np.sin((X * 1.1 + .5 * noise(np.c_[X.ravel(), Y.ravel()] * .6, 2, seed).reshape(X.shape) * 2) * TAU / r)) ** 1.6
        else: z = h * np.exp(-(d / r * 1.7) ** 2)
        H = H + z
    return H


def block(size=(4, 3, 2), layers=(("rock", .5),), top="grass", feats=(), half=None, seed=0, n=130, bump=.035, wobble=.05, below=()):
    """Ground as stacked solids. layers from the TOP down: (colour rgb or name, thickness share). half: 'front'/'back' of y=0.
    Returns [(mesh, rough)] top layer first."""
    w, d, h = size; y0, y1 = (-d / 2, d / 2) if half is None else ((-d / 2, 0) if half == "front" else (0, d / 2))
    ny = max(24, int(n * (y1 - y0) / w)); xs, ys = np.linspace(-w / 2, w / 2, n), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); xy = np.c_[X.ravel(), Y.ravel()]
    F = feature_height(X, Y, feats, seed); surf = F + bump * noise(xy * 2.6, 4, seed + 5).reshape(X.shape)
    tot = sum(max(.01, float(l[1])) for l in layers); z, out, up = 0.0, [], surf
    for k, (c, th) in enumerate(layers):
        z -= h * float(th) / tot; q = 1 - (k + 1) / len(layers)
        lo = np.full_like(X, -h) if k == len(layers) - 1 else z + F * np.clip(q, 0, 1) * .9 + wobble * noise(xy * .9 + 7 * k, 3, seed + 20 + k).reshape(X.shape)
        lo = np.minimum(lo, up - .015)
        out.append(_solid(X, Y, up, lo, c if k or c not in TOPS else top, top if k == 0 else None, seed + k)); up = lo
    return out


def _solid(X, Y, up, lo, c, top, seed):
    nx, ny = X.shape; N = nx * ny; T = np.stack([X, Y, up], 2).reshape(-1, 3); B = np.stack([X, Y, lo], 2).reshape(-1, 3)
    f = [grid_faces(nx, ny), grid_faces(nx, ny, flip=True) + N]; v = [T, B]; col = []
    base = np.array(TOPS[c][1] if isinstance(c, str) and c in TOPS else (c if not isinstance(c, str) else (.3, .25, .2)), float)
    if top:
        gx, gy = np.gradient(up, X[1, 0] - X[0, 0], Y[0, 1] - Y[0, 0]); st = np.clip(np.hypot(gx, gy).ravel() * 1.1 - .35, 0, 1)[:, None]
        nz = (.5 + .5 * noise(T * 2.2, 4, seed + 3))[:, None]; lo_c, hi_c, sc = [np.array(q) for q in TOPS.get(top, TOPS["rock"])]
        if top == "mountain":               # green lowland, bare rock higher up, burnt near the top
            zz = (up.ravel() - np.median(up)) / max(.2, np.ptp(up)); q = np.clip((zz + .10 * (nz[:, 0] - .5) - .02) / .10, 0, 1)[:, None]; b = np.clip((zz - .55) / .4, 0, 1)[:, None]
            col.append((lo_c + (hi_c - lo_c) * nz) * (1 - q) + ((sc * (.7 + .9 * nz)) * (1 - b) + np.array((.035, .028, .027)) * b) * q)
        else: col.append((lo_c + (hi_c - lo_c) * nz) * (1 - st) + sc * st)
    else: col.append(np.tile(base, (N, 1)))
    col.append(np.tile(base * .8, (N, 1))); k = 2 * N; I = np.arange(N).reshape(nx, ny); m = 7
    for e, flip in ((I[:, 0], False), (I[-1, :], False), (I[:, -1], True), (I[0, :], True)):     # sides with a few rows for strata colour
        q = np.linspace(0, 1, m)[None, :, None]; S = (T[e][:, None] * (1 - q) + B[e][:, None] * q).reshape(-1, 3)
        v.append(S); f.append(grid_faces(len(e), m, flip=not flip) + k); k += len(S)
        nz = noise(S * np.array([1.1, 1.1, 7]), 3, seed + 9)[:, None]; sp = noise(S * 9, 2, seed + 4)[:, None]
        col.append(base * np.clip(1 + .32 * nz + .22 * sp, .4, 1.8))
    return mesh(np.concatenate(v), f, True, col=np.concatenate(col), sharp=50)


def slab(path, thick=.35, depth=2.4, slide=0.0, n=120, seed=0, color=(.09, .10, .12), top=(.12, .19, .24), rows=6):
    """A bent plate that slides along its own path [(x,z)...]; its texture moves with it."""
    C = catmull([(p[0], 0, p[1]) for p in path], n); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.c_[-T[:, 2], np.zeros(n), T[:, 0]]
    q = np.linspace(0, 1, rows); ys = np.linspace(-depth / 2, depth / 2, 40); V, F, K, k = [], [], [], 0
    u = L - slide
    lump = lambda uu, yy: .05 * noise(np.c_[uu * 2.2, yy * 2.2], 3, seed) + .10 * np.clip(noise(np.c_[uu * 1.3, yy * 1.3], 1, seed + 1) - .25, 0, 1)
    for face in ("top", "bot", "front", "back"):
        if face in ("top", "bot"):
            A, Y = np.meshgrid(np.arange(n), ys, indexing="ij"); a, y = A.ravel(), Y.ravel()
            P = C[a] + (0 if face == "top" else -thick) * N[a]; uu = u[a]; P = P + (N[a] * lump(uu, y)[:, None] if face == "top" else 0); P[:, 1] = y
            c = np.array(top if face == "top" else color) * np.clip(1 + .8 * noise(np.c_[uu * 3, y * 3], 4, seed + 2), .35, 2)[:, None]
            F.append(grid_faces(n, len(ys), flip=face == "bot") + k)
        else:
            A, Q = np.meshgrid(np.arange(n), q, indexing="ij"); a, r = A.ravel(), Q.ravel(); y = np.full(len(a), -depth / 2 if face == "front" else depth / 2); uu = u[a]
            P = C[a] - (thick * r - (lump(uu, y) * (1 - r)))[:, None] * N[a]; P[:, 1] = y
            g = np.where((r < .28), 1.0, 0)[:, None]; c = (np.array(color) * (1 - g) + np.array(top) * .8 * g) * np.clip(1 + .55 * noise(np.c_[uu * 2.4, r * 2.2], 3, seed + 3), .4, 1.9)[:, None]
            F.append(grid_faces(n, rows, flip=face == "front") + k)
        V.append(P); K.append(np.clip(c, 0, 1)); k += len(P)
    return mesh(np.concatenate(V), F, True, col=np.concatenate(K), sharp=50)
