"""Realistic animals: ready-made models with painted coats and their own movement (assets/animals, licences in CREDITS.json)."""
import json, os
import numpy as np
import shapes as S
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "animals")
ALIAS = {"wolf": "dog", "shepherd": "dog", "german shepherd": "dog", "puppy": "shiba", "leopard": "jaguar", "cheetah": "jaguar", "panther": "jaguar", "macaw": "parrot", "cobra": "snake", "alligator": "crocodile", "lizard": "gecko", "great white": "shark", "great white shark": "shark",
         "sea turtle": "turtle", "tortoise": "turtle", "ray": "manta", "manta ray": "manta", "monarch": "butterfly", "fish": "clownfish", "brown bear": "bear", "red fox": "fox", "humpback whale": "whale", "honeybee": "bee", "snowy owl": "owl", "pecker": "woodpecker"}
ROUGH = {"dolphin": .32, "whale": .30, "shark": .40, "manta": .38, "clownfish": .30, "penguin": .5, "beetle": .3, "bee": .5, "snake": .4, "crocodile": .5, "turtle": .45, "jellyfish": .2, "gecko": .5, "woodpecker": .82}
PERCHERS = {"parrot", "cockatoo", "owl"}
STRIDE = {"elephant": 1.3, "rhino": 2.6, "giraffe": 1.5, "gecko": .9}


def has(kind): k = str(kind).lower().replace("_", " ").strip(); k = ALIAS.get(k, k); return k if os.path.exists(os.path.join(HERE, k + ".npz")) else None


def credit(kind):
    try: return json.load(open(os.path.join(HERE, "CREDITS.json")))[has(kind)]
    except Exception: return None


def credits(plan):
    """The makers' names their licences ask for, one line for the end of the film."""
    c = [credit(o.get("species") or o.get("kind")) for o in plan.get("objects") or [] if isinstance(o, dict)]; u = {(x["title"], x["maker"], x["licence"]) for x in c if x}
    return " · ".join(f"3D model “{a}” by {b}, {l}, adapted" for a, b, l in sorted(u))


def animal(o, s):
    from model import Part
    k = has(o.get("species") or o.get("kind")); z = np.load(os.path.join(HERE, k + ".npz")); V = z["v"].astype("f4") * float(z["q"]); f, uv, m = z["f"], z["uv"].astype("f4"), z["m"]; n = len(V); mode, secs = str(z["mode"]), float(z["secs"]); swing = mode == "always" and secs >= 3
    def at(w):                               # w = turns of the loop so far
        x = (w % 1) * n if not swing else (1 - abs((w % 2) - 1)) * (n - 1); i = int(x) % n; j = (i + 1) % n if not swing else min(i + 1, n - 1); a = x - int(x); return V[i] * (1 - a) + V[j] * a
    v = V[0]; parts = []; pace = float(o.get("pace", 1) or 1)
    for i in range(int(z["tex"])):
        q = m == i
        if not q.any(): continue
        used = np.unique(f[q]); mp = np.full(len(v), -1); mp[used] = np.arange(len(used)); me = S.mesh(v[used], [mp[f[q]]], True, s=np.clip(v[used][:, 2], 0, 1)); me["cuv"] = uv[q].reshape(-1, 2); base = os.path.join(HERE, f"{k}_{i}")
        p = Part("body" if not parts else f"coat{i}", me, "scan", o.get("color")); p.tex = (base + ".jpg", base + "a.png" if os.path.exists(base + "a.png") else None, ROUGH.get(k, .68))
        if n > 1: p.gait = (mode, secs / pace, STRIDE.get(k, 1.4), lambda w, u=used: at(w)[u])
        parts.append(p)
    if k in PERCHERS and o.get("perch") is not False:        # it sits on a branch
        f0 = v[v[:, 0] > -.05]; zf = f0[:, 2].min(); f0 = f0[f0[:, 2] < zf + .07]; b = trunk({"r": .085, "h": 10.0}, 3)[0][0]; q = b.mesh["v"].copy(); w = q[:, 2] - 5; b.mesh["v"] = np.c_[q[:, 0] + f0[:, 0].mean() + .05 * np.sin(w * 1.3), w, q[:, 1] + zf - .085 + .165 + .06 * np.sin(w * .8)]; b.name = "perch"; b.nofit = True; parts.append(b)
    front = v[v[:, 0] > v[:, 0].max() - .28 * np.ptp(v[:, 0])]; top = v[v[:, 2] > v[:, 2].max() - .22 * np.ptp(v[:, 2])]; nose = v[v[:, 0].argmax()]; c = v.mean(0); mid = lambda q: q.mean(0)
    an = {"nose": nose, "beak": nose, "mouth": nose - (0.05, 0, .03), "head": mid(front) * .5 + mid(top) * .5, "throat": mid(front) - (.15, 0, .1), "chest": (v[:, 0].max() * .45, 0, c[2]), "belly": (0, 0, c[2] - .1), "back": (0, 0, v[np.abs(v[:, 0]) < .2][:, 2].max() if (np.abs(v[:, 0]) < .2).any() else c[2]), "tail": v[v[:, 0].argmin()]}
    return parts, {a: tuple(float(x) for x in b) for a, b in an.items()}


def trunk(o, s):
    """A tree trunk with photographed bark (Poly Haven, CC0); radius 0.7, standing on z 0."""
    from model import Part
    from PIL import Image, ImageFilter
    path = os.path.join(os.path.dirname(HERE), "places", "pine_bark_diff_2k.jpg"); R, H = float(o.get("r", .7) or .7), min(24., float(o.get("h", 6) or 6)); A, Z = 760, int(min(2200, 230 * H)); a = np.linspace(0, 2 * np.pi, A + 1); z = np.linspace(0, H, Z); G, Q = np.meshgrid(a, z, indexing="ij"); G, Q = G.ravel(), Q.ravel(); c = np.c_[np.cos(G), np.sin(G)]
    turns = max(1, round(R / .7)); tile = 2 * np.pi * R / turns; u = G / (2 * np.pi) * turns; w = Q / tile
    im = Image.open(path).convert("L").resize((512, 512), Image.LANCZOS).filter(ImageFilter.GaussianBlur(3)); g = np.asarray(im, "f4") / 255; g = (g - g.mean()) / g.std(); Y, X = (1 - w % 1) * 510.99, (u % 1) * 510.99; y, x = Y.astype(int), X.astype(int); a1, a2 = Y - y, X - x; px = (g[y, x] * (1 - a2) + g[y, x + 1] * a2) * (1 - a1) + (g[y + 1, x] * (1 - a2) + g[y + 1, x + 1] * a2) * a1; big = S.noise(np.c_[c * 2.2, Q * .7], 3, s + 1); plates = S.noise(np.c_[c * 9 * R / .7, Q * 2.0], 2, s + 3)
    d = R * (1 + .05 * big) + min(1, R / .3) * (.013 * np.clip(px, -2, 2) + .040 * plates); f = S.grid_faces(A + 1, Z); me = S.mesh(np.c_[c * d[:, None], Q], [f], True); me["cuv"] = np.c_[u, w][f.ravel()]; p = Part("bark", me, "scan"); p.tex = (path, None, .92, .9); return [p], {"front": (0, -R - .05, H / 2), "right": (R, 0, H / 2), "left": (-R, 0, H / 2)}


def skull(o, s):
    """A woodpecker's skull from the side, open over the brain: beak to +x, 3 long, middle of the braincase at the origin. Parts: skull, sponge, brain, fluid, beak, jaw, tongue, hyoid."""
    from model import Part
    z = np.load(os.path.join(HERE, "woodpecker_skull.npz")); g = lambda n, smooth=True: S.mesh(z[n + "_v"].astype("f4"), [z[n + "_f"]], smooth); parts = []
    for n, name, mat, col in (("skull", "skull", "bone", "#e6d6b4"), ("sponge", "sponge", "bone", "#d9a56a"), ("brain", "brain", "flesh", "#e0918c"), ("fluid", "fluid", "clear", "#8fd0f0"), ("jaw", "jaw", "bone", "#dccba6"), ("beak", "beak", "horn", "#2c2a2b"), ("lower", "beak_low", "horn", "#2c2a2b")):
        p = Part(name, g(n), mat, o.get("color") if n == "skull" and o.get("color") else col); p.hidden = n == "fluid" and o.get("fluid") is False; parts.append(p)
    t = [(2.05, 0, -.20), (1.5, 0, -.225), (1.0, 0, -.30), (.62, 0, -.42)]; parts.append(Part("tongue", S.tube(t, .034), "flesh", "#d98a80")); tubes = []
    for q in (-1, 1):
        path = [(.70, .0, -.40), (.45, .07 * q, -.56), (.10, .17 * q, -.72), (-.30, .20 * q, -.74), (-.64, .15 * q, -.50), (-.76, .085 * q, -.10), (-.68, .055 * q, .30), (-.36, .05 * q, .585), (.05, .05 * q, .655), (.42, .05 * q, .52), (.72, .05 * q, .27), (.95, .06 * q, .125)]; tubes.append(S.tube(path, .030))
    me = tubes[0]; m2 = tubes[1]; n0 = len(me["v"]); parts.append(Part("hyoid", S.mesh(np.r_[me["v"], m2["v"]], list(me["f"]) + [np.asarray(f) + n0 for f in m2["f"]], True), "tendon", "#e79a86"))
    return parts, {"tip": (2.36, 0, -.185), "beak": (1.5, -.12, -.1), "brain": (0, -.1, .08), "sponge": (.45, -.05, .40), "top": (0, 0, .66), "back": (-.76, 0, -.1), "eye": (.40, -.4, .02), "hyoid": (-.68, -.06, .3)}
