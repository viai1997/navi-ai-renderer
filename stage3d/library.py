"""Ready-made models, so that a story plan can ask for a cat, a body or a tree instead of building one from balls.
Each maker takes the object from the plan and returns (parts, anchors). Part names can be animated ('body.stomach')."""
import math
import numpy as np
import shapes as S

pi, TAU = math.pi, S.TAU
F = lambda o, k, d: float(o.get(k, d)) if isinstance(o.get(k, d), (int, float)) else d


def tools():
    from model import Part, merge, mat4
    return Part, merge, mat4


def put(m, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    q = dict(m); q["v"] = (m["v"] * scale) @ S.rot(rot).T + np.array(at, float); return q


ball = lambda c, r: ("ball", c, r)
rod = lambda a, b, r, r2=None: ("rod", a, b, r, r2 if r2 is not None else r)


# ------------------------------------------------------------------ sky
def sun(o, s): Part, *_ = tools(); return [Part("sun", S.ellipsoid((2, 2, 2), 96, 64), "sun", o.get("color"))], {}


def moon(o, s):
    Part, *_ = tools(); m = S.ellipsoid((2, 2, 2), 300, 190); d = m["v"] / np.linalg.norm(m["v"], axis=1)[:, None]; R = np.random.default_rng(4); h = .012 * S.noise(d * 5, 4, 2); maria = np.clip(S.noise(d * 1.5, 2, 9) * 2.2, 0, 1)
    for _ in range(70):
        c = R.normal(size=3); c /= np.linalg.norm(c); r = R.uniform(.05, .27) ** 1.25 * 1.1; q = np.arccos(np.clip(d @ c, -1, 1)) / r; h += r * .30 * (np.where(q < 1, q * q - 1, 0) + .55 * np.exp(-((q - 1.05) / .18) ** 2))
    m["v"] = d * (1 + h)[:, None]; m["col"] = np.array((.42, .42, .44)) * (1 - .55 * maria)[:, None] * np.clip(1 + 6 * h, .55, 1.5)[:, None]; return [Part("moon", m, "vcol")], {}


def planet(o, s):
    Part, *_ = tools(); import looks_rgb as LR
    c = np.array(LR.rgb(o.get("color", "tan"))); m = S.ellipsoid((2, 2, 2), 120, 80); v = m["v"]; b = S.noise(np.c_[v[:, 2] * 4.5 + .25 * S.noise(v * 2.2, 3, s), 0 * v[:, 2], 0 * v[:, 2]], 3, s + 1); rough = S.noise(v * 3, 4, s)
    k = b if o.get("bands", o.get("rings", False)) else rough; m["col"] = np.clip(c * (1 + .75 * k)[:, None], 0, 1); p = [Part("globe", m, "vsoft")]
    if o.get("rings"):
        a = np.linspace(0, TAU, 161)[:-1]; r = np.linspace(1.28, 2.25, 60); A, Q = np.meshgrid(a, r, indexing="ij"); v = np.stack([np.cos(A) * Q, np.sin(A) * Q, 0 * Q], 2).reshape(-1, 3); g = .5 + .5 * S.noise(np.c_[Q.ravel() * 9, 0 * v[:, 0], 0 * v[:, 0]], 3, s + 3); gap = (np.abs(Q.ravel() - 1.86) < .035) | (np.abs(Q.ravel() - 1.5) < .012)
        f = S.grid_faces(160, 60, wrap_u=True); f = f[~gap[f].any(1)]; ring = S.mesh(np.r_[v, v - (0, 0, .012)], [f, f[:, ::-1] + len(v)], True, col=np.tile(np.array((.62, .52, .38)) * (.35 + g)[:, None], (2, 1))); p.append(Part("rings", ring, "vcol"))
    return p, {"ring": (1.8, 0, 0)}


def cloud(o, s):
    Part, *_ = tools(); R = np.random.default_rng(s); q = [ball((0, 0, 0), (.62, .45, .42)), ball((-.55, .05, -.08), (.45, .36, .3)), ball((.58, 0, -.06), (.5, .38, .32)), ball((.2, -.05, .28), (.42, .36, .34)), ball((-.25, .05, .22), (.36, .33, .3)), ball((.95, 0, -.16), (.28, .25, .2)), ball((-.95, 0, -.16), (.28, .25, .2))]
    m = S.blob(q, 84, .1); d = m["v"]; n = d / (np.linalg.norm(d, axis=1)[:, None] + .3); m["v"] = d + n * (.055 * (1 - 2 * np.abs(S.noise(d * 3.4, 3, s))))[:, None]
    return [Part("cloud", m, "cloud", "#8d97a6" if o.get("dark") else o.get("color"))], {"bottom": (0, 0, -.35)}


def droplet(o, s):
    Part, *_ = tools(); a = np.linspace(-pi / 2, pi / 2, 50); r = np.cos(a) * np.where(a > 0, (1 - np.sin(np.maximum(a, 0))) ** .42, 1); z = np.where(a > 0, np.sin(a) * 1.45, np.sin(a)); round_ = o.get("round"); return [Part("drop", S.revolve(np.c_[np.cos(a) if round_ else r, np.sin(a) if round_ else z], 72), "water", o.get("color"))], {}


def snowflake(o, s):
    Part, merge, _ = tools(); ms = [S.extrude([(.24 * math.cos(TAU * i / 6), .24 * math.sin(TAU * i / 6)) for i in range(6)], .1, .02)]
    for i in range(6):
        L = [S.rounded_box((.09, .09, 1.0), .03)]; L[0]["v"][:, 2] += .5
        for z, l in ((.42, .3), (.62, .38), (.8, .22)):
            for sg in (-1, 1): L.append(put(S.rounded_box((.065, .075, l), .025), (sg * l * .433, 0, z + l * .25), (0, sg * 60, 0)))
        ms += [put(q, rot=(0, 60 * i, 0)) for q in L]
    return [Part("flake", merge(ms), "ice")], {}


# ------------------------------------------------------------------ plants
def tree(o, s):
    Part, merge, _ = tools(); R = np.random.default_rng(s); q = [rod((0, 0, 0), (.03, 0, 1.0), .15, .09)] + [rod((.02, 0, .7 + .1 * i), (.55 * math.cos(2.4 * i), .55 * math.sin(2.4 * i), 1.25 + .1 * i), .06, .03) for i in range(4)] + [rod((0, 0, .1), (.32 * math.cos(1.6 * i), .32 * math.sin(1.6 * i), -.02), .08, .03) for i in range(4)]
    P = [((0, 0, 1.75), .62)] + [((.52 * math.cos(1.05 * i), .52 * math.sin(1.05 * i), 1.42 + .12 * (i % 2)), .46) for i in range(6)]; L = [put(S.lumpy(s + i, .34, 2.6), c, scale=r) for i, (c, r) in enumerate(P)]
    return [Part("trunk", S.blob(q, 80, .06, .012, s), "bark"), Part("leaves", merge(L), "leaf", o.get("color"))], {"top": (0, 0, 2.3), "roots": (0, 0, 0)}


def leaf(o, s):
    Part, merge, _ = tools(); u = np.linspace(0, 1, 60); w = .52 * np.sin(pi * u ** .8) ** .8 * (1 + .05 * np.sin(u * 40)); X, V = np.meshgrid(np.linspace(-1, 1, 41), u, indexing="ij"); x = X * w; z = V * 2 - 1; y = -.14 * X ** 2 * w - .12 * np.sin(pi * V) + .02 * np.abs(np.sin((V * 2 + np.abs(X) * .7) * 9)); top = np.stack([x, y, z], 2).reshape(-1, 3)
    f = S.grid_faces(41, 60); m = S.mesh(np.r_[top, top + (0, .02, 0)], [f, f[:, ::-1] + len(top)], True); at = lambda a, b: np.array([a * .52 * math.sin(pi * b ** .8) ** .8, -.14 * a * a * .5 - .12 * math.sin(pi * b) - .02, b * 2 - 1])
    ve = [S.tube([(0, .02, -1.45), (0, -.04, -.9), at(0, .3), at(0, .6), at(0, .97)], .035, .008)] + [S.tube([at(0, b), at(sg * .5, b + .12), at(sg * .9, b + .2)], .014, .004) for b in np.arange(.14, .8, .11) for sg in (-1, 1)]
    return [Part("blade", m, "leaf", o.get("color")), Part("veins", merge(ve), "leaf", o.get("vein_color", "#a9cf74"))], {"stem": (0, 0, -1.4)}


def flower(o, s):
    Part, merge, _ = tools(); pet = S.ellipsoid((.34, .07, .62), 32, 24); pet["v"][:, 2] += .42; pet["v"][:, 1] -= .25 * (pet["v"][:, 2]) ** 2 * .5; n = int(np.clip(F(o, "petals", 10), 4, 30)); P = merge([put(pet, rot=(0, 360 * i / n, 0)) for i in range(n)])
    P["v"] = P["v"] @ S.rot((-35, 0, 0)).T + (0, 0, 1.55); c = S.ellipsoid((.42, .2, .42)); c["v"] = c["v"] @ S.rot((-35, 0, 0)).T + (0, -.05, 1.52); st = S.tube([(0, .1, -.6), (.05, .08, .4), (0, .05, 1.5)], .045); lf = merge([put(S.ellipsoid((.6, .26, .05)), (sg * .32, .06, .2 + .25 * (sg > 0)), (0, -28 * sg, 0)) for sg in (-1, 1)])
    return [Part("petals", P, "leaf", o.get("color", "#ff8fb8")), Part("middle", c, "food", "#f2b52b"), Part("stem", merge([st, lf]), "leaf")], {"middle": (0, -.15, 1.55)}


# ------------------------------------------------------------------ animals
QUAD = {  # body length, body height, leg, head size, ear (kind, size), muzzle, tail (length, radius, lift), colour, belly
    "cat": (.62, .30, .42, .27, ("point", .16), .10, (.85, .05, .7), "#d98a45", "#f5e6d0"), "dog": (.70, .33, .52, .28, ("flop", .2), .24, (.5, .06, .5), "#b98552", "#f0dcc0"), "fox": (.62, .28, .44, .25, ("point", .2), .24, (.8, .13, .15), "#d9682a", "#f7eee2"),
    "bear": (.80, .48, .42, .34, ("round", .12), .2, (.1, .07, .2), "#6b4630", "#8a6248"), "polar bear": (.80, .46, .45, .32, ("round", .1), .22, (.1, .07, .2), "#eef0ee", "#ffffff"), "rabbit": (.42, .30, .24, .24, ("long", .5), .08, (.1, .1, .3), "#b9a48c", "#f2ebe0"),
    "mouse": (.36, .22, .14, .19, ("round", .2), .12, (.9, .025, .1), "#9b948c", "#e8dfd6"), "cow": (.95, .45, .55, .32, ("flop", .16), .26, (.6, .035, -.5), "#f2efe8", "#f0c9b8"), "horse": (.90, .40, .80, .28, ("point", .12), .42, (.6, .07, -.5), "#8a5534", "#a06a45"), "elephant": (1.0, .62, .62, .46, ("fan", .5), .2, (.45, .04, -.6), "#8b8f98", "#9aa0a8"),
    "tiger": (.78, .36, .48, .31, ("round", .11), .16, (.8, .055, .3), "#e08a2f", "#fbf2e4"), "lion": (.80, .37, .48, .33, ("round", .11), .18, (.8, .04, .2), "#d6a45a", "#f0dcb4"), "sheep": (.62, .42, .32, .23, ("flop", .13), .16, (.12, .07, .1), "#f3efe6", "#f3efe6"), "wolf": (.72, .33, .54, .28, ("point", .17), .26, (.6, .09, .0), "#7f858d", "#d9dce0")}


def animal(o, s):
    Part, merge, _ = tools(); sp = str(o.get("species", o.get("kind", "cat"))).lower(); L, H, G, hd, (ek, es), mz, (tl, tr, tup), col, bel = QUAD.get(sp, QUAD["dog"]); col = o.get("color") or col; z = G + H * .8; hx, hz = L * .78 + hd * .55, z + H * .55 + hd * .55
    if sp in ("horse",): hx, hz = L * .85 + hd * .4, z + H * .7 + hd * 1.7
    q = [ball((L * .38, 0, z), (L * .42, H * .72, H * .95)), ball((-L * .42, 0, z - .01), (L * .44, H * .78, H * 1.0)), rod((-L * .4, 0, z), (L * .4, 0, z), H * .84), rod((L * .55, 0, z + H * .2), (hx - hd * .25, 0, hz - hd * .2), H * .56, hd * .62), ball((hx, 0, hz), (hd * 1.02, hd * .96, hd * .92)), rod((hx + hd * .5, 0, hz - hd * .28), (hx + hd * .62 + mz, 0, hz - hd * .36), hd * .46, hd * .34)]
    for x in (L * .55, -L * .58):
        for y in (-1, 1): q += [rod((x, y * H * .48, z - H * .2), (x + .02, y * H * .5, .1), H * .30, H * .19), ball((x + .05, y * H * .5, .07), (H * .3, H * .22, .085))]
    if ek != "none":
        for y in (-1, 1):
            if ek == "point": q.append(rod((hx - hd * .1, y * hd * .5, hz + hd * .62), (hx - hd * .12, y * hd * .66, hz + hd * .75 + es), es * .5, .012))
            elif ek == "round": q.append(ball((hx - hd * .12, y * hd * .72, hz + hd * .72), (es * .35, es * .8, es * .8)))
            elif ek == "long": q.append(rod((hx - hd * .2, y * hd * .35, hz + hd * .7), (hx - hd * .55, y * hd * .5, hz + hd * .75 + es), .06, .05))
            elif ek == "fan": q.append(ball((hx - hd * .45, y * hd * 1.25, hz - hd * .05), (.06, es * .62, es * .75)))
            else: q.append(rod((hx - hd * .15, y * hd * .78, hz + hd * .5), (hx - hd * .1, y * hd * 1.05, hz + hd * .5 - es), .07, .045))
    if sp == "elephant": q += [rod((hx + hd * .8, 0, hz - hd * .3), (hx + hd * 1.25, 0, hz - hd * 1.4), .17, .11), rod((hx + hd * 1.25, 0, hz - hd * 1.4), (hx + hd * 1.5, 0, .35), .11, .07)]
    if sp == "lion": q.append(ball((hx - hd * .35, 0, hz - .02), (hd * .7, hd * 1.35, hd * 1.35)))
    m = S.blob(q, 110, .07); v = m["v"]; import looks_rgb as LR
    a, b = np.array(LR.rgb(col)), np.array(LR.rgb(bel)); under = np.clip((z - H * .45 - v[:, 2]) / (H * .5), 0, 1) * (np.abs(v[:, 1]) < H * .5) * (v[:, 2] > G * .85); face = np.clip((v[:, 0] - hx - hd * .55) / (hd * .35), 0, 1); k = np.clip(under + face, 0, 1)[:, None] * .85; c = a * (1 - k) + b * k; n = S.noise(v * 14, 2, 1)[:, None]
    if sp in ("tiger",) or (sp == "cat" and o.get("stripes", True)): st = np.clip((np.sin(v[:, 0] * (30 if sp == "cat" else 24) + 2 * S.noise(v * 3, 2, 3)) - .35) * 3, 0, 1) * (v[:, 2] > z - H * .3) * (1 - k[:, 0]); c = c * (1 - (.72 if sp == "tiger" else .38) * st)[:, None]
    if sp == "cow": c = c * (1 - .9 * np.clip((S.noise(v * 1.7, 2, 8) - .12) * 14, 0, 1))[:, None]
    m["col"] = np.clip(c * (1 + .18 * n), 0, 1); m["fur"] = np.clip(1 - .78 * np.clip((v[:, 0] - hx + hd * .3) / (hd * .9), 0, 1) - .45 * np.clip((G * .8 - v[:, 2]) / (G * .5), 0, 1) - .5 * (v[:, 2] > hz + hd * .75), .12, 1); p = [Part("body", m, "vfur")]
    long = {"sheep": .13, "polar bear": .12, "bear": .12, "wolf": .075, "fox": .065, "lion": .07, "dog": .06, "cat": .06, "rabbit": .07, "mouse": .035, "cow": .03, "horse": .025, "tiger": .05, "elephant": .012}.get(sp, .06)
    if sp == "lion": m["fur"] = np.where(np.linalg.norm((v - (hx - hd * .35, 0, hz - .02)) / (hd * .75, hd * 1.4, hd * 1.4), axis=1) < 1.05, 2.6, m["fur"])
    p[0].coat = dict(length=long, curl=.35 if sp == "sheep" else 0, lie=.5 if sp == "sheep" else 1.5, n=52000 if sp != "elephant" else 5000, radius=.0040 if sp != "sheep" else .0055); ex, ez, er = hx + hd * .74, hz + hd * .20, hd * .21
    p.append(Part("eyes", merge([S.mesh(e["v"] + (ex, y * hd * .46, ez), e["f"]) for y in (-1, 1) for e in [S.ellipsoid((er * 1.1, er * 1.7, er * 2))]]), "screen", "#0a0d12")); p.append(Part("nose", put(S.ellipsoid((hd * .22, hd * .32, hd * .22)), (hx + hd * .92 + mz, 0, hz - hd * .24)), "rubber", "#2a1a1a"))
    base = np.array((-L * .82, 0, z + H * .35)); T = S.tube([base, base + (-tl * .4, 0, tl * tup * .25), base + (-tl * .75, 0, tl * tup * .6), base + (-tl * .85, 0, tl * tup)], tr, tr * .7); p.append(Part("tail", T, "fur", col, at=(0, 0, 0))); p[-1].coat = dict(length=min(.16, max(.03, tr * 1.1)), n=16000, comb=(-1, 0, .3), radius=.0040)
    if sp == "cat" or sp in ("tiger", "lion", "mouse", "rabbit"): p.append(Part("whiskers", merge([S.tube([(hx + hd * .9, y * hd * .25, hz - hd * .3 + dz), (hx + hd * .95, y * hd * 1.15, hz - hd * .28 + dz * 2.4)], .006, .003, seg=6) for y in (-1, 1) for dz in (-.02, .01, .04)]), "paper", "white"))
    return p, {"head": (hx, 0, hz), "throat": (L * .72, 0, z + H * .35), "chest": (L * .4, 0, z), "belly": (0, 0, z - H * .6), "nose": (hx + hd + mz, 0, hz - hd * .25), "tail": tuple(base)}


def bird(o, s):
    Part, merge, _ = tools(); c = o.get("color", "#4f9bd8"); peng = o.get("species") == "penguin"
    if peng: b = S.blob([ball((0, 0, .75), (.36, .36, .62)), ball((.03, 0, 1.38), (.24, .24, .24))], 80, .12); b["col"] = np.where((b["v"][:, 0] > .1)[:, None] & (b["v"][:, 2] < 1.32)[:, None], (.85, .86, .88), (.03, .035, .05)); q = [Part("body", b, "vfur")]; w = [put(S.ellipsoid((.12, .06, .75)), (-.02, y * .37, .8), (y * -14, 0, 0)) for y in (-1, 1)]; q.append(Part("wings", merge(w), "feather", "#11151d")); hx, hz = .03, 1.38
    else: b = S.blob([ball((0, 0, .7), (.5, .3, .32)), ball((.42, 0, 1.02), (.23, .22, .22)), rod((-.35, 0, .72), (-.95, 0, .82), .15, .05)], 80, .1); q = [Part("body", b, "feather", c)]; w = [put(S.ellipsoid((.55, .06, .30)), (-.08, y * .3, .76), (0, 12, 0)) for y in (-1, 1)]; q.append(Part("wings", merge(w), "feather", c)); hx, hz = .42, 1.02
    q += [Part("beak", put(S.revolve([(0, 0), (.08, 0), (.045, .13), (.001, .26)], 24), (hx + .19, 0, hz - .02), (0, 95, 0)), "ceramic", "#f0a030"), Part("eyes", merge([put(S.ellipsoid((.06, .05, .07)), (hx + .14, y * .15, hz + .05)) for y in (-1, 1)]), "screen", "#0a0d12"), Part("legs", merge([S.tube([(.0, y * .11, .45 if not peng else .2), (.02, y * .12, .05), (.17, y * .13, .02)], .025) for y in (-1, 1)]), "ceramic", "#f0a030")]
    return q, {"head": (hx, 0, hz)}


def fish(o, s):
    Part, merge, _ = tools(); c = o.get("color", "#f58a2c"); a = np.linspace(0, 1, 40); r = .42 * np.sin(pi * a ** 1.35) ** .62; b = S.revolve(np.c_[r, a * 1.8 - .9], 60); b["v"] = b["v"][:, [2, 0, 1]] * (1, .5, 1)
    fin = lambda P, d=.03: S.extrude(P, d, .012); t = fin([(-.78, 0), (-1.35, .42), (-1.2, 0), (-1.35, -.42)]); d = fin([(-.35, .33), (.0, .62), (.35, .36)]); an = fin([(-.45, -.28), (-.35, -.55), (.05, -.38)])
    return [Part("body", b, "scale", c), Part("fins", merge([d, an]), "scale", c), Part("tail", t, "scale", c), Part("eyes", merge([put(S.ellipsoid((.11, .05, .11)), (.58, y * .165, .1)) for y in (-1, 1)]), "screen", "#0a0d12")], {"mouth": (.9, 0, 0), "gills": (.35, -.2, 0)}


def octopus(o, s):
    Part, merge, _ = tools(); q = [ball((0, 0, 1.15), (.46, .46, .58)), ball((0, 0, .62), (.4, .4, .3))]; R = np.random.default_rng(s)
    for i in range(8):
        a = TAU * i / 8 + .2; P = [np.array((r * math.cos(a + w), r * math.sin(a + w), z)) for r, w, z in ((.25, 0, .5), (.6, .08, .22), (.95, .25, .1), (1.25, .5, .14), (1.35, .8, .3))]; q += [rod(P[j], P[j + 1], .16 - .034 * j, .126 - .034 * j) for j in range(4)]
    c = o.get("color", "#d5563f"); E = [put(S.ellipsoid((.16, .12, .18)), (x, -.40, .78)) for x in (-.22, .22)]; return [Part("body", S.blob(q, 120, .07), "skin", c), Part("eyes", merge(E), "ceramic", "white"), Part("pupils", merge([put(S.ellipsoid((.11, .05, .05)), (x, -.46, .78)) for x in (-.22, .22)]), "screen", "#0a0d12")], {"head": (0, 0, 1.2), "arm": (1.1, -.6, .15)}


def bee(o, s):
    Part, merge, _ = tools(); b = S.ellipsoid((1.1, .62, .62), 72, 60); b["v"][:, 0] -= .35; x = b["v"][:, 0]; b["col"] = np.where((np.sin(x * 13 + 1.1) > .1)[:, None], (.90, .52, .04), (.025, .02, .018)); th = S.lumpy(3, .12, 4); th["v"] = th["v"] * .33 + (.38, 0, .04); h = S.ellipsoid((.40, .46, .42)); h["v"] += (.78, 0, 0); W = [put(S.ellipsoid((.42, .95, .02)), (.12 - .1 * k, y * .55, .38), (y * 14, 0, y * (12 + 22 * k)), 1 - .25 * k) for y in (-1, 1) for k in (0, 1)]
    L = [S.tube([(.35 - .2 * k, y * .22, -.15), (.4 - .3 * k, y * .48, -.28), (.42 - .34 * k, y * .55, -.55)], .025, .015) for k in range(3) for y in (-1, 1)]; A = [S.tube([(.92, y * .1, .15), (1.08, y * .2, .34), (1.25, y * .26, .32)], .018, .012) for y in (-1, 1)]
    return [Part("body", b, "vsoft"), Part("chest", th, "fur", "#c98a22"), Part("head", h, "rubber", "#1a1512"), Part("wings", merge(W), "glass"), Part("legs", merge(L + A), "rubber", "#15110f"), Part("eyes", merge([put(S.ellipsoid((.16, .12, .24)), (.86, y * .17, .05)) for y in (-1, 1)]), "screen", "#301508")], {"tail": (-.9, 0, 0), "head": (.8, 0, 0)}


# ------------------------------------------------------------------ people and the body
def _figure(arm=18.0):
    a = math.radians(arm); q = [ball((0, 0, 2.62), (.25, .28, .33)), rod((0, 0, 2.35), (0, 0, 2.12), .105, .12), rod((-.30, 0, 2.02), (.30, 0, 2.02), .145), ball((0, 0, 1.75), (.36, .22, .42)), ball((0, 0, 1.28), (.30, .20, .32))]
    for y in (-1, 1):
        e = np.array((y * (.47 + .60 * math.sin(a)), 0, 2.0 - .55 * math.cos(a))); h = e + (y * .5 * math.sin(a * .7), -.06, -.5 * math.cos(a * .7)); q += [rod((y * .40, 0, 2.0), e, .115, .085), rod(e, h, .085, .06), ball(h + (0, 0, -.08), (.07, .05, .11)), rod((y * .16, 0, 1.15), (y * .19, 0, .62), .165, .11), rod((y * .19, 0, .62), (y * .19, .02, .1), .105, .065), rod((y * .19, .04, .06), (y * .20, -.2, .04), .07, .055)]
    return q


def person(o, s):
    Part, merge, _ = tools(); m = S.blob(_figure(F(o, "arms", 22)), 130, .07); import looks_rgb as LR
    skin, top, leg, hair = [np.array(LR.rgb(o.get(k, d))) for k, d in (("skin", "#c98d66"), ("top", "#2f8fd8"), ("trousers", "#26364f"), ("hair", "#2a1b14"))]; v = m["v"]; c = np.tile(skin, (len(v), 1)); c[(v[:, 2] < 2.13) & (v[:, 2] > 1.12) & (np.abs(v[:, 0]) < .62)] = top; c[(v[:, 2] <= 1.12) & (np.abs(v[:, 0]) < .42)] = leg; c[(v[:, 2] < .13) & (np.abs(v[:, 0]) < .42)] = (.75, .75, .78); c[(v[:, 2] > 2.68 - .35 * np.clip(-v[:, 1] * -3, -1, 1)) & (v[:, 2] > 2.45) & ((v[:, 1] > -.1) | (v[:, 2] > 2.82))] = hair; m["col"] = c
    return [Part("body", m, "vsoft"), Part("eyes", merge([put(S.ellipsoid((.05, .04, .07)), (x, -.235, 2.64)) for x in (-.09, .09)]), "screen", "#0a0d12"), Part("smile", S.tube([(-.07, -.245, 2.50), (0, -.262, 2.475), (.07, -.245, 2.50)], .011), "rubber", "#7a2a2a")], {"head": (0, 0, 2.62), "mouth": (0, -.28, 2.49), "belly": (0, -.22, 1.35), "chest": (0, -.24, 1.8), "hand": (.62, -.06, 1.0)}


def organs(o, s):
    """A see-through person, waist up, with the organs that children's questions need."""
    Part, merge, _ = tools(); q = [x for x in _figure(14) if not (x[0] == "rod" and (x[1][2] < 1.2 or x[2][2] < 1.0))]; q = [x for x in q if x[0] == "rod" or x[1][2] > 1.0] + [ball((0, 0, 1.12), (.33, .21, .3))]
    p = [Part("skin", S.blob(q, 120, .08), "glass", o.get("color", "#9fd0ee"))]; g = lambda n, m, c, mat="flesh": p.append(Part(n, m, mat, c))
    lung = lambda y: S.blob([ball((y * .185, 0, 1.92), (.10, .10, .16)), ball((y * .19, .0, 1.72), (.135, .12, .2))], 48, .08, .012, 3)
    g("brain", _brain(), "#e8a0a0"); g("lungs", merge([lung(-1), lung(1)]), "#e88a90"); g("windpipe", merge([S.tube([(0, -.03, 2.42), (0, -.02, 2.2), (0, 0, 2.02)], .034), S.tube([(0, 0, 2.03), (.08, 0, 1.95), (.16, 0, 1.88)], .024, .015), S.tube([(0, 0, 2.03), (-.08, 0, 1.95), (-.16, 0, 1.88)], .024, .015)]), "#f0d9c8", "bone"); g("heart", put(_heart(), (.05, -.10, 1.78), (0, 0, 0), .125), "#c9202c")
    X, Y = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41), indexing="ij"); r = np.hypot(X, Y); k = np.maximum(1, r); dome = np.stack([X / k * .29, Y / k * .17, 1.545 - .11 * np.minimum(1, r) ** 2.2], 2).reshape(-1, 3); f = S.grid_faces(41, 41); g("diaphragm", S.mesh(np.r_[dome, dome - (0, 0, .025)], [f, f[:, ::-1] + len(dome)], True), "#d9503f")
    g("gullet", S.tube([(0, .05, 2.4), (0, .06, 2.0), (.02, .05, 1.6), (.07, 0, 1.47)], .026), "#d98a7a"); g("stomach", S.blob([ball((.13, -.02, 1.42), (.10, .085, .10)), rod((.14, -.02, 1.36), (.03, -.04, 1.24), .085, .05), rod((.03, -.04, 1.24), (-.07, -.03, 1.27), .05, .03)], 56, .06), "#e0705a"); g("liver", S.blob([ball((-.11, -.01, 1.43), (.16, .11, .085)), ball((.02, -.03, 1.46), (.1, .07, .05))], 48, .06), "#8a2f28")
    t = np.linspace(0, 1, 160); W = np.c_[.17 * np.sin(t * 34) * (1 - .15 * t), -.05 + .05 * np.cos(t * 23), 1.17 - .22 * t]; g("intestine", S.tube(W, .030, smooth_path=False), "#e59a86")
    return p, {"mouth": (0, -.28, 2.49), "throat": (0, -.03, 2.3), "stomach": (.09, -.14, 1.36), "lungs": (0, -.12, 1.8), "path": [(0, -.28, 2.49), (0, -.05, 2.4), (0, .02, 2.0), (.02, .0, 1.6), (.12, -.05, 1.42)]}


def _brain():
    m = S.ellipsoid((.36, .42, .32), 110, 76); d = m["v"] / np.linalg.norm(m["v"], axis=1)[:, None]; fold = np.abs(S.noise(d * 4.2 + .5 * S.noise(d * 3, 2, 5)[:, None], 2, 7)); m["v"] = m["v"] * (1 - .16 * np.exp(-(fold / .10) ** 2) - .14 * np.exp(-(d[:, 0] / .05) ** 2) * (d[:, 2] > -.3))[:, None] + (0, .01, 2.71); return m


def brain(o, s): Part, *_ = tools(); m = _brain(); m["v"] = (m["v"] - (0, .01, 2.71)) * 4.4; st = S.tube([(0, .1, -.45), (0, .16, -.8), (0, .16, -1.2)], .2, .13); return [Part("brain", m, "flesh", o.get("color", "#e8a0a0")), Part("stem", st, "flesh", "#e0b090")], {}


def _heart(): return S.blob([ball((-.38, 0, .28), (.55, .5, .5)), ball((.38, 0, .28), (.55, .5, .5)), rod((0, 0, .1), (.12, -.05, -.85), .66, .16)], 72, .16)


def _on(m, P, lift=.0):
    """Directions from the middle of a mesh -> points on its surface."""
    c = np.array((.03, 0, -.12)); d = m["v"] - c; r = np.linalg.norm(d, axis=1); u = d / r[:, None]; out = []
    for q in S.catmull([np.array(x, float) for x in P], 46): q = q / np.linalg.norm(q); k = np.argsort(-(u @ q))[:6]; w = np.exp((u[k] @ q - 1) * 900) + 1e-9; out.append(c + q * ((r[k] * w).sum() / w.sum() + lift))
    out = np.array(out); return np.r_[out[:1], (out[:-2] + out[1:-1] + out[2:]) / 3, out[-1:]]


def heart(o, s):
    """The heart as in an atlas: tilted chambers, great vessels with open ends, branching arteries on the surface."""
    Part, merge, _ = tools(); m = S.blob([ball((.24, .02, -.02), (.60, .54, .70)), ball((-.24, -.12, .06), (.56, .46, .60)), rod((.12, -.02, -.10), (.44, -.10, -.98), .58, .17), ball((-.56, .10, .52), (.34, .36, .38)), ball((.56, .14, .52), (.32, .34, .30))], 104, .13, .012, 4)
    pipe = lambda P, r, r2=None: S.tube(P, r, r2 or r, seg=30); hole = lambda P, r: put(S.revolve([(0, 0), (r * .78, 0), (r * .78, .004), (0, .004)], 30), P)
    ao = [(.02, .02, .45), (-.08, .02, .95), (.06, .06, 1.30), (.42, .16, 1.32), (.62, .30, 1.02), (.64, .36, .60)]; aorta = [pipe(ao, .165)] + [pipe([(x, y, 1.30), (x + dx, y, 1.52), (x + dx * 1.3, y, 1.72)], .058) for x, y, dx in ((.02, .06, -.06), (.18, .09, .0), (.34, .13, .06))]
    pul = [pipe([(-.14, -.34, .30), (-.08, -.30, .72), (.10, -.10, .98), (.52, .04, .98)], .165, .125), pipe([(.10, -.10, .97), (-.25, .12, .98), (-.62, .20, .94)], .12, .10)]; cava = [pipe([(-.52, .10, .62), (-.52, .10, 1.05), (-.50, .08, 1.52)], .135), pipe([(-.50, .20, .25), (-.52, .26, -.30), (-.52, .28, -.62)], .12)]
    A = [[(-.35, -.60, .70), (.02, -.95, .10), (.25, -.85, -.55), (.42, -.45, -1.0)], [(.02, -.95, .10), (.45, -.80, -.12), (.75, -.45, -.45)], [(.12, -.92, -.20), (.55, -.70, -.55), (.60, -.35, -.90)], [(-.35, -.60, .70), (-.75, -.70, .22), (-.80, -.45, -.25), (-.45, -.40, -.75)], [(-.72, -.70, .18), (-.35, -.90, -.20), (-.05, -.70, -.70)], [(.05, -.95, .02), (-.22, -.97, -.18), (-.18, -.85, -.55)]]
    red = [S.tube(_on(m, q, .008), .030 if i in (0, 3) else .019, .008, seg=12) for i, q in enumerate(A)]; blue = [S.tube(_on(m, [np.array(x) + (.07, 0, .05) for x in A[0]], .004), .020, .007, seg=12), S.tube(_on(m, [np.array(x) + (.05, 0, .07) for x in A[3]], .004), .018, .007, seg=12)]
    return [Part("heart", m, "flesh", o.get("color", "#a81f28")), Part("aorta", merge(aorta), "flesh", "#cf3a3e"), Part("lung artery", merge(pul), "flesh", "#4c63b4"), Part("vein", merge(cava), "flesh", "#3a4f9e"), Part("arteries", merge(red), "flesh", "#e0474a"), Part("heart veins", merge(blue), "flesh", "#4a5fb8")], {"top": (0, 0, 1.3), "aorta": (.05, .02, 1.25), "left": (.45, -.3, -.2), "right": (-.45, -.3, 0)}


def eye(o, s):
    Part, merge, _ = tools(); a = np.linspace(-pi / 2, pi / 2, 50); b = S.ellipsoid((2, 2, 2), 360, 240); d = b["v"]; t = np.arccos(np.clip(-d[:, 1], -1, 1)); import looks_rgb as LR
    ic = np.array(LR.rgb(o.get("color", "#3f86c9"))); an = np.arctan2(d[:, 0], d[:, 2]); iris = (t < .46)[:, None]; pup = (t < .19)[:, None]; fib = (.75 + .5 * S.noise(np.c_[an * 9, t * 3, 0 * t], 2, 1))[:, None]; b["v"] = d * np.where(t < .46, .985, 1)[:, None]; b["col"] = np.where(pup, .004, np.where(iris, ic * fib * (1 - .5 * (t > .40)[:, None]), np.array((.86, .84, .82)) - np.array((0, .25, .25)) * np.clip(S.noise(d * 7, 3, 3) - .25, 0, 1)[:, None]))
    c = S.ellipsoid((1.04, .5, 1.04)); c["v"] += (0, -.86, 0); return [Part("ball", b, "vsoft"), Part("lens", c, "glass", "#dff3ff"), Part("nerve", S.tube([(0, .9, 0), (.1, 1.4, 0), (.2, 1.9, -.1)], .17), "flesh", "#e8b89a")], {"pupil": (0, -1.05, 0), "back": (0, .9, 0)}


def skin(o, s):
    """A cube of skin, cut open: hairs, their roots, the tiny muscles, a sweat gland and blood vessels.
    {"type":"set","id":..,"to":1} gives it goosebumps: muscles shorten, hairs stand up, bumps rise."""
    Part, merge, _ = tools(); lay = [((.72, .42, .29), .24), ((.80, .50, .40), 1.05), ((.86, .62, .22), .85)]; from model import _join
    ms = S.block((3.4, 1.6, 2.0), lay, "sand", (), None, s, n=110, bump=.03, wobble=.10); ms[0]["col"] = np.tile(np.array((.72, .43, .30)), (len(ms[0]["v"]), 1)) * (1 + .15 * S.noise(ms[0]["v"] * 5, 3, 2))[:, None]; p = [Part("block", _join(ms), "vcol")]
    xs = (-1.15, -.05, 1.05); H, B, M = [], [], []
    for i, x in enumerate(xs):
        y = -.80; p.append(Part(f"hair{i+1}", S.tube([(0, 0, -.12), (.05, 0, .1), (.17, 0, .45), (.40, 0, .98)], .055, .012), "fur", "#3a2417", at=(x + .08, y, .0), pose=lambda a: ((0, 0, .10 * a), (0, -26 * a, 0), (1, 1, 1)))); B.append(S.blob([ball((x, y, -1.0), (.13, .11, .13)), rod((x, y, -.95), (x + .1, y, -.05), .10, .085)], 40, .05)); M.append(S.tube([(x + .06, y - .02, -.82), (x + .3, y - .03, -.45), (x + .62, y - .02, -.10)], .055, .045))
    p += [Part("roots", merge(B), "flesh", "#d99a86"), Part("muscles", merge(M), "flesh", "#c2342f", pose=lambda a: ((-.05 * a, -.02 * a, .02 * a), (0, 0, 0), (1, 1 + .5 * a, 1 - .16 * a)))]; t = np.linspace(0, 1, 120); gx = -.62
    p.append(Part("sweat gland", merge([S.tube([(gx, -.82, .02), (gx + .03, -.82, -.4), (gx - .02, -.82, -.95)], .03), S.tube(np.c_[gx + .13 * np.cos(t * 26), -.80 + .05 * np.sin(t * 26), -1.12 + .16 * np.sin(t * 9)], .032, smooth_path=False)]), "jelly", "#7cc4ee")); p.append(Part("blood vessels", merge([S.tube([(-1.7, -.8, -1.45), (-.6, -.82, -1.35), (.5, -.82, -1.5), (1.7, -.8, -1.38)], .05)]), "flesh", "#c02030")); p.append(Part("bumps", merge([put(S.ellipsoid((.70, .62, .30)), (x + .10, -.44, 0)) for x in xs]), "vsoft", None, at=(0, 0, -.05), pose=lambda a: ((0, 0, .06 * a), (0, 0, 0), (1, 1, 1 + .3 * a)))); q = p[-1].mesh; q["col"] = np.tile(np.array((.72, .43, .30)), (len(q["v"]), 1)) * (1 + .15 * S.noise(q["v"] * 5, 3, 2))[:, None]
    return p, {"surface": (0, -.5, .05), "muscle": (.25, -.85, -.45), "sweat": (gx, -.85, .05)}


def cell(o, s):
    Part, merge, _ = tools(); R = np.random.default_rng(s); q = S.ellipsoid((2, 2, 1.7), 90, 60); q["v"] *= (1 + .04 * S.noise(q["v"] * 1.6, 2, s))[:, None]; n = S.ellipsoid((.75, .75, .7)); n["v"] += (.1, 0, .05); mi = []
    for i in range(7): a = R.normal(size=3); a = a / np.linalg.norm(a) * .66 * (1, 1, .75); mi.append(put(S.ellipsoid((.32, .15, .15)), a, R.uniform(0, 180, 3)))
    return [Part("membrane", q, "jelly", o.get("color", "#8ed6e8")), Part("nucleus", n, "flesh", "#8e5bd9"), Part("mitochondria", merge(mi), "flesh", "#f08a3c")], {}


def water_molecule(o, s): Part, merge, _ = tools(); return [Part("oxygen", S.ellipsoid((1, 1, 1)), "ceramic", "#e0393e"), Part("hydrogen", merge([put(S.ellipsoid((.62, .62, .62)), (x * .52, 0, .42)) for x in (-1, 1)]), "ceramic", "#f2f4f8")], {}


# ------------------------------------------------------------------ things
def magnet(o, s):
    Part, *_ = tools()
    if o.get("shape") == "horseshoe":
        a = np.linspace(0, pi, 30); P = np.c_[.6 * np.cos(a), 0 * a, .6 * np.sin(a)]; m = S.tube(np.r_[[(.6, 0, -.7)], P, [(-.6, 0, -.7)]], .2, seg=20); return [Part("arch", m, "plastic", "#d8343c"), Part("tips", tools()[1]([put(S.revolve([(0, 0), (.21, 0), (.21, .32), (0, .32)], 40), (x, 0, -.95)) for x in (-.6, .6)]), "steel")], {"tip": (0, 0, -1)}
    return [Part("north", put(S.rounded_box((.5, .5, 1), .05), (0, 0, .5)), "plastic", "#e0393e"), Part("south", put(S.rounded_box((.5, .5, 1), .05), (0, 0, -.5)), "plastic", "#2f6fd6")], {"n": (0, 0, 1), "s": (0, 0, -1)}


def bulb(o, s):
    Part, merge, _ = tools(); a = np.linspace(-pi / 2 + .75, pi / 2, 40); P = [(.24, -.95), (.25, -.75)] + [(.62 * math.cos(x), .62 * math.sin(x)) for x in a]; g = S.revolve(S.catmull([(r, 0, z) for r, z in P], 60)[:, [0, 2]], 80); th = np.linspace(0, 1, 200); sc = S.tube(np.c_[.235 * np.cos(th * 31), .235 * np.sin(th * 31), -1.32 + .36 * th], .035, smooth_path=False); t = np.linspace(-1, 1, 90)
    return [Part("glass", g, "glass"), Part("filament", S.tube(np.c_[.2 * t, .035 * np.cos(t * 40), .12 + .035 * np.sin(t * 40) - .1 * t * t], .012, smooth_path=False), "steel", "#e8b070"), Part("wires", merge([S.tube([(x * .06, 0, -.9), (x * .09, 0, -.3), (x * .2, 0, .02)], .014) for x in (-1, 1)]), "steel"), Part("base", merge([S.revolve([(0, -1.45), (.1, -1.45), (.23, -1.33), (.23, -.92), (0, -.92)], 60), sc]), "steel")], {"filament": (0, 0, .1)}


def battery(o, s): Part, *_ = tools(); return [Part("case", S.revolve([(0, -.9), (.36, -.9), (.38, -.86), (.38, .45), (0, .45)], 72), "plastic", o.get("color", "#1f7a4d")), Part("top", S.revolve([(0, .45), (.38, .45), (.38, .84), (.35, .88), (.14, .88), (.13, 1.0), (0, 1.0)], 72), "copper"), Part("level", S.revolve([(.385, -.8), (.386, .38)], 72), "glow", "#23d5b5", fill=1.0, hidden=True)], {"plus": (0, 0, 1), "minus": (0, 0, -.9)}


def house(o, s):
    Part, merge, _ = tools(); w = put(S.rounded_box((1.7, 1.4, 1.1), .03), (0, 0, .55)); r = S.extrude([(-1.05, 1.05), (1.05, 1.05), (0, 1.85)], 1.7, .03); win = [put(S.rounded_box((.34, .05, .36), .02), (x, -.71, .62)) for x in (-.52, .52)]
    return [Part("walls", w, "paper", o.get("color", "#ecdcc0")), Part("roof", r, "fabric", "#b5482f"), Part("door", put(S.rounded_box((.32, .06, .62), .02), (0, -.71, .32)), "wood"), Part("windows", merge(win), "screen", "#7fc4ea"), Part("chimney", put(S.rounded_box((.22, .22, .6), .02), (.55, .2, 1.65)), "rock", "#9a5a48")], {"chimney": (.55, .2, 1.95), "door": (0, -.8, .3)}


def ocean(o, s):
    """A block of sea with moving waves. Animate with {"type":"set","id":..,"to":wave height}."""
    Part, *_ = tools(); w, d, h = [float(x) for x in (o.get("size") or (4.4, 2.4, 1.6))][:3]; n, k = 120, 40; X, Y = np.meshgrid(np.linspace(-w / 2, w / 2, n), np.linspace(-d / 2, d / 2, k), indexing="ij"); L = F(o, "wavelength", 1.5); amp = F(o, "waves", .16)
    def build(t, a):
        ph = lambda x, y: TAU * (x / L - .45 * t); z = a * (np.sin(ph(X, Y)) + .22 * np.sin(2 * ph(X, Y) + .6)) + .16 * a * np.sin(3.1 * Y + 2.3 * t + X) + .025 * S.noise(np.c_[(X - .5 * t).ravel() * 2.4, Y.ravel() * 2.4, np.full(X.size, .5 * t)], 2, 3).reshape(X.shape); x = X - a * .55 * np.cos(ph(X, Y))
        ms = S._solid(np.clip(x, -w / 2, w / 2), Y, z, np.full_like(X, -h), (.012, .10, .24), None, 1); v = ms["v"]; q = np.clip((v[:, 2] + h) / (h + a), 0, 1)[:, None]; foam = np.clip((v[:, 2] / max(a, .02) - .72) * 3, 0, 1)[:, None] * (a > .05); ms["col"] = (np.array((.006, .035, .10)) * (1 - q) + np.array((.02, .24, .42)) * q) * (1 - foam) + np.array((.75, .86, .92)) * foam; return ms
    return [Part("sea", build(0, amp), "sea", dynamic=("level", build, amp))], {"surface": (0, -d / 2, 0)}


LIB = {"sun": sun, "moon": moon, "planet": planet, "cloud": cloud, "droplet": droplet, "raindrop": droplet, "snowflake": snowflake, "tree": tree, "leaf": leaf, "flower": flower, "animal": animal, "bird": bird, "fish": fish, "octopus": octopus, "bee": bee,
       "person": person, "body": organs, "brain": brain, "heart": heart, "eye": eye, "skin": skin, "cell": cell, "molecule": water_molecule, "magnet": magnet, "bulb": bulb, "battery": battery, "house": house, "ocean": ocean, **{k: animal for k in QUAD}}
LIB["penguin"] = lambda o, s: bird({**o, "species": "penguin"}, s)
