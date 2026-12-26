"""Storyboard compiler: simple, Claude-writable story plan  ->  flyrender world spec.

STORY PLAN (what Claude writes)
{
 "topic": "Why ...?",
 "env": "rain|sunny|night|space|ocean|underwater|indoor|forest|garden|snow|desert|body",
 "objects": [ {"id": "sun", "kind": "icon", "icon": "sun", "x": 160, "y": 290, "size": 160},
              {"id": "drop", "kind": "droplet", "x": 760, "y": 640, "size": 10},
              {"id": "earth", "kind": "planet", "x": 540, "y": 600, "size": 420, "color": [80,150,230]},
              {"id": "bow", "kind": "rainbow", "x": 780, "y": 1180, "size": 600} ],
 "beats": [ {"text": "spoken sentence(s)", "tag": "whispers|excited|curious|gasps|giggles|amazed|softly|playfully|null",
             "focus": "objectId|null", "view": "wide|close|inside",
             "show": ["ids that appear now"], "hide": ["ids that leave now"],
             "effects": [ {"type": "label", "at": "id", "text": "Bends!"},
                          {"type": "arrow", "from": "id", "to": "id", "label": "optional"},
                          {"type": "beam", "from": "id", "to": "id", "color": "white|yellow|rainbow|blue|red"},
                          {"type": "prism", "at": "id"}, {"type": "optics", "at": "dropletId"},
                          {"type": "particles", "at": "id", "kind": "dots|steam|bubbles|sparkles|heat", "flow": "up|down|in|out|right|around"},
                          {"type": "orbit", "at": "centerId", "body": "icon name", "size": 120},
                          {"type": "highlight", "at": "id"}, {"type": "bands", "at": "rainbowId"},
                          {"type": "circle", "at": "rainbowId"},
                          {"type": "quiz", "options": ["idA", "idB"], "answer": 1} ] } ],
 "outro": "You cracked the case! See you tomorrow!"
}
World canvas: x 0..1080, y 0..1300 (ground line y=1150 for rain/sunny/night/ocean/indoor). Objects may be tiny
(size 4..20: a droplet, a cell, an atom) - use view "inside" to fly in - or huge (planets 300..700).
"""
import json, math, sys

ENV = {
    "rain":       dict(sky=[[104, 178, 240], [196, 236, 250]], props=[{"type": "hills"}], rain=True, alt=True),
    "sunny":      dict(sky=[[96, 186, 250], [214, 242, 255]], props=[{"type": "hills"}], alt=True),
    "night":      dict(sky=[[14, 20, 60], [70, 60, 140]], props=[{"type": "stars"}, {"type": "hills", "dark": True}]),
    "space":      dict(sky=[[6, 8, 30], [36, 22, 80]], props=[{"type": "stars"}]),
    "ocean":      dict(sky=[[96, 186, 250], [214, 242, 255]], props=[{"type": "sea"}], alt=True),
    "underwater": dict(sky=[[30, 150, 210], [10, 60, 130]], props=[{"type": "bubbles_bg"}]),
    "indoor":     dict(sky=[[255, 242, 222], [250, 226, 196]], props=[{"type": "floor"}]),
    "forest":     dict(sky=[[110, 190, 245], [214, 242, 255]], props=[{"type": "trees"}, {"type": "hills"}], alt=True),
    "garden":     dict(sky=[[110, 196, 250], [220, 245, 255]], props=[{"type": "soil", "y": 820}], alt=True),
    "snow":       dict(sky=[[150, 190, 235], [232, 242, 255]], props=[{"type": "snowfall"}, {"type": "snow_ground"}]),
    "desert":     dict(sky=[[255, 196, 120], [255, 236, 196]], props=[{"type": "dunes"}], alt=True),
    "body":       dict(sky=[[255, 176, 172], [255, 218, 206]], props=[{"type": "body_bg"}]),
}
import os
WIDE = os.environ.get("NAVI_FORMAT", "") == "wide"
SW, SH = (1920, 880) if WIDE else (1080, 1462)
CX0, CY0, Z0 = (960.0, 700.0, 0.95) if WIDE else (540.0, 731.0, 1.0)   # default "wide" camera
JK = 0.72 if WIDE else 1.0            # Jinny size factor on the shorter wide stage
CANVAS_W = 1920 if WIDE else 1080
TAG_OK = {"whispers", "excited", "curious", "gasps", "giggles", "laughs", "amazed", "softly", "playfully"}


def _clamp(v, a, b):
    return max(a, min(b, v))


def visible_spans(objs, beats):
    """[(from, to), ...] per object for a video without a host. An object may leave and come back, an object an
    effect points at is on screen for that beat, and a beat never hides the last picture."""
    ids, on, seen, shown = list(objs), set(), set(), []
    listed = {x for b in beats for x in b.get("show", [])}
    refs = [{x for x in [b.get("focus")] + [e.get(k) for e in b.get("effects", []) for k in ("at", "from", "to")]
             + [y for e in b.get("effects", []) for k in ("options", "nodes", "path") for y in e.get(k, [])] if x in objs}
            for b in beats]
    on |= {o for o in ids if o not in listed and not any(o in r for r in refs)}   # never mentioned: scenery
    for b, r in zip(beats, refs):
        new = {o for o in b.get("show", []) if o in objs} | (r - seen)
        left = (on - set(b.get("hide", []))) | new
        on = left or on
        seen |= on
        shown.append(on | r)
    if shown and not shown[0]:
        shown[0] = next((v for v in shown if v), set())
    spans = {}
    for o in ids:
        runs = []
        for i, v in enumerate(shown):
            if o in v:
                if runs and runs[-1][1] == i - 1: runs[-1][1] = i
                else: runs.append([i, i])
        spans[o] = runs
    return spans


def frame_all(objs):
    """Camera that fills the stage with these objects (labels and effects need some room around them)."""
    if not objs:
        return CX0, CY0, Z0
    x0 = min(o["x"] - o.get("size", 150) / 2 for o in objs) - 70; x1 = max(o["x"] + o.get("size", 150) / 2 for o in objs) + 70
    y0 = min(o["y"] - o.get("size", 150) / 2 for o in objs) - 130; y1 = max(o["y"] + o.get("size", 150) / 2 for o in objs) + 60
    z = min(SW / (x1 - x0), (SH - 260) / (y1 - y0), 1.9)
    if z < Z0:
        return CX0, CY0, Z0
    return (x0 + x1) / 2, (y0 + y1) / 2 - 60 / z, z      # a little low: the title sits at the top


def spread_labels(props, cam):
    """Labels go on top of everything else, and move up when they would cover an earlier label."""
    z, boxes = cam[2], []
    for p in props:
        if p["type"] != "label":
            continue
        w, h, x, y = (22 * len(p["text"]) + 50) / z, 76 / z, p["x"], p["y"]
        for _ in range(8):
            hit = next((q for q in boxes if abs(q[0] - x) < (q[2] + w) / 2 and abs(q[1] - y) < h), None)
            if not hit: break
            y = hit[1] - h
        p["y"] = y; boxes.append((x, y, w))
    return [p for p in props if p["type"] != "label"] + [p for p in props if p["type"] == "label"]


def compile_story(plan, voice=None, music=None, seconds=50, host="jinny"):
    env = ENV.get(plan.get("env", "sunny"), ENV["sunny"])
    objs = {o["id"]: dict(o) for o in plan.get("objects", [])}
    beats_in = plan["beats"]
    nb = len(beats_in)

    # ---- planets are lit from the nearest sun
    suns = [o for o in objs.values() if o.get("kind") == "sun" or o.get("icon") == "sun"]
    for o in objs.values():
        if o.get("kind") == "planet" and suns:
            s_ = min(suns, key=lambda q: math.hypot(q["x"] - o["x"], q["y"] - o["y"]))
            o["_light"] = [s_["x"] - o["x"], s_["y"] - o["y"]]

    # ---- object visibility
    first = {oid: None for oid in objs}
    last = {oid: nb - 1 for oid in objs}
    for i, b in enumerate(beats_in):
        for oid in b.get("show", []):
            if oid in first and first[oid] is None:
                first[oid] = i
        for oid in b.get("hide", []):
            if oid in last:
                last[oid] = i - 1
        refs = [b.get("focus")] + [e.get(k) for e in b.get("effects", []) for k in ("at", "from", "to")]
        refs += [x for e in b.get("effects", []) for k in ("options", "nodes", "path") for x in e.get(k, [])]
        for oid in refs:
            if oid in first and first[oid] is None:
                first[oid] = i
    for oid in objs:
        if first[oid] is None:
            first[oid] = 0

    solo = host == "none"        # no host to fill the wait: pictures, camera and effects start with the beat
    spans = visible_spans(objs, beats_in) if solo else {o: [[first[o], last[o]]] for o in objs}
    t_obj, t_cam, t_fx = (0.0, 0.2, 0.2) if solo else (0.32, 0.33, 0.36)
    on_screen = [[objs[o] for o in objs if any(a <= i <= z for a, z in spans[o])] for i in range(nb)]

    # draw order: env background bits, objects (big/far first), ground last-ish
    back = [p for p in env["props"] if p["type"] in ("stars", "bubbles_bg", "trees", "body_bg", "snowfall")]
    ground = [p for p in env["props"] if p["type"] in ("hills", "sea", "floor", "soil", "snow_ground", "dunes")]
    G = [dict(p) for p in back]
    if env.get("rain"):
        G.append(dict(type="rain", box=plan.get("rain_box", [CANVAS_W * 0.48, CANVAS_W * 0.98, 360, 1150])))
    obj_props, fg_props = [], []
    for oid, o in objs.items():
        for a, z in spans[oid]:
            p = obj_prop(o)
            p.update({"from": a, "to": z, "animate": True, "in": t_obj, "pop": min(0.06, 4 / max(4, len(beats_in[a]["text"]))) if solo else 0.12,
                      "oid": oid, "kind": o.get("kind", "icon"), "size": o.get("size", 150)})
            if solo and a == 0:      # on screen from the very first frame
                p.update({"in": 0, "animate": False})
            if o.get("kind") == "rainbow":
                p["prog"] = [[t_obj, 0], [0.85, 1]]; p["animate"] = False
            (fg_props if o.get("front") else obj_props).append(p)
    # rainbows/clouds/sun behind ground; people/icons in front
    behind = [p for p in obj_props if p["type"] in ("rainbow", "cloud", "sun", "planet", "orbit")]
    front = [p for p in obj_props if p not in behind]
    G += behind + [dict(p) for p in ground] + front + fg_props

    # ---- camera & Jinny per beat
    out_beats = []
    prev_cam = (CX0, CY0, Z0)
    prev_js = (SW + 270.0, SH * 0.36, JK)
    side = 1
    for i, b in enumerate(beats_in):
        tag = b.get("tag") if b.get("tag") in TAG_OK else None
        view = b.get("view", "wide")
        fo = objs.get(b.get("focus") or "")
        if fo and view == "inside":
            z = _clamp(880.0 / max(1.0, fo["size"]), 0.4, 400)
            cam = (fo["x"] - 80 / z, fo["y"] - 60 / z, z)
        elif fo and view == "close":
            z = _clamp(520.0 / max(1.0, fo["size"]), 0.4, 200)
            cam = (fo["x"], fo["y"] - 40 / z, z)
        elif fo and fo["size"] > 0 and (fo["x"] < -100 or fo["x"] > CANVAS_W + 100 or fo["y"] < -100 or fo["y"] > 1400):
            cam = (fo["x"], fo["y"], 1.0)        # far-away object: pan there at normal zoom
        else:
            cam = tuple(b.get("cam") or (frame_all(on_screen[i]) if solo else (CX0, CY0, Z0)))
        # Jinny target (screen space)
        if tag == "whispers" and not fo:
            js = (SW / 2, SH * 0.52, 2.1 * JK)
        elif fo and view == "inside":
            js = (SW * 0.82, SH * 0.25, 0.46 * JK)
        else:
            if fo:
                fx = (fo["x"] - cam[0]) * cam[2] + SW / 2
                fy = (fo["y"] - cam[1]) * cam[2] + SH / 2
                fr = fo["size"] * cam[2] / 2
                side = -1 if fx > SW / 2 else 1
                jx = fx + side * (fr + 190)
                if not (170 <= jx <= SW - 170):
                    side = -side; jx = fx + side * (fr + 190)
                js = (_clamp(jx, 170, SW - 170), _clamp(fy - 120, SH * 0.25, SH * 0.8), 0.78 * JK)
            else:
                js = (SW / 2 + (420 if WIDE else 180) * side, SH * 0.52, 0.9 * JK)
                side = -side
        if solo:     # arrive in about 0.8 s (speech is near 15 characters a second); a far jump or an all-new scene is a cut
            t_cam = min(0.2, 12 / max(12, len(b["text"])))
            seen = lambda o, c: abs(o["x"] - c[0]) * c[2] < SW * .5 and abs(o["y"] - c[1]) * c[2] < SH * .5
            same = i == 0 or any(o in on_screen[i - 1] and seen(o, prev_cam) and seen(o, cam) for o in on_screen[i])
            if not same or math.hypot(cam[0] - prev_cam[0], cam[1] - prev_cam[1]) * min(cam[2], prev_cam[2]) > SH * 0.8:
                prev_cam = (cam[0], cam[1], cam[2] * 0.94)
        cam_keys = [[0, *prev_cam], [t_cam, *cam], [1, cam[0] + 6 / cam[2], cam[1], cam[2] * 1.02]]
        js_keys = [[0, *prev_js], [0.3, *js], [1, js[0] + 8, js[1] - 6, js[2]]]
        if i == 0:
            cam_keys = [[0, *cam], [1, cam[0], cam[1], cam[2] * 1.02]]
            js_keys = [[0, SW + 270, SH * 0.36, JK], [0.4, *js], [1, js[0], js[1], js[2]]]
        effects = b.get("effects", [])
        props = []
        n = max(1, len(effects))
        for k, e in enumerate(effects):
            t_in = t_fx + k * (0.5 / n)
            props += effect_props(e, objs, t_in, view, fo)
        if solo:
            props = spread_labels(props, cam)
        ob = dict(tag=tag, text=b["text"], cam=cam_keys, jinny=[[0, CX0, CY0, 1.0]], jinny_s=js_keys, props=props)
        if b.get("gesture"):
            ob["gesture"] = b["gesture"]
        if fo:
            fx = (fo["x"] - cam[0]) * cam[2] + SW / 2
            fy = (fo["y"] - cam[1]) * cam[2] + SH / 2
            ob["look"] = [_clamp((fx - js[0]) / 300, -1, 1), _clamp((fy - js[1]) / 300, -1, 1)]
        sfx = []
        if any(e.get("type") in ("bands", "circle", "optics", "prism") for e in effects):
            sfx.append([0.4, "sparkle"])
        if any(e.get("type") == "quiz" for e in effects):
            pass
        ob["sfx"] = sfx
        out_beats.append(ob)
        prev_cam, prev_js = cam, js

    return {"topic": plan.get("topic", ""), "seconds": seconds, "voice": voice, "music": music,
            "env3d": plan.get("env", "sunny") if plan.get("env") in ENV else "sunny", "sky": env["sky"], "alt": env.get("alt", False),
            "outro": plan.get("outro", "You cracked the case! See you tomorrow!"), "global": G, "beats": out_beats}


def obj_prop(o):
    k = o.get("kind", "icon")
    s = o.get("size", 150)
    if k == "droplet":
        return dict(type="droplet", x=o["x"], y=o["y"], r=s / 2)
    if k == "planet":
        return dict(type="planet", x=o["x"], y=o["y"], r=s / 2, col=o.get("color", [80, 150, 230]),
                    shade=o.get("shade", True), light=o.get("_light", [-1, 0]), spin=0.25)
    if k == "rainbow":
        return dict(type="rainbow", x=o["x"], y=o["y"], r=s / 2, band=max(6, s / 30))
    if k == "cloud":
        return dict(type="cloud", x=o["x"], y=o["y"], s=s / 300, dark=o.get("dark", False))
    if k == "sun":
        return dict(type="sun", x=o["x"], y=o["y"], r=s / 2)
    if k == "prism":
        return dict(type="prism", x=o["x"], y=o["y"], s=s / 300, prog=[[0, 0]])
    return dict(type="icon", name=o.get("icon", o.get("id", "sparkles")), x=o["x"], y=o["y"], size=s,
                spin=o.get("spin", 0))


def _edge(a, b):
    """Point on object a's edge toward b."""
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    L = math.hypot(dx, dy) or 1
    r = a["size"] / 2 * 0.95
    return (a["x"] + dx / L * r, a["y"] + dy / L * r)


def effect_props(e, objs, t_in, view, fo):
    from world import droplet_paths, deviation_deg
    typ = e.get("type")
    o = objs.get(e.get("at", ""))
    P = []
    if typ == "label" and o:
        s = o["size"]
        P.append(dict(type="label", x=o["x"] + s * 0.15, y=o["y"] - s * 0.62, text=e.get("text", "")[:28],
                      bg=e.get("bg", [255, 236, 160] if e.get("hot") else [255, 255, 255]), **{"in": t_in}))
    elif typ in ("arrow", "beam") and e.get("from") and e.get("from") == e.get("to") and objs.get(e["from"]):
        o = objs[e["from"]]
        P.append(dict(type="spin", x=o["x"], y=o["y"], r=o["size"] * 0.62, **{"in": t_in}))
        if e.get("label"):
            P.append(dict(type="label", x=o["x"], y=o["y"] - o["size"] * 0.7, text=e["label"][:28], bg=[255, 236, 160], **{"in": t_in}))
    elif typ == "spin" and o:
        P.append(dict(type="spin", x=o["x"], y=o["y"], r=o["size"] * 0.62, **{"in": t_in}))
    elif typ in ("arrow", "beam"):
        a, b = objs.get(e.get("from", "")), objs.get(e.get("to", ""))
        if a and b:
            p0, p1 = _edge(a, b), _edge(b, a)
            prog = [[t_in, 0], [min(0.98, t_in + 0.25), 1]]
            if typ == "arrow":
                P.append(dict(type="dashed", pts=[p0, p1], prog=prog, col=e.get("col", [255, 170, 40])))
            else:
                P.append(dict(type="beam", pts=[p0, p1], prog=prog, col=e.get("color", "white")))
            if e.get("label"):
                P.append(dict(type="label", x=(p0[0] + p1[0]) / 2, y=(p0[1] + p1[1]) / 2 - 50,
                              text=e["label"][:28], bg=[255, 236, 160], **{"in": min(0.95, t_in + 0.2)}))
    elif typ == "prism" and o:
        P.append(dict(type="prism", x=o["x"], y=o["y"], s=o["size"] / 300, prog=[[t_in, 0], [min(0.98, t_in + 0.45), 1]],
                      **{"in": t_in - 0.05}))
    elif typ == "optics" and o:
        R = o["size"] / 2
        paths = droplet_paths(o["x"], o["y"], R, 0.86, exit_len=R * 8, in_len=R * 8)
        s, P1, P2, P3, E = paths[0]
        dev = deviation_deg(paths[0])
        P.append(dict(type="optics", x=o["x"], y=o["y"], r=R, prog=[[t_in, 0], [0.97, 1]], exit=R * 8, inlen=R * 8))
        span = 0.97 - t_in
        P.append(dict(type="label", x=P1[0] - R * 0.32, y=P1[1] - R * 0.26, text="Bends!", **{"in": t_in + span * 0.25}))
        P.append(dict(type="label", x=o["x"], y=o["y"] - R * 0.25, text="Splits!", bg=[255, 236, 160], **{"in": t_in + span * 0.4}))
        P.append(dict(type="label", x=P2[0] + R * 0.3, y=P2[1] - R * 0.18, text="Bounces back!", **{"in": t_in + span * 0.62}))
        P.append(dict(type="angle", x=P3[0], y=P3[1], r=R * 0.28, a0=180 - dev, a1=180, text=f"{round(dev)}°",
                      **{"in": t_in + span * 0.85}))
    elif typ == "particles" and o:
        P.append(dict(type="particles", x=o["x"], y=o["y"], r=o["size"] * 0.7, kind=e.get("kind", "dots"),
                      flow=e.get("flow", "around"), **{"in": t_in}))
    elif typ == "orbit" and o:
        P.append(dict(type="orbit", x=o["x"], y=o["y"], r=o["size"] * 0.9, body=e.get("body", "full moon"),
                      size=e.get("size", o["size"] * 0.25), **{"in": t_in}))
    elif typ == "highlight" and o:
        P.append(dict(type="highlight", x=o["x"], y=o["y"], r=o["size"] * 0.62, **{"in": t_in}))
    elif typ == "bands" and o:
        P.append(dict(type="rainbow", x=o["x"], y=o["y"], r=o["size"] / 2, band=max(6, o["size"] / 30), prog=[[0, 1]],
                      bands=[[t_in, 0], [0.97, 7]], animate=False, **{"in": 0}))
    elif typ == "circle" and o:
        r = o["size"] / 2
        P.append(dict(type="circle_hint", x=o["x"], y=o["y"], r=r + max(6, o["size"] / 30) * 3.5, prog=[[t_in, 0], [t_in + 0.2, 1]]))
        P.append(dict(type="rainbow", x=o["x"], y=o["y"], r=r, band=max(6, o["size"] / 30), a0=0, span=180,
                      prog=[[t_in + 0.2, 0], [min(0.98, t_in + 0.5), 1]], animate=False))
    elif typ == "cycle":
        ns = [objs[x] for x in e.get("nodes", []) if x in objs]
        if len(ns) >= 2:
            P.append(dict(type="cycle", pts=[(q["x"], q["y"]) for q in ns], r=[q["size"] * 0.6 for q in ns],
                          prog=[[t_in, 0], [min(0.98, t_in + 0.5), 1]], label=e.get("label", "")[:22], **{"in": t_in}))
    elif typ == "travel":
        ns = [objs[x] for x in e.get("path", []) if x in objs]
        if len(ns) >= 2:
            P.append(dict(type="travel", pts=[(q["x"], q["y"]) for q in ns], body=e.get("body", "red circle"),
                          size=e.get("size", 100), **{"in": t_in}))
    elif typ == "grow" and o:
        P.append(dict(type="icon", name=e.get("icon", o.get("icon", "seedling")), x=o["x"], y=o["y"] - o["size"] * 0.1,
                      size=e.get("size", o["size"] * 1.3), growk=[[t_in, 0.1], [min(0.98, t_in + 0.45), 1]],
                      animate=False, still=True, **{"in": t_in}))
    elif typ == "pulse" and o and o.get("kind", "icon") == "icon":
        P.append(dict(type="icon", name=o.get("icon", o["id"]), x=o["x"], y=o["y"], size=o["size"], pulse=True,
                      still=True, animate=False, **{"in": t_in}))
    elif typ == "quiz":
        ops = [objs[x] for x in e.get("options", []) if x in objs]
        if len(ops) >= 2:
            mx = sum(q["x"] for q in ops) / len(ops); my = sum(q["y"] for q in ops) / len(ops)
            ans = ops[min(len(ops) - 1, max(0, int(e.get("answer", 0))))]
            P.append(dict(type="quiz", x=mx, y=my - 40, ax=ans["x"] + ans["size"] * 0.35, ay=ans["y"] - ans["size"] * 0.4,
                          reveal=0.82, **{"in": t_in}))
            for q in ops:
                P.append(dict(type="label", x=q["x"], y=q["y"] - q["size"] * 0.7, text="?", bg=[255, 236, 160], **{"in": t_in}))
    return P


if __name__ == "__main__":
    plan = json.load(open(sys.argv[1]))
    spec = compile_story(plan, *(sys.argv[2:4] if len(sys.argv) > 3 else []))
    json.dump(spec, open(sys.argv[-1] if sys.argv[-1].endswith(".spec.json") else "out.spec.json", "w"), indent=1)
    print("compiled", len(spec["beats"]), "beats")
