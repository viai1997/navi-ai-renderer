"""Reads the story plan that the language model wrote, repairs what can be repaired and says whether it is good enough to film.
python check.py plan.json words.json   -> report, exit code 1 when the day should fall back to the 2D look"""
import difflib, json, math, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
WORD = re.compile(r"[A-Za-z0-9'’]+")
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())


class Unusable(Exception): pass


def read(text):
    """The JSON object in a reply, with code fences, comments, trailing commas or a cut-off end forgiven."""
    if isinstance(text, dict): return text
    t = re.sub(r"```(?:json)?", "", str(text)).strip(); a = t.find("{")
    if a < 0: raise Unusable("no JSON object in the story plan")
    t = t[a:]
    for q in (t, t[: t.rfind("}") + 1], re.sub(r",\s*([}\]])", r"\1", re.sub(r"(?m)^\s*//.*$", "", t[: t.rfind("}") + 1]))):
        try: return json.loads(q)
        except Exception: pass
    for cut in [m.end() for m in re.finditer(r"\}", t)][::-1][:400]:       # cut off in the middle: close what is open
        q = t[:cut]; st = []; ins = False; esc = False
        for ch in q:
            if ins: esc = (ch == "\\" and not esc); ins = not (ch == '"' and not esc) if ch == '"' else ins; continue
            if ch == '"': ins = True
            elif ch in "{[": st.append("}" if ch == "{" else "]")
            elif ch in "}]" and st: st.pop()
        try: return json.loads(q + "".join(reversed(st)))
        except Exception: continue
    raise Unusable("the story plan is not valid JSON")


def match_script(plan, script, notes):
    """Every spoken word must belong to exactly one beat, in order: captions and timing hang on it."""
    toks = re.sub(r"\[\w+\]", " ", script).split(); toks = [x for x in toks if WORD.search(x)] and toks
    beats = [b for b in plan.get("beats", []) if isinstance(b, dict) and WORD.search(str(b.get("text", "")))]
    if len(beats) < 3: raise Unusable("fewer than 3 usable beats")
    A = [norm(x) for x in toks]; B, own = [], []
    for i, b in enumerate(beats):
        for x in re.sub(r"\[\w+\]", " ", str(b["text"])).split(): B.append(norm(x)); own.append(i)
    if A != B:
        sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
        if sm.ratio() < .8: raise Unusable(f"beats do not follow the script (match {sm.ratio():.0%})")
        who = [None] * len(A)
        for i, j, n in sm.get_matching_blocks():
            for k in range(n): who[i + k] = own[j + k]
        cur = 0
        for i in range(len(A)): cur = max(cur, who[i]) if who[i] is not None else cur; who[i] = cur
        notes.append(f"beat texts differed from the script and were lined up again ({sm.ratio():.0%})")
    else: who = own
    out = []
    for i, b in enumerate(beats):
        t = " ".join(x for x, w in zip(toks, who) if w == i)
        if WORD.search(t): b["text"] = t; out.append(b)
        elif out:                                 # a beat that lost its words hands its actions to the one before
            out[-1].setdefault("do", []).extend(b.get("do") or [])
    plan["beats"] = out; return plan


def tidy(plan, notes):
    """Names that point nowhere, wrong types, and stages that would be empty."""
    from plan import vec
    ob = [o for o in plan.get("objects", []) if isinstance(o, dict)]; ids = {}
    for o in ob:
        o["id"] = re.sub(r"[^A-Za-z0-9_\-]", "_", str(o.get("id") or f"obj{len(ids)}")); ids.setdefault(o["id"], o)
    plan["objects"] = list(ids.values())[:40]
    if not ids: raise Unusable("no objects")
    low = {k.lower(): k for k in ids}; name = lambda x: (lambda a: low.get(a[0].lower(), a[0]) + ("." + a[1] if len(a) > 1 else ""))(str(x).split(".", 1))
    lst = lambda v: [] if v is None else [name(x) for x in (v if isinstance(v, list) else [v]) if isinstance(x, (str, int))]
    for i, b in enumerate(plan["beats"]):
        for k in ("show", "hide"): b[k] = lst(b.get(k))
        c = b.get("camera"); c = {"on": c} if isinstance(c, (str, list)) else c if isinstance(c, dict) else {}; c["on"] = [x for x in lst(c.get("on")) if x.split(".")[0] in ids]; b["camera"] = c
        d = b.get("do"); b["do"] = [a for a in (d if isinstance(d, list) else [d]) if isinstance(a, dict)][:14]
        for a in b["do"]:
            if "id" in a: a["id"] = lst(a["id"])
            if "type" not in a and "do" in a: a["type"] = a["do"]
        b["keys"] = [str(x) for x in (b.get("keys") if isinstance(b.get("keys"), list) else [])]
    return plan


def corners(m, i, frac):
    """Where the things in focus land on the screen (0..1), and whether the camera sits inside something."""
    from plan import FOV, CY, look
    b = m.beats[i]; t = b["t0"] + frac * (b["t1"] - b["t0"]); c, d, az, el = m.cam.at(t); f, r, u = look(az, el); eye = c + f * d; hv = math.tan(FOV / 2); out, inside = {}, []
    for o in m.objs.values():
        if float(m.ch.get(o.id, "vis", 0.0, t)) < .5: continue
        ps = [p for p in o.parts if float(m.ch.get(f"{o.id}.{p.name}", "vis", 0.0 if p.hidden else 1.0, t)) > .5 and not p.nofit]
        if not ps: continue
        q = m.box(ps, o, t); lo, hi = q.min(0), q.max(0)
        if np.all(eye > lo - .05) and np.all(eye < hi + .05): inside.append(o.id)
        z = np.maximum((eye - q) @ f, .05); out[o.id] = (.5 + (q - eye) @ r / z / hv / (9 / 16) / 2, CY - (q - eye) @ u / z / hv / 2)
    return out, inside


def inspect(m):
    """Problems a viewer would notice, as (beat, kind, detail)."""
    P = []
    for i, b in enumerate(m.beats):
        on = [str(x).split(".")[0] for x in ((b.get("camera") or {}).get("on") or [])]
        scr, inside = corners(m, i, .7)
        if not scr: P.append((i, "empty", "nothing on stage")); continue
        if inside: P.append((i, "inside", ",".join(inside)))
        see = [k for k, (x, y) in scr.items() if x.max() > .05 and x.min() < .95 and y.max() > .1 and y.min() < .9]
        if not see: P.append((i, "out of frame", ",".join(scr))); continue
        q = [scr[k] for k in on if k in scr]
        if q:                                       # everything in focus together
            w = np.clip(max(x.max() for x, y in q), 0, 1) - np.clip(min(x.min() for x, y in q), 0, 1); h = np.clip(max(y.max() for x, y in q), 0, 1) - np.clip(min(y.min() for x, y in q), 0, 1)
            if w < .22 and h < .16: P.append((i, "tiny", f"{on[0]} fills {w:.0%} x {h:.0%}"))
    return P


def repair(plan, words, total, notes):
    """Film the plan in numbers, fix the shots that would fail, and return the model."""
    from model import Model
    for round_ in range(3):
        m = Model(json.loads(json.dumps(plan)), words, total); bad = inspect(m)
        if not m.objs: raise Unusable("no object could be built")
        if not [b for b in bad if b[1] != "tiny"] and (round_ or not bad): break
        for i, kind, det in bad:
            b = plan["beats"][i]; c = b["camera"]
            if kind == "empty": b["show"] = plan["beats"][i - 1]["camera"]["on"][:2] if i else [plan["objects"][0]["id"]]; b["show"] = [x.split(".")[0] for x in b["show"]] or [plan["objects"][0]["id"]]
            elif kind == "inside": c["zoom"] = min(float(c.get("zoom") or 1), 1) * .75; c["tilt"] = 22
            elif kind == "out of frame": b["camera"] = {"on": [x for x in det.split(",")][:3]}
            elif kind == "tiny": c["on"] = [det.split(" ")[0]]; c["zoom"] = 1.0
        notes += [f"beat {i}: {k} ({d}), fixed" for i, k, d in bad]
    left = [x for x in inspect(m) if x[1] in ("empty", "out of frame", "inside")]
    if len(left) > max(1, len(m.beats) // 6): raise Unusable("too many broken shots: " + str(left[:5]))
    return m


def prepare(plan, script, words, total):
    notes = []; plan = tidy(match_script(read(plan), script, notes), notes); m = repair(plan, words, total, notes); real = [n for n in m.notes]
    if len(m.objs) < max(1, .6 * len(plan["objects"])): raise Unusable("too many objects failed: " + "; ".join(real[:5]))
    return plan, notes + real


if __name__ == "__main__":
    p, w = open(sys.argv[1]).read(), json.load(open(sys.argv[2])); sc = " ".join(b["text"] for b in read(p)["beats"])
    try: plan, notes = prepare(p, sc, w["words"], w["total"]); print("usable;", len(notes), "notes"); [print(" -", n) for n in notes]
    except Unusable as e: print("NOT usable:", e); sys.exit(1)
