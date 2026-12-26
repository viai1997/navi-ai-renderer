"""Render a 'Jinny flies there and explains' video from a world story spec.

python3 flyrender.py story.json out.mp4      (story.json from stories.py)
"""
import json, math, os, random, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import audio_env, ease, back_out, lerp
from vjinny import VJinny, W as JW, H as JH, HX, HY, sparkle4
import askjinny as A
from askjinny2 import Confetti, bubble, draw_caption_glow, draw_progress_star, EMOTE, EXPR
from askjinny import split_captions, paste_clip, VW, VH, PANEL_Y
from world import World, Cam, track, jetpack_layer, droplet_paths, SW, SH
import sfx

FPS = 24
SKY_LOW = ((104, 178, 240), (196, 236, 250))
SKY_HIGH = ((40, 90, 190), (130, 190, 245))


KEEP2D = ("rainbow", "prism", "rain", "snowfall", "bubbles_bg")   # drawn over Blender frames; all else is 3D


def dump_3d(spec, beats, gprops, nframes, lead, beat_at):
    """Per-frame camera (cx, cy, zoom) and object scale (0 = hidden) for scene3d.py."""
    from world import SW as _SW, SH as _SH
    objs, oids = [], []
    for p in gprops:
        if p.get("oid") and p["type"] not in KEEP2D:
            o = {k: p.get(k) for k in ("oid", "type", "kind", "name", "x", "y", "r", "s", "size", "col", "light", "dark")}
            if p["type"] == "icon":
                os.makedirs(os.path.join(spec["dump3d"], "icons"), exist_ok=True)
                ip = os.path.join(spec["dump3d"], "icons", p["oid"] + ".png")
                try:
                    A.icon(p["name"], 512, outline=0).save(ip)
                    o["png"] = ip
                except Exception as e:
                    print("3D icon skipped:", p["name"], e, flush=True)
            objs.append(o); oids.append(p)
    frames = []
    for fno in range(nframes):
        tt = fno / FPS
        bi = beat_at(tt); b = beats[bi]
        u = max(0.0, min(1.0, (tt - b["t0"]) / (b["t1"] - b["t0"]))) if tt >= lead else 0.0
        cx, cy, z = track(b["cam"], u, cam=True)
        sc = []
        for p in oids:
            if not (p.get("from", 0) <= bi <= p.get("to", 99)):
                sc.append(0.0); continue
            uu = 1.0 if p.get("from", 0) < bi else u
            a_in = p.get("in", 0.0)
            if uu < a_in:
                sc.append(0.0); continue
            sc.append(round(min(1.0, back_out((uu - a_in) / max(0.02, p.get("pop", 0.08)), 1.6)) if p.get("animate", True) else 1.0, 3))
        frames.append([round(cx, 3), round(cy, 3), round(z * A.ZK, 5), sc])
    json.dump({"env": spec.get("env3d", "space"), "sky": spec.get("sky"), "sw": _SW, "sh": _SH, "vw": VW, "vh": VH,
               "fps": FPS, "objects": objs, "frames": frames}, open(os.path.join(spec["dump3d"], "timeline.json"), "w"))
    print("3D timeline:", nframes, "frames,", len(objs), "objects", flush=True)


def main(spec_path, out_path):
    spec = json.load(open(spec_path))
    beats = spec["beats"]
    gprops = spec.get("global", [])
    for p in gprops + [p for b in beats for p in b.get("props", [])]:
        if p["type"] == "optics":
            p["_paths"] = droplet_paths(p["x"], p["y"], p["r"], p.get("b", 0.86), exit_len=p.get("exit", 40),
                                        in_len=p.get("inlen", 40))
    voice = spec.get("voice")
    if voice:
        rms, vdur = audio_env(voice)
    else:
        rms, vdur = None, float(spec.get("seconds", 50))
    lead, outro = spec.get("lead", 0.5), spec.get("outro_len", 2.2)
    chapter_end = spec.get("chapter_end", False)   # long video: quiet hand-off to the next chapter
    total = lead + vdur + outro
    nframes = int(total * FPS)

    ws = [len(b["text"]) + 12 * b["text"].count("...") + 6 for b in beats]
    acc, bounds = 0, []
    for w in ws[:-1]:
        acc += w; bounds.append(acc / sum(ws) * vdur)
    if spec.get("beat_ends"): bounds = [e - .12 for e in spec["beat_ends"][:-1]]
    elif rms is not None:
        thr = np.percentile(rms, 35); q = rms < thr; nb = []
        for bnd in bounds:
            f = int(bnd * 30); best, bd = bnd, 1e9
            for k in range(max(0, f - 21), min(len(q) - 3, f + 21)):
                if q[k] and q[k + 1] and q[k + 2] and abs(k - f) < bd:
                    best, bd = (k + 1.5) / 30, abs(k - f)
            nb.append(best)
        bounds = nb
    for b, s0, e0 in zip(beats, [0.0] + bounds, bounds + [vdur]):
        b["t0"], b["t1"] = s0 + lead, e0 + lead
        caps = split_captions(b["text"]); cw = [len(c) + 4 for c in caps]
        t = b["t0"]; b["caps"] = []
        for c, w in zip(caps, cw):
            dd = (b["t1"] - b["t0"]) * w / sum(cw)
            words = c.split(); wl = [len(x) + 2 for x in words]; wt, tw = [], 0.0
            for x in wl:
                wd = dd * x / sum(wl); wt.append((tw, tw + wd)); tw += wd
            b["caps"].append((t, t + dd, c, wt)); t += dd

    print("beats:", [(round(b["t0"], 1), round(b["t1"], 1)) for b in beats], flush=True)
    mouth = np.zeros(nframes)
    if rms is not None:
        src = np.arange(len(rms)) / 30.0
        lo, hi = np.percentile(rms, 30), np.percentile(rms, 97)
        m = np.clip((rms - lo) / (hi - lo + 1e-9), 0, 1) ** 0.8
        mouth = np.interp(np.arange(nframes) / FPS - lead, src, m, left=0, right=0)
    else:
        for b in beats:
            for fno in range(int(b["t0"] * FPS), min(nframes, int(b["t1"] * FPS))):
                tt = fno / FPS
                mouth[fno] = max(0, 0.5 + 0.5 * math.sin(tt * 17) * math.sin(tt * 6.1))

    world = World()
    host = spec.get("host", "jinny")   # "none" = narrator-only explainer (no on-screen character)
    jin = VJinny()
    header = A.build_header(spec.get("header", "ASK JINNY")); panel = A.build_panel()
    conf = Confetti()
    rnd = random.Random(2)
    blinks, t = [], 0.8
    while t < total:
        blinks.append(t); t += rnd.uniform(2.0, 3.6)
    bubbles = {}
    for b in beats:
        em = b.get("emote") or EMOTE.get(b.get("tag"))
        if em:
            bubbles[em] = bubble(em)
    sfx_ev = [(0.1, "whoosh", 0.6)]
    fired = set()

    frames_path = out_path + ".video.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                           "-pix_fmt", "yuv420p", frames_path], stdin=subprocess.PIPE)

    def beat_at(tt):
        for i, b in enumerate(beats):
            if b["t0"] <= tt < b["t1"]: return i
        return len(beats) - 1 if tt >= beats[-1]["t0"] else 0

    if spec.get("dump3d"):   # pass 1 of a 3D chapter: write camera + object timeline for Blender, no video
        ff.stdin.close(); ff.wait()
        if os.path.exists(frames_path):
            os.remove(frames_path)
        dump_3d(spec, beats, gprops, nframes, lead, beat_at)
        return
    bg3d = spec.get("bg3d")  # pass 2: Blender frames replace the sky and the 3D objects
    prev_scr = prev_cam = None
    trail = []
    for fno in range(nframes):
        tt = fno / FPS
        bi = beat_at(tt); b = beats[bi]
        span = b["t1"] - b["t0"]
        u = max(0.0, min(1.0, (tt - b["t0"]) / span)) if tt >= lead else 0.0
        bt = tt - b["t0"]
        in_outro = tt >= lead + vdur
        tag = b.get("tag")

        cx, cy, z = track(b["cam"], u, cam=True)
        z *= A.ZK
        cam = Cam(cx, cy, z)
        # sky by altitude
        base = spec.get("sky") or SKY_LOW
        alt = max(0.0, min(1.0, (-cy + 200) / 1200)) if spec.get("alt", "sky" not in spec) else 0.0
        top = tuple(int(lerp(a_, b_, alt)) for a_, b_ in zip(base[0], SKY_HIGH[0]))
        bot = tuple(int(lerp(a_, b_, alt)) for a_, b_ in zip(base[1], SKY_HIGH[1]))
        if bg3d:
            frame = Image.open(os.path.join(bg3d, f"{fno:05d}.jpg")).convert("RGBA")
            if frame.size != (VW, VH):
                frame = frame.resize((VW, VH), Image.BICUBIC)
        else:
            frame = Image.new("RGBA", (VW, VH), (0, 0, 0, 255))
            world.sky(frame, top, bot)
        for p in gprops:
            if bg3d and p["type"] not in KEEP2D:
                continue
            if p.get("from", 0) <= bi <= p.get("to", 99):
                q = dict(p); q.setdefault("animate", False)
                world.draw(frame, cam, q, tt, 1.0 if q.get("from", 0) < bi else u, bt)
        for p in b.get("props", []):
            key = f"{bi}:{id(p)}"
            if u >= p.get("in", 0) and key not in fired and p["type"] in ("label", "icon", "droplet", "prism", "angle"):
                fired.add(key); sfx_ev.append((tt, "pop", 0.6))
            world.draw(frame, cam, p, tt, u, bt)
        if bi > 0:
            for p in beats[bi - 1].get("props", []):
                if p.get("keep"):
                    world.draw(frame, cam, dict(p, animate=False), tt, 1.0, bt)

        # ---- Jinny (world position -> screen)
        if "jinny_s" in b:   # screen-space flight (used during big zooms)
            sx, sy, scale = track([[k[0], k[1], k[2], k[3]] for k in b["jinny_s"]], u)
            scale = max(0.12, min(2.6, scale))
        else:
            jx, jy, jsz = track(b["jinny"], u)
            sx, sy = cam.p(jx, jy)
            scale = max(0.12, min(2.6, jsz * z))
        vx = 0.0 if prev_scr is None else (sx - prev_scr[0])
        vy = 0.0 if prev_scr is None else (sy - prev_scr[1])
        speed = math.hypot(vx, vy) / max(0.3, scale)
        prev_scr = (sx, sy)
        moved = speed > 9
        if host == "none":   # nobody flies: the whoosh follows the camera instead (screen pixels or zoom per frame)
            moved = prev_cam is not None and (math.hypot(cx - prev_cam[0], cy - prev_cam[1]) * z > 14
                                              or abs(math.log(z / prev_cam[2])) > 0.02)
            prev_cam = (cx, cy, z)
        if moved and "wh" + str(bi) not in fired:
            fired.add("wh" + str(bi)); sfx_ev.append((tt, "whoosh", 0.5))
        thrust = min(1.0, 0.25 + speed / 30)
        bank = max(-22, min(22, -vx * 0.9 / max(0.4, scale)))
        gest = b.get("gesture") or ("present" if speed > 6 else {"whispers": "whisper", "excited": "cheer",
                                    "amazed": "cheer", "gasps": "cheer", "giggles": "wave", "laughs": "wave",
                                    "playfully": "wave"}.get(tag, "point"))
        expr = EXPR.get(tag, "normal")
        if in_outro:
            gest, expr = "wave", "happy"
        blink = 0.0
        for bk in blinks:
            if 0 <= tt - bk < 0.15: blink = 1 - abs((tt - bk) / 0.075 - 1)
        look = b.get("look", (0.0, 0.0))
        hover = math.sin(tt * 2.6) * 10 * scale
        if host != "none":
            jl = jin.frame(tt, mouth=float(mouth[fno]), expr=expr, gesture=gest, blink=blink,
                           tilt=3 * math.sin(tt * 1.3), look=tuple(look))
            jp = jetpack_layer(tt, thrust, JW, JH, HX, HY)
            comp = Image.new("RGBA", (JW, JH), (0, 0, 0, 0))
            comp.alpha_composite(jp); comp.alpha_composite(jl)
            cs = comp.resize((max(1, int(JW * scale)), max(1, int(JH * scale))), Image.BILINEAR)
            if abs(bank) > 0.5:   # rotate after scaling: same picture, far fewer pixels
                cs = cs.rotate(bank, resample=Image.BICUBIC, center=(HX * scale, (HY + 120) * scale))
        # sparkle trail
        trail.append((sx, sy + (178 + 60) * scale + hover, tt, scale))
        trail = [q for q in trail if tt - q[2] < 0.6]
        dtr = ImageDraw.Draw(frame)
        for (qx, qy, qt, qs) in (trail[::2] if host != "none" else []):
            age = (tt - qt) / 0.6
            if speed > 3:
                sparkle4(dtr, qx + math.sin(qt * 20) * 10 * qs, qy + age * 30 * qs, max(3, 16 * qs * (1 - age)),
                         (255, 240, 170, int(255 * (1 - age))))
        if host != "none":
            paste_clip(frame, cs, int(sx - HX * scale), int(sy + hover - HY * scale))

        # reaction bubble
        em = b.get("emote") or EMOTE.get(tag)
        if em and host != "none" and not in_outro and 0.05 < bt < 1.7:
            if f"em{bi}" not in fired:
                fired.add(f"em{bi}"); sfx_ev.append((tt, "pop", 0.8))
            pb = back_out((bt - 0.05) / 0.35, 2.4) * (1 - ease((bt - 1.35) / 0.35))
            A.paste_center(frame, bubbles[em], min(VW - 120, sx + 230 * scale), max(170 if A.WIDE else 250, sy - 230 * scale),
                           pb * max(0.8, min(1.35, scale)))

        # beat-level sfx cues
        for (cu, name) in b.get("sfx", []):
            k = f"sfx{bi}{cu}{name}"
            if u >= cu and k not in fired:
                fired.add(k); sfx_ev.append((tt, name, 0.8))
        if host != "none" and tag in ("gasps",) and f"cf{bi}" not in fired and bt > 0.2:
            fired.add(f"cf{bi}"); conf.burst(sx, sy, 50, 13)

        hy = 28 if A.WIDE else 94
        frame.alpha_composite(header, ((VW - header.width) // 2, hy if tt > 0.5 else hy - int((1 - back_out(tt / 0.5)) * 200)))
        if in_outro and not chapter_end and host != "none":
            if fno % 2 == 0: conf.rain(5)
            if "outro" not in fired:
                fired.add("outro"); conf.burst(VW // 2, SH // 2, 90, 18); sfx_ev.append((tt, "tada", 0.9))
        conf.step_draw(frame)
        frame.alpha_composite(panel, (0, PANEL_Y))
        cap = next(((c0, c, wt) for (c0, c1, c, wt) in b["caps"] if c0 <= tt < c1), None)
        if in_outro:
            cap = None if chapter_end else (lead + vdur, spec.get("outro", "See you tomorrow!"), [])
        if cap:
            draw_caption_glow(frame, cap[1], tt - cap[0], cap[2])
        draw_progress_star(frame, (tt - lead) / vdur, tt)

        ff.stdin.write(frame.convert("RGB").tobytes())
        if fno % 120 == 0:
            print(f"frame {fno}/{nframes}", flush=True)
    ff.stdin.close(); ff.wait()

    if spec.get("sound") == "story":    # daily explainer: effects follow the story, the music builds (soundscape.py)
        import glob, soundscape
        camera = [t for t, name, _ in sfx_ev if name == "whoosh"]
        audio = None
        try:
            audio = soundscape.build(spec, beats, camera, lead, vdur, total, out_path)
        except Exception as e:      # never lose the day's video over its sound: use the older mix below
            print("story sound failed, using the simple mix:", repr(e), flush=True)
        if audio:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", frames_path, "-i", audio, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                            "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.2f}", "-movflags", "+faststart", out_path], check=True)
            os.remove(frames_path)
        for f in glob.glob(glob.escape(out_path) + ".*.wav"):
            os.remove(f)
        if audio:
            print("done", out_path)
            return

    sfx_path = out_path + ".sfx.wav"
    sfx.render_track(sorted(sfx_ev), total, sfx_path)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", frames_path]
    filt, idx = [], 1
    if voice:
        cmd += ["-i", voice]; filt.append(f"[{idx}:a]adelay={int(lead*1000)}|{int(lead*1000)},apad,atrim=0:{total:.2f}[v]"); idx += 1
    music = spec.get("music")
    if music:
        cmd += ["-stream_loop", "-1", "-i", music]
        filt.append(f"[{idx}:a]atrim=0:{total:.2f},volume=0.28,afade=t=in:d=0.6,afade=t=out:st={total-1.5:.2f}:d=1.5[m]"); idx += 1
    cmd += ["-i", sfx_path]; filt.append(f"[{idx}:a]volume=0.55,atrim=0:{total:.2f}[s]")
    if voice and music:
        filt += ["[v]asplit=2[v1][v2]", "[m][v1]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=350[md]",
                 "[md][v2][s]amix=inputs=3:normalize=0:duration=longest[a]"]
    elif voice:
        filt += ["[v][s]amix=inputs=2:normalize=0:duration=longest[a]"]
    elif music:
        filt += ["[m][s]amix=inputs=2:normalize=0:duration=longest[a]"]
    else:
        filt += ["[s]anull[a]"]
    cmd += ["-filter_complex", ";".join(filt), "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            "-t", f"{total:.2f}", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True)
    os.remove(frames_path); os.remove(sfx_path)
    print("done", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
