"""JINNY SPECIAL (weekly long video, 16:9): chapters -> one MP4.

python3 render_long.py job.json            (writes out.mp4 + job_result.json)

job.json = {"video_id": "SPECIAL-20261219", "topic": "...", "music_id": "<drive id>",
            "chapters": [{"title": "Into the Cloud", "script": "tagged text", "story": "plan JSON text",
                          "voice_id": "<drive id>"}, ...]}
Each chapter is compiled with the wide storyboard compiler and rendered by flyrender; a title card
opens the video and every chapter; one music bed (ducked under the voice) runs across the whole video.
"""
import json, math, os, random, re, subprocess, sys, time
import multiprocessing as mp
os.environ["NAVI_FORMAT"] = "wide"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import askjinny as A
from askjinny import VW, VH, nfont, NAVY, YEL
from vjinny import VJinny, W as JW, H as JH, HX, HY, sparkle4
from render import ease, back_out
from world import jetpack_layer
import sfx

FPS = 24
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def sh(cmd):
    subprocess.run(cmd, check=True)


STYLE = {"style": "jinny"}   # set per job: "jinny" (kids special) or "explainer" (general, narrator only)


def title_card(path, kicker, title, seconds=2.6, seed=0):
    """Animated chapter card: night-sky gradient, sparkles, Jinny zooms through, title pops in."""
    rnd = random.Random(seed)
    exp = STYLE["style"] == "explainer"
    jin = VJinny()
    n = int(seconds * FPS)
    y = np.linspace(0, 1, VH)[:, None, None]
    top, bot = (np.array([8, 14, 32]), np.array([18, 52, 78])) if exp else (np.array([34, 28, 96]), np.array([118, 70, 170]))
    bg = Image.fromarray(np.repeat((top + (bot - top) * y).astype(np.uint8), VW, 1), "RGB").convert("RGBA")
    stars = [(rnd.uniform(0, VW), rnd.uniform(0, VH), rnd.uniform(3, 9), rnd.uniform(0, 6)) for _ in range(70)]
    fk, ft = nfont(56, 900), nfont(104 if len(title) < 22 else 80, 900)
    lines = [title]
    if ft.getlength(title) > 1500:   # long titles: two balanced lines
        w = title.split(); best = None
        for k in range(1, len(w)):
            a, b = " ".join(w[:k]), " ".join(w[k:])
            m = max(ft.getlength(a), ft.getlength(b))
            if best is None or m < best[0]: best = (m, [a, b])
        if best: lines = best[1]
    ch = 370 + 95 * (len(lines) - 1)
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                           "-r", str(FPS), "-i", "-"] + X264 + [path + ".v.mp4"], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        fr = bg.copy(); d = ImageDraw.Draw(fr)
        for (sx, sy, r, ph) in stars:
            a = 0.5 + 0.5 * math.sin(t * 3 + ph)
            sparkle4(d, sx, sy, r * (0.6 + 0.4 * a), (255, 240, 190, int(120 + 135 * a)))
        # Jinny swoops left -> right behind the title
        u = min(1.0, t / 1.6)
        if exp:   # explainer: no character, a thin light streak sweeps the frame
            d.line([(-200 + (VW + 400) * ease(u) - 500, VH * 0.5 + 220), (-200 + (VW + 400) * ease(u), VH * 0.5 + 220)],
                   fill=(120, 220, 255, 180), width=4)
        jx = -300 + (VW + 600) * ease(u); jy = VH * 0.62 - 160 * math.sin(u * math.pi)
        jl = jin.frame(t, mouth=0.4, expr="star", gesture="cheer", blink=0, tilt=-8, look=(1, 0))
        if not exp:
            comp = Image.new("RGBA", (JW, JH), (0, 0, 0, 0))
            comp.alpha_composite(jetpack_layer(t, 1.0, JW, JH, HX, HY)); comp.alpha_composite(jl)
            comp = comp.rotate(-12, resample=Image.BICUBIC, center=(HX, HY + 120))
            s = 0.55
            cs = comp.resize((int(JW * s), int(JH * s)), Image.BILINEAR)
            A.paste_clip(fr, cs, int(jx - HX * s), int(jy - HY * s))
        # card
        p = back_out(min(1.0, max(0.0, (t - 0.25) / 0.45)), 2.0)
        if p > 0.02:
            card = Image.new("RGBA", (VW, VH), (0, 0, 0, 0)); dc = ImageDraw.Draw(card)
            tw = min(VW - 80, max(max(ft.getlength(l) for l in lines), fk.getlength(kicker)) + 160)
            x0, x1 = VW / 2 - tw / 2, VW / 2 + tw / 2
            y0 = VH / 2 - ch / 2
            dc.rounded_rectangle([x0, y0, x1, y0 + ch], radius=70, fill=NAVY + (255,))
            dc.rounded_rectangle([x0 + 10, y0 + 10, x1 - 10, y0 + ch - 10], radius=62, fill=(255, 255, 255, 255))
            dc.text((VW / 2, y0 + 100), kicker, font=fk, fill=(0, 140, 190) if exp else (255, 150, 50), anchor="mm")
            for k, l in enumerate(lines):
                dc.text((VW / 2, y0 + 240 + 95 * k), l, font=ft, fill=NAVY, anchor="mm")
            if not exp:
                sparkle4(dc, x0 + 60, y0 + 100, 22, YEL + (255,)); sparkle4(dc, x1 - 60, y0 + 100, 22, YEL + (255,))
            A.paste_center(fr, card, VW / 2, VH / 2, p)
        if t > seconds - 0.35:   # quick fade to white flash -> next scene
            w = (t - (seconds - 0.35)) / 0.35
            fr = Image.blend(fr, Image.new("RGBA", (VW, VH), (255, 255, 255, 255)), w * 0.85)
        ff.stdin.write(fr.convert("RGB").tobytes())
    ff.stdin.close(); ff.wait()
    sfx.render_track([(0.05, "whoosh", 0.7), (0.35, "pop", 0.8), (0.55, "chime", 0.6), (seconds - 0.4, "whoosh", 0.5)],
                     seconds, path + ".a.wav")
    sh(["ffmpeg", "-y", "-v", "error", "-i", path + ".v.mp4", "-i", path + ".a.wav", "-c:v", "copy", "-c:a", "aac",
        "-ar", "44100", "-ac", "2", "-shortest", path])
    os.remove(path + ".v.mp4"); os.remove(path + ".a.wav")


def to_parts(mp4, stem):
    """Split a segment into video (same H.264 settings, stream copy) + 44.1 kHz stereo wav, so it concatenates cleanly."""
    sh(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-an", "-c:v", "copy", stem + ".v.mp4"])
    sh(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn", "-ar", "44100", "-ac", "2", stem + ".wav"])
    return stem + ".v.mp4", stem + ".wav"


def probe(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                capture_output=True, text=True).stdout.strip())


def make_short(src, out, a, b, title):
    """9:16 Short from a slice of the wide video: blurred fill behind, full frame in the middle, title on top."""
    card = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
    f = nfont(74 if len(title) < 20 else 60, 900)
    tw = f.getlength(title) + 100
    d.rounded_rectangle([540 - tw / 2, 300, 540 + tw / 2, 430], radius=60, fill=(255, 255, 255, 235))
    d.text((540, 365), title, font=f, fill=NAVY, anchor="mm")
    d.text((540, 1560), "Full video on the channel", font=nfont(46, 800), fill=(255, 255, 255), anchor="mm")
    card.save("short_overlay.png")
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.2f}", "-i", src, "-i", "short_overlay.png", "-t", f"{b - a:.2f}",
        "-filter_complex",
        "[0:v]split=2[bg][fg];[bg]scale=-2:1920,crop=1080:1920,boxblur=24:2,eq=brightness=-0.18[b];"
        "[fg]scale=1080:-2[f];[b][f]overlay=0:(H-h)/2[v];[v][1:v]overlay=0:0,fps=24,format=yuv420p[o]",
        "-map", "[o]", "-map", "0:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-c:a", "aac", "-b:a", "160k", "-af", "afade=t=in:d=0.3", "-movflags", "+faststart", out])


def render_chapter(args):
    from render_job import gdrive_download, fallback_plan, plan_text_matches
    import compiler, flyrender
    i, ch, n, topic, outro = args
    voice = gdrive_download(ch.get("voice_id"), f"voice{i}.mp3") if ch.get("voice_id") else None
    script, story = ch.get("script", ""), ch.get("story", "")
    used = "story"
    try:
        plan = json.loads(re.sub(r"^```(json)?|```$", "", story.strip())) if story.strip() else None
        if plan and script and not plan_text_matches(plan, script):
            print("chapter", i, "story text does not match script"); plan = None
    except Exception as e:
        print("chapter", i, "story invalid:", e); plan = None
    if not plan:
        plan, used = fallback_plan(ch.get("title", topic), script), "fallback"
    last = i == n
    spec = compiler.compile_story(plan, voice=voice, music=None, seconds=ch.get("seconds", 60))
    exp = STYLE["style"] == "explainer"
    spec.update(topic=topic, header=f"CH {i} · {ch.get('title', '')}"[:44 if STYLE['style'] == 'explainer' else 30].upper(),
                outro_len=2.4 if last else 0.6, chapter_end=not last)
    if exp:
        spec["host"] = "none"
    if last:
        spec["outro"] = outro or ("Thanks for watching. See you tomorrow!" if exp else "What an adventure! See you next Saturday!")
    phase = os.environ.get("NAVI_PHASE", "")          # "" = all in one job; "prep" / "final" = split across jobs
    want3d = ch.get("visual") == "3d" or STYLE.get("all3d")
    d = os.path.abspath(f"bg3d_{i}")
    if want3d and phase == "prep":     # only write the timeline; Blender runs in parallel jobs
        os.makedirs(d, exist_ok=True)
        json.dump(dict(spec, dump3d=d), open(f"spec{i}.json", "w"))
        flyrender.main(f"spec{i}.json", f"ch{i}.mp4")
        return [], used
    if phase == "prep":
        return [], used
    if want3d and phase == "final":
        tl = os.path.join(d, "timeline.json")
        if os.path.exists(tl):
            n_need = len(json.load(open(tl))["frames"])
            n_fr = len([f for f in os.listdir(d) if f.endswith(".jpg")])
            print(f"chapter {i} 3D frames {n_fr}/{n_need}", flush=True)
            if n_fr >= n_need:
                spec["bg3d"] = d; used += "+3d"
        want3d = False
    if want3d and os.environ.get("BLENDER"):   # pass 1: timeline for Blender, then Blender renders the 3D background frames
        d = os.path.abspath(f"bg3d_{i}")
        os.makedirs(d, exist_ok=True)
        json.dump(dict(spec, dump3d=d), open(f"spec{i}.json", "w"))
        flyrender.main(f"spec{i}.json", f"ch{i}.mp4")
        t0 = time.time()
        r = subprocess.run([os.environ["BLENDER"], "-b", "--factory-startup", "-noaudio", "-P",
                            os.path.join(HERE, "scene3d.py"), "--", os.path.join(d, "timeline.json"), d],
                           capture_output=True, text=True)
        n_fr = len([f for f in os.listdir(d) if f.endswith(".jpg")])
        n_need = len(json.load(open(os.path.join(d, "timeline.json")))["frames"])
        print(f"chapter {i} blender: rc={r.returncode} frames {n_fr}/{n_need} in {time.time() - t0:.0f}s", flush=True)
        if r.returncode == 0 and n_fr >= n_need:
            spec["bg3d"] = d; used += "+3d"
        else:
            print("blender failed, chapter falls back to 2D:", (r.stdout + r.stderr)[-1500:], flush=True)
    json.dump(spec, open(f"spec{i}.json", "w"))
    flyrender.main(f"spec{i}.json", f"ch{i}.mp4")
    return to_parts(f"ch{i}.mp4", f"p{i:02d}b"), used


def main(job_path):
    from render_job import gdrive_download
    job = json.load(open(job_path))
    STYLE["style"] = job.get("style", "jinny")
    STYLE["all3d"] = bool(job.get("all3d"))
    kicker = "NAVI AI EXPLAINS" if STYLE["style"] == "explainer" else "JINNY SPECIAL"
    vid, topic = job.get("video_id", "special"), job.get("topic", "")
    chs = job["chapters"]
    music = gdrive_download(job.get("music_id"), "music.mp3") if job.get("music_id") else None
    vparts, aparts, report = [], [], []
    if os.environ.get("NAVI_PHASE") == "prep":
        with mp.get_context("fork").Pool(max(1, min(len(chs), os.cpu_count() or 2))) as pool:
            pool.map(render_chapter, [(i, ch, len(chs), topic, job.get("outro")) for i, ch in enumerate(chs, 1)])
        step = int(os.environ.get("NAVI_3D_CHUNK", "120"))
        chunks = []
        for i in range(1, len(chs) + 1):
            tl = os.path.join(f"bg3d_{i}", "timeline.json")
            if os.path.exists(tl):
                n = len(json.load(open(tl))["frames"])
                chunks += [{"ch": i, "a": a, "b": min(n, a + step) - 1} for a in range(0, n, step)]
        json.dump(chunks, open("chunks.json", "w"))
        print("3D chunks:", len(chunks), flush=True)
        return
    title_card("card0.mp4", kicker, topic[:70] or "Big Adventure", seconds=3.2, seed=0)
    for p in to_parts("card0.mp4", "p00"):
        (vparts if p.endswith(".mp4") else aparts).append(p)
    with mp.get_context("fork").Pool(max(1, min(len(chs), os.cpu_count() or 2))) as pool:
        results = pool.map(render_chapter, [(i, ch, len(chs), topic, job.get("outro")) for i, ch in enumerate(chs, 1)])
    for i, (parts, used) in enumerate(results, 1):
        title_card(f"card{i}.mp4", f"CHAPTER {i}", chs[i - 1].get("title", "")[:34], seed=i)
        v, a = to_parts(f"card{i}.mp4", f"p{i:02d}a"); vparts.append(v); aparts.append(a)
        vparts.append(parts[0]); aparts.append(parts[1])
        report.append({"chapter": i, "plan": used})
    seg = []   # (start, end) of each chapter body in the final video, for Shorts
    pos = 0.0
    for p in vparts:
        d = probe(p)
        if re.search(r"p\d\db\.v\.mp4$", p):
            seg.append((pos, pos + d))
        pos += d
    open("v.txt", "w").write("".join(f"file '{p}'\n" for p in vparts))
    open("a.txt", "w").write("".join(f"file '{p}'\n" for p in aparts))
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "v.txt", "-c", "copy", "video.mp4"])
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "a.txt", "-c", "pcm_s16le", "speech.wav"])
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                "video.mp4"], capture_output=True, text=True).stdout.strip())
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", "video.mp4", "-i", "speech.wav"]
    if music:
        cmd += ["-stream_loop", "-1", "-i", music, "-filter_complex",
                f"[2:a]atrim=0:{dur:.2f},volume=0.24,afade=t=in:d=1,afade=t=out:st={dur - 3:.2f}:d=3[m];"
                "[1:a]asplit=2[s1][s2];[m][s1]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=350[md];"
                "[md][s2]amix=inputs=2:normalize=0:duration=first[a]", "-map", "0:v", "-map", "[a]"]
    else:
        cmd += ["-map", "0:v", "-map", "1:a"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{dur:.2f}", "-movflags", "+faststart", "out.mp4"]
    sh(cmd)
    shorts = []
    for k, ci in enumerate(job.get("shorts", []), 1):   # chapter numbers to cut as vertical Shorts
        if 1 <= ci <= len(seg):
            a, b = seg[ci - 1]
            make_short("out.mp4", f"short{k}.mp4", a, min(b, a + 58), chs[ci - 1].get("title", topic))
            shorts.append(f"short{k}.mp4")
    json.dump({"video_id": vid, "duration": round(dur, 1), "chapters": report, "shorts": shorts,
               "plan": ",".join(r["plan"] for r in report)}, open("job_result.json", "w"))
    print("rendered", vid, round(dur, 1), report)


if __name__ == "__main__":
    main(sys.argv[1])
