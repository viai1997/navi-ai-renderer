"""Build a narrated vertical film from AI-animated clips and drawn science cut-aways.
usage: film.py job.json assets_dir out.mp4 [--sheet sheet.jpg]
job["shots"]: {"from": "l1", "to": "l2", "clip": "x.mp4", "a": 0.2, "b": 3.8, "push": .04, "cx": .5} or {"from", "to", "pot": "steam"}"""
import json, os, subprocess, sys
import multiprocessing as mp
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E
from PIL import ImageFont
cv2.setNumThreads(1); FPS = 24; VW, VH = E.VW, E.VH


class Film:
    def __init__(s, job, d):
        s.job, s.d = job, d; s.clk = E.Clock(job, d); s.dur = s.clk.end; s.sh = []
        for q in job["shots"]:
            s.sh.append({**q, "t0": s.clk(q["from"]), "t1": s.clk(q["to"])})
        s.sh[0]["t0"] = 0.0
        if any("pot" in q for q in s.sh):
            import pot; s.pot = pot.Pot()
        for q in s.sh:
            if "clip" in q:
                cap = cv2.VideoCapture(os.path.join(d, q["clip"])); fr = []
                while True:
                    ok, f = cap.read()
                    if not ok: break
                    fr.append(f)
                q["fr"] = fr[int(q.get("a", 0) * 24):int(q.get("b", 99) * 24)]; assert q["fr"], q["clip"]
                q["rate"] = min(1.0, (len(q["fr"]) - 1) / 24 / (q["t1"] - q["t0"])); print(q["clip"], "needs", round(q["t1"] - q["t0"], 2), "s, speed", round(q["rate"], 2))
        wj = os.path.join(d, job["voice"] + "-words.json"); WT = json.load(open(wj))["words"] if os.path.exists(wj) else {}
        s.caps = []
        for (t0, dd, _, l) in s.clk.lines.values():
            for (a, b, rows) in E.cards(l, t0, dd, WT.get(l["id"])):
                sp = []
                for r, c in zip(rows, (E.WHITE, E.YEL) if len(rows) > 1 else (E.YEL,)):
                    z = 104
                    while z > 56 and ImageFont.truetype(E.FONT, z).getlength(r) > 930: z -= 4
                    sp.append(E.text_sprite(r, z, c))
                s.caps.append((a, b, sp))

    def front(s, g, px, foam, z):
        import kitchen, pot, stage
        k = (px, foam); c = s.__dict__.setdefault("fc", {})
        if k not in c:
            if len(c) > 45: c.clear()
            c[k] = pot.pm(stage.raster(kitchen.front(px=px, foam=foam), 1.0))
        im = c[k]
        im = cv2.warpAffine(im, np.float64([[z[0], 0, z[1]], [0, z[2], z[3]]]), (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        pot.over(g, im)

    def frame(s, t):
        q = [x for x in s.sh if x["t0"] <= t][-1]; dt = t - q["t0"]; d = q["t1"] - q["t0"]
        if "pot" in q:
            u0, u1 = q.get("span", [0, 1]); g = s.pot.draw(q["pot"], u0 + (u1 - u0) * min(1, dt / d), dt, d)
            z = 1 + .045 * E.ease(dt / d); g = cv2.warpAffine(g, np.float64([[z, 0, 540 * (1 - z)], [0, z, 830 * (1 - z)]]), (VW, VH), flags=cv2.INTER_LINEAR)
        else:
            i = dt * 24 * q["rate"]; n = len(q["fr"]); k = min(n - 1, int(i)); f = q["fr"][k]
            if q["rate"] < .97 and k + 1 < n: f = cv2.addWeighted(f, 1 - (i - k), q["fr"][k + 1], i - k, 0)
            h, w = f.shape[:2]; cw = int(h * VW / VH); z = q.get("zoom", 1) + q.get("push", .05) * dt / d; ww, hh = cw / z, h / z; x0, y0 = (w - ww) * q.get("cx", .5), (h - hh) * q.get("cy", .4)
            g = cv2.warpAffine(f, np.float64([[VW / ww, 0, -x0 * VW / ww], [0, VH / hh, -y0 * VH / hh]]), (VW, VH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            g = cv2.addWeighted(g, 1.7, cv2.GaussianBlur(g, (0, 0), 2.2), -.7, 0)
            if "front" in q:  # drawn counter + pan over the clip; foam rises from f0 to f1
                r = q["front"]; u = min(1, max(0, (dt / d - r.get("start", 0)) / r.get("len", 1))); fo = r.get("f0", 0) + (r.get("f1", 0) - r.get("f0", 0)) * u
                s.front(g, r.get("px", 330), round(fo * 40) / 40, (VW / ww * cw / VW, (((w - cw) / 2) - x0) * VW / ww, VH / hh * h / VH, -y0 * VH / hh))
        for (a, b, sp) in s.caps:
            if a <= t < b:
                e = E.back((t - a + .05) / .16, 1.6); y = q.get("cap_y", s.job.get("cap_y", 1330))
                for r in sp:
                    k = .72 + .28 * e; im = cv2.resize(r, None, fx=k, fy=k); E.over(g, im, (VW - im.shape[1]) // 2, y + (r.shape[0] - im.shape[0]) // 2); y += r.shape[0] - 26
        return g


F = None


def seg(a):
    i0, i1, p = a
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "1", p], stdin=subprocess.PIPE)
    for i in range(i0, i1): ff.stdin.write(F.frame(i / FPS).tobytes())
    ff.stdin.close(); assert ff.wait() == 0; return p


if __name__ == "__main__":
    job = json.load(open(sys.argv[1])); F = Film(job, sys.argv[2])
    if "--sheet" in sys.argv:
        im = []
        for q in F.sh:
            for u in (.2, .8): im.append(cv2.resize(F.frame(q["t0"] + u * (q["t1"] - q["t0"])), (216, 384), interpolation=cv2.INTER_AREA))
        while len(im) % 8: im.append(np.zeros_like(im[0]))
        cv2.imwrite(sys.argv[sys.argv.index("--sheet") + 1], np.vstack([np.hstack(im[i:i + 8]) for i in range(0, len(im), 8)])); print(round(F.dur, 2)); sys.exit()
    n, c = int(F.dur * FPS), os.cpu_count() or 2; m = c * 2; cut = [n * k // m for k in range(m + 1)]
    with mp.get_context("fork").Pool(c) as pool: parts = pool.map(seg, [(cut[k], cut[k + 1], f"seg{k:02d}.mp4") for k in range(m)], chunksize=1)
    open("segs.txt", "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    E.audio(job, F, os.environ.get("FLAT_MUSIC", ""), "mix.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", "segs.txt", "-i", "mix.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", sys.argv[3]], check=True)
    print("film", round(F.dur, 2), "s")
