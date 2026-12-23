"""Cut AI-animated clips into a vertical film with two-row captions and music.
usage: cut.py cut.json clips_dir out.mp4   (FLAT_MUSIC = music file)"""
import json, os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import text_sprite, over, WHITE, YEL, back, VW, VH, FONT
from PIL import ImageFont
job, d, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]; FPS = 24
ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                       "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "v.mp4"], stdin=subprocess.PIPE)
n = 0
for s in job["shots"]:
    sp = []
    for r, c in zip(s["cap"], (WHITE, YEL) if len(s["cap"]) > 1 else (YEL,)):
        z = 112
        while z > 60 and ImageFont.truetype(FONT, z).getlength(r) > 930: z -= 4
        sp.append(text_sprite(r, z, c))
    cap = cv2.VideoCapture(os.path.join(d, s["clip"])); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    fr = fr[int(s["a"] * 24):int(s["b"] * 24)]; assert fr, s
    for i, f in enumerate(fr):
        h, w = f.shape[:2]; cw = int(h * VW / VH); z = 1 + s.get("push", .04) * i / len(fr); ww, hh = cw / z, h / z
        x0 = (w - ww) * s.get("cx", .5); y0 = (h - hh) * s.get("cy", .5)
        M = np.float64([[VW / ww, 0, -x0 * VW / ww], [0, VH / hh, -y0 * VH / hh]])
        g = cv2.warpAffine(f, M, (VW, VH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        bl = cv2.GaussianBlur(g, (0, 0), 2.2); g = cv2.addWeighted(g, 1.7, bl, -.7, 0)
        q = back((i / FPS + .05) / .18, 1.6); y = job.get("cap_y", 1320)
        for r in sp:
            k = .72 + .28 * q; im = cv2.resize(r, None, fx=k, fy=k); over(g, im, (VW - im.shape[1]) // 2, y + (r.shape[0] - im.shape[0]) // 2); y += r.shape[0] - 26
        ff.stdin.write(g.tobytes()); n += 1
ff.stdin.close(); assert ff.wait() == 0
T = n / FPS; m = os.environ.get("FLAT_MUSIC", "")
if os.path.exists(m):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "v.mp4", "-stream_loop", "-1", "-i", m, "-t", f"{T:.3f}", "-af", f"loudnorm=I=-18:TP=-2,afade=t=in:d=0.4,afade=t=out:st={T - 1.2:.2f}:d=1.2",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
else:
    os.replace("v.mp4", out)
print("cut", round(T, 2), "s")
