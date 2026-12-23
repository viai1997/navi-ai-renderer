"""green-screen clip -> cut-out frames with the feet on the bottom row. usage: key.py clip.mp4 outdir [first last]"""
import sys, os, cv2, numpy as np
c = cv2.VideoCapture(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True); F = []
while True:
    ok, f = c.read()
    if not ok: break
    F.append(f)
if len(sys.argv) > 4: F = F[int(sys.argv[3]):int(sys.argv[4])]
O, P = [], None
for f in F:
    f = cv2.resize(f, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_LANCZOS4); f = cv2.addWeighted(f, 1.7, cv2.GaussianBlur(f, (0, 0), 1.8), -.7, 0)
    k = f.astype(np.int32); lim = np.maximum(k[..., 0], k[..., 2]); g = k[..., 1] - lim; a = np.clip((62 - g) / 44., 0, 1).astype(np.float32)
    m = (a > .5).astype(np.uint8); n, l, s, _ = cv2.connectedComponentsWithStats(m); m = (l == 1 + np.argmax(s[1:, 4])).astype(np.uint8); a *= cv2.dilate(m, np.ones((5, 5), np.uint8))
    a = np.clip((cv2.GaussianBlur(a, (0, 0), 1.1) - .30) / .62, 0, 1); k[..., 1] = np.minimum(k[..., 1], lim + 2)
    O.append(np.dstack([np.clip(k, 0, 255), a * 255]).astype(np.uint8))
al = np.max([o[..., 3] for o in O], 0); xs = np.where(al.max(0) > 60)[0]; ys = np.where(al.max(1) > 60)[0]
bot = [np.where((o[..., 3] > 130).sum(1) > 12)[0].max() for o in O]; print("feet rows", min(bot), max(bot), "frames", len(O)); b = int(np.median(bot)) + 3
for i, o in enumerate(O): cv2.imwrite(f"{sys.argv[2]}/{i:03d}.png", o[max(0, ys.min() - 2):b, max(0, xs.min() - 2):xs.max() + 3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
