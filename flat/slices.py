"""Cut one painting into real depth layers. Depth Anything V2 (small, Apache-2.0) finds the distance of every pixel;
LaMa (Apache-2.0) paints what is hidden behind each layer, so nearer things can slide without leaving holes.
usage: slices.py in.jpg out_prefix n_layers  -> <out>-depth.png, <out>-L0.png (farthest, full) .. L(n-1) (nearest), 1536 px"""
import sys, cv2, json, numpy as np, torch
from PIL import Image
from transformers import pipeline
from simple_lama_inpainting import SimpleLama
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); im = cv2.imread(src)
d = np.array(pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device="cpu")(Image.fromarray(im[..., ::-1]))["predicted_depth"].squeeze(), np.float32)
d = cv2.resize(d, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC); d = (d - np.percentile(d, .5)) / (np.percentile(d, 99.5) - np.percentile(d, .5)); d = np.clip(d, 0, 1)
g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
def guided(I, p, r, e):   # edges of the depth snap to edges of the painting
    b = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1)); mI, mp = b(I), b(p); a = (b(I * p) - mI * mp) / (b(I * I) - mI * mI + e); c = mp - a * mI; return b(a) * I + b(c)
d = np.clip(guided(g, d, 6, 4e-4), 0, 1); cv2.imwrite(out + "-depth.png", (d * 65535).astype(np.uint16))
q = d[: int(d.shape[0] * .75)]                                            # k-means on depth, ignoring the floor
_, _, cen = cv2.kmeans(q[::4, ::4].reshape(-1, 1), n, None, (3, 60, 1e-4), 4, cv2.KMEANS_PP_CENTERS); cen = np.sort(cen.ravel()); th = (cen[1:] + cen[:-1]) / 2; print("centres", cen, "cuts", th)
lama = SimpleLama(device="cpu"); full = im.copy(); U = 1536 / im.shape[1]; up = lambda x, i=cv2.INTER_LANCZOS4: cv2.resize(x, None, fx=U, fy=U, interpolation=i)
for k in range(n - 1, 0, -1):
    m = (d > th[k - 1]).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.1)
    a = np.clip((a - .35) / .45, 0, 1); cv2.imwrite(f"{out}-L{k}.png", np.dstack([up(full), (np.clip(up(a, cv2.INTER_CUBIC), 0, 1) * 255).astype(np.uint8)]))
    hole = cv2.dilate(m, np.ones((15, 15), np.uint8)); r = np.array(lama(Image.fromarray(full[..., ::-1]), Image.fromarray(hole * 255)))[..., ::-1][: im.shape[0], : im.shape[1]]
    f = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2)[..., None]; full = (full * (1 - f) + r * f).astype(np.uint8); print("layer", k, "covers", round(float(m.mean()), 2), flush=True)
cv2.imwrite(f"{out}-L0.png", up(full)); json.dump({"centres": cen.tolist(), "cuts": th.tolist()}, open(out + ".json", "w"))
