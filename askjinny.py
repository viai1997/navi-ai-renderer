"""ASK JINNY renderer — clean vector explainer style (reference-matched).

python3 askjinny.py spec.json out.mp4

spec = {
 "topic": "...", "voice": "v.mp3"|null, "music": "m.mp3"|null, "seconds": 20,
 "beats": [ {"tag": "whispers"|..., "text": "spoken words", "gesture": optional,
             "card": {"layout": "hero|compare|callout|flow|word|big|count|none",
                      "icons": ["droplet", ...], "labels": ["No ice", "With ice"],
                      "text": "Water vapor|Liquid drops", "word": "con den sa tion", "note": "Cold glass"}} ]
}
"""
import json, math, os, random, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import audio_env, snap_boundaries, build_ffmpeg, ease, back_out, lerp, TAGS
from vjinny import VJinny, W as JW, H as JH, HX, HY, sparkle4

WIDE = os.environ.get("NAVI_FORMAT", "") == "wide"
VW, VH, FPS = (1920, 1080, 24) if WIDE else (1080, 1920, 24)
ZK = 1.0          # camera zoom factor for the wide stage
NUNITO = os.environ.get("NUNITO", os.path.join(HERE, "..", "gfonts", "ofl", "nunito", "Nunito[wght].ttf"))
FLUENT = os.environ.get("FLUENT_REPO", os.path.join(HERE, "..", "fluent"))
CINDEX = os.path.join(HERE, "fluent_color_index.txt")
CACHE = os.path.join(HERE, "icon_cache_color"); os.makedirs(CACHE, exist_ok=True)

NAVY = (20, 36, 66)
PANEL = (18, 41, 74)
CREAM = (252, 240, 204)
GOLD = (232, 180, 76)
TEALT = (16, 98, 104)
YEL = (255, 196, 46)
ORANGE = (255, 150, 50)
MINT_T, MINT_B = (122, 222, 214), (226, 249, 240)

CARD = (80, 955, 1000, 1440)
PANEL_Y = 880 if WIDE else 1462
CAP_Y = 948 if WIDE else 1598       # caption centre
PROG_Y = 1046 if WIDE else 1752     # progress bar
PROG_X = (260, 1660) if WIDE else (130, 950)
CAP_W = 1560 if WIDE else 860
CAP_F = 54 if WIDE else 62
CAP_LINES = 2 if WIDE else 3
CAP_LH = 64 if WIDE else 78

# ------------------------------------------------------------------ fonts
_fc = {}
def nfont(size, weight=800):
    k = (size, weight)
    if k not in _fc:
        f = ImageFont.truetype(NUNITO, size)
        f.set_variation_by_axes([weight])
        _fc[k] = f
    return _fc[k]

# ------------------------------------------------------------------ icons
_cidx = [l.strip() for l in open(CINDEX) if l.strip()]
_cnames = {}
for p in _cidx:
    _cnames.setdefault(p.split("/")[1].lower(), p)

def _resolve(name):
    import difflib
    n = name.lower().strip()
    if n in _cnames: return _cnames[n]
    c = [k for k in _cnames if n in k.split() or k.startswith(n)]
    if c: return _cnames[sorted(c, key=len)[0]]
    m = difflib.get_close_matches(n, list(_cnames), n=1, cutoff=0.5)
    return _cnames[m[0]] if m else _cnames["sparkles"]

_ic = {}
def icon(name, size, outline=7):
    k = (name, size)
    if k in _ic: return _ic[k]
    path = _resolve(name)
    base = os.path.join(CACHE, re.sub(r"[^a-z0-9]+", "_", path.lower()))
    svg, png = base + ".svg", base + f"_{size}.png"
    tmp = f".tmp{os.getpid()}"   # write-then-rename: parallel chapter renders share this cache safely
    if not os.path.exists(svg):
        for attempt in range(4):   # blobless clone: the blob is fetched on demand and can fail transiently
            r_ = subprocess.run(["git", "-C", FLUENT, "show", f"HEAD:{path}"], capture_output=True)
            if r_.returncode == 0:
                break
            print("icon fetch retry", name, r_.stderr[:160], flush=True)
            import time as _t; _t.sleep(2 + 3 * attempt)
        r_.check_returncode()
        data = r_.stdout
        open(svg[:-4] + tmp + ".svg", "wb").write(data); os.replace(svg[:-4] + tmp + ".svg", svg)
    if not os.path.exists(png):
        r = subprocess.run(["rsvg-convert", "-w", str(size), "-h", str(size), "--keep-aspect-ratio", svg, "-o",
                            png[:-4] + tmp + ".png"], capture_output=True)
        if r.returncode != 0:   # a few emoji SVGs break librsvg: use a safe icon instead of crashing the render
            print("icon failed:", name, r.stderr[:120], flush=True)
            if os.path.exists(png[:-4] + tmp + ".png"):
                os.remove(png[:-4] + tmp + ".png")
            out = icon("sparkles", size, outline) if name != "sparkles" else Image.new("RGBA", (size, size), (0, 0, 0, 0))
            _ic[k] = out
            return out
        os.replace(png[:-4] + tmp + ".png", png)
    im = Image.open(png).convert("RGBA")
    pad = outline * 2 + 4
    can = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    can.alpha_composite(im, (pad, pad))
    a = can.getchannel("A").point(lambda v: 255 if v > 40 else 0).filter(ImageFilter.MaxFilter(outline * 2 + 1))
    ol = Image.new("RGBA", can.size, NAVY + (255,)); ol.putalpha(a)
    out = Image.new("RGBA", can.size, (0, 0, 0, 0))
    out.alpha_composite(ol); out.alpha_composite(can)
    _ic[k] = out
    return out

# ------------------------------------------------------------------ static layers


def build_header(txt="ASK JINNY"):
    f = nfont(50 if len(txt) < 24 else 40, 850)
    tw = f.getlength(txt)
    w, h = int(tw + 160), 96
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=NAVY + (255,))
    d.text((w / 2, h / 2 + 2), txt, font=f, fill=(255, 255, 255), anchor="mm")
    sparkle4(d, 48, h / 2, 16, YEL + (255,))
    sparkle4(d, w - 48, h / 2, 16, YEL + (255,))
    return im


def build_panel():
    im = Image.new("RGBA", (VW, VH - PANEL_Y), PANEL + (255,))
    return im

# ------------------------------------------------------------------ card content
def ground_shadow(d, cx, cy, w):
    d.ellipse([cx - w / 2, cy - 14, cx + w / 2, cy + 14], fill=(200, 170, 110, 120))


def pill(d, cx, cy, text, bg, fg=(255, 255, 255), size=40):
    f = nfont(size, 800)
    tw = f.getlength(text)
    d.rounded_rectangle([cx - tw / 2 - 34, cy - 30, cx + tw / 2 + 34, cy + 30], radius=30, fill=bg + (255,))
    d.text((cx, cy + 1), text, font=f, fill=fg, anchor="mm")


def paste_center(layer, im, cx, cy, scale=1.0, rot=0.0):
    if scale <= 0.02: return
    if abs(scale - 1) > 0.01:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    if abs(rot) > 0.3:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    layer.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))


# ------------------------------------------------------------------ captions
INTERACTIVE = re.compile(r"(your (turn|pick|guess)|point to|what do you think|can you|guess|\?$)", re.I)

def split_captions(text):
    parts = re.findall(r"[^,.!?;:]+[,.!?;:]*(?:\.\.\.)?", text)
    out, cur = [], ""
    for p in parts:
        p = p.strip()
        if not p: continue
        if len(cur) + len(p) < (80 if WIDE else 46):
            cur = (cur + " " + p).strip()
        else:
            if cur: out.append(cur)
            cur = p
    if cur: out.append(cur)
    return out or [text]


def draw_progress(frame, frac):
    d = ImageDraw.Draw(frame)
    (x0, x1), y = PROG_X, PROG_Y
    d.rounded_rectangle([x0, y - 5, x1, y + 5], radius=5, fill=(43, 68, 102))
    xe = x0 + (x1 - x0) * max(0.0, min(1.0, frac))
    if xe > x0 + 6:
        d.rounded_rectangle([x0, y - 5, xe, y + 5], radius=5, fill=(246, 185, 46))

# ------------------------------------------------------------------ main
GESTURE_FOR_TAG = {None: "present", "whispers": "whisper", "excited": "cheer", "amazed": "cheer",
                   "curious": "present", "gasps": "cheer", "laughs": "wave", "giggles": "wave",
                   "softly": "present", "playfully": "wave"}
EXPR_FOR_TAG = {None: "normal", "whispers": "half", "excited": "star", "amazed": "star", "curious": "normal",
                "gasps": "wide", "laughs": "happy", "giggles": "happy", "softly": "happy", "playfully": "happy"}


def paste_clip(frame, im, x, y):
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(VW, x + im.width), min(VH, y + im.height)
    if x1 > x0 and y1 > y0:
        frame.alpha_composite(im.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))
