"""ASK JINNY v2 — reference style + kid-engagement layer.

Adds: synthesized SFX, Jinny hops/reaction bubbles/sparkles, countdown ring, answer reveal
(tick + confetti), syllable pops, word-glow captions, drifting clouds, star progress runner,
intro pop-in and confetti finale.

python3 askjinny2.py spec.json out.mp4
Extra spec fields per beat: "emote": icon name (optional), card.layout may also be "reveal"
with card.answer = index of the correct item.
"""
import json, math, os, random, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render import audio_env, ease, back_out, lerp
from vjinny import VJinny, W as JW, H as JH, HX, HY, sparkle4
import askjinny as A
from askjinny import (icon, nfont, pill, ground_shadow, paste_center, split_captions, INTERACTIVE,
                      paste_clip, CARD, PANEL_Y, NAVY, TEALT, YEL, ORANGE, VW, VH)
import sfx

FPS = 24
GREEN = (46, 190, 110)
CONF_COLS = [(255, 196, 46), (255, 120, 80), (46, 190, 110), (70, 170, 255), (255, 110, 170), (150, 110, 255)]

GESTURE = {None: "present", "whispers": "whisper", "excited": "cheer", "amazed": "cheer", "curious": "present",
           "gasps": "cheer", "laughs": "wave", "giggles": "wave", "softly": "present", "playfully": "wave"}
EXPR = {None: "normal", "whispers": "half", "excited": "star", "amazed": "star", "curious": "normal",
        "gasps": "wide", "laughs": "happy", "giggles": "happy", "softly": "happy", "playfully": "happy"}
EMOTE = {"curious": "red question mark", "gasps": "red exclamation mark", "excited": "glowing star",
         "amazed": "star-struck", "whispers": "shushing face", "giggles": "sparkling heart",
         "laughs": "grinning squinting face", "playfully": "sparkles"}

# ======================================================================= helpers

class Confetti:
    def __init__(self, seed=1):
        self.rnd = random.Random(seed)
        self.p = []

    def burst(self, x, y, n=60, speed=14, up=True):
        for _ in range(n):
            a = self.rnd.uniform(-math.pi, 0) if up else self.rnd.uniform(0, 2 * math.pi)
            v = self.rnd.uniform(0.4, 1.0) * speed
            self.p.append([x, y, math.cos(a) * v, math.sin(a) * v - (6 if up else 0), self.rnd.uniform(0, 360),
                           self.rnd.uniform(-12, 12), self.rnd.choice(CONF_COLS), self.rnd.uniform(10, 18), 1.0])

    def rain(self, n=6):
        for _ in range(n):
            self.p.append([self.rnd.uniform(0, VW), -20, self.rnd.uniform(-1.5, 1.5), self.rnd.uniform(3, 7),
                           self.rnd.uniform(0, 360), self.rnd.uniform(-10, 10), self.rnd.choice(CONF_COLS),
                           self.rnd.uniform(10, 18), 1.0])

    def step_draw(self, frame):
        d = ImageDraw.Draw(frame)
        alive = []
        for q in self.p:
            q[0] += q[2]; q[1] += q[3]; q[3] += 0.55; q[2] *= 0.985; q[4] += q[5]
            if q[1] > VH + 40:
                continue
            alive.append(q)
            w, h = q[7], q[7] * 0.55 * abs(math.cos(math.radians(q[4] * 2)))
            a = math.radians(q[4])
            pts = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
            pts = [(q[0] + x * math.cos(a) - y * math.sin(a), q[1] + x * math.sin(a) + y * math.cos(a)) for x, y in pts]
            d.polygon(pts, fill=q[6] + (255,))
        self.p = alive


def bubble(name, scale=1.0):
    """White speech-bubble with an icon, tail bottom-left."""
    w, h = 170, 150
    im = Image.new("RGBA", (w, h + 34), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([4, 4, w - 4, h - 4], radius=60, fill=NAVY + (255,))
    d.polygon([(34, h - 30), (70, h - 20), (20, h + 30)], fill=NAVY + (255,))
    d.rounded_rectangle([11, 11, w - 11, h - 11], radius=54, fill=(255, 255, 255, 255))
    d.polygon([(38, h - 26), (66, h - 16), (28, h + 17)], fill=(255, 255, 255, 255))
    ic = icon(name, 96, 4)
    im.alpha_composite(ic, ((w - ic.width) // 2, (h - ic.height) // 2))
    return im


def draw_progress_star(frame, frac, tt):
    A.draw_progress(frame, frac)
    d = ImageDraw.Draw(frame)
    x = A.PROG_X[0] + (A.PROG_X[1] - A.PROG_X[0]) * max(0.0, min(1.0, frac))
    y = A.PROG_Y
    d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=NAVY + (255,))
    rot = tt * 2.0
    pts = []
    for i in range(10):
        rr = 20 if i % 2 == 0 else 9
        a = -math.pi / 2 + i * math.pi / 5 + rot
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    d.polygon(pts, fill=YEL + (255,))


def draw_caption_glow(frame, text, ct, words_t):
    """Sentence caption with the currently spoken word glowing yellow-orange."""
    f = nfont(A.CAP_F, 800)
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        if f.getlength(test) <= A.CAP_W:
            cur.append(w)
        else:
            lines.append(cur); cur = [w]
    if cur:
        lines.append(cur)
    lines = lines[:A.CAP_LINES]
    base = YEL if INTERACTIVE.search(text.strip()) else (255, 255, 255)
    a = ease(ct / 0.16)
    d = ImageDraw.Draw(frame)
    cy = A.CAP_Y + (1 - a) * 16
    wi = 0
    for i, ln in enumerate(lines):
        y = cy + (i - (len(lines) - 1) / 2) * A.CAP_LH
        lw = f.getlength(" ".join(ln))
        x = VW / 2 - lw / 2
        for w in ln:
            active = wi < len(words_t) and words_t[wi][0] <= ct < words_t[wi][1]
            col = (255, 170, 60) if (active and base == YEL) else (YEL if active else base)
            if active:
                d.text((x, y - 4), w, font=f, fill=col + (int(255 * a),), anchor="lm",
                       stroke_width=2, stroke_fill=col + (int(255 * a),))
            else:
                d.text((x, y), w, font=f, fill=col + (int(255 * a),), anchor="lm")
            x += f.getlength(w + " ")
            wi += 1

# ======================================================================= card (engaging)


# ======================================================================= main
