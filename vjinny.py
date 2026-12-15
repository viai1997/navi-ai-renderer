"""Vector 'ASK JINNY' character in clean sticker style (navy outlines, cel shading).

VJinny().frame(t, mouth, expr, gesture, blink, tilt) -> RGBA layer (W x H), anchor HEAD=(cx, cy).
"""
import math
from PIL import Image, ImageDraw, ImageFilter

SS = 2
W, H = 640, 700
HX, HY = 320, 260          # head centre (1x)

NAVY = (20, 36, 66, 255)
WHITE = (250, 252, 255, 255)
SHADE = (214, 228, 242, 255)
ORANGE = (255, 176, 40, 255)
ORANGE_D = (240, 140, 30, 255)
BALL = (255, 132, 48, 255)
YELLOW = (255, 198, 46, 255)
CYAN = (78, 230, 240, 255)
TEAL = (24, 140, 168, 255)
VISOR_T = (38, 70, 110)
VISOR_B = (12, 28, 58)
PINK = (255, 128, 150, 255)
ARM = (220, 232, 245, 255)
OL = 7                      # outline width (1x)


def s(v):
    return int(round(v * SS))


def sparkle4(d, cx, cy, r, fill):
    pts = []
    for i in range(8):
        rr = r if i % 2 == 0 else r * 0.32
        a = -math.pi / 2 + i * math.pi / 4
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def _glove(pose):
    """Glove sprite drawn fingers-up, wrist at bottom-centre. Returns (img, wrist_xy) at SS scale."""
    w, h = s(170), s(210)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx, wy = w // 2, h - s(18)
    pc = (cx, wy - s(48))          # palm centre

    def capsule(x0, y0, x1, y1, r, fill, outline=True):
        if outline:
            d.line([x0, y0, x1, y1], fill=NAVY, width=int(2 * r + s(OL) * 1.1))
            for (x, y) in ((x0, y0), (x1, y1)):
                d.ellipse([x - r - s(OL) * 0.55, y - r - s(OL) * 0.55, x + r + s(OL) * 0.55, y + r + s(OL) * 0.55], fill=NAVY)
        d.line([x0, y0, x1, y1], fill=fill, width=int(2 * r))
        for (x, y) in ((x0, y0), (x1, y1)):
            d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    fr = s(10)
    if pose == "open":
        fingers = [(-24, -40, -34, -78), (-8, -46, -10, -90), (8, -46, 12, -88), (22, -40, 32, -74)]
        thumb = (-30, -6, -50, -28)
    elif pose == "point":
        fingers = [(-4, -44, -4, -96)]
        thumb = (-26, -10, -36, -30)
    else:  # relaxed
        fingers = [(-18, -40, -22, -66), (-4, -44, -4, -72), (10, -42, 14, -68)]
        thumb = (-28, -8, -44, -24)
    # outlines first (all), then fills, so fingers merge into palm
    parts = [(pc[0] + s(a), pc[1] + s(b), pc[0] + s(c), pc[1] + s(e)) for (a, b, c, e) in fingers]
    tp = (pc[0] + s(thumb[0]), pc[1] + s(thumb[1]), pc[0] + s(thumb[2]), pc[1] + s(thumb[3]))
    pr = s(30)
    o = s(OL) * 0.55
    d.ellipse([pc[0] - pr - o, pc[1] - pr - o, pc[0] + pr + o, pc[1] + pr + o], fill=NAVY)
    for p in parts + [tp]:
        capsule(*p, fr, WHITE, outline=True)
    if pose != "open":
        # curled knuckles bump for point/relaxed
        d.ellipse([pc[0] - s(26) - o, pc[1] - s(40) - o, pc[0] + s(26) + o, pc[1] - s(10) + o], fill=NAVY)
    for p in parts + [tp]:
        capsule(*p, fr, WHITE, outline=False)
    d.ellipse([pc[0] - pr, pc[1] - pr, pc[0] + pr, pc[1] + pr], fill=WHITE)
    if pose != "open":
        d.ellipse([pc[0] - s(26), pc[1] - s(40), pc[0] + s(26), pc[1] - s(10)], fill=WHITE)
        d.arc([pc[0] - s(20), pc[1] - s(36), pc[0] + s(4), pc[1] - s(14)], 200, 340, fill=NAVY, width=s(3))
    # finger crease lines (cartoon glove)
    d.arc([pc[0] - s(14), pc[1] - s(10), pc[0] + s(14), pc[1] + s(22)], 210, 330, fill=(190, 205, 225), width=s(3))
    # yellow cuff
    cw, chh = s(40), s(15)
    cy = pc[1] + pr - s(4)
    d.rounded_rectangle([cx - cw - o, cy - o, cx + cw + o, cy + chh * 2 + o], radius=s(10), fill=NAVY)
    d.rounded_rectangle([cx - cw, cy, cx + cw, cy + chh * 2], radius=s(10), fill=YELLOW)
    d.line([cx - cw + s(6), cy + chh, cx + cw - s(6), cy + chh], fill=(230, 160, 20), width=s(3))
    wx, wy = cx, cy + chh * 2 - s(6)
    R = s(150)
    sq = Image.new("RGBA", (2 * R, 2 * R), (0, 0, 0, 0))
    sq.alpha_composite(im, (R - wx, R - wy))
    return sq, (R, R)


class VJinny:
    def __init__(self):
        self.gloves = {p: _glove(p) for p in ("open", "point", "relaxed")}

    # --------------------------------------------------------------- pieces
    def _arm(self, d, im, sx, sy, ang, length, side, pose, hand_rot_extra=0):
        a = math.radians(ang)
        ex = sx + math.sin(a) * length * side
        ey = sy + math.cos(a) * length
        # tube with outline
        d.line([s(sx), s(sy), s(ex), s(ey)], fill=NAVY, width=s(26))
        d.line([s(sx), s(sy), s(ex), s(ey)], fill=ARM, width=s(26 - 2 * OL + 2))
        g, (wx, wy) = self.gloves[pose]
        if side < 0:
            g = g.transpose(Image.FLIP_LEFT_RIGHT)
        rot = math.degrees(a) * side + 180 + hand_rot_extra * side
        gr = g.rotate(rot, resample=Image.BICUBIC, center=(wx, wy))
        return gr, (int(s(ex) - wx), int(s(ey) - wy))

    def frame(self, t, mouth=0.0, expr="normal", gesture="present", blink=0.0, tilt=0.0, look=(0, 0)):
        im = Image.new("RGBA", (s(W), s(H)), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        bx, by = HX, HY + 178        # body centre
        o = OL

        # little legs / thrusters
        for k, dx in enumerate((-22, 0, 22)):
            ln = 16 + 5 * math.sin(t * 8 + k)
            d.line([s(bx + dx), s(by + 50), s(bx + dx), s(by + 50 + ln)], fill=NAVY, width=s(14))
            d.line([s(bx + dx), s(by + 50), s(bx + dx), s(by + 50 + ln)], fill=WHITE, width=s(7))

        # arms + gloves (behind body)
        wob = math.sin(t * 2.4)
        G = {   # (angle, pose, finger-rot, length) for left, right
            "present": ((62 + wob * 5, "open", 105, 96), (62 - wob * 5, "open", 105, 96)),
            "wave":    ((60 + wob * 4, "open", 105, 96), (118, "open", -20 + math.sin(t * 10) * 18, 150)),
            "point":   ((62 + wob * 4, "open", 105, 96), (40 + wob * 3, "point", 0, 104)),
            "cheer":   ((132 + math.sin(t * 9) * 6, "open", -10, 150), (132 + math.sin(t * 9 + 1) * 6, "open", -10, 150)),
            "whisper": ((45 + wob * 3, "open", 105, 96), (153, "open", 15, 108)),
            "think":   ((45 + wob * 3, "open", 105, 96), (237, "relaxed", 30, 97)),
            "shrug":   ((100 + wob * 4, "open", -40, 110), (100 - wob * 4, "open", -40, 110)),
        }
        (la, lp, lr, ll), (ra, rp, rr, rl) = G.get(gesture, G["present"])
        sh_y = by - 18
        front = []
        for (ang, pose, extra, length, side) in ((la, lp, lr, ll, -1), (ra, rp, rr, rl, 1)):
            g, pos = self._arm(d, im, bx + side * 62, sh_y, ang, length, side, pose, extra)
            if (gesture in ("whisper", "think", "wave", "cheer") and side > 0) or gesture == "cheer":
                front.append((g, pos))
            else:
                im.alpha_composite(g, pos)

        # body
        d.ellipse([s(bx - 80 - o / 2), s(by - 62 - o / 2), s(bx + 80 + o / 2), s(by + 62 + o / 2)], fill=NAVY)
        d.ellipse([s(bx - 80 + o / 2), s(by - 62 + o / 2), s(bx + 80 - o / 2), s(by + 62 - o / 2)], fill=WHITE)
        d.chord([s(bx - 72), s(by - 40), s(bx + 72), s(by + 56)], 20, 160, fill=SHADE)
        # badge
        d.ellipse([s(bx - 30), s(by - 28), s(bx + 30), s(by + 32)], fill=NAVY)
        d.ellipse([s(bx - 25), s(by - 23), s(bx + 25), s(by + 27)], fill=YELLOW)
        sparkle4(d, s(bx), s(by + 2), s(18), WHITE)

        # head group
        hg = Image.new("RGBA", (s(W), s(H)), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hg)
        hx, hy = HX, HY
        # antenna
        ax0, ay0 = hx + 18, hy - 128
        sway = math.sin(t * 3.5) * 6
        pts = [(ax0 + (30 + sway) * (k / 10) ** 1.2, ay0 - 52 * math.sin(k / 10 * math.pi / 2)) for k in range(11)]
        hd.line([(s(x), s(y)) for x, y in pts], fill=NAVY, width=s(7), joint="curve")
        bxx, byy = pts[-1][0] + 6, pts[-1][1] - 14
        hd.ellipse([s(bxx - 19), s(byy - 19), s(bxx + 19), s(byy + 19)], fill=NAVY)
        hd.ellipse([s(bxx - 13), s(byy - 13), s(bxx + 13), s(byy + 13)], fill=BALL)
        hd.ellipse([s(bxx - 7), s(byy - 9), s(bxx + 2), s(byy - 1)], fill=(255, 220, 120))
        # ear pods
        for side in (-1, 1):
            ex = hx + side * 168
            hd.rounded_rectangle([s(ex - 26 - o / 2), s(hy - 52 - o / 2), s(ex + 26 + o / 2), s(hy + 52 + o / 2)],
                                 radius=s(24), fill=NAVY)
            hd.rounded_rectangle([s(ex - 26 + o / 2), s(hy - 52 + o / 2), s(ex + 26 - o / 2), s(hy + 52 - o / 2)],
                                 radius=s(20), fill=ORANGE)
            hd.rounded_rectangle([s(ex + side * 4 - 8), s(hy - 40), s(ex + side * 4 + 8), s(hy + 40)],
                                 radius=s(8), fill=ORANGE_D)
        # shell
        hw, hh = 172, 136
        hd.rounded_rectangle([s(hx - hw - o / 2), s(hy - hh - o / 2), s(hx + hw + o / 2), s(hy + hh + o / 2)],
                             radius=s(118), fill=NAVY)
        hd.rounded_rectangle([s(hx - hw + o / 2), s(hy - hh + o / 2), s(hx + hw - o / 2), s(hy + hh - o / 2)],
                             radius=s(112), fill=WHITE)
        hd.rounded_rectangle([s(hx - hw + 18), s(hy - hh + 40), s(hx + hw - 6), s(hy + hh - 8)],
                             radius=s(100), fill=SHADE)
        hd.rounded_rectangle([s(hx - hw + o), s(hy - hh + o), s(hx + hw - 20), s(hy + hh - 26)],
                             radius=s(104), fill=WHITE)
        # visor (vertical gradient)
        vw, vh = 140, 96
        vis = Image.new("RGBA", (s(2 * vw), s(2 * vh)), (0, 0, 0, 0))
        grad = Image.new("RGBA", vis.size)
        gd = ImageDraw.Draw(grad)
        for yy in range(vis.height):
            f = yy / vis.height
            c = tuple(int(VISOR_T[i] * (1 - f) + VISOR_B[i] * f) for i in range(3)) + (255,)
            gd.line([0, yy, vis.width, yy], fill=c)
        msk = Image.new("L", vis.size, 0)
        ImageDraw.Draw(msk).rounded_rectangle([0, 0, vis.width - 1, vis.height - 1], radius=s(84), fill=255)
        vis.paste(grad, (0, 0), msk)
        hd.rounded_rectangle([s(hx - vw - o / 2), s(hy - vh - o / 2 + 4), s(hx + vw + o / 2), s(hy + vh + o / 2 + 4)],
                             radius=s(88), fill=NAVY)
        hg.alpha_composite(vis, (s(hx - vw), s(hy - vh + 4)))
        hd.arc([s(hx - vw + 18), s(hy - vh + 16), s(hx + vw - 18), s(hy + vh)], 200, 250, fill=(70, 110, 160), width=s(5))
        # face
        lx, ly = look
        ey = hy + 4 + ly * 4
        for side in (-1, 1):
            ex = hx + side * 62 + lx * 6
            self._eye(hd, ex, ey, expr, blink, side)
            hd.ellipse([s(ex + side * 12 - 18), s(ey + 34), s(ex + side * 12 + 18), s(ey + 46)], fill=PINK)
        self._mouth(hd, hx + lx * 4, hy + 52, mouth, expr)
        if abs(tilt) > 0.05:
            hg = hg.rotate(tilt, center=(s(hx), s(hy + 120)), resample=Image.BICUBIC)
        im.alpha_composite(hg)
        for g, pos in front:
            im.alpha_composite(g, pos)
        return im.resize((W, H), Image.LANCZOS)

    def _eye(self, d, ex, ey, expr, blink, side):
        if expr == "happy":
            d.arc([s(ex - 22), s(ey - 14), s(ex + 22), s(ey + 22)], 200, 340, fill=CYAN, width=s(8))
            return
        if expr == "star":
            sparkle4(d, s(ex), s(ey), s(30), CYAN)
            return
        rw, rh = 22, 28
        if expr == "wide":
            rw, rh = 25, 32
        if expr == "half":
            rh *= 0.55
        rh = max(3, rh * (1 - blink))
        d.ellipse([s(ex - rw), s(ey - rh), s(ex + rw), s(ey + rh)], fill=CYAN)
        if rh > 8:
            iw, ih = rw * 0.62, rh * 0.66
            d.ellipse([s(ex - iw), s(ey - ih + 2), s(ex + iw), s(ey + ih + 2)], fill=TEAL)
            d.ellipse([s(ex - iw * 0.5), s(ey - ih * 0.4 + 4), s(ex + iw * 0.5), s(ey + ih * 0.6 + 4)], fill=(14, 70, 100, 255))
            d.ellipse([s(ex - rw * 0.62), s(ey - rh * 0.7), s(ex - rw * 0.02), s(ey - rh * 0.12)], fill=WHITE)
            d.ellipse([s(ex + rw * 0.18), s(ey + rh * 0.25), s(ex + rw * 0.5), s(ey + rh * 0.55)], fill=WHITE)
        if expr == "half":
            d.line([s(ex - rw - 2), s(ey - rh), s(ex + rw + 2), s(ey - rh)], fill=(38, 70, 110), width=s(6))

    def _mouth(self, d, mx, my, mo, expr):
        mo = max(0.0, min(1.0, mo))
        if expr == "wide":
            mo = max(mo, 0.6)
        if mo < 0.08 and expr != "wide":
            d.arc([s(mx - 20), s(my - 14), s(mx + 20), s(my + 10)], 20, 160, fill=CYAN, width=s(5))
            return
        w = 22 - 4 * mo
        h = 8 + 20 * mo
        box = [s(mx - w), s(my - h * 0.35), s(mx + w), s(my + h)]
        d.chord([box[0] - s(3), box[1] - s(3), box[2] + s(3), box[3] + s(3)], 0, 180, fill=CYAN)
        d.rectangle([box[0] - s(3), box[1] - s(3), box[2] + s(3), box[1] + (box[3] - box[1]) // 2], fill=CYAN)
        d.chord(box, 0, 180, fill=(10, 18, 36))
        d.rectangle([box[0], box[1], box[2], box[1] + (box[3] - box[1]) // 2], fill=(10, 18, 36))
        tw = w * 0.62
        d.chord([s(mx - tw), s(my + h * 0.25), s(mx + tw), s(my + h * 1.0)], 180, 360, fill=PINK)
        d.rectangle([s(mx - tw), s(my + h * 0.62), s(mx + tw), s(my + h * 0.98)], fill=PINK)
        # clip tongue bottom back to mouth shape
        d.arc([box[0] - s(1), box[1] - s(1), box[2] + s(1), box[3] + s(1)], 0, 180, fill=CYAN, width=s(4))


if __name__ == "__main__":
    j = VJinny()
    poses = [("normal", "present", 0.0), ("happy", "wave", 0.5), ("normal", "point", 0.3),
             ("star", "cheer", 0.7), ("half", "whisper", 0.2), ("wide", "think", 0.6)]
    sheet = Image.new("RGBA", (W * 3, H * 2), (170, 236, 228, 255))
    for i, (e, g, m) in enumerate(poses):
        sheet.alpha_composite(j.frame(1.0 + i, mouth=m, expr=e, gesture=g, tilt=4), ((i % 3) * W, (i // 3) * H))
    sheet.convert("RGB").save("vsheet.png")
