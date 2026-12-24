"""Portrait science insert for the Ask Jinny honeybee lesson. Coordinates in stage pixels."""

from functools import lru_cache
from math import atan2, cos, degrees, pi, sin
from random import Random

from PIL import Image, ImageDraw, ImageFilter

INK = "#352237"
GOLD = "#ffbc27"
CREAM = "#fff6c9"
CUES = (
    "secret",
    "flowers",
    "dance",
    "nectar",
    "waggle run",
    "turn left",
    "straight up",
    "right of up",
    "sun moves",
    "water",
    "your turn",
    "close or far",
    "farther",
    "sweet secret",
)


def matches(beats):
    return len(beats) == len(CUES) and all(
        cue in " ".join(b["text"].lower().split()) for b, cue in zip(beats, CUES)
    )


def disk(d, x, y, r, fill, edge=None, w=3):
    d.ellipse((x - r, y - r, x + r, y + r), fill, edge, w)


def flower(d, x, y, r, color):
    d.line((x, y, x + r * 0.2, y + 4 * r), "#126958", max(4, int(r * 0.16)))
    for j in range(10):
        a = j * pi / 5
        disk(d, x + r * 0.64 * cos(a), y + r * 0.64 * sin(a), r * 0.35, color)
    disk(d, x, y, r * 0.44, "#e57d22")
    disk(d, x, y - r * 0.07, r * 0.35, "#ffce3b")
    for j in range(14):
        disk(
            d,
            x + r * 0.25 * cos(j * 2.4),
            y + r * 0.22 * sin(j * 2.4),
            r * 0.034,
            "#aa5025",
        )


@lru_cache(maxsize=2)
def layers(hive):
    rng = Random(29)
    back = Image.new("RGBA", (1380, 1560))
    d = ImageDraw.Draw(back)
    top, bottom = (
        ((87, 35, 53), (239, 122, 30)) if hive else ((36, 155, 179), (255, 246, 166))
    )
    for y in range(back.height):
        d.line(
            (0, y, 1380, y),
            tuple(round(a + (b - a) * y / 1450) for a, b in zip(top, bottom)),
        )
    near = Image.new("RGBA", back.size)
    n = ImageDraw.Draw(near)
    if hive:
        for i in range(14):
            for j in range(-1, 13):
                x, y = 108 * i, 125 * j + 62.5 * (i % 2)
                for r, c in [
                    (72, "#f39a2b"),
                    (65, "#ffd270"),
                    (58, "#9e431f"),
                    (51, rng.choice(["#ce5e1a", "#bd501b", "#df7622"])),
                ]:
                    d.polygon(
                        [
                            (x + r * cos(k * pi / 3), y + r * sin(k * pi / 3))
                            for k in range(6)
                        ],
                        c,
                    )
                d.arc((x - 49, y - 49, x + 49, y + 49), 40, 135, "#ffc341", 6)
        back = Image.blend(back, Image.new("RGBA", back.size, "#582437"), 0.32)
    else:
        for j, c in enumerate(["#80c895", "#45ad84", "#238673"]):
            for x in range(-50, 1550, 320):
                disk(d, x, 1160 + 185 * j + rng.randrange(150), 360, c)
        for i in range(44):
            flower(
                d,
                rng.randrange(1380),
                rng.randrange(960, 1520),
                rng.randrange(22, 66),
                rng.choice(["#ffa695", CREAM, "#ffda65"]),
            )
        for x in range(0, 1500, 165):
            flower(
                n,
                x,
                rng.randrange(1240, 1500),
                rng.randrange(90, 164),
                rng.choice(["#ff8071", CREAM]),
            )
    for _ in range(60):
        x, y = rng.randrange(1380), rng.randrange(1560)
        disk(n, x, y, rng.randrange(3, 19), (255, 240, 143, 100))
    return back.filter(ImageFilter.GaussianBlur(2 if hive else 9)), near.filter(
        ImageFilter.GaussianBlur(6)
    )


@lru_cache(maxsize=24)
def insect(phase, folded):
    im = Image.new("RGBA", (440, 440))
    d = ImageDraw.Draw(im)
    for sign in (-1, 1):
        for i in range(3):
            y = 167 + 43 * i
            d.line(
                [
                    (220, y),
                    (220 + sign * 84, y + 24),
                    (220 + sign * 110, y - 16 + 22 * i),
                ],
                INK,
                8,
            )
        d.line((220, 124, 220 + sign * 55, 58, 220 + sign * 78, 50), INK, 6)
        disk(d, 220 + sign * 78, 50, 8, INK)
    d.ellipse((148, 173, 292, 382), GOLD, INK, 9)
    for y in (240, 285, 330):
        d.arc((144, y - 56, 296, y + 28), 17, 163, INK, 20)
    disk(d, 220, 192, 67, "#ec8b23", INK, 9)
    for s in (-1, 1):
        for h in (0, 1):
            wing = Image.new("RGBA", im.size)
            w = ImageDraw.Draw(wing)
            w.ellipse((174, 173, 266, 347 - h * 45), (221, 252, 255, 204), INK, 6)
            w.line((220, 188, 220, 315 - h * 45), "#60abb5", 4)
            im.alpha_composite(
                wing.rotate(
                    s
                    * (
                        (11 + 7 * h)
                        if folded
                        else 38 + 27 * h + 12 * sin(phase * pi / 6)
                    ),
                    center=(220, 187),
                    resample=Image.Resampling.BICUBIC,
                )
            )
    disk(d, 220, 133, 72, "#ffce45", INK, 8)
    for x in (188, 252):
        disk(d, x, 122, 21, INK)
        disk(d, x - 5, 115, 7, "white")
    d.arc((199, 138, 241, 166), 0, 180, INK, 6)
    return im


def bee(im, x, y, size, angle, t, folded=False):
    sprite = insect(int(t * 24) % 12, folded).resize(
        (size, size), Image.Resampling.LANCZOS
    )
    sprite = sprite.rotate(-angle, Image.Resampling.BICUBIC, expand=True)
    pos = (int(x - sprite.width / 2), int(y - sprite.height / 2))
    shade = Image.new("RGBA", sprite.size, INK)
    shade.putalpha(
        sprite.getchannel("A")
        .filter(ImageFilter.GaussianBlur(10))
        .point(lambda a: a // 3)
    )
    im.alpha_composite(shade, (pos[0] + 6, pos[1] + 17))
    im.alpha_composite(sprite, pos)


def path(p):
    # Both straight runs go UP. Alternate the return side, never reverse the message.
    side = 1 if p % 2 < 1 else -1
    q = p % 1
    if q < 0.45:
        return 10 * sin(12 * pi * q / 0.45), 168 - 336 * q / 0.45
    a = (q - 0.45) / 0.55 * pi
    return side * 260 * sin(a), -168 * cos(a)


def paint(im, i, u, t, font, style="meadow"):
    hive = i in (2, 4, 5, 6, 7, 8, 10, 11) or (i == 3 and u > 0.58)
    back, front = layers(hive)
    dx = sin(0.8 * t) * 115
    im.paste(back, (-150 + int(0.21 * dx), -40))
    d = ImageDraw.Draw(im)

    def title(y, msg, size=50):
        f = font(size)
        half = d.textlength(msg, font=f) / 2 + 35
        d.rounded_rectangle((540 - half, y - 47, 540 + half, y + 47), 42, INK)
        d.text((540, y - 3), msg, font=f, fill=CREAM, anchor="mm")

    if hive:
        direction = 0 if i < 7 else (38 if i == 7 else 38 - 27 * u if i == 8 else 0)
        a = direction * pi / 180

        def point(p):
            x, y = path(p)
            return 540 + x * cos(a) - y * sin(a), 730 + x * sin(a) + y * cos(a)

        p = {4: 0.45 * u, 5: 0.45 + 1.55 * u, 11: 0.44 * u}.get(i, 2 * u)
        for k in range(100):
            x, y = point(k / 50)
            disk(d, x, y, 8 if k / 50 < p else 5, CREAM if k / 50 < p else "#ffa941")
        if i in (6, 7, 8):
            # Reference arrow on the comb, separate from the outdoor sun.
            d.line((540, 730, 540, 414), CREAM, 7)
            d.polygon([(540, 382), (520, 420), (560, 420)], CREAM)
            d.line((540, 730, 540 + 320 * sin(a), 730 - 320 * cos(a)), "#60f6ed", 12)
            title(
                304,
                ("UP = TOWARD THE SUN", "RIGHT OF THE SUN", "THE ANGLE CHANGES")[i - 6],
                42,
            )
        else:
            title(
                332,
                {
                    2: "THEY DANCE!",
                    3: "BACK TO THE HIVE",
                    4: "THE WAGGLE RUN",
                    5: "RIGHT, THEN LEFT",
                    10: "YOUR TURN!",
                    11: "NEAR OR FAR?",
                }[i],
            )
        x, y = point(p)
        angle = direction + 14 * sin(27 * t)
        if p % 1 >= 0.45:
            x1, y1 = point(p + 0.002)
            angle = degrees(atan2(x1 - x, y - y1))
        bee(im, x, y, 255, angle, t, folded=True)
        if i in (6, 7, 8):
            # Overhead inset: destination fixed, sun bearing changes. The angle
            # between the two rays equals the tilt on the vertical comb.
            mx, my = 755, 1320
            target = 0 if i == 6 else 38 * pi / 180
            sun = target - a
            d.rounded_rectangle((471, 1036, 1010, 1402), 48, "#143d50", CREAM, 5)
            d.text((741, 1080), "OUTSIDE", font=font(32), fill=CREAM, anchor="mm")
            for bearing, col in ((sun, GOLD), (target, "#60f6ed")):
                d.line(
                    (mx, my, mx + 155 * sin(bearing), my - 155 * cos(bearing)), col, 9
                )
            disk(d, mx + 185 * sin(sun), my - 185 * cos(sun), 24, GOLD)
            fx, fy = mx + 117 * sin(target), my - 117 * cos(target)
            for k in range(6):
                disk(
                    d,
                    fx + 18 * cos(k * pi / 3),
                    fy + 18 * sin(k * pi / 3),
                    12,
                    "#ff9d8a",
                )
            disk(d, fx, fy, 12, CREAM)
            disk(d, mx, my, 15, CREAM)
            d.text((mx, my + 40), "HIVE", font=font(27), anchor="mm", fill=CREAM)
        elif i in (4, 5, 11):
            d.text(
                (719, 1200),
                "ON THE COMB",
                font=font(39),
                anchor="mm",
                fill=CREAM,
                stroke_width=4,
                stroke_fill=INK,
            )
    else:
        disk(d, 857, 435, 102, "#ffe993")
        disk(d, 857, 435, 83, "#ffcf50")
        x = 535 + int(dx * 0.47)
        flower(d, x, 969, 205, "#ff8776" if style == "meadow" else "#fff1cf")
        if i == 9:
            d.ellipse((180, 844, 910, 1100), "#4bcce2", CREAM, 12)
            for r in (60, 120, 180):
                d.ellipse(
                    (540 - r, 924 - r * 0.38, 540 + r, 924 + r * 0.38),
                    None,
                    "#a8f9ff",
                    6,
                )
        title(
            327,
            {
                0: "A BEE’S SECRET",
                1: "WHERE ARE THE FLOWERS?",
                3: "NECTAR!",
                9: "WATER, TOO!",
                12: "LONGER RUN = FARTHER",
                13: "PASS IT ON!",
            }[i],
            43,
        )
        x = x + 100 * sin(3 * t)
        if i == 3:
            x += max(0, u - 0.32) * 2400
        bee(im, x, 657 + 60 * sin(4 * t), 490 if i == 0 else 345, 16 * sin(3 * t), t)
        if i in (12, 13):
            for s in (-1, 1):
                bee(
                    im,
                    540 + s * (240 + 110 * u),
                    790 + 55 * sin(4 * t + s),
                    209,
                    25 * s,
                    t,
                )
    if style == "meadow" and not hive:
        # Slow camera push. Foreground pollen is composited after the camera move.
        crop = int(22 + 20 * sin(t * 0.95))
        im.paste(
            im.crop((crop, crop, 1080 - crop, 1462 - crop)).resize((1080, 1462)), (0, 0)
        )
    if style == "macro":
        # Slow push towards the demonstration, leaving the header and captions clear.
        amount = int(52 * (0.5 - 0.5 * cos(pi * u)))
        if amount:
            im.paste(
                im.crop((amount, amount, 1080 - amount, 1462 - amount)).resize(
                    (1080, 1462)
                ),
                (0, 0),
            )
    im.alpha_composite(front, (-150 + int(dx), -40))


def prepare(spec, wide=False):
    """Replace only matching vertical science beats. No change to voice, music, timing or captions."""
    if wide or spec.get("bg3d") or spec.get("dump3d") or not matches(spec["beats"]):
        return False
    for beat in spec["beats"]:
        beat.update(
            props=[],
            jinny_s=[[0, 220, 1170, 0.54], [1, 220, 1170, 0.54]],
            look=[0.65, -0.65],
        )
    spec["global"] = []
    return True
