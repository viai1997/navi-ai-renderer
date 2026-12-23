"""Drawn Indian kitchen: wall (behind people) and counter with stove + steel pan of milk (in front). 1080x1920."""
import math, random, os, sys
import numpy as np, cv2
import stage, pot as P
W, H = 1080, 1920


def brass(x, y, k, kind):
    a, b, l = "#d79a3a", "#a86c1f", "#f4cf7a"
    if kind == "lota":
        return f'<g transform="translate({x} {y}) scale({k})"><path d="M -34 -92 H 34 L 26 -74 Q 62 -56 60 -28 Q 56 0 24 0 H -24 Q -56 0 -60 -28 Q -62 -56 -26 -74 Z" fill="{a}" stroke="#3b2214" stroke-width="6"/><path d="M -44 -34 Q -44 -54 -24 -62" stroke="{l}" stroke-width="8" fill="none" stroke-linecap="round"/><path d="M -58 -22 Q 0 -8 58 -22" stroke="{b}" stroke-width="5" fill="none"/></g>'
    if kind == "dabba":
        s = "".join(f'<rect x="-46" y="{-44*(i+1)}" width="92" height="42" rx="8" fill="#c9d0db" stroke="#2a2430" stroke-width="6"/><path d="M -32 {-44*i-34} V {-44*i-12}" stroke="#f3f6fa" stroke-width="8" stroke-linecap="round"/>' for i in range(3))
        return f'<g transform="translate({x} {y}) scale({k})">{s}<path d="M -56 0 V -146 Q 0 -190 56 -146 V 0" fill="none" stroke="#2a2430" stroke-width="7"/></g>'
    c = {"red": "#c4442e", "turmeric": "#eaa31f", "green": "#5d8f3b"}[kind]
    return f'<g transform="translate({x} {y}) scale({k})"><rect x="-38" y="-96" width="76" height="96" rx="12" fill="#e9f0f2" stroke="#2a2430" stroke-width="6"/><rect x="-33" y="-66" width="66" height="61" rx="8" fill="{c}"/><rect x="-42" y="-116" width="84" height="26" rx="8" fill="#8a4a2c" stroke="#2a2430" stroke-width="6"/></g>'


def wall():
    b = P._bg(False); i = b.index("<rect y=\"1240\""); b = b[:i]
    s = ""
    for y, L in ((330, [("dabba", 120, .95), ("turmeric", 270, 1), ("red", 385, 1), ("green", 500, 1), ("lota", 640, 1.05), ("lota", 800, .85), ("dabba", 950, .95)]),):
        for k, x, q in L: s += brass(x, y, q, k)
        s += f'<rect x="30" y="{y}" width="1020" height="26" rx="6" fill="#8a4a2c" stroke="#3b2214" stroke-width="6"/><path d="M 130 {y+26} L 130 {y+80} L 190 {y+26} M 950 {y+26} L 950 {y+80} L 890 {y+26}" stroke="#3b2214" stroke-width="9" fill="none"/>'
    return b + s + "</svg>"


def front(px=330, foam=0.0, flame=True):
    """counter, stove and whole steel pan centred at px; foam 0..1 = milk spilling over"""
    y = 1290; b = f'<rect y="{y}" width="1080" height="{H-y}" fill="#7a3f2c"/><rect y="{y}" width="1080" height="30" fill="#a9674a"/><rect y="{y+30}" width="1080" height="10" fill="#4c241a"/>'
    b += f'<rect x="{px-265}" y="{y-48}" width="530" height="64" rx="20" fill="#2b2730" stroke="#17141b" stroke-width="7"/><path d="M {px-180} {y-84} V {y-48} M {px+180} {y-84} V {y-48} M {px-60} {y-80} V {y-48} M {px+60} {y-80} V {y-48}" stroke="#17141b" stroke-width="20"/><path d="M {px-215} {y-90} H {px+215}" stroke="#17141b" stroke-width="18" stroke-linecap="round"/>'
    if flame:
        for i in range(9):
            x = px - 150 + i * 37; b += f'<path d="M {x-14} {y-48} Q {x-16} {y-72} {x} {y-88} Q {x+16} {y-72} {x+14} {y-48} Z" fill="#2f8fe0"/><path d="M {x-7} {y-48} Q {x-7} {y-62} {x} {y-72} Q {x+7} {y-62} {x+7} {y-48} Z" fill="#c9efff"/>'
    t, bt = y - 330, y - 98
    b += f'<path d="M {px+196} {t+60} H {px+390} Q {px+420} {t+60} {px+420} {t+84} Q {px+420} {t+106} {px+390} {t+106} H {px+196} Z" fill="#2f2a35" stroke="#1e1822" stroke-width="7"/>'
    b += f'<ellipse cx="{px}" cy="{t}" rx="212" ry="46" fill="#8d95a3" stroke="#1e1822" stroke-width="7"/><ellipse cx="{px}" cy="{t+14}" rx="190" ry="34" fill="#fdf8ef"/>'
    b += f'<path d="M {px-212} {t} Q {px} {t+92} {px+212} {t} L {px+200} {bt-30} Q {px+196} {bt} {px+160} {bt} H {px-160} Q {px-196} {bt} {px-200} {bt-30} Z" fill="#c3cad6" stroke="#1e1822" stroke-width="7" stroke-linejoin="round"/><path d="M {px-176} {t+58} L {px-168} {bt-34}" stroke="#f3f6fb" stroke-width="16" stroke-linecap="round"/><path d="M {px+150} {t+66} L {px+146} {bt-30}" stroke="#9aa3b2" stroke-width="22" stroke-linecap="round"/>'
    if foam > 0:
        r = random.Random(6); D = []
        for i in range(150):
            a = r.uniform(-1, 1); D.append((px + a * 205, t + 26 * (1 - a * a) - r.random() * (120 * foam * (1 - .75 * a * a)) , r.uniform(20, 40)))
        for x0, L in ((-190, 210), (-95, 150), (30, 95), (120, 240), (185, 170)):
            for j in range(int(L * foam / 15)):
                D.append((px + x0 + r.uniform(-20, 20), t + 40 * (1 - (x0 / 212) ** 2) + j * 15, r.uniform(20, 34) * (1 - .3 * j * 15 / L)))
        D.sort(key=lambda q: q[1]); b += "".join(f'<circle cx="{x:.0f}" cy="{q:.0f}" r="{z+6:.0f}" fill="#4a3540"/>' for x, q, z in D) + "".join(f'<circle cx="{x:.0f}" cy="{q:.0f}" r="{z:.0f}" fill="{"#fffdf8" if i % 4 else "#f1e6da"}"/>' for i, (x, q, z) in enumerate(D))
        if foam > .6: b += f'<path d="M {px-250} {y+6} Q {px-240} {y-26} {px-120} {y-22} Q {px} {y-34} {px+130} {y-22} Q {px+260} {y-28} {px+262} {y+8} Q {px+200} {y+44} {px+120} {y+22} Q {px+10} {y+52} {px-110} {y+24} Q {px-220} {y+44} {px-250} {y+6} Z" fill="#fffdf8" stroke="#4a3540" stroke-width="6"/>'
    return stage.svg(b, W, H)


def compose(person, x, y, h, mirror=False, **f):
    """person: BGRA cut-out; x centre, y bottom, h height"""
    im = cv2.cvtColor(stage.raster(wall(), 1.0), cv2.COLOR_BGRA2BGR)
    if person is not None:
        q = person[:, ::-1] if mirror else person; k = h / q.shape[0]; q = cv2.resize(P.pm(q), None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        import engine as E; E.over(im, q, int(x - q.shape[1] / 2), int(y - h))
    P.over(im, P.pm(stage.raster(front(**f), 1.0))); return im
