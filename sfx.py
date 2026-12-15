"""Synthesised kid-friendly sound effects (no external assets). All mono float32 @ 44.1 kHz."""
import numpy as np
import wave

SR = 44100


def _t(d):
    return np.arange(int(SR * d)) / SR


def env(n, a=0.005, r=None):
    e = np.ones(n)
    na = max(1, int(a * SR))
    e[:na] = np.linspace(0, 1, na)
    if r:
        e *= np.exp(-np.arange(n) / (r * SR))
    return e


def pop():
    t = _t(0.11)
    f = 520 + 1400 * (t / t[-1]) ** 0.6
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return 0.55 * s * env(len(t), 0.002, 0.03)


def whoosh():
    t = _t(0.32)
    n = np.random.default_rng(1).standard_normal(len(t))
    # simple moving-average low-pass with sweeping width
    out = np.zeros_like(n)
    acc = 0.0
    for i in range(len(n)):
        k = 0.02 + 0.25 * (i / len(n))
        acc += k * (n[i] - acc)
        out[i] = acc
    e = np.sin(np.pi * t / t[-1]) ** 1.5
    return 0.9 * out * e


def chime(freqs=(1318.5, 1975.5), d=0.7):
    t = _t(d)
    s = sum(np.sin(2 * np.pi * f * t) * (0.6 ** i) for i, f in enumerate(freqs))
    s += 0.25 * np.sin(2 * np.pi * freqs[0] * 2.01 * t)
    return 0.32 * s * env(len(t), 0.003, d / 4)


def sparkle():
    out = np.zeros(int(SR * 0.6))
    for i, f in enumerate((1568, 2093, 2637, 3136)):
        c = chime((f,), 0.35) * 0.7
        o = int(i * 0.05 * SR)
        out[o:o + len(c)] += c[: len(out) - o]
    return out


def tick():
    t = _t(0.045)
    return 0.5 * np.sin(2 * np.pi * 2200 * t) * env(len(t), 0.001, 0.008)


def tock():
    t = _t(0.06)
    return 0.5 * np.sin(2 * np.pi * 1300 * t) * env(len(t), 0.001, 0.012)


def boing():
    t = _t(0.45)
    f = 180 + 260 * np.exp(-t * 6) + 30 * np.sin(2 * np.pi * 14 * t) * np.exp(-t * 4)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return 0.5 * s * env(len(t), 0.003, 0.18)


def tada():
    out = np.zeros(int(SR * 1.3))
    notes = [(523.3, 0.0), (659.3, 0.09), (784.0, 0.18), (1046.5, 0.3)]
    for f, st in notes:
        d = 1.0 if f > 1000 else 0.3
        t = _t(d)
        s = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t) + 0.2 * np.sin(2 * np.pi * 3 * f * t))
        s *= env(len(t), 0.004, d / 3) * 0.28
        o = int(st * SR)
        out[o:o + len(s)] += s[: len(out) - o]
    sp = np.concatenate([np.zeros(int(0.3 * SR)), sparkle()])[: len(out)]
    out[: len(sp)] += sp * 0.6
    return out


def _concat(a, b):
    return np.concatenate([a, b])


BANK = {"pop": pop, "whoosh": whoosh, "chime": chime, "sparkle": sparkle, "tick": tick, "tock": tock,
        "boing": boing, "tada": tada, "correct": lambda: _concat(chime((1046.5, 1568.0), 0.18), chime((1568.0, 2349.3), 0.6))}
_cache = {}


def get(name):
    if name not in _cache:
        _cache[name] = BANK[name]().astype(np.float32)
    return _cache[name]


def render_track(events, total, path, gain=0.6):
    """events: list of (time_sec, name, vol)."""
    out = np.zeros(int(SR * (total + 1.5)), np.float32)
    for t0, name, vol in events:
        s = get(name) * vol
        o = int(t0 * SR)
        if o >= len(out):
            continue
        out[o:o + len(s)] += s[: len(out) - o]
    out = np.tanh(out * gain * 1.2) * 0.9
    pcm = (out * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path
