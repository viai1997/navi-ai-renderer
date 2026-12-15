"""Shared helpers for the ASK JINNY renderer (audio envelope, easing, ffmpeg command)."""
import re, subprocess
import numpy as np

VW, VH, FPS = 1080, 1920, 30
TAGS = ["whispers", "excited", "curious", "gasps", "laughs", "giggles", "softly", "playfully", "amazed"]


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def back_out(x, s=1.9):
    x = max(0.0, min(1.0, x)) - 1
    return x * x * ((s + 1) * x + s) + 1


def lerp(a, b, f):
    return a + (b - a) * f


def audio_env(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    dur = len(a) / 16000
    hop = 16000 // FPS
    n = len(a) // hop
    rms = np.sqrt(np.mean(a[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-9)
    return rms, dur


def snap_boundaries(bounds, rms, dur):
    """Move beat boundaries to the nearest pause (low energy run) within +-0.7s."""
    thr = np.percentile(rms, 35)
    quiet = rms < thr
    out = []
    for b in bounds:
        f = int(b * FPS)
        best, bestd = b, 1e9
        for k in range(max(0, f - 21), min(len(quiet) - 3, f + 21)):
            if quiet[k] and quiet[k + 1] and quiet[k + 2]:
                d = abs(k - f)
                if d < bestd:
                    best, bestd = (k + 1.5) / FPS, d
        out.append(best)
    return out


def build_ffmpeg(out, voice, music, lead, total):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
           "-r", str(FPS), "-i", "-"]
    filt, maps = [], ["-map", "0:v"]
    idx = 1
    vlab = mlab = None
    if voice:
        cmd += ["-i", voice]
        filt.append(f"[{idx}:a]adelay={int(lead*1000)}|{int(lead*1000)},apad,atrim=0:{total:.2f},volume=1.0[v]")
        vlab = "[v]"; idx += 1
    if music:
        cmd += ["-stream_loop", "-1", "-i", music]
        filt.append(f"[{idx}:a]atrim=0:{total:.2f},volume=0.30,afade=t=in:d=0.8,afade=t=out:st={total-1.6:.2f}:d=1.6[m]")
        mlab = "[m]"; idx += 1
    if vlab and mlab:
        filt.append("[v]asplit=2[v1][v2]")
        filt.append("[m][v1]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=350[md]")
        filt.append("[md][v2]amix=inputs=2:normalize=0:duration=longest[a]")
        alab = "[a]"
    else:
        alab = vlab or mlab
    if alab:
        cmd += ["-filter_complex", ";".join(filt), "-map", alab, "-c:a", "aac", "-b:a", "160k"]
    cmd += maps if False else []
    cmd += ["-map", "0:v", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-t", f"{total:.2f}", out]
    # fix duplicate map ordering: video map must come once
    return cmd
