"""Original background music for Makeasy Reels (made from scratch with numpy, no samples).

    python scripts/make_music.py assets/music/makeasy-bed.mp3

A light, upbeat lo-fi / tech bed: 100 BPM, Am-F-C-G, soft pad, plucked arpeggio, round bass,
gentle kick, snare and hats. 16 bars (about 38 s); render.py loops it under the voice at low volume.
Made for Makeasy AI, so there is no third-party licence or Content ID claim (see assets/music/LICENSE.md).
"""
import os, subprocess, sys, tempfile, wave
import numpy as np

SR, BPM, BARS = 44100, 100, 16
BEAT = 60 / BPM
N = int(SR * BEAT * 4 * BARS)
rng = np.random.default_rng(7)
t_all = np.arange(N) / SR


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env(n, a=0.01, d=0.3, s=0.6, r=0.2, length=None):
    length = length or n / SR
    t = np.arange(n) / SR
    e = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / d))
    rel = np.clip((length - t) / r, 0, 1)
    return e * rel


def add(buf, start, sig):
    i = int(start * SR)
    j = min(len(buf), i + len(sig))
    if i < len(buf):
        buf[i:j] += sig[: j - i]


def lowpass(x, cutoff):
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x); prev = 0.0
    for k in range(len(x)):
        prev = (1 - a) * x[k] + a * prev; y[k] = prev
    return y


# chords: Am, F, C, G (MIDI notes)
CHORDS = [[57, 60, 64, 69], [53, 57, 60, 65], [55, 60, 64, 67], [55, 59, 62, 67]]
ROOTS = [45, 41, 48, 43]
pad, arp, bass, drums = (np.zeros(N, np.float32) for _ in range(4))
bar = BEAT * 4

for b in range(BARS):
    ci = b % 4; t0 = b * bar
    # pad: detuned saws, softened
    n = int(SR * bar); t = np.arange(n) / SR
    s = np.zeros(n)
    for m in CHORDS[ci]:
        for det in (-0.08, 0.08):
            f = hz(m + det)
            s += 2 * ((t * f) % 1) - 1
    add(pad, t0, (s / 8 * env(n, a=0.4, d=1.5, s=0.8, r=0.5, length=bar)).astype(np.float32))
    # arpeggio: 8th-note plucks
    notes = CHORDS[ci] + [CHORDS[ci][1] + 12, CHORDS[ci][2] + 12, CHORDS[ci][3], CHORDS[ci][2]]
    for k, m in enumerate(notes):
        dur = BEAT / 2; n2 = int(SR * dur * 1.6); tt = np.arange(n2) / SR
        f = hz(m + 12)
        tone = np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)
        add(arp, t0 + k * dur, (tone * np.exp(-tt * 9) * 0.22).astype(np.float32))
    # bass: root on 1 and the "and" of 2, 3
    for beat_pos in (0, 1.5, 2, 3.5):
        dur = BEAT * (1.4 if beat_pos in (0, 2) else 0.45); n3 = int(SR * dur); tt = np.arange(n3) / SR
        f = hz(ROOTS[ci])
        tone = np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt)
        add(bass, t0 + beat_pos * BEAT, (tone * env(n3, a=0.005, d=0.25, s=0.5, r=0.06, length=dur) * 0.45).astype(np.float32))
    # drums (bars 1-2 of the loop keep it lighter)
    for beat in range(4):
        tb = t0 + beat * BEAT
        if beat in (0, 2) or (b % 2 and beat == 3 and False):
            n4 = int(SR * 0.35); tt = np.arange(n4) / SR
            f = 55 + 70 * np.exp(-tt * 30)
            kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9)
            add(drums, tb, (kick * 0.7).astype(np.float32))
        if beat in (1, 3) and b >= 2:
            n5 = int(SR * 0.2); tt = np.arange(n5) / SR
            sn = (rng.standard_normal(n5) * 0.6 + np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt * 18)
            add(drums, tb, (sn * 0.25).astype(np.float32))
        for half in (0, 0.5):
            n6 = int(SR * 0.05); tt = np.arange(n6) / SR
            hat = np.diff(rng.standard_normal(n6 + 1)) * np.exp(-tt * 70)
            add(drums, tb + half * BEAT, (hat * (0.08 if half else 0.05)).astype(np.float32))

pad = lowpass(pad, 1400)
mix = 0.55 * pad + 0.8 * arp + 0.9 * bass + 0.8 * drums
# gentle sidechain-style pump on each beat
pump = 1 - 0.25 * np.exp(-((t_all % BEAT) / 0.12))
mix = mix * pump
mix = mix / np.max(np.abs(mix)) * 0.85
stereo = np.stack([mix, np.roll(mix, int(0.012 * SR)) * 0.97], axis=1)

out = sys.argv[1] if len(sys.argv) > 1 else "assets/music/makeasy-bed.mp3"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
tmp = os.path.join(tempfile.mkdtemp(), "bed.wav")
with wave.open(tmp, "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
    wf.writeframes((np.clip(stereo, -1, 1) * 32767).astype(np.int16).tobytes())
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-af", "loudnorm=I=-16:TP=-1.5",
                "-c:a", "libmp3lame", "-b:a", "192k", out], check=True)
print("wrote", out)
