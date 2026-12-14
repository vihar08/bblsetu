"""30 s score: temple bells, layered strings, air and birds. Synthesised, 48 kHz stereo.
   python3 audio/score.py out.wav
Bells hit on the cuts (every 3.75 s); strings move through a D drone progression."""
import sys, wave, numpy as np

SR, DUR = 48000, 30.0
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(11)
mix = np.zeros((N, 2))


def pan(sig, p):  # p in [-1, 1], equal-power
    a = (p + 1) * np.pi / 4
    return np.stack([sig * np.cos(a), sig * np.sin(a)], -1)




def lp_fft(x, cutoff):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / np.sqrt(1 + (f / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def reverb(x, seconds=3.5, wet=0.35, seed=0):
    r = np.random.default_rng(seed)
    n = int(SR * seconds)
    ir = r.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir = lp_fft(ir, 5000)
    L = len(x) + n
    y = np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(ir / np.sqrt((ir ** 2).sum()), L), L)[: len(x)]
    return x * (1 - wet) + y * wet


# ---- strings: additive saw-like voices with vibrato, layered in three registers
D = 146.83
chords = [  # semitone offsets from D3, one chord per shot
    [0, 7, 12, 15], [0, 7, 12, 17], [-2, 5, 10, 14], [0, 7, 12, 15],
    [-4, 3, 8, 12], [-2, 5, 10, 17], [0, 7, 14, 19], [0, 7, 12, 16]]
shot = DUR / 8
strings = np.zeros(N)
for ci, ch in enumerate(chords):
    t0 = ci * shot
    seg = (t >= t0 - 0.8) & (t < t0 + shot + 1.2)
    env = np.clip((t - (t0 - 0.8)) / 1.6, 0, 1) * np.clip((t0 + shot + 1.2 - t) / 1.6, 0, 1)
    for layer, (octv, gain) in enumerate([(-1, 0.5), (0, 0.35), (1, 0.18)]):
        for k, semi in enumerate(ch):
            f0 = D * 2 ** (octv + semi / 12)
            for det in (-0.06, 0.05):  # two desks per part, slightly detuned
                vib = 1 + 0.004 * np.sin(2 * np.pi * (5.1 + k * 0.3) * t + det * 40)
                ph = 2 * np.pi * np.cumsum(f0 * (1 + det / 100) * vib) / SR
                v = sum(np.sin(h * ph) / h for h in range(1, 9))
                strings += np.where(seg, v * env * gain * 0.05, 0)
swell = 0.55 + 0.45 * np.sin(np.pi * np.clip(t / DUR, 0, 1)) ** 1.5
strings = lp_fft(strings * swell, 2600)
mix += pan(strings, -0.15) * 0.9 + pan(np.roll(strings, 900), 0.25) * 0.6

# ---- bells: inharmonic partials (temple bell ratios), long decay, on each cut
ratios = [0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 4.166]
bells = np.zeros((N, 2))
for i in range(8):
    t0 = i * shot + 0.02
    f0 = [587.3, 440.0, 523.3, 587.3, 392.0, 440.0, 293.7, 587.3][i]
    m = t >= t0; tt = t[m] - t0
    b = np.zeros_like(tt)
    for j, r in enumerate(ratios):
        b += np.sin(2 * np.pi * f0 * r * tt + j) * np.exp(-tt * (0.35 + 0.55 * j)) / (1 + 0.6 * j)
    b *= 1 - np.exp(-tt * 400)
    b *= 0.22 if i in (0, 6) else 0.13
    out = np.zeros(N); out[m] = b
    bells += pan(out, [-0.4, 0.3, -0.2, 0.4, 0.0, -0.3, 0.1, 0.35][i])
mix += bells

# ---- air: slow-breathing filtered noise
noise = rng.standard_normal(N)
air = lp_fft(noise, 700) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 9.0 + 1.0)) * 0.06
air2 = lp_fft(rng.standard_normal(N), 1800) * (0.5 + 0.5 * np.sin(2 * np.pi * t / 6.5)) * 0.03
mix += pan(air, -0.5) + pan(air2, 0.5)

# ---- birds: FM chirps scattered across the stereo field
birds = np.zeros((N, 2))
for _ in range(70):
    t0 = rng.uniform(0.5, DUR - 1); n = rng.integers(2, 6); base = rng.uniform(2800, 5200)
    p = rng.uniform(-0.9, 0.9); g = rng.uniform(0.01, 0.035)
    for k in range(n):
        s0 = int((t0 + k * rng.uniform(0.09, 0.16)) * SR); ln = int(SR * rng.uniform(0.04, 0.09))
        if s0 + ln >= N: break
        tt = np.arange(ln) / SR
        sweep = base * (1 + 0.35 * np.sin(np.pi * tt / tt[-1])) * (1 + rng.uniform(-0.1, 0.1))
        ph = 2 * np.pi * np.cumsum(sweep) / SR
        c = np.sin(ph + 2.2 * np.sin(2 * np.pi * 90 * tt)) * np.sin(np.pi * tt / tt[-1]) ** 2 * g
        birds[s0:s0 + ln] += pan(c, p)
mix += birds

# ---- room, fades, master
for c in range(2):
    mix[:, c] = reverb(mix[:, c], 3.8, 0.38, seed=c)
fade = np.clip(t / 1.5, 0, 1) * np.clip((DUR - t) / 2.5, 0, 1)
mix *= fade[:, None]
mix = np.tanh(mix * 1.4) / np.tanh(1.4)
mix *= 0.89 / np.abs(mix).max()

with wave.open(sys.argv[1] if len(sys.argv) > 1 else "score.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print("[score] wrote", DUR, "s")
