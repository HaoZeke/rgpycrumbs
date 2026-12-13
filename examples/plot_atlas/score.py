"""Original stereo score in D minor. Each plate lasts three bars at 96 bpm."""

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

RATE = 48_000
BEAT = 60 / 96
FRAMES_PER_BEAT = 15
FPS = 24
BARS = (
    (38, (53, 57, 60, 64)),  # D minor ninth
    (34, (53, 57, 62, 65)),  # B flat major seventh
    (36, (52, 55, 62, 64)),  # C added ninth
    (33, (52, 55, 60, 64)),  # A minor seventh
    (31, (50, 53, 57, 62)),  # G minor ninth
    (41, (53, 57, 60, 67)),  # F added ninth
)
FORM = (
    0,
    0,
    1,
    5,
    2,
    0,
    4,
    1,
    2,
    0,
    3,
    1,
    0,
    5,
    2,
    4,
    3,
    0,
    1,
    5,
    2,
    4,
    1,
    3,
    0,
    2,
    1,
    4,
    2,
    3,
    0,
    0,
)
ARP = ((0, 2, 3, 1, 2, 0), (1, 2, 0, 3, 2, 1), (2, 1, 3, 0, 1, 3))


def score(path):
    """Write a deterministic 48 kHz score with a two-bar coda."""
    rng = np.random.default_rng(38)
    count = round(RATE * BEAT * 4 * len(FORM))
    mix = np.zeros((count, 2))
    keys = np.zeros_like(mix)

    def mix_in(bus, start, sound, pan=0.0):
        index = round(start * BEAT * RATE)
        clip = sound[: count - index]
        position = (pan + 1) * np.pi / 4
        bus[index : index + len(clip), 0] += clip * np.cos(position)
        bus[index : index + len(clip), 1] += clip * np.sin(position)

    def note(midi, start, duration, level, pan=0.0, voice="bell"):
        t = np.arange(round(duration * BEAT * RATE)) / RATE
        phase = 2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t
        if voice == "bass":
            sound = np.sin(phase) + 0.27 * np.sin(phase * 2) + 0.12 * np.sin(phase * 3)
            envelope = (1 - np.exp(-65 * t)) * np.exp(-1.85 * t)
        elif voice == "pad":
            sound = (
                np.sin(phase)
                + 0.62 * np.sin(phase * 1.003)
                + 0.38 * np.sin(phase * 0.998)
                + 0.24 * np.cos(phase * 2)
            )
            envelope = np.sin(np.pi * t / (duration * BEAT)) ** 1.4
        else:
            sound = (
                np.sin(phase + 1.1 * np.sin(2 * phase) * np.exp(-18 * t))
                + 0.20 * np.sin(phase * 2.004) * np.exp(-4 * t)
                + 0.12 * np.sin(phase * 4.011) * np.exp(-9 * t)
            )
            envelope = (1 - np.exp(-390 * t)) * np.exp(-3.45 * t)
        tail = np.minimum(1, (t[-1] - t) / 0.07)
        mix_in(
            keys if voice == "bell" else mix, start, level * sound * envelope * tail, pan
        )

    time = np.arange(RATE // 2) / RATE
    kick = np.sin(2 * np.pi * (51 * time + 2.45 * (1 - np.exp(-42 * time)))) * np.exp(
        -12 * time
    )
    kick *= np.minimum(1, time / 0.004) * np.minimum(1, (time[-1] - time) / 0.025)
    high = butter(2, 6400, btype="highpass", fs=RATE, output="sos")
    mid = butter(2, (1200, 5200), btype="bandpass", fs=RATE, output="sos")
    for bar, chord_id in enumerate(FORM):
        start = 4 * bar
        bass, chord = BARS[chord_id]
        if bar == 31:
            break
        for j, pitch in enumerate(chord):
            note(pitch, start + 0.026 * j, 5.6, 0.072, (j - 1.5) / 2.5, "pad")
        note(bass, start, 3.8, 0.36, voice="bass")
        if bar == 30:
            for j, pitch in enumerate((62, 65, 69, 76)):
                note(pitch, start + 0.12 * j, 4.0, 0.27, (j - 1.5) / 2.5)
            break
        if 2 <= bar < 29:
            note(bass + 12, start + 2.55, 1.3, 0.18, voice="bass")
        for j, slot in enumerate(ARP[bar % 3]):
            if bar in (0, 1, 9, 21, 28, 29) and j % 2:
                continue
            onset = start + (0, 0.51, 1.49, 2, 2.76, 3.5)[j]
            jump = 12 if (j in (2, 5) or bar in (4, 13, 26)) else 0
            note(
                chord[slot] + jump,
                onset,
                2.5,
                0.23 if j % 3 == 0 else 0.15,
                0.56 * np.sin(bar + 2 * j),
            )
        if bar % 3 == 0:
            note(chord[-1] + 12, start, 3.4, 0.26, 0.27)
        if 2 <= bar <= 28 and bar != 21:
            for offset in (0, 1.75, 2.5) if bar % 3 == 2 else (0, 2):
                mix_in(mix, start + offset, kick * 0.44)
            for hit in range(8):
                volume = 0.059 if hit % 2 else 0.024
                hat = sosfilt(high, rng.normal(size=len(time))) * np.exp(-38 * time)
                mix_in(mix, start + hit / 2, hat * volume, (-1) ** hit * 0.34)
            for offset in (1, 3):
                brush = sosfilt(mid, rng.normal(size=len(time))) * np.exp(-26 * time)
                mix_in(mix, start + offset + 0.014, brush * 0.108, -0.12)
    mix += keys
    for echo, gain in enumerate((0.26, 0.13, 0.08, 0.04), start=1):
        delay = round(echo * BEAT * RATE * 0.75)
        mix[delay:] += keys[:-delay, :: -1 if echo % 2 else 1] * gain
    mix *= np.minimum(1, np.arange(count) / (0.03 * RATE))[:, None]
    mix *= np.minimum(1, np.arange(count)[::-1] / (2.5 * RATE))[:, None]
    mix = np.tanh(mix * 1.5)
    write(path, RATE, np.round(mix * (28_000 / np.max(np.abs(mix)))).astype("<i2"))
