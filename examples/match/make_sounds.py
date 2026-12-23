"""Write the sounds of example.match.toml: invented, made by sums of sines, no recording in them.

    python examples/match/make_sounds.py
    python tools/match.py examples/match/example.match.toml out/match

"Ours" differs from the reference in two known ways, so you can see how a sheet tells them: the body of the kick (300 Hz)
is 12 dB lower, and the harmonics 4 and 5 of every bass note are 6 dB lower.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
KICKS = [.1 + k for k in range(8)]
NOTES = ((.1, 36), (2.1, 41), (4.1, 36), (6.1, 36))                                   # (s, MIDI note)


def _add(x, t, y):
    i = round(t * SR)
    y = y[:len(x) - i]
    x[i:i + len(y)] += y[:, None]


def drums(body, seed):
    x = np.random.default_rng(seed).normal(0, 1e-5, (int(8.2 * SR), 2))
    t = np.arange(int(.3 * SR)) / SR
    for k in KICKS:
        _add(x, k, .6 * np.sin(2 * np.pi * 60 * t) * np.exp(-t / .08) + body * np.sin(2 * np.pi * 300 * t) * np.exp(-t / .06))
    return x


def bass(gain, seed):
    x = np.random.default_rng(seed).normal(0, 1e-5, (int(8.2 * SR), 2))
    t = np.arange(int(.4 * SR)) / SR
    for at, midi in NOTES:
        f = 440 * 2 ** ((midi - 69) / 12)
        y = sum((gain if h in (4, 5) else 1) * .3 / h * np.sin(2 * np.pi * f * h * t) for h in range(1, 9))
        _add(x, at, y * np.minimum(1, (.4 - t) / .02))
    return x


def main(folder):
    for name, y in (("reference/drums", drums(.08, 1)), ("ours/drums", drums(.02, 2)), ("ours_separated/drums", drums(.02, 3)),
                    ("reference/bass", bass(1.0, 4)), ("ours/bass", bass(.5, 5))):
        p = Path(folder) / f"{name}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), y, SR)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)
