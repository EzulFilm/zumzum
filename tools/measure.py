"""Print the numbers you need before you write a program: for one recording, or for two side by side.

    python tools/measure.py talk.mp3
    python tools/measure.py talk.mp3 example.mp3        # the second one is the sound to aim at
    python tools/measure.py talk.mp3 --over -7          # every moment whose peak passes -7 dBFS
    python tools/measure.py talk.mp3 --json talk_numbers.json

It only measures. It changes no file, proposes no setting and gives no score. Needs ffmpeg on your PATH, as convert.py.

- loudness in LUFS (ITU-R BS.1770-4) and the true peak in dBTP;
- the noise floor: the level (RMS) of the quietest tenth of the recording, and how far it lies under the loud parts.
  Digital silence (under -110 dBFS, as a cut or a gate leaves it) is no noise floor: it is left out and named;
- quiet spans: the longest stretches near that level. One without speech can be the noise sample of `denoise`, another
  one the pause a `drop` check measures;
- the tone: the average level per octave of the loud parts (within 15 dB of the loudest tenth), against their whole level.
  Noise under a voice counts in it;
- mains hum, clicks and single pitches that hold for a quarter of a second or more, as `zumzum/analysis.py` finds them;
- the loudest moments. They decide how loud one gain can make the file.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.convert import decode  # noqa: E402
from zumzum import loudness  # noqa: E402
from zumzum.analysis import OCTAVES, _db, analyze  # noqa: E402
from zumzum.audio import load  # noqa: E402
from zumzum.engine import _runs  # noqa: E402
from zumzum.measure import hum_excess_psd, hum_nperseg  # noqa: E402
from zumzum.stft import bin_freqs, frame_times, stft  # noqa: E402

SIZE, HOP = 4096, 1024
SILENCE = 1e-11                     # -110 dBFS
NORM = SIZE * 0.375 * SIZE / 2      # Hann power sum: a frame then reads as its RMS, a full-scale sine -3 dB


def _round(v, n=1):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def peaks(x, sr, count=8, apart_s=0.3):
    """The loudest moments: [{"t_s": seconds, "dbfs": sample peak}], loudest first, at least apart_s from each other."""
    h = max(1, int(0.02 * sr))
    top = np.abs(x).max(axis=0)
    level = np.array([top[i:i + h].max() for i in range(0, len(top), h)])
    out = []
    for i in np.argsort(-level):
        if level[i] <= 0 or len(out) == count:
            break
        t = i * h / sr
        if all(abs(t - p["t_s"]) >= apart_s for p in out):
            out.append({"t_s": round(t, 2), "dbfs": round(20 * float(np.log10(level[i])), 1)})
    return out


def over(x, sr, dbfs):
    """Every span whose sample peak passes `dbfs`: [{"t_s": [from, to], "dbfs": its peak}] in order of time, in steps of
    20 ms. Spans less than 60 ms apart are one."""
    h = max(1, int(0.02 * sr))
    top = np.abs(x).max(axis=0)
    level = np.array([top[i:i + h].max() for i in range(0, len(top), h)])
    out = []
    for i in np.flatnonzero(level > 10 ** (dbfs / 20)):
        if out and i - out[-1][1] < 4:
            out[-1][1:] = [i, max(out[-1][2], level[i])]
        else:
            out.append([i, i, level[i]])
    return [{"t_s": [round(a * h / sr, 2), round((b + 1) * h / sr, 2)], "dbfs": round(20 * float(np.log10(v)), 1)} for a, b, v in out]


def hum_lines(x, sr, f0):
    """How many of the first ten multiples of f0 stand 6 dB over the sound beside them. Mains hum has several; a single tone
    that happens to be a multiple (441 Hz is 9 x 49) has one."""
    f, P = signal.welch(x, sr, nperseg=hum_nperseg(x.shape[1]), axis=-1)
    P, n = P.sum(axis=0), 0
    for k in range(1, 11):
        _, over_it, beside = hum_excess_psd(f, P, k * f0, 1, search=0)
        n += beside > 0 and over_it > 4 * beside
    return n


def measure(x, sr):
    """Everything this command prints, as a dict. x is (channels, samples)."""
    d = analyze(x, sr)
    P = sum(np.abs(stft(ch, SIZE, HOP)) ** 2 for ch in x) / x.shape[0] / NORM
    times, freqs = frame_times(P.shape[1], SIZE, HOP, sr), bin_freqs(SIZE, sr)
    inside = (times >= 0) & (times <= x.shape[1] / sr)
    P, times = P[:, inside], times[inside]
    frame = P.sum(axis=0)
    silent = frame <= SILENCE                                  # every frame, when the whole file is silent
    some = np.flatnonzero(~silent) if not silent.all() else np.arange(len(frame))
    order, tenth = some[np.argsort(frame[some])], max(1, len(some) // 10)
    quiet, loud = _db(frame[order[:tenth]].mean()), frame[order[-tenth:]].mean()
    parts = frame >= loud * 10 ** -1.5
    whole = frame[parts].mean()
    tone = {}
    for lo in OCTAVES:
        b = (freqs >= lo) & (freqs < min(2 * lo, sr / 2))
        if b.any():
            tone[f"{lo:g}"] = _round(_db(P[b][:, parts].sum(axis=0).mean() / max(whole, 1e-30)))
    near = (10 * np.log10(frame + 1e-30) <= quiet + 6) & ~silent
    spans = sorted(((times[s], times[e]) for s, e in _runs(near) if times[e] - times[s] >= 0.3), key=lambda s: s[0] - s[1])[:5]
    lufs = loudness.integrated(x, sr)
    return {"duration_s": d["duration_s"], "sr": sr, "channels": d["channels"], "lufs": _round(lufs),
            "true_peak_dbtp": _round(loudness.true_peak(x, sr)), "noise_floor_dbfs": None if silent.all() else _round(quiet),
            "floor_under_loud_db": None if silent.all() else _round(_db(whole) - quiet),
            "digital_silence_s": _round(silent.mean() * x.shape[1] / sr), "quiet_spans_s": [[_round(a, 2), _round(b, 2)] for a, b in spans],
            "tone_db": tone, "hum": d["hum"] if d["hum"] and hum_lines(x, sr, d["hum"]["f0_hz"]) >= 3 else None, "clicks": d["clicks"], "steady_pitches": [p for p in d["tonal_events"] if p["t_s"][1] - p["t_s"][0] >= 0.25][:8],
            "loudest": peaks(x, sr)}


def read(path):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"
        decode(path, wav)
        return load(wav)


ROWS = (("length, s", "duration_s"), ("sample rate, Hz", "sr"), ("channels", "channels"), ("loudness, LUFS", "lufs"),
        ("true peak, dBTP", "true_peak_dbtp"), ("noise floor, dBFS", "noise_floor_dbfs"),
        ("loud parts over the noise floor, dB", "floor_under_loud_db"))
PLAIN = ("duration_s", "sr", "channels")      # a difference of these says nothing


def lines(d, e=None, names=("recording", "example")):
    """The printed text: one column for a recording, or two and their difference."""
    def row(what, a, b=None, diff=True):
        t = f"{what:<38}{'-' if a is None else a:>10}"
        if e is None:
            return t
        gap = "" if a is None or b is None or not diff else f"{b - a:+.1f}"
        return (t + f"{'-' if b is None else b:>10}{gap:>12}").rstrip()
    out = []
    if e is not None:
        out += [f"recording: {names[0]}", f"example:   {names[1]}", "",
                f"{'':<38}{'recording':>10}{'example':>10}{'difference':>12}"]
    out += [row(what, d[k], e and e[k], k not in PLAIN) for what, k in ROWS]
    out += ["", "tone of the loud parts: dB per octave, against their whole level"]
    for k in (e["tone_db"] if e and len(e["tone_db"]) > len(d["tone_db"]) else d["tone_db"]):
        out.append(row(f"  from {k} Hz", d["tone_db"].get(k), e and e["tone_db"].get(k)))
    for name, m in zip(names, (d, e) if e else (d,)):
        hum = m["hum"]
        out += ["", *([f"{name}:"] if e else []),
                "quiet spans, s: " + (", ".join(f"{a}..{b}" for a, b in m["quiet_spans_s"]) or "none"),
                "mains hum: " + (f"{hum['f0_hz']} Hz and its multiples, {hum['above_floor_db']} dB over the sound beside them" if hum
                                 else "none found"),
                f"clicks: {m['clicks']}",
                *([f"digital silence: {m['digital_silence_s']} s, left out of the noise floor"] if m["digital_silence_s"] else []),
                "steady single pitches: " + ("; ".join(f"{p['t_s'][0]}..{p['t_s'][1]} s at {p['f_hz']} Hz" for p in m["steady_pitches"])
                                             or "none"),
                "loudest moments: " + ("; ".join(f"{p['t_s']} s {p['dbfs']} dBFS" for p in m["loudest"]) or "none, it is silent")]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Print the numbers of a recording, and of an example beside it.")
    ap.add_argument("recording")
    ap.add_argument("example", nargs="?", help="a recording that sounds the way you want; its numbers go beside yours")
    ap.add_argument("--over", type=float, metavar="DBFS", help="also list every moment of the recording whose peak passes this")
    ap.add_argument("--json", help="also write the numbers to this file (not over an existing one)")
    a = ap.parse_args()
    files = [p for p in (a.recording, a.example) if p]
    for p in files:
        if not Path(p).is_file():
            raise SystemExit(f"{p}: there is no such file")
    if a.json and Path(a.json).exists():
        raise SystemExit(f"{a.json} exists")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg is needed for this and was not found on your PATH: https://ffmpeg.org/")
    found, moments = [], None
    for p in files:
        try:
            x, sr = read(p)
        except subprocess.CalledProcessError:
            raise SystemExit(f"{p}: ffmpeg can't read this as sound") from None
        found.append(measure(x, sr))
        if a.over is not None and moments is None:
            moments = found[0]["over"] = over(x, sr, a.over)
    print(lines(*found, names=[Path(p).name for p in files]))
    if moments is not None:
        print(f"\n{len(moments)} moments of {Path(a.recording).name} over {a.over:g} dBFS")
        for m in moments:
            print(f"  {m['t_s'][0]}..{m['t_s'][1]} s: {m['dbfs']} dBFS")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(zip(("recording", "example"), found)), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
