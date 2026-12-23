"""One recording over the range of many finished ones: where is it unusual? (review only, never an edit)

Three measures, each drawn as a grey range (half of the records inside the inner band, nine of ten inside the whole grey)
with the recordings in question as lines on top. A line outside the range is a place to listen, not a fault: every
finished record has some values outside the range of the others, so `spread` counts them and the sheet says how many.

- tone       level per third octave, against the whole
- width      side against middle per third octave
- sections   how far loud and quiet parts lie apart: 3 s loudness, 90th minus 20th percentile (LU). Whole songs only

`measure` reads one recording, `spread` many of them, `range_sheet` draws. The range is always data given by the caller;
none is built in, because it depends on the music it came from.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from . import loudness, sheets  # noqa: E402
from .audio import validate  # noqa: E402

THIRDS_HZ = 1000 * 2.0 ** (np.arange(-14, 12) / 3)       # 39 Hz to 12.7 kHz: above that, compressed files differ
PERCENTILES = (5, 25, 50, 75, 95)
BANDED = (("tone_db", THIRDS_HZ), ("width_db", THIRDS_HZ))
MIN_RATE = 27000                                         # the highest third octave ends at 14.3 kHz, over half of a lower rate
COLORS = ("#ff9f43", "#4fc3ff", "#8ce99a", "#ff7eb6", "#c9a7ff", "#ffe08a", "#ffffff")


def _pair(x):
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    return (x[0] + x[-1]) / 2, (x[0] - x[-1]) / 2


def _bands(P, f, centres, per_oct):
    """Power per band, with bins that lie across an edge counted in part."""
    e, d = 2 ** (.5 / per_oct), f[1] - f[0]
    W = np.array([np.clip((np.minimum(f + d / 2, c * e) - np.maximum(f - d / 2, c / e)) / d, 0, 1) for c in centres])
    return W @ P


def measure(x, sr, sections=True):
    """The three measures of one recording ((channels, samples) or (samples,)), as plain lists and numbers. At least two
    seconds, at a sample rate of 27 kHz or more."""
    validate(x, sr)
    if sr < MIN_RATE or np.shape(x)[-1] < 2 * sr:
        raise ValueError(f"{np.shape(x)[-1] / sr:.1f} s at {sr} Hz: a range needs at least 2 s at {MIN_RATE} Hz or more")
    m, s = _pair(x)
    f, Pm = signal.welch(m, sr, nperseg=16384)
    Ps = signal.welch(s, sr, nperseg=16384)[1]
    M, S = _bands(Pm, f, THIRDS_HZ, 3), _bands(Ps, f, THIRDS_HZ, 3)
    whole = (M + S).sum() + 1e-30
    out = dict(tone_db=(10 * np.log10((M + S) / whole + 1e-12)).tolist(),
               width_db=(10 * np.log10((S + 1e-30) / (M + 1e-30))).clip(-60, 30).tolist(), sections_lu=None)
    if sections:
        q = loudness.block_loudness(x, sr, 3.0, 1.0)
        q = q[q > -70]
        if len(q) >= 20:
            out["sections_lu"] = float(np.percentile(q, 90) - np.percentile(q, 20))
    return out


def spread(measures):
    """Percentiles (5, 25, 50, 75, 95) of many `measure` results, per band. Needs at least 20 recordings. `outside`: how many
    values of one of them lie outside the range of all the others. That is what a new recording must be compared with: a
    recording that helped to make the range lies outside it less often."""
    if len(measures) < 20:
        raise ValueError(f"{len(measures)} recordings are too few for a range (20 needed): show the numbers alone")
    V = {k: np.array([m[k] for m in measures], dtype=float) for k, _ in BANDED}

    def bands(use):
        return {k: np.percentile(v[use], PERCENTILES, axis=0).tolist() for k, v in V.items()}

    n = len(measures)
    out = dict(n=n, **bands(np.arange(n)))
    v = [m["sections_lu"] for m in measures if m["sections_lu"] is not None]
    out["sections_lu"] = np.percentile(v, PERCENTILES).tolist() if len(v) >= 20 else None
    out["outside"] = np.percentile([count_outside(m, bands(np.arange(n) != i)) for i, m in enumerate(measures)], PERCENTILES).tolist()
    return out


def count_outside(m, sp):
    """How many of the banded values (tone, width) of one recording lie outside the grey."""
    return sum(len(outside(m, sp, k)) for k, _ in BANDED)


def outside(m, sp, key):
    """[(Hz, dB beyond the grey: + above, - below)] of one measure."""
    v, lo, hi = np.array(m[key], float), np.array(sp[key][0]), np.array(sp[key][4])
    hz = dict(BANDED)[key]
    d = np.where(v > hi, v - hi, np.where(v < lo, v - lo, 0))
    return [(float(h), round(float(q), 1)) for h, q in zip(hz, d) if q]


def _hz(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def range_sheet(path, tracks, sp, title, source="finished records"):
    """`tracks`: [(name, `measure` result)], at most seven. `sp`: from `spread`. Returns what lies outside per track."""
    if not 1 <= len(tracks) <= len(COLORS):
        raise ValueError(f"1 to {len(COLORS)} recordings fit on a sheet, got {len(tracks)}")
    if len({nm for nm, _ in tracks}) < len(tracks):
        raise ValueError("two recordings have the same name")
    usual, total = sp["outside"], sum(len(hz) for _, hz in BANDED)
    songs = sp["sections_lu"] is not None and any(m["sections_lu"] is not None for _, m in tracks)
    ratios = [5, 4.2] + ([2.2] if songs else [])                 # no empty panel when there are no whole songs
    fig = plt.figure(figsize=(22, 20), facecolor=sheets.BG)
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=.42 if songs else .32, left=.06, right=.975, top=.895, bottom=.045)
    fig.text(.06, .972, title, color=sheets.FG, fontsize=24, weight="bold", parse_math=False)
    fig.text(.06, .955, f"Grey: {sp['n']} {source}. Inner band = half of them, all of the grey = nine of ten, dotted = the middle one.\n"
             f"Outside the grey: a place to listen, not a fault and not a score. One of these records has "
             f"{usual[0]:.0f} to {usual[4]:.0f} of its {total} values outside the grey of the others, typically {usual[2]:.0f}.", color=sheets.FG, fontsize=14, va="top", linespacing=1.4, parse_math=False)
    x0, rep = .06, {}
    for (nm, m), c in zip(tracks, COLORS):
        rep[nm] = dict(outside=count_outside(m, sp))
        t = fig.text(x0, .918, f"\u2501 {nm} ({rep[nm]['outside']} outside)", color=c, fontsize=16, weight="bold", parse_math=False)
        x0 = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + .02
    rows = (("tone_db", THIRDS_HZ, "Tone: how loud each range is", "dB against the whole", "higher = more of it"),
            ("width_db", THIRDS_HZ, "Width: sides against middle", "side minus middle, dB", "higher = wider, 0 = as much side as middle"))
    for r, (k, hz, head, unit, how) in enumerate(rows):
        ax = fig.add_subplot(gs[r])
        sheets._style(ax)
        p5, p25, p50, p75, p95 = np.array(sp[k])
        ax.fill_between(hz, p5, p95, color="#8b93a5", alpha=.28, lw=0)
        ax.fill_between(hz, p25, p75, color="#8b93a5", alpha=.45, lw=0)
        ax.plot(hz, p50, ":", color="#e8eaf0", lw=2)
        for (nm, m), c in zip(tracks, COLORS):
            v, o = np.array(m[k], float), outside(m, sp, k)
            rep[nm][k] = o
            ax.plot(hz, v, color=c, lw=2.6)
            at = {q for q, _ in o}
            i = [n for n, q in enumerate(hz) if float(q) in at]
            ax.plot(hz[i], v[i], "o", color=c, ms=10, mec=sheets.BG, mew=1.5)
        ax.set_xscale("log")
        tk = [40, 60, 100, 200, 400, 800, 1600, 3000, 6000, 12000]
        ax.set_xticks(tk)
        ax.set_xticklabels([_hz(v) for v in tk], fontsize=13)
        ax.minorticks_off()
        ax.set_xlim(hz[0] / 1.06, hz[-1] * 1.06)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylabel(unit, fontsize=13, color=sheets.FG)
        ax.grid(color="#ffffff", alpha=.08)
        ax.set_title(f"{head}   ({how}; dots = outside the grey)", color=sheets.FG, fontsize=16, loc="left", pad=10)
    if songs:
        ax = fig.add_subplot(gs[2])
        sheets._style(ax)
        ax.set_yticks([])
        p5, p25, p50, p75, p95 = sp["sections_lu"]
        ax.axvspan(p5, p95, color="#8b93a5", alpha=.28, lw=0)
        ax.axvspan(p25, p75, color="#8b93a5", alpha=.45, lw=0)
        ax.axvline(p50, ls=":", color="#e8eaf0", lw=2)
        far = max([p95] + [m["sections_lu"] or 0 for _, m in tracks]) * 1.25
        for i, ((nm, m), c) in enumerate(zip(tracks, COLORS)):
            v = m["sections_lu"]
            if v is None:
                continue
            rep[nm]["sections_lu"] = round(v, 1)
            y = len(tracks) - i
            ax.plot([v], [y], "o", color=c, ms=13)
            ax.text(v + far * .01, y, f"{nm}  {v:.1f}", color=c, fontsize=13, va="center", parse_math=False)
        ax.set_ylim(.2, len(tracks) + .8)
        ax.set_xlim(0, far)
        ax.tick_params(axis="x", labelsize=13)
        ax.set_title("Quiet and loud parts: how far they lie apart (LU, whole songs only; not in the count)", color=sheets.FG, fontsize=16,
                     loc="left", pad=10)
    fig.savefig(path, dpi=80, facecolor=sheets.BG)
    plt.close(fig)
    return rep
