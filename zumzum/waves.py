"""Do two versions of a sound swing together? Hit by hit, one low band at a time (review only, never an edit).

Equal levels do not make equal waves. A kick can have the right level in every band and still start early by another amount
in each, so that whatever plays on top of it adds where it should take away. And equal waves do not make equal sounds: a
tone 35 dB under the kick can be missing while the likeness reads 0.998. So this sheet shows both, side by side::

    draw(measure(ref, ours, sr, times), "waves.png")

- likeness   of the two waves as they lie, for every hit and band: 1 the same, 0 unrelated, -1 turned over
- early/late the time difference at which that band would be most alike. A number only: no sound is moved
- levels     ours minus the reference in short spans after the hit, so that a missing tail or tone shows

There is no number for whole recordings, and none for a hit over all bands.
"""
import numpy as np
from matplotlib.figure import Figure
from scipy import signal

BANDS = ((35, 90), (90, 180), (180, 350), (350, 650))
SPANS_MS = ((0, 20), (20, 45), (45, 70), (70, 100), (100, 140))
FLOOR_DB = -60.0  # under the loudest span of all: too quiet to compare


def _mono(x):
    x = np.asarray(x, float)
    if x.ndim == 2 and x.shape[0] in (1, 2):
        x = x.mean(0)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono or channels-first stereo samples")
    return x


def _alike(a, b):
    e = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / e) if e > 0 else np.nan


def measure(ref, ours, sr, times, *, bands=BANDS, length_ms=140, max_shift_ms=4.0, spans_ms=SPANS_MS):
    """Compare every hit in `times` (seconds) with the same hit in ours. Both start at the same moment.

    likeness (hits, bands): of the waves as they lie. shift_ms, best (hits, bands): ours is that much late (+) or early (-)
    in this band, and how alike it would be then; NaN when no time difference within `max_shift_ms`, and within a third of
    one swing of the band, makes them alike (0.8 or more). ref_db, ours_db (hits, bands, spans): levels in dBFS.
    Everything compares the two recordings with each other; nothing says how even the hits of one recording are.
    """
    ref, ours = _mono(ref), _mono(ours)
    times = np.atleast_1d(np.asarray(times, float))
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("Give the hits as a list of seconds")
    for lo, hi in bands:
        if not 0 < lo < hi < sr / 2:
            raise ValueError(f"band {lo} to {hi} Hz does not fit between 0 and half the sample rate")
    n, size = round(length_ms * sr / 1000), min(len(ref), len(ours))
    start = np.rint(times * sr).astype(int)
    ends = [round(b * sr / 1000) for _, b in spans_ms]
    late = [f"{t:g} s" for t, k in zip(times, start) if k < 0 or k + max(n, *ends) > size]
    if late:
        raise ValueError("these hits do not lie inside both recordings: " + ", ".join(late))
    H, B = len(times), len(bands)
    like, best, shift = (np.full((H, B), np.nan) for _ in range(3))
    rdb, odb = np.zeros((H, B, len(spans_ms))), np.zeros((H, B, len(spans_ms)))
    typical = np.zeros((B, 2, n))
    for j, (lo, hi) in enumerate(bands):
        sos = signal.butter(3, (lo, hi), "bandpass", fs=sr, output="sos")
        a, b = (signal.sosfiltfilt(sos, x[:size]) for x in (ref, ours))
        reach = int(min(max_shift_ms / 1000, 1 / (3 * np.sqrt(lo * hi))) * sr)
        A, O = np.stack([a[k:k + n] for k in start]), np.stack([b[k:k + n] for k in start])
        typical[j] = np.median(A, 0), np.median(O, 0)
        for i, k in enumerate(start):
            like[i, j] = _alike(A[i], O[i])
            c = [(_alike(A[i], b[k + d:k + d + n]), d) for d in range(-reach, reach + 1) if 0 <= k + d and k + d + n <= size]
            c = [q for q in c if np.isfinite(q[0])]
            if c and max(c)[0] >= .8 and abs(max(c)[1]) < reach:
                best[i, j], shift[i, j] = max(c)[0], max(c)[1] / sr * 1000
            for s, (p, q) in enumerate(spans_ms):
                u = slice(k + round(p * sr / 1000), k + round(q * sr / 1000))
                rdb[i, j, s], odb[i, j, s] = (10 * np.log10(np.mean(z[u] ** 2) + 1e-20) for z in (a, b))
    return dict(times_s=times, bands_hz=[tuple(b) for b in bands], spans_ms=[tuple(s) for s in spans_ms], sr=sr,
                likeness=like, best=best, shift_ms=shift, ref_db=rdb, ours_db=odb, typical=typical)


def level_gaps(m):
    """Typical level of ours minus the reference, (bands, spans), dB. NaN where both lie under FLOOR_DB of the loudest."""
    a, b = np.median(m["ref_db"], 0), np.median(m["ours_db"], 0)
    return np.where(np.maximum(a, b) < max(a.max(), b.max()) + FLOOR_DB, np.nan, b - a)


def draw(m, path=None, title="Do the waves swing together?", names=("reference", "ours"), labels=None):
    """Left the typical wave per band as it lies, middle every hit, right the levels in time. Returns the Figure."""
    B, H = len(m["bands_hz"]), len(m["times_s"])
    lb = list(labels) if labels is not None else [f"{t:.2f}" for t in m["times_s"]]
    if len(lb) != H:
        raise ValueError(f"{len(lb)} labels for {H} hits")
    ink, muted, colors = "#152f43", "#4d6675", ("#186299", "#c94b19")
    fig = Figure(figsize=(19, 2.6 + 2.1 * B), facecolor="white")
    top, h = 1 - 1.75 / (2.6 + 2.1 * B), 2.1 / (2.6 + 2.1 * B)
    fig.text(.03, 1 - .45 / (2.6 + 2.1 * B), title, fontsize=20, weight="bold", color=ink, va="center")
    fig.text(.03, 1 - .9 / (2.6 + 2.1 * B), "Middle of the stereo image. Nothing is moved: early and late are only read off.",
             fontsize=12, color=muted, va="center")
    for x, s in ((.03, "The typical hit"), (.44, "Every hit: likeness of the two waves (1 = the same)"), (.755, "Level after the hit, ours minus reference, dB")):
        fig.text(x, top + .1 * h, s, fontsize=13, weight="bold", color=ink)
    gaps, t = level_gaps(m), np.arange(m["typical"].shape[2]) / m["sr"] * 1000
    for j, (lo, hi) in enumerate(m["bands_hz"]):
        y = top - (j + 1) * h + .24 * h
        ax = fig.add_axes([.085, y, .325, .68 * h])
        for w, c, nm in zip(m["typical"][j], colors, names):
            ax.plot(t, w, color=c, lw=1.6, label=nm)
        ax.set_xlim(0, t[-1])
        ax.set_yticks([])
        ax.axhline(0, color="#c6d1d8", lw=.7, zorder=0)
        ax.tick_params(length=2, colors=muted, labelsize=9)
        ax.spines[:].set_visible(False)
        s = m["shift_ms"][:, j]
        ok = np.isfinite(s)
        say = ("no time difference makes them alike" if ok.sum() * 2 < H else "in time" if abs(np.median(s[ok])) < .1 else
               f"ours {abs(np.median(s[ok])):.1f} ms {'late' if np.median(s[ok]) > 0 else 'early'}")
        fig.text(.03, y + .34 * h, f"{lo:g}–{hi:g}\nHz", fontsize=12, weight="bold", color=ink, va="center")
        ax.set_title(say, fontsize=11, color=ink, loc="right", pad=2)
        if j == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(0, 1.22), ncol=2, frameon=False, fontsize=11)
        ax = fig.add_axes([.465, y, .26, .68 * h])
        ax.axhspan(-1.05, 0, color="#f3f5f6", zorder=0)
        ax.plot(np.arange(H), m["likeness"][:, j], "o", color=colors[1], ms=6)
        ax.set(xlim=(-.6, H - .4), ylim=(-1.05, 1.08), yticks=(-1, 0, 1))
        step = max(1, int(np.ceil(H / 14)))
        ax.set_xticks(np.arange(0, H, step), lb[::step] if j == B - 1 else [""] * len(lb[::step]), fontsize=9)
        ax.tick_params(length=2, colors=muted, labelsize=9)
        ax.spines[:].set_visible(False)
        ax = fig.add_axes([.765, y, .21, .68 * h])
        for k, g in enumerate(gaps[j]):
            strong = np.isfinite(g) and abs(g) >= 6
            ax.text(k, .5, f"{g:+.0f}" if np.isfinite(g) else "–", ha="center", va="center", fontsize=17 if strong else 13,
                    weight="bold" if strong else "normal", color=ink if strong else muted)
        ax.set(xlim=(-.5, gaps.shape[1] - .5), ylim=(0, 1), yticks=[])
        ax.set_xticks(np.arange(gaps.shape[1]), [f"{a:g}–{b:g}" for a, b in m["spans_ms"]] if j == B - 1 else [""] * gaps.shape[1], fontsize=9)
        ax.tick_params(length=0, colors=muted)
        ax.spines[:].set_visible(False)
    fig.text(.24, .035 / B + .01, "ms after the hit", fontsize=10, color=muted, ha="center")
    fig.text(.595, .035 / B + .01, "hit", fontsize=10, color=muted, ha="center")
    fig.text(.87, .035 / B + .01, "ms after the hit   ·   – too quiet in both", fontsize=10, color=muted, ha="center")
    if path is not None:
        fig.savefig(path, dpi=80)
    return fig
