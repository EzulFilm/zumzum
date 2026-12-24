"""Do two versions of a sound swing together? Hit by hit, one low band at a time (review only, never an edit).

Equal levels do not make equal waves. A kick can have the right level in every band and still start early by another amount
in each, so that whatever plays on top of it adds where it should take away. And equal waves do not make equal sounds: a
tone 35 dB under the kick can be missing while the likeness reads 0.998. So this sheet shows both, side by side::

    draw(measure(ref, ours, sr, times), "waves.png")

- likeness   of the two waves as they lie, for every hit and band: 1 the same, 0 unrelated, -1 turned over. Two unrelated
             noises also reach some likeness in so short a time: that zone is shaded
- early/late the time difference at which that band would be most alike, when the hits together say so. A number only: no
             sound is moved
- levels     ours minus the reference in short spans after the hit, so that a missing tail or tone shows. Grey numbers are
             not sure: chance alone could make such a difference, or there are fewer than four hits

There is no number for whole recordings, and none for a hit over all bands.
"""
import numpy as np
from matplotlib.figure import Figure
from scipy import signal

from . import match, sheets

BANDS = ((35, 90), (90, 180), (180, 350), (350, 650))
SPANS_MS = ((0, 20), (20, 45), (45, 70), (70, 100), (100, 140))
FLOOR_DB = -45.0  # under the loudest span of all: too quiet to compare, as in the match sheet
SILENT_DB = -90.0 # dBFS: nothing under this is compared, however quiet the rest is
ALONE_DB = 30.0   # a hit that is this much softer in one recording than in the other is missing there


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


def _quiet(ref_db, ours_db, floor_db):
    """Which spans are too quiet to compare in both recordings."""
    loud = np.maximum(ref_db, ours_db)
    return loud < max(loud.max() + floor_db, SILENT_DB)


def measure(ref, ours, sr, times, *, bands=BANDS, length_ms=140, max_shift_ms=4.0, spans_ms=SPANS_MS, floor_db=FLOOR_DB):
    """Compare every hit in `times` (seconds) with the same hit in ours. Both start at the same moment.

    likeness (hits, bands): of the waves as they lie. shift_ms, best (hits, bands): ours is that much late (+) or early (-)
    in this band, and how alike it would be then; NaN when no time difference within reach_ms makes them alike (0.8 or
    more). reach_ms (bands): `max_shift_ms`, but at most a third of one swing of the band, because further away the next
    swing fits as well. noise (bands): the likeness that two unrelated noises stay under 95 times in 100. ref_db, ours_db
    (hits, bands, spans): levels in dBFS. missing: the hits that only one recording plays; nothing else is said about them.
    Where a band is too quiet to compare in both, its likeness is NaN: `floor_db` under the loudest span of all, or more.
    Lower it to compare soft tails, such as a room; then the noise of the recording counts too.
    Everything compares the two recordings with each other; nothing says how even the hits of one recording are.
    """
    ref, ours = _mono(ref), _mono(ours)
    times = np.atleast_1d(np.asarray(times, float))
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("Give the hits as a list of seconds")
    if not len(bands):
        raise ValueError("Give at least one band")
    for lo, hi in bands:
        if not 0 < lo < hi < sr / 2:
            raise ValueError(f"band {lo} to {hi} Hz does not fit between 0 and half the sample rate")
    for name, v in (("length_ms", length_ms), ("max_shift_ms", max_shift_ms)):
        if not np.isfinite(v) or v * sr < 2000:
            raise ValueError(f"{name} must be a number of ms, at least two samples long")
    if not -100 <= floor_db < 0:
        raise ValueError("floor_db must be a number of dB under the loudest, from -100 up to 0")
    if not len(spans_ms) or any(not 0 <= a < b < np.inf or round(b * sr / 1000) <= round(a * sr / 1000) for a, b in spans_ms):
        raise ValueError("Each span needs a start and a later end in ms after the hit")
    n, size = round(length_ms * sr / 1000), min(len(ref), len(ours))
    start = np.rint(times * sr).astype(int)
    ends = [round(b * sr / 1000) for _, b in spans_ms]
    late = [f"{t:g} s" for t, k in zip(times, start) if k < 0 or k + max(n, *ends) > size]
    if late:
        raise ValueError("these hits do not lie inside both recordings: " + ", ".join(late))
    H, B = len(times), len(bands)
    like, best, shift = (np.full((H, B), np.nan) for _ in range(3))
    rdb, odb = np.zeros((H, B, len(spans_ms))), np.zeros((H, B, len(spans_ms)))
    typical, reaches, waves = np.zeros((B, 2, n)), np.zeros(B), []
    for j, (lo, hi) in enumerate(bands):
        sos = signal.butter(3, (lo, hi), "bandpass", fs=sr, output="sos")
        a, b = (signal.sosfiltfilt(sos, x[:size]) for x in (ref, ours))
        reach = int(min(max_shift_ms / 1000, 1 / (3 * np.sqrt(lo * hi))) * sr)
        A, O = np.stack([a[k:k + n] for k in start]), np.stack([b[k:k + n] for k in start])
        reaches[j] = reach / sr * 1000
        waves.append((A, O))
        for i, k in enumerate(start):
            like[i, j] = _alike(A[i], O[i])
            c = [(_alike(A[i], b[k + d:k + d + n]), d) for d in range(-reach, reach + 1) if 0 <= k + d and k + d + n <= size]
            c = [q for q in c if np.isfinite(q[0])]
            if c and max(c)[0] >= .8 and abs(max(c)[1]) < reach:
                best[i, j], shift[i, j] = max(c)[0], max(c)[1] / sr * 1000
            for s, (p, q) in enumerate(spans_ms):
                u = slice(k + round(p * sr / 1000), k + round(q * sr / 1000))
                rdb[i, j, s], odb[i, j, s] = (10 * np.log10(np.mean(z[u] ** 2) + 1e-20) for z in (a, b))
    soft = _quiet(rdb, odb, floor_db)
    peak = np.stack([rdb.max((1, 2)), odb.max((1, 2))])
    gone = (abs(peak[0] - peak[1]) >= ALONE_DB) & ~soft.all((1, 2))
    missing = [dict(hit=int(i), where="ours" if peak[0, i] > peak[1, i] else "reference") for i in np.flatnonzero(gone)]
    quiet = soft.all(2)
    for v in (like, best, shift):
        v[gone[:, None] | quiet] = np.nan
    both = ~gone if (~gone).any() else np.ones(H, bool)
    for j, (A, O) in enumerate(waves):
        typical[j] = np.median(A[both], 0), np.median(O[both], 0)
    noise = np.minimum(1.96 / np.sqrt(2 * np.array([hi - lo for lo, hi in bands]) * n / sr), 1)
    return dict(times_s=times, bands_hz=[tuple(b) for b in bands], spans_ms=[tuple(s) for s in spans_ms], floor_db=floor_db, sr=sr,
                likeness=like, best=best, shift_ms=shift, reach_ms=reaches, noise=noise, missing=missing, ref_db=rdb, ours_db=odb, typical=typical)


def level_gaps(m):
    """(gap, chance), both (bands, spans), dB: the typical difference, ours minus the reference, taken hit by hit, and how large
    it gets by chance alone (`match.chance`; infinite with fewer than `match.FEW` hits). Hits that only one recording plays are
    left out. NaN where both are too quiet to compare."""
    a, b = m["ref_db"], m["ours_db"]
    top = max(a.max(), b.max())
    D = np.where(_quiet(a, b, m["floor_db"]), np.nan, np.maximum(b, top - 100) - np.maximum(a, top - 100))
    D[[v["hit"] for v in m["missing"]]] = np.nan
    with np.errstate(all="ignore"):
        gap = np.ma.median(np.ma.masked_invalid(D), axis=0).filled(np.nan)
    gap[np.isfinite(D).sum(0) * 2 <= len(D) - len(m["missing"])] = np.nan          # too quiet in most hits
    return gap, match.chance(D)


def time_gap(m, j):
    """(words, sure): what the hits together say about early and late in band `j`, ours against the reference.

    "in time" needs three quarters of the hits to be so themselves. Early or late needs three quarters that are alike at some
    time difference, and a typical one larger than chance makes it (`match.chance`); else it is not sure. Fewer than
    `match.FEW` hits are listed."""
    heard = np.isfinite(m["likeness"][:, j])
    s, used = m["shift_ms"][heard, j], heard.sum()
    alike = s[np.isfinite(s)]
    if not used:
        return "too quiet to compare", False
    if used < match.FEW:
        return ", ".join("not alike" if np.isnan(v) else _ms(v) for v in s), False
    if len(alike) * 2 < used:
        return f"not alike within ±{m['reach_ms'][j]:.1f} ms", True
    if (abs(alike) < .1).sum() * 4 >= used * 3:
        return "in time", True
    mid = np.median(alike)
    if len(alike) * 4 >= used * 3 and abs(mid) >= .05 and abs(mid) > match.chance(s[:, None])[0]:
        return "ours " + _ms(mid), True
    return "not sure", False


def _ms(v):
    return "in time" if abs(v) < .05 else f"{abs(v):.1f} ms {'late' if v > 0 else 'early'}"


def draw(m, path=None, title="Do the waves swing together?", names=("reference", "ours"), labels=None):
    """Left the typical wave per band as it lies, middle every hit, right the levels in time. Returns the Figure."""
    B, H = len(m["bands_hz"]), len(m["times_s"])
    lb = [str(v) for v in labels] if labels is not None else [f"{t:.2f}" for t in m["times_s"]]
    if len(lb) != H:
        raise ValueError(f"{len(lb)} labels for {H} hits")
    fg, dim, colors, P = sheets.FG, "#9aa0ac", ("#4fc3ff", "#ff9f43"), dict(parse_math=False)
    tall = 3.0 + 2.1 * B
    fig = Figure(figsize=(20, tall), facecolor=sheets.BG)
    top, h = 1 - 2.15 / tall, 2.1 / tall
    fig.text(.03, 1 - .45 / tall, title, fontsize=20, weight="bold", color=fg, va="center", **P)
    soft = np.delete(_quiet(m["ref_db"], m["ours_db"], m["floor_db"]), [v["hit"] for v in m["missing"]], axis=0)
    under = (f"{-SILENT_DB:g} dB under full scale" if max(m["ref_db"].max(), m["ours_db"].max()) + m["floor_db"] < SILENT_DB else
             f"{-m['floor_db']:g} dB under the loudest")
    left = f"   {soft.sum()} of {soft.size} spans are more than {under} and not compared." if soft.any() else ""
    fig.text(.03, 1 - .88 / tall, "Middle of the stereo image. Nothing is moved: early and late are only read off." + left, fontsize=12, color=dim, va="center")
    said = [f"Silent in {n} only: " + ", ".join(lb[v["hit"]] for v in m["missing"] if v["where"] == w) for w, n in
            (("reference", names[0]), ("ours", names[1])) if any(v["where"] == w for v in m["missing"])]
    if H - len(m["missing"]) < match.FEW:
        said.append(f"Too few hits to know: {H - len(m['missing'])}, at least {match.FEW} are needed to tell a difference from chance")
    fig.text(.03, 1 - 1.25 / tall, "   ·   ".join(said), fontsize=12, color="#ffe08a", va="center", **P)
    for x, t in ((.03, "The typical hit"), (.44, "Every hit: likeness of the two waves (1 = the same)"),
                 (.745, "Level after the hit, ours minus reference, dB")):
        fig.text(x, top + .12 * h, t, fontsize=13, weight="bold", color=fg)
    (gaps, luck), t = level_gaps(m), np.arange(m["typical"].shape[2]) / m["sr"] * 1000

    def panel(box):
        ax = fig.add_axes(box, facecolor=sheets.FLOOR)
        ax.tick_params(length=2, colors=dim, labelsize=9)
        ax.spines[:].set_visible(False)
        return ax

    for j, (lo, hi) in enumerate(m["bands_hz"]):
        y, last = top - (j + 1) * h + .24 * h, j == B - 1
        fig.text(.03, y + .34 * h, f"{lo:g}–{hi:g}\nHz", fontsize=12, weight="bold", color=fg, va="center")
        ax = panel([.085, y, .325, .68 * h])
        for w, c, nm in zip(m["typical"][j], colors, names):
            ax.plot(t, w, color=c, lw=1.6, label=nm)
        ax.set(xlim=(0, t[-1]), yticks=[])
        ax.axhline(0, color="#3a3f4b", lw=.7, zorder=0)
        say, sure = time_gap(m, j)
        ax.set_title(say, fontsize=11, color=fg if sure else dim, loc="right", pad=2)
        if j == 0:
            for q in ax.legend(loc="lower left", bbox_to_anchor=(0, .97), ncol=2, frameon=False, fontsize=11, labelcolor=fg).get_texts():
                q.set_parse_math(False)
        ax = panel([.46, y, .255, .68 * h])
        ax.axhspan(-m["noise"][j], m["noise"][j], color="#2a2e38", zorder=0)
        ax.axhline(0, color="#3a3f4b", lw=.7, zorder=1)
        ax.plot(np.arange(H), m["likeness"][:, j], "o", color=colors[1], ms=6)
        ax.set(xlim=(-.6, H - .4), ylim=(-1.08, 1.08), yticks=(-1, 0, 1))
        step = max(1, int(np.ceil(H / 14)))
        ax.set_xticks(np.arange(0, H, step), lb[::step] if last else [""] * len(lb[::step]), fontsize=9, **P)
        ax = panel([.745, y, .225, .68 * h])
        for k, g in enumerate(gaps[j]):
            sure = np.isfinite(g) and abs(g) > luck[j, k]
            strong = sure and abs(g) >= 6
            ax.text(k, .5, f"{g:+.0f}" if np.isfinite(g) else "–", ha="center", va="center", fontsize=17 if strong else 13,
                    weight="bold" if strong else "normal", color=fg if sure else "#6b7280")
        ax.set(xlim=(-.5, gaps.shape[1] - .5), ylim=(0, 1), yticks=[])
        ax.set_xticks(np.arange(gaps.shape[1]), [f"{a:g}–{b:g}" for a, b in m["spans_ms"]] if last else [""] * gaps.shape[1], fontsize=9)
    low = .3 / tall
    fig.text(.2475, low, "ms after the hit", fontsize=10, color=dim, ha="center")
    fig.text(.5875, low, "hit   ·   shaded: unrelated noise gets this far too", fontsize=10, color=dim, ha="center")
    fig.text(.8575, low, "ms after the hit   ·   grey: not sure   ·   – too quiet", fontsize=10, color=dim, ha="center")
    if path is not None:
        fig.savefig(path, dpi=80, facecolor=sheets.BG)
    return fig
