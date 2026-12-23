"""Named places of a sound (Hz from-to, ms from-to), followed through every hit (review only)."""
import numpy as np
from scipy import signal

from . import sheets

MIN_MS, MIN_RATIO = 5, 1.05                                                # the smallest place: 5 ms long, 5 % wide


def measure(specs, tracks, sr, times, labels, cents=0, shift_ms=0.0, lined_up=True, floor_dbfs=-np.inf):
    """Each spec is (name, middle/side, Hz pair, ms pair, optional event indices).
    Measure paired RMS levels with zero-phase bandpass filters. Keep per-event
    values so that a single loud crash cannot masquerade as the typical hit. The filter is 6 dB down at both ends of the
    Hz pair, so put the ends between two harmonics of a note, not on one. `tracks`: reference, ours, and our separated
    copy or None. `cents`: tuning of the reference; its Hz pair moves along. `shift_ms`: how `match.compare_hits` moved ours
    (negative = ours is late), taken away here too; `lined_up=False`: it could not be lined up.
    `floor_dbfs`: a place that stays under this level in both can't be heard next to the rest of the hit.
    `says`: "add" or "reduce" only when the typical difference is 1 dB or more and more than chance (`match.chance`), else
    "close" or "unsure"; "check" when the separated copy does not show it; "not heard" under `floor_dbfs`; None with too few hits or when not lined up (then there is no difference either).
    """
    from .match import chance                                              # match draws these places, so not at the top
    rows, moved = [], int(round(-shift_ms * sr / 1000))
    for name, place, hz, ms, *subset in specs:
        if place not in ("middle", "side"):
            raise ValueError(f"place {name!r}: {place!r} is neither 'middle' nor 'side'")
        if not 0 < hz[0] < hz[1] or hz[1] * max(1, 2 ** (cents / 1200)) >= sr / 2:
            raise ValueError(f"place {name!r}: {hz[0]}-{hz[1]} Hz is not a range between 0 and {sr / 2:g} Hz")
        if hz[1] < hz[0] * MIN_RATIO:
            raise ValueError(f"place {name!r}: {hz[0]}-{hz[1]} Hz is too narrow: at least {(MIN_RATIO - 1) * 100:.0f} % wide")
        if not ms[0] < ms[1]:
            raise ValueError(f"place {name!r}: {ms[0]} to {ms[1]} ms: the first number must be the smaller one")
        if ms[1] - ms[0] < MIN_MS:
            raise ValueError(f"place {name!r}: {ms[0]} to {ms[1]} ms is too short: at least {MIN_MS} ms")
        ids = np.array(subset[0] if subset else range(len(times)), dtype=int)
        start = np.rint((np.asarray(times)[ids] + ms[0] / 1000) * sr).astype(int)
        n = round((ms[1] - ms[0]) * sr / 1000)
        size = min(x.shape[-1] for x in tracks if x is not None)
        valid = (np.minimum(start, start + moved) >= 0) & (np.maximum(start, start + moved) + n <= size)
        if not valid.any() and (start >= 0).any() and (start[start >= 0] + n <= size).any():      # only after the shift
            rows.append(dict(name=name, place=place, hz=hz, ms=ms, labels=[], levels_dbfs=[[] for x in tracks if x is not None],
                             median_gap_db=None, checked_gap_db=None, stable=True, says=None, same_direction=0))
            continue
        if not valid.any():
            raise ValueError(f"place {name!r}: {ms[0]} to {ms[1]} ms lies outside the recordings for every hit")
        levels = []
        for i, x in enumerate(tracks):
            if x is None:
                continue
            freq = np.array(hz) * (2 ** (cents / 1200) if i == 0 else 1)
            sos = signal.butter(3, freq, fs=sr, btype="bandpass", output="sos")
            # Use context, even for very short gates. Do not join unrelated hits.
            pad = int(sr * max(.05, 8 / freq[0]))
            values = []
            for j in start[valid] + (moved if i else 0):
                a = max(0, j - pad)
                y = np.atleast_2d(x)[..., a:j+n+pad]
                if place == "side":
                    z = (y[0] - y[-1]) / 2
                else:
                    z = (y[0] + y[-1]) / 2
                v = signal.sosfiltfilt(sos, z)[j-a:j-a+n]
                values.append(10 * np.log10(np.mean(v**2) + 1e-14))
            levels.append(np.array(values))
        gaps = [v - levels[0] for v in levels[1:]]
        d = [round(float(np.median(g)), 1) for g in gaps]
        stable = len(d) == 1 or (np.sign(d[0]) == np.sign(d[1]) and abs(d[1]) >= abs(d[0]) / 2)
        sure = float(chance(gaps[0][:, None])[0])                              # infinite with too few hits
        heard = max(float(np.median(v)) for v in levels[:2]) >= floor_dbfs
        says = (None if not lined_up or not np.isfinite(sure) else "not heard" if not heard else "close" if abs(d[0]) < 1 else "unsure" if abs(d[0]) < sure
                else "check" if not stable else "reduce" if d[0] > 0 else "add")
        rows.append(dict(name=name, place=place, hz=hz, ms=ms, labels=[labels[k] for k in ids[valid]],
                         levels_dbfs=np.round(levels, 2).tolist(), median_gap_db=d[0] if lined_up else None,
                         checked_gap_db=d[1] if len(d) == 2 and lined_up else None, stable=bool(stable), says=says,
                         same_direction=int(np.sum(np.sign(gaps[0]) == np.sign(d[0])))))
    return rows


def draw(fig, rows, height, colors, down=0.0, names=("reference", "ours", "ours, separated")):
    """Up to three comparisons, in audition order. All three traces share a scale."""
    fig.text(.04, 1 - (1.18 + down) / height, "NAMED PLACES through every hit: level in dBFS; the title gives the median difference, " + names[1] + " minus " + names[0],
             fontsize=11, color=sheets.FG, va="top")
    for j, name in enumerate(names):
        if j < len(rows[0]["levels_dbfs"]):
            fig.text(.66 + .09 * j, 1 - (1.18 + down) / height, name, color=colors[j], fontsize=12, va="top")
    for i, row in enumerate(rows[:3]):
        left = .04 + .315 * i
        gap, checked = row["median_gap_db"], row["checked_gap_db"]
        fig.text(left, 1 - (1.55 + down) / height, f"{row['name']}   " + (f"/   {row['says']}   " if row["says"] else "") + ("(outside the recordings)" if not row["labels"] else "(not lined up)" if gap is None else f"({gap:+.1f} dB)"),
                 fontsize=15, color=colors[1] if gap and gap > 0 else colors[0], va="top", weight="bold")
        a, b = row["ms"]
        l, h = row["hz"]
        sub = f"{row['place']}   {l}-{h} Hz   {a} to {b} ms"
        if checked is not None:
            sub += f"    separated {checked:+.1f} dB"
        fig.text(left, 1 - (1.93 + down) / height, sub, color=sheets.FG, fontsize=11, va="top")
        ax = fig.add_axes([left + .018, 1 - (4.04 + down) / height, .272, 1.72 / height])
        sheets._style(ax)
        for y, col in zip(row["levels_dbfs"], colors):
            ax.plot(y, "o-", color=col, lw=1.55, ms=4)
        ax.grid(color="#262b36")
        labels = row["labels"]
        ticks = range(0, len(labels), max(1, int(np.ceil(len(labels) / 10))))
        ax.set_xticks(list(ticks), [labels[t] for t in ticks])
        ax.tick_params(labelsize=9)

