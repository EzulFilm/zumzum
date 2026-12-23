"""What a listener follows inside the bar, for comparing two records of the same music (review only, never an edit).

Average spectra and levels can agree while two mixes sound nothing alike. These views keep what an average throws away:

- `steps`: how loud and how sharp every sixteenth is, bar by bar, in one band: accents, ghost notes, a second rhythm;
- `fold`: the level inside one repeating cycle, so the floor between hits and the swell after them show;
- `width_map`: side against middle in every third-octave band over time;
- `colour`: the upper part of a sound against its low part over time: notes that open, growl or stay plain;
- `lead_over`: how far the leading part stands over everything else, moment by moment;
- `texture`: how noisy or pitched the sound is over time, from the flatness of its spectrum;
- `fill_map`: the level of every band through one bar, against that band's own peak: what stays between the hits;
- `tone_map`: every band of one part against its strongest band, moment by moment: vowels, breath, a dull synth;
- `bar_likeness`: which bars are the same recording again (a loop), not merely the same notes.

`groove_sheet` draws them for two or more records side by side.

The grid is given (tempo and the time of the first bar line); nothing here estimates a tempo. Levels are dB of power.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

from . import sheets  # noqa: E402
from .audio import validate  # noqa: E402

EPS = 1e-12
SELF = .5                                                                 # likeness of a sound to itself a little later: above it, held


def _2d(x):
    x = np.asarray(x, float)
    return x[None] if x.ndim == 1 else x


def _band(x, sr, lo, hi):
    hi = min(hi, .49 * sr)
    kind, w = ("lowpass", hi) if lo <= 0 else ("bandpass", [lo, hi])
    return signal.sosfiltfilt(signal.butter(3, w, kind, fs=sr, output="sos"), _2d(x), axis=-1)


def envelope(x, sr, lo, hi, win_s=.010, hop_s=.002):
    """Power envelope (dB) of the band, both channels together: (times of the window centres, level)."""
    p = (_band(x, sr, lo, hi) ** 2).mean(0)
    w, h = max(1, int(round(win_s * sr))), max(1, int(round(hop_s * sr)))
    if len(p) < w:
        return np.zeros(0), np.zeros(0)
    c = np.r_[0, np.cumsum(p)]
    i = np.arange(0, len(p) - w + 1, h)
    return (i + w / 2) / sr, 10 * np.log10((c[i + w] - c[i]) / w + EPS)


def steps(x, sr, bpm, lo, hi, t0=0.0, per_bar=16, beats=4, early_s=.02):
    """Per bar and step: the peak level (dB) and the rise (dB) over the quietest moment of the 60 ms before it.

    A step's window opens `early_s` before its grid time and closes the same amount before the next one. Only whole
    bars are returned. The rise of a step that opens with the clip itself is blank: what came before it is unknown.
    Levels are held at 70 dB under the loudest moment, so a hit out of digital silence reads at most 70."""
    t, e = envelope(x, sr, lo, hi)
    dur, step = _2d(x).shape[1] / sr, beats * 60 / bpm / per_bar
    bars = int(np.floor((dur - t0) / (step * per_bar) + 1e-3))
    L, R = np.full((bars, per_bar), np.nan), np.zeros((bars, per_bar))
    if not len(e):
        return L, R
    e = np.maximum(e, e.max() - 70)
    for b in range(bars):
        for s in range(per_bar):
            a = t0 + (b * per_bar + s) * step - early_s
            k = np.flatnonzero((t >= a) & (t < a + step))
            if not len(k):
                continue
            L[b, s] = e[k].max()
            # the largest climb inside the window, each moment against the quietest one of the 60 ms before it
            j = np.arange(max(0, k[0] - 30), k[-1] + 1)
            q = e[j]
            m = np.array([q[max(0, i - 30):i + 1].min() for i in range(len(q))])
            R[b, s] = (q - m)[j >= k[0]].max() if k[0] > 0 else np.nan
    return L, R


def fold(x, sr, bpm, lo, hi, t0=0.0, beats=2):
    """The level through one cycle of `beats` beats: (seconds, lower quartile, median, upper quartile), dB.

    Each cycle is read against the loudest median moment, so 0 dB is the hit and the curve shows how far the sound
    falls between hits."""
    t, e = envelope(x, sr, lo, hi)
    cyc = beats * 60 / bpm
    n = int(np.floor((_2d(x).shape[1] / sr - t0) / cyc + 1e-3))
    g = np.arange(0, cyc, .002)
    if n < 1 or not len(e):
        return g, *(np.full(len(g), np.nan),) * 3
    M = np.array([np.interp(t0 + c * cyc + g, t, e) for c in range(n)])
    a, m, b = np.percentile(M, [25, 50, 75], axis=0)
    top = m.max()
    return g, a - top, m - top, b - top


def _power_spec(y, sr, win_s, hop_s):
    n = int(2 ** np.round(np.log2(win_s * sr)))
    h = max(1, int(round(hop_s * sr)))
    f, t, Z = signal.stft(y, sr, window="hann", nperseg=n, noverlap=n - h, boundary=None, padded=False)
    return f, t, np.abs(Z) ** 2


def _thirds(fmin, fmax):
    k = np.arange(np.ceil(3 * np.log2(fmin / 1000)), np.floor(3 * np.log2(fmax / 1000)) + 1)
    return 1000 * 2 ** (k / 3)


def width_map(x, sr, fmin=125.0, fmax=12500.0, win_s=.093, hop_s=.023, floor_db=50.0):
    """Side over middle (dB) per third-octave band and moment: (centres Hz, times, map).

    Cells more than `floor_db` under the loudest cell are blank: their width is that of noise. Mono input reads -60."""
    x = _2d(x)
    m, s = (x.mean(0), (x[0] - x[1]) / 2) if x.shape[0] > 1 else (x[0], np.zeros(x.shape[1]))
    f, t, M = _power_spec(m, sr, win_s, hop_s)
    S = _power_spec(s, sr, win_s, hop_s)[2]
    fc = _thirds(fmin, min(fmax, .45 * sr))
    sel = [(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6)) for c in fc]
    keep = [i for i, k in enumerate(sel) if k.any()]
    PM, PS = (np.array([P[sel[i]].sum(0) for i in keep]) for P in (M, S))
    tot = PM + PS
    W = np.clip(10 * np.log10((PS + EPS * 1e-6) / (PM + EPS * 1e-6)), -60, 60)
    W[tot < tot.max() * 10 ** (-floor_db / 10)] = np.nan
    return fc[keep], t, W


def colour(x, sr, low=(40.0, 300.0), high=(300.0, 1500.0), win_s=.080, hop_s=.010, floor_db=30.0):
    """The upper band over the lower one (dB) through time; blank where the low band is `floor_db` under its peak."""
    t, a = envelope(x, sr, *low, win_s, hop_s)
    _, b = envelope(x, sr, *high, win_s, hop_s)
    c = b - a
    if len(a):
        c[a < a.max() - floor_db] = np.nan
    return t, c


def lead_over(lead, others, sr, lo=250.0, hi=4000.0, win_s=.096, hop_s=.010, floor_db=30.0):
    """The leading part over the sum of the others (dB) in one band; blank while the lead rests."""
    t, a = envelope(lead, sr, lo, hi, win_s, hop_s)
    _, b = envelope(sum(_2d(o) for o in others), sr, lo, hi, win_s, hop_s)
    d = np.clip(a - b, -40, 40)
    if len(a):
        d[a < a.max() - floor_db] = np.nan
    return t, d


def texture(x, sr, lo=700.0, hi=6000.0, win_s=.046, hop_s=.010, floor_db=45.0):
    """Flatness of the spectrum in the band (dB, 0 = white noise, very negative = clear pitches) over time.

    White noise reads about -2.5 because single frames scatter. Blank where the band is `floor_db` under its peak."""
    f, t, P = _power_spec(_2d(x).mean(0), sr, win_s, hop_s)
    Q = P[(f >= lo) & (f <= hi)] + EPS * 1e-6
    fl = 10 * (np.log10(Q).mean(0) - np.log10(Q.mean(0)))
    p = Q.mean(0)
    fl[p < p.max() * 10 ** (-floor_db / 10)] = np.nan
    return t, fl


def _third_levels(x, sr, fmin, fmax, win_s, hop_s):
    f, t, P = 0, 0, 0
    for ch in _2d(x):
        f, t, Q = _power_spec(ch, sr, win_s, hop_s)
        P = P + Q / _2d(x).shape[0]
    fc = _thirds(fmin, min(fmax, .45 * sr))
    sel = [(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6)) for c in fc]
    keep = [i for i, k in enumerate(sel) if k.any()]
    return fc[keep], t, 10 * np.log10(np.array([P[sel[i]].sum(0) for i in keep]) + EPS)


def fill_map(x, sr, bpm, t0=0.0, beats=4, fmin=250.0, fmax=14000.0):
    """The median level of every third-octave band through a cycle of `beats` beats, dB under that band's own peak:
    (centres Hz, seconds, map). Windows are 23 ms, so a gap shorter than that does not reach its full depth."""
    fc, t, D = _third_levels(x, sr, fmin, fmax, .023, .005)
    cyc = beats * 60 / bpm
    n = int(np.floor((_2d(x).shape[1] / sr - t0) / cyc + 1e-3))
    g = np.arange(0, cyc, .005)
    if n < 1:
        return fc, g, np.full((len(fc), len(g)), np.nan)
    M = np.array([[np.interp(t0 + c * cyc + g, t, row) for row in D] for c in range(n)])
    M = np.median(M, axis=0)
    return fc, g, M - M.max(axis=1, keepdims=True)


def tone_map(x, sr, fmin=200.0, fmax=12500.0, floor_db=35.0):
    """Every third-octave band against the strongest band of the same moment (dB): (centres Hz, times, map).
    Moments `floor_db` under the loudest one are blank."""
    fc, t, D = _third_levels(x, sr, fmin, fmax, .046, .010)
    top = D.max(axis=0)
    T = D - top
    T[:, top < top.max() - floor_db] = np.nan
    return fc, t, T


def _whiten(y, sr, lo, hi):
    _, _, S = signal.stft(y, sr, nperseg=2048, noverlap=1536)
    a = np.abs(S)
    S = S / (uniform_filter1d(a, 31, axis=0) + a.max() * 1e-4 + EPS)
    f = np.arange(S.shape[0]) * sr / 2048
    S[(f < lo) | (f > hi)] = 0
    return signal.istft(S, sr, nperseg=2048, noverlap=1536)[1][:len(y)]


def bar_likeness(x, sr, bpm, t0=0.0, beats=4, lo=300.0, hi=6000.0, pieces=8, slack_s=.009):
    """Bars x bars, 0 to 1: how far each bar is the same recording as another one.

    Every bar is cut into pieces; a piece is slid over the same place of the other bar by up to `slack_s` and the best
    normalised correlation of the flattened spectrum counts; the median over the pieces is kept. A loop reads near 1,
    the same notes played again near 0. A held note matches itself anywhere, loop or not: pieces that resemble their own
    bar a little later (`SELF`) prove nothing and are left out, as silent ones are. A pair with under half of its
    sounding pieces left is blank: it cannot be told. A voice over a loop lowers the likeness: give the drums alone to find theirs."""
    y = _whiten(_2d(x).mean(0), sr, lo, hi)
    bar = beats * 60 / bpm
    n = int(np.floor((len(y) / sr - t0) / bar + 1e-3))
    w, k = int(bar * sr / pieces), int(slack_s * sr)
    nf = int(2 ** np.ceil(np.log2(2 * w + 2 * k)))
    yp = np.pad(y, (k, k + w))
    C = np.r_[0, np.cumsum(yp ** 2)]
    loud = (y ** 2).mean()
    if not np.any(x) or n < 1:
        return np.full((max(n, 0),) * 2, np.nan)
    A, B, E, own = {}, {}, {}, {}
    far = np.r_[int(.008 * sr):int(.040 * sr)]                            # shifts at which only a held sound still fits itself
    for b in range(n):
        for q in range(pieces):
            i = int(round((t0 + (b + q / pieces) * bar) * sr))
            h = yp[i + k:i + k + w]
            A[b, q], E[b, q] = np.fft.rfft(h, nf), (h ** 2).sum()
            B[b, q] = np.fft.rfft(yp[i:i + w + 2 * k], nf), C[i + w:i + w + 2 * k + 1] - C[i:i + 2 * k + 1]
            r = np.fft.irfft(np.abs(A[b, q]) ** 2, nf)
            c2 = np.cumsum(h ** 2)                                        # energy of the parts that overlap at each shift
            j = far[far < w // 2]
            both = np.sqrt((c2[-1] - c2[j - 1]) * c2[w - 1 - j]) + loud * w * 1e-4
            own[b, q] = float(np.max(np.abs(r[j]) / both))
    R = np.full((n, n), np.nan)
    for a in range(n):
        for b in range(n):
            v, heard = [], 0
            for q in range(pieces):
                F, e = B[b, q]
                if E[a, q] < loud * w * 1e-3 or e.max() < loud * w * 1e-3:
                    continue
                heard += 1
                if min(own[a, q], own[b, q]) > SELF:
                    continue
                c = np.fft.irfft(F * np.conj(A[a, q]), nf)[:2 * k + 1]
                v.append(np.max(np.abs(c) / np.sqrt(E[a, q] * np.maximum(e, loud * w * 1e-4))))
            if v and len(v) >= heard / 2:
                R[a, b] = min(1.0, np.median(v))
    return np.fmax(R, R.T)


def _heat(ax, M, f, x1, lo, hi, title, cmap):
    sheets._style(ax)
    ax.set_facecolor(sheets.FLOOR)
    ax.grid(False)
    im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest",
                   extent=[0, x1, -.5, len(f) - .5])
    tk = [v for v in (250, 500, 1000, 2000, 4000, 8000) if f[0] <= v * 1.01 and v <= f[-1] * 1.01]
    ax.set_yticks([np.interp(np.log2(v), np.log2(f), np.arange(len(f))) for v in tk])
    ax.set_yticklabels([f"{v / 1000:g}k" if v >= 1000 else str(v) for v in tk])
    ax.set_title(title, fontsize=10, loc="left", color=sheets.FG)
    return im


def groove_sheet(path, tracks, title, bpm, t0=0.0, section=None, beats=4):
    """tracks: [(name, {"mix": audio, "lead": audio, "rest": audio}, sr)], one column each; "lead" and "rest" are
    optional. `section` = (first bar, last bar), counted from 1, for every view but the bar-against-bar one, which
    always shows the whole clip. Returns the numbers written in the titles, one dict per track."""
    bar = beats * 60 / bpm
    for nm, parts, sr in tracks:
        for y in parts.values():
            validate(y, sr)
        n = int((_2d(parts["mix"]).shape[1] / sr - t0) / bar + 1e-3)
        a, b = section or (1, n)
        if t0 < 0 or not 1 <= a <= b <= n:
            raise ValueError(f"{nm}: bars {a}-{b} do not lie inside the clip ({max(n, 0)} whole bars after t0 = {t0:g} s)")
    has = all("lead" in p for _, p, _ in tracks)
    rows = 5 if has else 2
    fig = plt.figure(figsize=(8.2 * len(tracks), 3.5 * rows + 1.2), facecolor=sheets.BG)
    gs = fig.add_gridspec(rows, len(tracks), hspace=.42, wspace=.14, left=.055, right=.94, top=1 - 1.15 / (3.5 * rows + 1.2),
                          bottom=.035)
    seq, div = sheets.zz_cmap(), "RdBu_r"
    out = []

    def bar_ax(im, j, r, label):
        if j == len(tracks) - 1:
            p = fig.axes[-1].get_position()
            c = fig.colorbar(im, cax=fig.add_axes([.95, p.y0, .009, p.height]))
            c.set_label(label, color=sheets.FG, fontsize=8)
            c.ax.tick_params(colors="#9aa0ac", labelsize=8)

    for j, (nm, parts, sr) in enumerate(tracks):
        b0, b1 = section or (1, int((_2d(parts["mix"]).shape[1] / sr - t0) / bar + 1e-3))

        def cut(y):
            return _2d(y)[:, int(round((t0 + (b0 - 1) * bar) * sr)):int(round((t0 + b1 * bar) * sr))]

        mix, m = cut(parts["mix"]), {}
        dur = mix.shape[1] / sr
        # 1. what stays between the hits
        f, g, F = fill_map(mix, sr, bpm, beats=beats)
        hi = fold(mix, sr, bpm, 8000, 15000)[2]
        m["highs_fall_db"] = round(float(-np.nanmin(hi)), 1) if np.isfinite(hi).any() else None
        ax = fig.add_subplot(gs[0, j])
        im = _heat(ax, F, f, beats, -45, 0, f"{nm}: one bar (median of bars {b0}-{b1}), each band under its own peak\n"
                   f"8-15 kHz falls {m['highs_fall_db']} dB between hits; dark = empty", seq)
        ax.set_xlabel("beat"); ax.set_xticks(range(beats)); ax.set_xticklabels(range(1, beats + 1)); ax.set_ylabel("Hz")
        bar_ax(im, j, 0, "dB under the band's peak")
        # 2. the same bar again?
        R = bar_likeness(parts["mix"], sr, bpm, t0, beats)
        n = len(R)
        ax = fig.add_subplot(gs[1, j]); sheets._style(ax); ax.grid(False); ax.set_facecolor(sheets.FLOOR)
        D = R.copy(); np.fill_diagonal(D, np.nan)
        prs = [(a + 1, b + 1) for a in range(n) for b in range(a + 1, n) if D[a, b] >= .6]
        m["looped_bars"] = prs
        m["unclear_pairs"] = int(np.isnan(D[np.triu_indices(n, 1)]).sum())     # held notes or silence: cannot be told
        im = ax.imshow(D, origin="lower", cmap=seq, vmin=0, vmax=1, aspect="auto", extent=[.5, n + .5, .5, n + .5])
        ax.set_xticks(range(1, n + 1)); ax.set_yticks(range(1, n + 1))
        ax.set_xlabel("bar"); ax.set_ylabel("bar")
        ax.set_title(f"{nm}: is a bar the same recording as another bar? bright = a loop\n"
                     + (f"loops: {', '.join(f'{a}={b}' for a, b in prs[:8])}" if prs else
                        "cannot be told: held notes or silence" if n > 1 and m["unclear_pairs"] == n * (n - 1) // 2 else
                        "no loop found in the mix (a voice on top can hide one)")
                     + (f"; {m['unclear_pairs']} pairs unclear (held notes)" if 0 < m["unclear_pairs"] < n * (n - 1) // 2 else ""), fontsize=10,
                     loc="left", color=sheets.FG)
        bar_ax(im, j, 1, "likeness 0-1")
        if has:
            lead = cut(parts["lead"])
            if not np.any(lead):
                m |= dict(lead_top_db=None, lead_width_db=None, lead_noise_db=None)
                if "rest" in parts:
                    m["lead_over_rest_db"] = None
                for r in (2, 3, 4):
                    ax = fig.add_subplot(gs[r, j]); sheets._style(ax); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
                    ax.set_title(f"{nm}: the lead is silent here", fontsize=10, loc="left", color=sheets.FG)
                out.append(m)
                continue
            f, t, T = tone_map(lead, sr)
            k = f >= 1250
            m["lead_top_db"] = round(float(np.nanmedian(np.nanmax(np.where(np.isnan(T[k]), -99, T[k]), 0)[~np.isnan(T[0])])), 1)
            ax = fig.add_subplot(gs[2, j])
            im = _heat(ax, np.ma.masked_invalid(T), f, dur, -40, 0, f"{nm}: the lead's tone, each band against its strongest\n"
                       f"best band above 1.25 kHz: {m['lead_top_db']} dB (median); moving bright patches = vowels", seq)
            ax.set_ylabel("Hz"); bar_ax(im, j, 2, "dB")
            f, t, W = width_map(lead, sr, fmin=200)
            m["lead_width_db"] = round(float(np.nanmedian(W[(f >= 1000) & (f <= 5000)])), 1)
            ax = fig.add_subplot(gs[3, j])
            im = _heat(ax, np.ma.masked_invalid(W), f, dur, -20, 20, f"{nm}: where the lead stands, side against middle\n"
                       f"1-5 kHz: {m['lead_width_db']} dB (median); blue = in the centre, red = at the sides", div)
            ax.set_ylabel("Hz"); bar_ax(im, j, 3, "side / middle, dB")
            ax = fig.add_subplot(gs[4, j]); sheets._style(ax)
            t, x = texture(lead, sr)
            m["lead_noise_db"] = round(float(np.nanmedian(x)), 1)
            ax.plot(t, x, color="#ffb347", lw=1, label="noisy (0) or pitched (-40), 0.7-6 kHz")
            if "rest" in parts:
                t, d = lead_over(lead, [cut(parts["rest"])], sr)
                m["lead_over_rest_db"] = round(float(np.nanmedian(d)), 1)
                ax.plot(t, d, color="#4fc7b0", lw=1, label="lead over the rest, 250 Hz-4 kHz")
            ax.axhline(0, color="#8a909c", lw=.6); ax.set_ylim(-45, 25); ax.set_xlim(0, dur)
            ax.set_ylabel("dB"); ax.set_xlabel("time (s)")
            ax.legend(fontsize=8, facecolor=sheets.BG, labelcolor=sheets.FG, loc="lower right", ncol=2)
            ax.set_title(f"{nm}: noise in the lead {m['lead_noise_db']} dB"
                         + (f", lead over the rest {m['lead_over_rest_db']} dB (medians)" if "rest" in parts else " (median)"),
                         fontsize=10, loc="left", color=sheets.FG)
        out.append(m)
    fig.suptitle(title, color=sheets.FG, fontsize=14, x=.055, y=1 - .25 / (3.5 * rows + 1.2), ha="left", va="top",
                 parse_math=False)
    fig.savefig(path, dpi=80, facecolor=sheets.BG)
    plt.close(fig)
    return out
