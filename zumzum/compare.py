"""Comparison sheet: a reference and our versions on the same scales (review output only; never an input to an edit).

Made for questions like "how does a mix compare with a reference mix?" (2026-11-30). Rows, top to
bottom:
- one spectrogram per track (Zumzum's multi-resolution display, `sheets.pretty_spec`), all on the first track's level
  scale, so brighter / louder reads as brighter / louder;
- level and brightness over time: RMS level (dBFS, a full-scale sine reads -3) and the spectral centroid of the mid
  signal, both from 4096-point frames every 1024 samples, drawn at the frame centres; the centroid is hidden where the
  level is more than 50 dB under the track's peak (the centroid of silence or hiss is meaningless);
- long-term spectrum in 1/3 octaves (31.5 Hz - 16 kHz), each track relative to its own loudest band;
- stereo per band: side level relative to mid, per 1/3 octave.

The band measurements come from Welch averaging with 32768-point Hann segments (1.35 Hz bins at 44.1 kHz), so even the
31.5 Hz band holds five bins. (A 4096-point FFT leaves one or two bins per band under 90 Hz and reads them up to 15 dB
wrong; that was found in a hand-drawn figure, 2026-11-30.)

All time rows share one time axis (the colour bars have their own column), and all band rows one frequency axis.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from scipy import signal  # noqa: E402

from zumzum import sheets  # noqa: E402

BANDS_HZ = 1000.0 * 2.0 ** (np.arange(-15, 13) / 3.0)       # 1/3-octave centres, 31.5 Hz .. 16 kHz
WELCH_N = 32768
FRAME, HOP = 4096, 1024
COLOURS = ("#e8e8e8", "#4fc7b0", "#ffb347", "#5cb6ff", "#ff8a80", "#c792ea")


def _ms(x):
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    mid = x.mean(0)
    side = (x[0] - x[1]) / 2 if x.shape[0] > 1 else np.zeros_like(mid)
    return mid, side


def _band_power(x, sr, n=WELCH_N):
    """mean-square power of x in each 1/3-octave band (Welch PSD integrated over the band); nan above Nyquist"""
    n = min(n, len(x))
    f, P = signal.welch(x, sr, window="hann", nperseg=n, noverlap=n // 2, scaling="density")
    df = f[1] - f[0]
    out = np.full(len(BANDS_HZ), np.nan)
    for i, c in enumerate(BANDS_HZ):
        lo, hi = c / 2 ** (1 / 6), c * 2 ** (1 / 6)
        if hi >= sr / 2:
            continue
        # each bin covers [f - df/2, f + df/2]: count the part of it inside the band (whole bins in or out would
        # move a 5-bin band by up to 1 dB)
        w = np.clip((np.minimum(f + df / 2, hi) - np.maximum(f - df / 2, lo)) / df, 0, 1)
        out[i] = (P * w).sum() * df
    return out


def third_octave_db(x, sr):
    """(band centres, mean-square level of the mid signal per 1/3 octave in dB): a sine of amplitude A in a band reads
    20 log10(A / sqrt 2)"""
    mid, _ = _ms(x)
    return BANDS_HZ, 10 * np.log10(_band_power(mid, sr) + 1e-20)


def side_re_mid_db(x, sr):
    """(band centres, side level relative to mid per 1/3 octave, dB): mono reads very low, L = -R very high"""
    mid, side = _ms(x)
    return BANDS_HZ, 10 * np.log10((_band_power(side, sr) + 1e-20) / (_band_power(mid, sr) + 1e-20))


def level_curve(x, sr, frame=FRAME, hop=HOP):
    """(frame-centre times s, RMS level dBFS of the mid, spectral centroid Hz of the mid)"""
    mid, _ = _ms(x)
    if len(mid) < frame:
        mid = np.pad(mid, (0, frame - len(mid)))
    n = 1 + (len(mid) - frame) // hop
    w = np.hanning(frame)
    f = np.fft.rfftfreq(frame, 1 / sr)
    lv, cen = np.empty(n), np.empty(n)
    for a in range(0, n, 512):
        idx = np.arange(frame)[None, :] + hop * np.arange(a, min(n, a + 512))[:, None]
        fr = mid[idx]
        lv[a:a + len(idx)] = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-20)
        P = np.abs(np.fft.rfft(fr * w, axis=1)) ** 2
        cen[a:a + len(idx)] = (P * f).sum(1) / (P.sum(1) + 1e-30)
    t = (np.arange(n) * hop + frame / 2) / sr
    return t, lv, cen


def compare_sheet(path, tracks, title, fmax=8000.0, range_db=80.0, gamma=0.7):
    """tracks: [(name, audio (channels, samples) or (samples,), sr)], the reference first. Writes a PNG and returns
    (layout, numbers): layout = [(row name, x0, x1, xlim)] of every panel; numbers = the measured curves per track."""
    nums = []
    for name, x, sr in tracks:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        fb, lt = third_octave_db(x, sr)
        _, sd = side_re_mid_db(x, sr)
        t, lv, cen = level_curve(x, sr)
        S, f, ts = sheets.pretty_spec(x, sr, fmax=fmax)
        nums.append(dict(name=name, sr=sr, dur=x.shape[1] / sr, bands_hz=fb, ltas_db=lt, side_re_mid_db=sd,
                         t=t, level_db=lv, centroid_hz=cen, spec=(S, f, ts)))
    T = max(d["dur"] for d in nums)
    vmin, vmax = sheets.levels(nums[0]["spec"][0], range_db)
    norm = PowerNorm(gamma=1 / gamma, vmin=vmin, vmax=vmax, clip=True)
    nt = len(nums)
    heights = [2.0] * nt + [1.4, 1.4, 2.0, 1.6]
    fig = plt.figure(figsize=(14, sum(heights) * 1.15 + 1.0), facecolor=sheets.BG)
    gs = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=[1, 0.015], hspace=0.45, wspace=0.02,
                          left=0.07, right=0.93, top=0.95, bottom=0.05)
    layout, axes_t = [], []
    for i, d in enumerate(nums):
        ax = fig.add_subplot(gs[i, 0], sharex=axes_t[0] if axes_t else None)
        sheets._style(ax)
        ax.set_facecolor(sheets.FLOOR)
        S, f, ts = d["spec"]
        im = sheets._show(ax, S, f, ts, True, sheets.zz_cmap(), norm)
        ax.set_title(f"{d['name']}: spectrogram (levels on {nums[0]['name']}'s scale)", fontsize=10, loc="left",
                     color=sheets.FG)
        ax.set_ylabel("Hz")
        axes_t.append(ax)
        if i == 0:
            cb = fig.colorbar(im, cax=fig.add_subplot(gs[0:nt, 1]))
            cb.ax.tick_params(colors=sheets.FG, labelsize=8)
            cb.set_label(sheets.LEVEL_LABEL, color=sheets.FG, fontsize=8)
    ax = fig.add_subplot(gs[nt, 0], sharex=axes_t[0])
    sheets._style(ax)
    for k, d in enumerate(nums):
        ax.plot(d["t"], d["level_db"], lw=0.7, color=COLOURS[k % len(COLOURS)], label=d["name"])
    top = max(d["level_db"].max() for d in nums)
    ax.set_ylim(max(top - 60, min(np.percentile(d["level_db"], 2) for d in nums) - 3), top + 3)  # not the fade's floor
    ax.set_ylabel("RMS dBFS")
    ax.set_title("level over time (RMS, 93 ms frames; a full-scale sine reads -3 dBFS)", fontsize=10, loc="left",
                 color=sheets.FG)
    ax.legend(fontsize=8, facecolor=sheets.BG, labelcolor=sheets.FG, loc="lower left", ncol=len(nums))
    axes_t.append(ax)
    ax = fig.add_subplot(gs[nt + 1, 0], sharex=axes_t[0])
    sheets._style(ax)
    for k, d in enumerate(nums):
        cm = np.where(d["level_db"] > d["level_db"].max() - 50, d["centroid_hz"], np.nan)
        ax.plot(d["t"], cm, lw=0.6, color=COLOURS[k % len(COLOURS)], alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(100, 5000)
    ax.set_yticks([125, 250, 500, 1000, 2000, 4000])
    ax.set_yticklabels(["125", "250", "500", "1k", "2k", "4k"])
    ax.minorticks_off()
    ax.set_ylabel("centroid Hz")
    ax.set_xlabel("time (s)")
    ax.set_title("brightness over time (spectral centroid; hidden > 50 dB under each track's peak)", fontsize=10,
                 loc="left", color=sheets.FG)
    axes_t.append(ax)
    axes_t[0].set_xlim(0, T)
    names = [f"spectrogram {d['name']}" for d in nums] + ["level", "brightness"]
    for nm, a in zip(names, axes_t):
        layout.append((nm, a))
    for r, (key, lab, rel) in enumerate((("ltas_db", "long-term spectrum, 1/3 octave, dB re its loudest band", True),
                                         ("side_re_mid_db", "stereo: side re mid per 1/3 octave, dB", False))):
        ax = fig.add_subplot(gs[nt + 2 + r, 0])
        sheets._style(ax)
        for k, d in enumerate(nums):
            v = d[key] - (np.nanmax(d[key]) if rel else 0)
            ax.semilogx(d["bands_hz"], v, "-o", ms=2.5, lw=1.2, color=COLOURS[k % len(COLOURS)], label=d["name"])
        ax.set_xlim(25, 20000)
        ax.set_xticks([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
        ax.set_xticklabels(["31.5", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"])
        ax.minorticks_off()
        ax.grid(alpha=0.15)
        ax.set_ylabel("dB")
        ax.set_xlabel("Hz")
        ax.set_title(lab, fontsize=10, loc="left", color=sheets.FG)
        ax.legend(fontsize=8, facecolor=sheets.BG, labelcolor=sheets.FG)
        layout.append(("ltas" if rel else "side", ax))
    fig.suptitle(title, color=sheets.FG, fontsize=13, x=0.07, y=0.99, ha="left", parse_math=False)
    fig.canvas.draw()
    out = [(nm, round(a.get_position().x0, 4), round(a.get_position().x1, 4), a.get_xlim()) for nm, a in layout]
    fig.savefig(path, dpi=90, facecolor=sheets.BG)
    plt.close(fig)
    for d in nums:
        d.pop("spec")
    return out, nums
