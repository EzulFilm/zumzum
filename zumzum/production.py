"""Production views: how the parts of a mix interact and how each is produced (review output only; never an input to an
edit). Five measures, each checked on signals whose answer is known (tests/test_production.py):

- kick_bass   how the kick and the bass share the low end: the bass's dip at each kick (sidechain "ducking", dB) and
              the share of time both are loud together in 40-150 Hz
- masking     for one part (the lead), its level minus the loudest other part, per 1/3 octave and 50 ms frame: where
              the lead sits on top, and where it is covered
- space       how much of a part's sound comes after the hit: clarity (energy in the first 50 ms after an onset over
              the energy 50-400 ms after it, dB; dry parts read high) and the tail's decay (an RT60-like estimate, s)
- density     short-term crest (the 50 ms frame's peak over its RMS, median dB; compression and saturation lower it:
              a sine reads 3.0, noise about 11-12)
- pan         where a part sits left-right (-1 .. 1, the constant-power pan that would give its L/R energy balance)
              and how wide it is (side re mid, dB)
production_sheet() draws them for several records side by side, the parts named the same in each.
"""

from itertools import cycle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from zumzum import sheets  # noqa: E402
from zumzum.audio import validate  # noqa: E402

BANDS_HZ = 1000.0 * 2.0 ** (np.arange(-15, 13) / 3.0)


def _2d(x):
    return np.atleast_2d(np.asarray(x, dtype=np.float64))


def _mid(x):
    return _2d(x).mean(0)


def _env_db(y, sr, lo, hi, win_s):
    """RMS envelope (dB) of y band-passed to lo-hi Hz, one value per win_s/2 hop -> (times, dB)"""
    sos = signal.butter(4, [lo, min(hi, sr / 2 - 100)], "bandpass", fs=sr, output="sos")
    z = signal.sosfiltfilt(sos, y) ** 2
    w = max(1, int(win_s * sr))
    h = max(1, w // 2)
    e = np.convolve(z, np.ones(w) / w, "same")[::h]
    return np.arange(len(e)) * h / sr, 10 * np.log10(e + 1e-20)


def onset_times(x, sr, lo=40.0, hi=150.0, rise_db=8.0, min_gap_s=0.08, loud_db=30.0, time_band=None):
    """times where the band's 10 ms level rises by rise_db within 30 ms (hits) and comes within loud_db of the band's
    99th-percentile level. A hit on the very first sample is not found: nothing rises before it. (A kick is the loudest
    low event: on a real drum stem the snare and the hats carry low-end bleed, which a 30 dB gate counts as kicks.)"""
    t, e = _env_db(_mid(x), sr, lo, hi, 0.010)
    lag = max(1, int(round(0.030 / (t[1] - t[0]))))
    rise = e[lag:] - e[:-lag]
    peak_ahead = np.array([e[i:i + 3 * lag].max() for i in range(lag, len(e))])
    loud = peak_ahead > np.percentile(e, 99) - loud_db
    out, next_ok = [], -1e9
    for i in np.flatnonzero((rise > rise_db) & loud):
        if t[i + lag] >= next_ok:
            # the hit's time: where the level first comes within 6 dB of the hit's peak (the rise's start reads early:
            # the zero-phase band filter rings before the hit)
            seg = e[i:i + 4 * lag]                   # 120 ms: the real peak is inside even after a pre-ring start
            j = i + int(np.argmax(seg >= seg.max() - 6.0))
            out.append(t[j])
            # no new hit until this one's peak has passed (+ half the minimum gap): a rise that starts in the filter's
            # pre-ring and continues into the hit is one hit, not two
            next_ok = max(t[i + int(np.argmax(seg))], t[j]) + min_gap_s / 2
    out = np.array(out)
    if len(out):
        # the time of each hit is read on a CAUSAL envelope: the zero-phase detection filter smears energy backward,
        # so its -6 dB point came 40-70 ms before the hit. A 2nd-order forward band-pass and a 5 ms trailing RMS
        # cannot ring before the hit (their delay is a few ms)
        lo2, hi2 = time_band if time_band is not None else (lo, hi)
        sos = signal.butter(2, [lo2, min(hi2, sr / 2 - 100)], "bandpass", fs=sr, output="sos")
        w = max(1, int(.005 * sr))

        def cross(z, a):
            ec = 10 * np.log10(np.convolve(z ** 2, np.ones(w) / w, "full")[:len(z)] + 1e-20)
            i0, i1 = max(0, int((a - .06) * sr)), min(len(ec), int((a + .12) * sr))
            seg = ec[i0:i1]
            pk = int(np.argmax(seg))
            return (i0 + int(np.argmax(seg[:pk + 1] >= seg[pk] - 6.0))) / sr
        # the filter + window delay, calibrated: a tone switched on at 0.2 s at the band's centre reads late by this
        fc = np.sqrt(lo2 * min(hi2, sr / 2 - 100))
        cal = np.zeros(int(.5 * sr)); n0 = int(.2 * sr)
        cal[n0:] = np.sin(2 * np.pi * fc * np.arange(len(cal) - n0) / sr)
        delay = cross(signal.sosfilt(sos, cal), .2) - .2
        zc = signal.sosfilt(sos, _mid(x))
        for n_, a in enumerate(out):
            out[n_] = max(0.0, cross(zc, a) - delay)     # a hit on the first sample would read just under 0 s
    # one hit, one time: candidates that land within min_gap_s of the previous kept one are the same hit (a narrow
    # band's pre-ring can start a rise more than one window ahead of it)
    keep = []
    for a in np.sort(out):
        if not keep or a - keep[-1] >= min_gap_s:
            keep.append(a)
    return np.array(keep)


def kick_bass(kick, bass, sr, lo=40.0, hi=150.0, kick_hi=100.0, kick_loud_db=10.0):
    """-> dict(duck_db: median dip of the bass's low band after each kick (level 40-5 ms before the kick minus the
    lowest level 0-150 ms after it), both_share: share of 10 ms frames where both are within 30 dB of their own
    loudest and within 10 dB of each other, kicks: count) and the curves for the sheet"""
    # kicks: 40-100 Hz rises within 10 dB of the loudest. Checked against a drum stem with known kick times (a rendered
    # score): precision .96, recall .98, no snare counted; 40-150 Hz with a 30 dB gate counted every snare and many
    # hats (precision .54), which made the "dip after a kick" partly a dip after a snare
    on = onset_times(kick, sr, lo, kick_hi, loud_db=kick_loud_db, time_band=(lo, hi))
    # 30 ms windows: longer than a 40 Hz cycle, so a steady bass reads steady (a 10 ms window rippled ~1 dB at 62 Hz)
    tb, eb = _env_db(_mid(bass), sr, lo, hi, 0.030)
    tk, ek = _env_db(_mid(kick), sr, lo, hi, 0.030)
    dips = []
    for t in on:
        pre = eb[(tb >= t - .060) & (tb <= t - .015)]
        post = eb[(tb >= t) & (tb <= t + .150)]
        if len(pre) and len(post) and pre.mean() > np.percentile(eb, 95) - 30:
            dips.append(pre.mean() - np.percentile(post, 10))
    n = min(len(eb), len(ek))
    act = (eb[:n] > np.percentile(eb, 99) - 30) & (ek[:n] > np.percentile(ek, 99) - 30)
    both = act & (np.abs(eb[:n] - ek[:n]) < 10)
    return dict(duck_db=round(float(np.median(dips)), 2) if dips else None, kicks=int(len(on)),
                both_share=round(float(both.mean()), 3), t=tb[:n], kick_db=ek[:n], bass_db=eb[:n], onsets=on)


def _band_frames(y, sr, hop_s=0.05):
    """1/3-octave band levels (dB) per frame -> (times, band centres, (bands, frames))"""
    n = 4096
    hop = int(hop_s * sr)
    f, t, Z = signal.stft(y, sr, nperseg=n, noverlap=n - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    out = np.full((len(BANDS_HZ), P.shape[1]), -200.0)
    for i, c in enumerate(BANDS_HZ):
        k = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        if k.any():
            out[i] = 10 * np.log10(P[k].sum(0) + 1e-20)
    return t, BANDS_HZ, out


MAP_PER_OCT, MAP_HOP_S, MAP_N = 6, 0.025, 4096
SILENT_DB = -150.0          # a band under this level holds no sound


def map_grid(y, sr, per_oct=MAP_PER_OCT, hop_s=MAP_HOP_S, n=MAP_N, fmin=31.5, fmax=16000.0):
    """band power (dB) on a 1/per_oct-octave x hop_s grid, for the drawn maps:
    -> (frame centre times s, time edges s, band centres Hz, band edges Hz, (bands, frames) dB).
    Each frame is an n-sample Hann window centred at its time (the signal is zero-padded by n/2 at both ends, so the
    first frame is centred at 0 s). Each STFT bin counts in a band by the share of its width inside the band, so the
    narrow low bands (narrower than a bin) still read a level rather than nothing."""
    hop = int(round(hop_s * sr))
    f, t, Z = signal.stft(y, sr, window="hann", nperseg=n, noverlap=n - hop, boundary="zeros", padded=True)
    P = np.abs(Z) ** 2
    k = np.arange(int(np.ceil(np.log2(fmin / 1000) * per_oct)), int(np.floor(np.log2(min(fmax, sr / 2.2) / 1000) * per_oct)) + 1)
    c = 1000.0 * 2.0 ** (k / per_oct)
    lo, hi = c * 2 ** (-.5 / per_oct), c * 2 ** (.5 / per_oct)
    df = f[1] - f[0]
    W = np.clip((np.minimum(f[None] + df / 2, hi[:, None]) - np.maximum(f[None] - df / 2, lo[:, None])) / df, 0, 1)
    B = 10 * np.log10(W @ P + 1e-20)
    edges_f = np.r_[lo, hi[-1]]
    edges_t = np.r_[t - hop / sr / 2, t[-1] + hop / sr / 2]
    return t, edges_t, c, edges_f, B


def masking(target, others, sr, f_lo=100.0, f_hi=8000.0):
    """target's band level minus the loudest other part's, per 1/3 octave and 50 ms frame, where the target sounds
    (within 30 dB of its own loudest cell) -> dict(on_top: share of those cells with margin > 0 dB, masked: share
    < -10 dB, median_db) and the margin map (nan where the target is silent)"""
    n = min(_2d(v).shape[1] for v in (target, *others))            # parts of unequal length: up to the shortest
    target, others = _2d(target)[:, :n], [_2d(o)[:, :n] for o in others]
    t, fb, T = _band_frames(_mid(target), sr)
    O = np.max([_band_frames(_mid(o), sr)[2][:, :T.shape[1]] for o in others], axis=0)
    M = T - O[:, :T.shape[1]]
    sel = (fb >= f_lo) & (fb <= f_hi)
    live = (T > np.max(T[sel]) - 30) & (T > SILENT_DB)
    M = np.where(live, M, np.nan)
    v = M[sel][np.isfinite(M[sel])]
    # the drawn map: the same margin on the finer grid (1/6 octave, 25 ms), power smoothed over 3 frames (75 ms) so
    # noise-like parts don't speckle; the numbers above stay on the validated 1/3-octave, 50 ms grid
    tm, te, fc, fe, Tm = map_grid(_mid(target), sr)
    Om = np.max([map_grid(_mid(o), sr)[4] for o in others], axis=0)
    sm = lambda D: 10 * np.log10(signal.convolve2d(10 ** (D / 10), np.ones((1, 3)) / 3, mode="same", boundary="symm"))  # noqa: E731
    Ts, Os = sm(Tm), sm(Om)
    Mm = np.where((Ts > Ts.max() - 30) & (Ts > SILENT_DB), Ts - Os, np.nan)
    return dict(on_top=round(float(np.mean(v > 0)), 3) if v.size else None,
                masked=round(float(np.mean(v < -10)), 3) if v.size else None,
                median_db=round(float(np.median(v)), 1) if v.size else None, t=t, bands=fb, map=M,
                grid=dict(t=tm, t_edges=te, f=fc, f_edges=fe, map=Mm))


def space(x, sr, min_gap_s=0.45):
    """clarity_db: median of 10 log10(E[0, 50 ms] / E[50, 400 ms]) after onsets followed by min_gap_s without another
    onset (dry hits read high, reverberant ones low); tail_rt60_s: 60 dB over the median decay rate of the 20 ms level
    60-350 ms after those onsets"""
    y = _mid(x)
    on = onset_times(x, sr, 60.0, min(12000.0, sr / 2 - 200), rise_db=10.0)
    keep = [t for i, t in enumerate(on) if (on[i + 1] if i + 1 < len(on) else 1e9) - t >= min_gap_s]
    cl, rates = [], []
    w = int(.02 * sr)
    e = np.convolve(y ** 2, np.ones(w) / w, "same")
    for t in keep:
        a = int(t * sr)
        if a + int(.4 * sr) >= len(y):
            continue
        pk = a + int(np.argmax(e[a:a + int(.03 * sr)]))
        early = e[pk:pk + int(.05 * sr)].sum()
        late = e[pk + int(.05 * sr):pk + int(.4 * sr)].sum()
        cl.append(10 * np.log10((early + 1e-20) / (late + 1e-20)))
        seg = 10 * np.log10(e[pk + int(.06 * sr):pk + int(.35 * sr):int(.005 * sr)] + 1e-20)
        tt = np.arange(len(seg)) * .005
        ok = seg > seg.max() - 50
        # only a tail that really falls (>= 15 dB in the window) is a decay: in dense music notes overlap and a
        # flat level would read as an absurd RT (24-80 s on dense music in the first version)
        if ok.sum() > 10 and seg.max() - seg.min() >= 15:
            # and the fall is a decay: a straight line in dB (r^2 >= 0.9). A tail interrupted by the next note slipped
            # through the 15 dB test alone and read 7-9 s on dense music
            pf = np.polyfit(tt[ok], seg[ok], 1)
            res = seg[ok] - np.polyval(pf, tt[ok])
            r2 = 1 - np.sum(res ** 2) / (np.sum((seg[ok] - seg[ok].mean()) ** 2) + 1e-20)
            if r2 >= .9 and pf[0] < 0:
                rates.append(-pf[0])
    rate = float(np.median(rates)) if len(rates) >= 3 else None     # one or two lucky tails are not a room
    return dict(clarity_db=round(float(np.median(cl)), 1) if cl else None, hits=len(cl),
                tail_rt60_s=round(60.0 / rate, 2) if rate and rate > 0 else None)


def density(x, sr, frame_s=0.05):
    """short-term crest: per 50 ms frame, peak over RMS (dB), median over frames within 30 dB of the loudest"""
    y = _mid(x)
    n = int(frame_s * sr)
    k = len(y) // n
    F = y[:k * n].reshape(k, n)
    rms = np.sqrt((F ** 2).mean(1)) + 1e-12
    crest = 20 * np.log10((np.abs(F).max(1) + 1e-12) / rms)
    lv = 20 * np.log10(rms)
    return dict(crest_db=round(float(np.median(crest[lv > lv.max() - 30])), 2))


def pan(x, sr):
    """-> dict(position: -1 (left) .. 1 (right), the constant-power pan giving the part's L/R energy balance;
    width_db: side re mid, 200 Hz - 8 kHz)"""
    x = _2d(x)
    if x.shape[0] < 2:
        return dict(position=0.0, width_db=-200.0)
    sos = signal.butter(4, [200, min(8000, sr / 2 - 100)], "bandpass", fs=sr, output="sos")
    L, R = signal.sosfiltfilt(sos, x[0]), signal.sosfiltfilt(sos, x[1])
    el, er = np.sum(L ** 2), np.sum(R ** 2)
    b = (er - el) / (er + el + 1e-20)
    pos = 2 / np.pi * np.arcsin(np.clip(b, -1, 1))
    mid, side = (L + R) / 2, (L - R) / 2
    return dict(position=round(float(pos), 3),
                width_db=round(float(10 * np.log10((np.sum(side ** 2) + 1e-20) / (np.sum(mid ** 2) + 1e-20))), 1))


def measure(parts, sr, lead="vocals", kick="drums", bass="bass"):
    """parts: {name: audio}. -> dict of every measure, per part where it applies"""
    out = dict(parts={})
    for k, y in parts.items():
        validate(y, sr)
        out["parts"][k] = dict(**space(y, sr), **density(y, sr), **pan(y, sr))
    if kick in parts and bass in parts:
        kb = kick_bass(parts[kick], parts[bass], sr)
        out["kick_bass"] = {k: v for k, v in kb.items() if k in ("duck_db", "kicks", "both_share")}
        out["_kb"] = kb
    if lead in parts and len(parts) > 1:
        mk = masking(parts[lead], [v for k, v in parts.items() if k != lead], sr)
        out["masking"] = {k: v for k, v in mk.items() if k in ("on_top", "masked", "median_db")}
        out["_mk"] = mk
    return out


def production_sheet(path, records, title, lead="vocals", window_s=8.0):
    """records: [(name, {part: audio}, sr)], the parts named alike. One column per record:
    kick vs bass in 40-150 Hz (the first window_s seconds) | the lead's margin over the loudest other part |
    each part's pan position and width | each part's clarity and short-term crest. Returns the measures."""
    ms = [(nm, measure(p, sr, lead=lead), sr) for nm, p, sr in records]
    cols = len(ms)
    fig = plt.figure(figsize=(6.8 * cols, 16), facecolor=sheets.BG)
    gs = fig.add_gridspec(4, cols, height_ratios=[1.2, 1.7, 1.2, 1.4], hspace=0.55, wspace=0.28,
                          left=0.06, right=0.97, top=0.93, bottom=0.05)
    parts_all = sorted({k for _, m, _ in ms for k in m["parts"]})
    colours = dict(zip(parts_all, cycle(("#ffb347", "#5cb6ff", "#ff8a80", "#4fc7b0", "#c792ea", "#e8e8e8"))))
    layout = []
    for j, (nm, m, sr) in enumerate(ms):
        # 1. kick vs bass, 40-150 Hz, 30 ms RMS levels drawn at their window centres; detected kicks as lines
        ax = fig.add_subplot(gs[0, j]); sheets._style(ax)
        if "_kb" in m:
            kb = m["_kb"]; k = kb["t"] <= window_s
            ax.plot(kb["t"][k], kb["bass_db"][k], color=colours.get("bass", "w"), lw=1.0, label="bass")
            ax.plot(kb["t"][k], kb["kick_db"][k], color=colours.get("drums", "w"), lw=1.0, label="drums")
            for o in kb["onsets"][kb["onsets"] <= window_s]:
                ax.axvline(o, color="#8a909c", lw=.5, ls=":")
            top = max(kb["bass_db"][k].max(), kb["kick_db"][k].max())
            ax.set_ylim(top - 45, top + 3)
            ax.legend(fontsize=7, facecolor=sheets.BG, labelcolor=sheets.FG, loc="lower right")
            ax.set_title(f"{nm}: 40-150 Hz level (30 ms RMS); dotted = detected kicks\nthe bass dips "
                         f"{m['kick_bass']['duck_db']} dB after a kick (median); both loud {100 * m['kick_bass']['both_share']:.0f} % of the time",
                         fontsize=9, loc="left", color=sheets.FG)
        ax.set_xlim(0, window_s); ax.set_ylabel("dB"); ax.set_xlabel("time (s)")
        layout.append(("kick_bass", j, ax))
        ax_kb = ax
        # 2. the lead's margin over the loudest other part: frames centred on their times, bands on a log Hz axis
        ax = fig.add_subplot(gs[1, j]); sheets._style(ax); ax.set_facecolor(sheets.FLOOR)
        if "_mk" in m:
            g = m["_mk"]["grid"]
            kt = g["t_edges"][:-1] <= window_s
            kf = (g["f"] >= 63) & (g["f"] <= 12500)
            fe = g["f_edges"][np.r_[np.flatnonzero(kf), np.flatnonzero(kf)[-1] + 1]]
            te = g["t_edges"][np.r_[np.flatnonzero(kt), np.flatnonzero(kt)[-1] + 1]]
            im = ax.pcolormesh(te, fe, g["map"][kf][:, kt], cmap="RdBu_r", vmin=-24, vmax=24, shading="flat")
            ax.set_yscale("log"); ax.set_ylim(fe[0], fe[-1])
            ax.set_yticks([63, 125, 250, 500, 1000, 2000, 4000, 8000])
            ax.set_yticklabels(["63", "125", "250", "500", "1k", "2k", "4k", "8k"]); ax.minorticks_off()
            cb = fig.colorbar(im, ax=ax, pad=.01, fraction=.04); cb.ax.tick_params(colors=sheets.FG, labelsize=7)
            cb.set_label("dB", color=sheets.FG, fontsize=8)
            # the kick/bass row gives up the same width, so both time rows of the column share one axis
            fig.colorbar(im, ax=ax_kb, pad=.01, fraction=.04).ax.set_visible(False)
            ax.set_title(f"{lead} minus the loudest other part (1/6 octave, 75 ms; dark: {lead} silent)\nred: on top, "
                         "blue: covered. " + (f"{lead} is silent" if m["masking"]["on_top"] is None else
                                              f"1/3-oct cells on top {100 * m['masking']['on_top']:.0f} %, covered by 10+ dB "
                                              f"{100 * m['masking']['masked']:.0f} %"), fontsize=9, loc="left", color=sheets.FG)
        ax.set_xlim(0, window_s); ax.set_ylabel("Hz"); ax.set_xlabel("time (s)")
        layout.append(("masking", j, ax))
        # 3. the stage: position = the constant-power pan of the part's L/R energy; the bar's half-length = the
        # side/mid amplitude ratio (0 = mono point, 1 = side as loud as mid)
        ax = fig.add_subplot(gs[2, j]); sheets._style(ax)
        for i, part in enumerate(parts_all):
            if part in m["parts"]:
                p = m["parts"][part]
                spread = float(np.clip(10 ** (p["width_db"] / 20), 0, 1))
                ax.plot([p["position"] - spread, p["position"] + spread], [i, i], color=colours[part], lw=7, alpha=.35,
                        solid_capstyle="butt")
                ax.plot(p["position"], i, "o", color=colours[part], ms=8)
                ax.text(p["position"], i + .3, f"{p['position']:+.2f}, side {p['width_db']:.0f} dB" if p["width_db"] > -100
                        else f"{p['position']:+.2f}, mono", fontsize=7, color=sheets.FG, va="bottom", ha="center")
        ax.set_yticks(range(len(parts_all))); ax.set_yticklabels(parts_all, fontsize=8); ax.set_ylim(-.6, len(parts_all) - .1)
        ax.set_xlim(-1.35, 1.35); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.axvline(0, color="#555b66", lw=.5)
        ax.set_title("stage: position L -1 .. R +1 (dot); width as side/mid amplitude (bar)", fontsize=9, loc="left",
                     color=sheets.FG)
        layout.append(("stage", j, ax))
        # 4. space and density: values written on the bars; fewer than 5 decaying hits = not measured (hatched)
        ax = fig.add_subplot(gs[3, j]); sheets._style(ax)
        xs = np.arange(len(parts_all))
        for i, part in enumerate(parts_all):
            p = m["parts"].get(part)
            if p is None:
                continue
            ok = p["clarity_db"] is not None and p["hits"] >= 5
            if ok:
                ax.bar(i - .2, p["clarity_db"], .38, color="#5cb6ff")
                ax.text(i - .2, p["clarity_db"], f"{p['clarity_db']:.0f}", fontsize=7, color=sheets.FG, ha="center",
                        va="bottom" if p["clarity_db"] >= 0 else "top")
            else:
                ax.bar(i - .2, 2, .38, color="none", edgecolor="#5cb6ff", hatch="///", lw=.6)
                ax.text(i - .2, 2.3, f"n/a ({p['hits']} hits)", fontsize=6, color=sheets.FG, ha="center", rotation=90,
                        va="bottom")
            ax.bar(i + .2, p["crest_db"], .38, color="#ffb347")
            ax.text(i + .2, p["crest_db"], f"{p['crest_db']:.1f}", fontsize=7, color=sheets.FG, ha="center", va="bottom")
        ax.axhline(0, color="#555b66", lw=.5)
        ax.set_xticks(xs); ax.set_xticklabels(parts_all, fontsize=8); ax.set_ylabel("dB")
        ax.set_title("blue: clarity after hits (dry = high; hatched = too few clean hits)\norange: short-term crest "
                     "(a sine 3.0, noise ~11; compressed / dense = low)", fontsize=9, loc="left", color=sheets.FG)
        layout.append(("space_density", j, ax))
    fig.suptitle(title, color=sheets.FG, fontsize=13, x=0.06, y=0.985, ha="left", parse_math=False)
    fig.canvas.draw()
    lay = [(r, j, round(a.get_position().x0, 4), round(a.get_position().x1, 4), a.get_xlim()) for r, j, a in layout]
    fig.savefig(path, dpi=110, facecolor=sheets.BG)
    plt.close(fig)
    return [(nm, {k: v for k, v in m.items() if not k.startswith("_")}) for nm, m, _ in ms], lay


# ------------------------------------------------------------------ separated parts and their combination
OCTAVES_HZ = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)


def pileup(parts, sr, mix=None):
    """How the parts combine, per 1/3 octave and 50 ms frame: the combination's level minus its loudest single part
    (0 dB: one part owns the band; +3 dB: two equal parts; more: several stack up). The combination is `mix` if
    given (a real mix, its own interactions included), else the power sum of the parts.
    -> dict(t, bands, map, long_term_db (per band, over the whole), sharing (per band: median count of parts within
    6 dB of the loudest, where the band sounds))"""
    fr = {k: _band_frames(_mid(y), sr) for k, y in parts.items()}
    t, fb = next(iter(fr.values()))[:2]
    n = min(v[2].shape[1] for v in fr.values())
    L = np.stack([v[2][:, :n] for v in fr.values()])                  # (parts, bands, frames)
    top = L.max(0)
    if mix is not None:
        C = _band_frames(_mid(mix), sr)[2][:, :n]
    else:
        C = 10 * np.log10(np.sum(10 ** (L / 10), 0) + 1e-20)
    live = C > C.max() - 50
    M = np.where(live, C - top, np.nan)
    share = np.where(live, (L > top[None] - 6).sum(0), np.nan)
    lt_c = 10 * np.log10(np.sum(10 ** (C / 10), 1) + 1e-20)
    lt_top = 10 * np.log10(np.max(np.sum(10 ** (L / 10), 2), 0) + 1e-20)
    # the drawn map: 1/6 octave x 25 ms frames centred on their times, power smoothed over 3 frames (75 ms). Per cell,
    # parts that fluctuate (noise, voices) read below their long-term stack: two equal noises read ~2.2 dB, not 3.0,
    # because the louder of two fluctuating levels sits above their mean
    g = {k: map_grid(_mid(y), sr) for k, y in parts.items()}
    tm, te, fc, fe = next(iter(g.values()))[:4]
    sm = lambda D: signal.convolve2d(10 ** (D / 10), np.ones((1, 3)) / 3, mode="same", boundary="symm")  # noqa: E731
    Lg = np.stack([sm(v[4]) for v in g.values()])
    Cg = sm(map_grid(_mid(mix), sr)[4]) if mix is not None else Lg.sum(0)
    Cdb = 10 * np.log10(Cg + 1e-20)
    Mg = np.where(Cdb > Cdb.max() - 50, Cdb - 10 * np.log10(Lg.max(0) + 1e-20), np.nan)
    import warnings
    with warnings.catch_warnings():                       # a band silent throughout has no sharing count (nan)
        warnings.simplefilter("ignore", RuntimeWarning)
        sharing = np.round(np.nanmedian(share, 1), 1)
    return dict(t=t[:n], bands=fb, map=M, long_term_db=np.round(lt_c - lt_top, 2),
                sharing=sharing, grid=dict(t=tm, t_edges=te, f=fc, f_edges=fe, map=Mg))


def room_by_band(x, sr):
    """the decay after hits in each octave band of the combination (the room as heard in the mix):
    {octave centre Hz: tail_rt60_s}, from space() on the band-passed signal"""
    y = _mid(x)
    out = {}
    for c in OCTAVES_HZ:
        if c * np.sqrt(2) >= sr / 2:
            continue
        sos = signal.butter(4, [c / np.sqrt(2), c * np.sqrt(2)], "bandpass", fs=sr, output="sos")
        out[int(c)] = space(signal.sosfiltfilt(sos, y), sr)["tail_rt60_s"]
    return out


def stems_sheet(path, parts, sr, title, mix=None, t0=0.0, dur=10.0, fmax=12000.0):
    """The separated parts and their combination on one level scale and one time axis:
    one spectrogram per part | the combination | the pile-up map (the combination minus its loudest part) |
    per band: the long-term pile-up and how many parts share the band | the room's decay per octave.
    Returns the numbers."""
    from matplotlib.colors import PowerNorm
    for y in (*parts.values(), *(() if mix is None else (mix,))):
        validate(y, sr)
    a, b = int(t0 * sr), int((t0 + dur) * sr)
    b = min(b, *(_2d(v).shape[1] for v in (*parts.values(), *(() if mix is None else (mix,)))))    # up to the shortest
    if not 0 <= a < b:
        raise ValueError(f"the piece from {t0:g} s, {dur:g} s long, does not lie inside every part")
    P = {k: _2d(v)[:, a:b] for k, v in parts.items()}
    comb = _2d(mix)[:, a:b] if mix is not None else sum(P.values())
    specs = [(k, sheets.pretty_spec(v, sr, fmax=fmax)) for k, v in P.items()]
    cs = sheets.pretty_spec(comb, sr, fmax=fmax)
    vmin, vmax = sheets.levels(cs[0], 80)
    norm = PowerNorm(gamma=1 / .7, vmin=vmin, vmax=vmax, clip=True)
    pu = pileup(P, sr, comb if mix is not None else None)
    rm = room_by_band(comb, sr)
    ns = len(P) + 1
    heights = [1.6] * ns + [1.6, 1.4, 1.3]
    fig = plt.figure(figsize=(14, sum(heights) * 1.25 + 1.0), facecolor=sheets.BG)
    gs = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=[1, .015], hspace=.6, wspace=.02,
                          left=.07, right=.93, top=.95, bottom=.04)
    axes = []
    label = "combination (the mix)" if mix is not None else "combination (the sum of the parts)"
    for i, (k, (S, f, ts)) in enumerate(specs + [(label, cs)]):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        sheets._style(ax); ax.set_facecolor(sheets.FLOOR)
        im = sheets._show(ax, S, f, ts, True, sheets.zz_cmap(), norm)
        ax.set_title(f"{k} (levels on the combination scale)", fontsize=10, loc="left", color=sheets.FG)
        ax.set_ylabel("Hz"); axes.append(ax)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0:ns, 1]))
    cb.ax.tick_params(colors=sheets.FG, labelsize=8); cb.set_label(sheets.LEVEL_LABEL, color=sheets.FG, fontsize=8)
    # the pile-up map, on the spectrograms' own axes: time shared, frequency as log2(Hz) with the same ticks
    ax = fig.add_subplot(gs[ns, 0], sharex=axes[0]); sheets._style(ax); ax.set_facecolor(sheets.FLOOR)
    g = pu["grid"]
    f0, f1 = specs[0][1][1][0], specs[0][1][1][-1]
    kf = (g["f_edges"][:-1] >= f0 / 2 ** (1 / 12)) & (g["f_edges"][1:] <= f1 * 2 ** (1 / 12))
    idx = np.flatnonzero(kf)
    fe = np.log2(g["f_edges"][np.r_[idx, idx[-1] + 1]])
    im2 = ax.pcolormesh(g["t_edges"], fe, g["map"][kf], cmap="magma", vmin=0, vmax=9, shading="flat",
                        rasterized=True)
    ax.set_ylim(np.log2(f0), np.log2(f1)); sheets._log_ticks(ax, f0, f1)
    ax.set_title("pile-up: the combination minus its loudest single part (1/6 octave, 75 ms; 0 = one part owns the "
                 "band, 3 = two equal parts, more = several stack; dark = silent)", fontsize=10, loc="left",
                 color=sheets.FG)
    ax.set_ylabel("Hz"); ax.set_xlabel("time (s)")
    cb2 = fig.colorbar(im2, cax=fig.add_subplot(gs[ns, 1])); cb2.ax.tick_params(colors=sheets.FG, labelsize=8)
    cb2.set_label("dB", color=sheets.FG, fontsize=8)
    axes.append(ax)
    axes[0].set_xlim(0, dur)
    ax = fig.add_subplot(gs[ns + 1, 0]); sheets._style(ax)
    ax.semilogx(pu["bands"], pu["long_term_db"], "-o", ms=3, color="#ffb347", label="stack, dB (left)")
    ax.axhline(3.01, color="#ffb347", lw=.5, ls=":")
    ax2 = ax.twinx()
    ax2.semilogx(pu["bands"], pu["sharing"], "-s", ms=3, color="#5cb6ff", label="parts within 6 dB (right)")
    ax2.set_ylim(0, len(P) + .5); ax2.tick_params(colors=sheets.FG, labelsize=8)
    ax2.set_yticks(range(0, len(P) + 1))
    ax.set_xlim(25, 20000); ax.set_ylim(0, 9)
    ax.set_xticks([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ax.set_xticklabels(["31.5", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]); ax.minorticks_off()
    ax.set_ylabel("dB"); ax.set_xlabel("Hz")
    ax.set_title("per 1/3 octave over the whole window: how much the parts stack (orange; dotted = two equal parts) "
                 "and how many share it (blue)", fontsize=10, loc="left", color=sheets.FG)
    ax = fig.add_subplot(gs[ns + 2, 0]); sheets._style(ax)
    ks = list(rm.keys())
    for i, k in enumerate(ks):
        if rm[k] is not None:
            ax.bar(i, rm[k], .6, color="#4fc7b0")
            ax.text(i, rm[k], f"{rm[k]:.2f} s", fontsize=8, color=sheets.FG, ha="center", va="bottom")
        else:
            ax.text(i, 0.02, "unreadable:\nno tail falls 15 dB", fontsize=7, color="#8a909c", ha="center", va="bottom")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k} Hz" for k in ks], fontsize=8)
    ax.set_xlim(-.6, len(ks) - .4); ax.set_ylim(0, max([v for v in rm.values() if v] + [1.0]) * 1.25)
    ax.set_ylabel("s")
    ax.set_title("the room in the combination: decay after clean hits per octave (an RT60-like time; it needs gaps, "
                 "so a dense band often can't be read)", fontsize=10, loc="left", color=sheets.FG)
    fig.suptitle(title, color=sheets.FG, fontsize=13, x=0.07, y=0.99, ha="left", parse_math=False)
    fig.canvas.draw()
    lay = [(round(a.get_position().x0, 4), round(a.get_position().x1, 4), a.get_xlim(), a.get_ylim()) for a in axes]
    fig.savefig(path, dpi=110, facecolor=sheets.BG)
    plt.close(fig)
    return dict(long_term_pileup_db=dict(zip([int(f) for f in pu["bands"]], pu["long_term_db"].tolist())),
                sharing=dict(zip([int(f) for f in pu["bands"]], pu["sharing"].tolist())), room_rt60_s=rm,
                layout=lay)
