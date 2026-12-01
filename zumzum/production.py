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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from zumzum import sheets  # noqa: E402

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


def onset_times(x, sr, lo=40.0, hi=150.0, rise_db=8.0, min_gap_s=0.08):
    """times where the band's 10 ms level rises by rise_db within 30 ms (hits)"""
    t, e = _env_db(_mid(x), sr, lo, hi, 0.010)
    lag = max(1, int(round(0.030 / (t[1] - t[0]))))
    rise = e[lag:] - e[:-lag]
    loud = e[lag:] > np.percentile(e, 99) - 30
    out, last = [], -1e9
    for i in np.flatnonzero((rise > rise_db) & loud):
        if t[i + lag] - last >= min_gap_s:
            # the hit's time: where the level first comes within 6 dB of the hit's peak (the rise's start reads early:
            # the zero-phase band filter rings before the hit)
            seg = e[i:i + 3 * lag]
            j = i + int(np.argmax(seg >= seg.max() - 6.0))
            out.append(t[j]); last = t[j]
    return np.array(out)


def kick_bass(kick, bass, sr, lo=40.0, hi=150.0):
    """-> dict(duck_db: median dip of the bass's low band after each kick (level 40-5 ms before the kick minus the
    lowest level 0-150 ms after it), both_share: share of 10 ms frames where both are within 30 dB of their own
    loudest and within 10 dB of each other, kicks: count) and the curves for the sheet"""
    on = onset_times(kick, sr, lo, hi)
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


def masking(target, others, sr, f_lo=100.0, f_hi=8000.0):
    """target's band level minus the loudest other part's, per 1/3 octave and 50 ms frame, where the target sounds
    (within 30 dB of its own loudest cell) -> dict(on_top: share of those cells with margin > 0 dB, masked: share
    < -10 dB, median_db) and the margin map (nan where the target is silent)"""
    t, fb, T = _band_frames(_mid(target), sr)
    O = np.max([_band_frames(_mid(o), sr)[2][:, :T.shape[1]] for o in others], axis=0)
    M = T - O[:, :T.shape[1]]
    sel = (fb >= f_lo) & (fb <= f_hi)
    live = T > np.max(T[sel]) - 30
    M = np.where(live, M, np.nan)
    v = M[sel][np.isfinite(M[sel])]
    return dict(on_top=round(float(np.mean(v > 0)), 3) if v.size else None,
                masked=round(float(np.mean(v < -10)), 3) if v.size else None,
                median_db=round(float(np.median(v)), 1) if v.size else None, t=t, bands=fb, map=M)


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
            rates.append(-np.polyfit(tt[ok], seg[ok], 1)[0])
    rate = float(np.median(rates)) if rates else None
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
    fig = plt.figure(figsize=(6.6 * cols, 15), facecolor=sheets.BG)
    gs = fig.add_gridspec(4, cols, height_ratios=[1.2, 1.6, 1.2, 1.4], hspace=0.5, wspace=0.25,
                          left=0.06, right=0.97, top=0.93, bottom=0.05)
    parts_all = sorted({k for _, m, _ in ms for k in m["parts"]})
    colours = dict(zip(parts_all, ("#ffb347", "#5cb6ff", "#ff8a80", "#4fc7b0", "#c792ea", "#e8e8e8")))
    for j, (nm, m, sr) in enumerate(ms):
        ax = fig.add_subplot(gs[0, j]); sheets._style(ax)
        if "_kb" in m:
            kb = m["_kb"]; k = kb["t"] <= window_s
            ax.plot(kb["t"][k], kb["bass_db"][k], color=colours.get("bass", "w"), lw=.8, label="bass")
            ax.plot(kb["t"][k], kb["kick_db"][k], color=colours.get("drums", "w"), lw=.8, label="kick / drums")
            for o in kb["onsets"][kb["onsets"] <= window_s]:
                ax.axvline(o, color="#555b66", lw=.4)
            top = max(kb["bass_db"][k].max(), kb["kick_db"][k].max())
            ax.set_ylim(top - 45, top + 3); ax.set_xlim(0, window_s)
            ax.legend(fontsize=7, facecolor=sheets.BG, labelcolor=sheets.FG, loc="lower right")
            ax.set_title(f"{nm}: low end 40-150 Hz; bass dips {m['kick_bass']['duck_db']} dB at kicks, "
                         f"both loud {100 * m['kick_bass']['both_share']:.0f} %", fontsize=9, loc="left", color=sheets.FG)
        ax.set_ylabel("dB"); ax.set_xlabel("s")
        ax = fig.add_subplot(gs[1, j]); sheets._style(ax)
        if "_mk" in m:
            mk = m["_mk"]; k = mk["t"] <= window_s
            sel = (mk["bands"] >= 63) & (mk["bands"] <= 12500)
            im = ax.imshow(mk["map"][sel][:, k], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-25, vmax=25,
                           extent=[0, mk["t"][k][-1], 0, sel.sum()])
            ax.set_yticks(np.arange(sel.sum())[::3] + .5)
            ax.set_yticklabels([f"{f:.0f}" for f in mk["bands"][sel][::3]], fontsize=7)
            cb = fig.colorbar(im, ax=ax, pad=.01, fraction=.04); cb.ax.tick_params(colors=sheets.FG, labelsize=7)
            ax.set_title(f"{lead} minus the loudest other part (red: on top; blue: covered); on top "
                         f"{100 * m['masking']['on_top']:.0f} %, covered by 10+ dB {100 * m['masking']['masked']:.0f} %",
                         fontsize=9, loc="left", color=sheets.FG)
        ax.set_ylabel("Hz"); ax.set_xlabel("s")
        ax = fig.add_subplot(gs[2, j]); sheets._style(ax)
        for i, part in enumerate(parts_all):
            if part in m["parts"]:
                p = m["parts"][part]
                spread = np.clip((p["width_db"] + 30) / 30, 0, 1)
                ax.plot([p["position"] - spread, p["position"] + spread], [i, i], color=colours[part], lw=6, alpha=.35)
                ax.plot(p["position"], i, "o", color=colours[part], ms=8)
        ax.set_yticks(range(len(parts_all))); ax.set_yticklabels(parts_all, fontsize=8)
        ax.set_xlim(-1.2, 1.2); ax.axvline(0, color="#555b66", lw=.5)
        ax.set_title("left-right position (dot) and width (bar: side re mid -30 dB = point, 0 dB = full)",
                     fontsize=9, loc="left", color=sheets.FG)
        ax = fig.add_subplot(gs[3, j]); sheets._style(ax)
        xs = np.arange(len(parts_all))
        cl = [m["parts"].get(p, {}).get("clarity_db") or np.nan for p in parts_all]
        cr = [m["parts"].get(p, {}).get("crest_db") or np.nan for p in parts_all]
        ax.bar(xs - .2, cl, .4, color="#5cb6ff", label="clarity dB (dry = high)")
        ax.bar(xs + .2, cr, .4, color="#ffb347", label="short-term crest dB (dense = low)")
        ax.set_xticks(xs); ax.set_xticklabels(parts_all, fontsize=8)
        ax.legend(fontsize=7, facecolor=sheets.BG, labelcolor=sheets.FG)
        ax.set_title("space and density per part", fontsize=9, loc="left", color=sheets.FG)
    fig.suptitle(title, color=sheets.FG, fontsize=13, x=0.06, y=0.985, ha="left", parse_math=False)
    fig.savefig(path, dpi=80, facecolor=sheets.BG)
    plt.close(fig)
    return [(nm, {k: v for k, v in m.items() if not k.startswith("_")}) for nm, m, _ in ms]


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
    return dict(t=t[:n], bands=fb, map=M, long_term_db=np.round(lt_c - lt_top, 2),
                sharing=np.round(np.nanmedian(share, 1), 1))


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
    a, b = int(t0 * sr), int((t0 + dur) * sr)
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
    ax = fig.add_subplot(gs[ns, 0], sharex=axes[0]); sheets._style(ax)
    sel = (pu["bands"] >= 31) & (pu["bands"] <= fmax)
    im2 = ax.imshow(pu["map"][sel], origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=9,
                    extent=[0, pu["t"][-1] if len(pu["t"]) else dur, 0, sel.sum()])
    ax.set_yticks(np.arange(sel.sum())[::3] + .5)
    ax.set_yticklabels([f"{f:.0f}" for f in pu["bands"][sel][::3]], fontsize=7)
    ax.set_title("pile-up: the combination minus its loudest single part (0 = one part owns the band, 3 = two equal "
                 "parts, more = several stack)", fontsize=10, loc="left", color=sheets.FG)
    ax.set_ylabel("Hz"); ax.set_xlabel("time (s)")
    cb2 = fig.colorbar(im2, cax=fig.add_subplot(gs[ns, 1])); cb2.ax.tick_params(colors=sheets.FG, labelsize=8)
    cb2.set_label("dB", color=sheets.FG, fontsize=8)
    axes[0].set_xlim(0, dur)
    ax = fig.add_subplot(gs[ns + 1, 0]); sheets._style(ax)
    ax.semilogx(pu["bands"], pu["long_term_db"], "-o", ms=3, color="#ffb347")
    ax2 = ax.twinx()
    ax2.semilogx(pu["bands"], pu["sharing"], "-s", ms=3, color="#5cb6ff")
    ax2.set_ylim(0, len(P) + .5); ax2.tick_params(colors=sheets.FG, labelsize=8)
    ax.set_xlim(25, 20000); ax.set_ylim(0, 9)
    ax.set_xticks([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
    ax.set_xticklabels(["31.5", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"]); ax.minorticks_off()
    ax.set_ylabel("dB")
    ax.set_title("per band: how much the parts stack (orange, dB, left) and how many share it (blue, count, right)",
                 fontsize=10, loc="left", color=sheets.FG)
    ax = fig.add_subplot(gs[ns + 2, 0]); sheets._style(ax)
    ks = list(rm.keys())
    ax.bar(range(len(ks)), [rm[k] or 0 for k in ks], color="#4fc7b0")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k} Hz" for k in ks], fontsize=8)
    ax.set_ylabel("s")
    ax.set_title("the room in the combination: decay after hits per octave (an RT60-like time)", fontsize=10,
                 loc="left", color=sheets.FG)
    fig.suptitle(title, color=sheets.FG, fontsize=13, x=0.07, y=0.99, ha="left", parse_math=False)
    fig.savefig(path, dpi=80, facecolor=sheets.BG)
    plt.close(fig)
    return dict(long_term_pileup_db=dict(zip([int(f) for f in pu["bands"]], pu["long_term_db"].tolist())),
                sharing=dict(zip([int(f) for f in pu["bands"]], pu["sharing"].tolist())), room_rt60_s=rm)
