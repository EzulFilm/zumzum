"""Pop view: songs side by side, the same rows on the same scales, to see WHY one song has character and another has
none (2026-11-30). A plain waveform shows level only; this view draws what each part does over time.

Each track is one column. Rows (from the visualisation literature and DJ / mixing tools):
  mix (RGB)     the mix as a frequency-coloured waveform, as in DJ software: red = lows < 200 Hz,
                green = mids 200 Hz-2 kHz, blue = highs 2-16 kHz; each band's peak envelope sets its colour's
                brightness, so kick, body and air read as separate events
  stem lanes    the same for each separated part (vocals, drums, bass, other ...), when a folder of stems is given
  voice pitch   the lead's pitch contour (YIN on the vocal stem), the "unhearable made visible" (Heyen et al., TVCG
                2026): slides, scoops, held notes, ornaments
  loudness      momentary (0.4 s) and short-term (3 s) loudness, BS.1770 (zumzum.loudness), and the stereo width
                (side re mid, dB, per 0.5 s) on the right axis: how the mix moves
  structure     self-similarity matrix of 0.5 s frames (log-band energies + chroma, cosine) with Foote's
                checkerboard novelty under it: blocks = sections, stripes = repeats, a flat field = no change
Every mix is first set to -14 LUFS (one gain, its stems get the same gain), so colours compare across columns.

    python tools/pop_view.py OUT.png --track "song=mix.wav,STEMS_DIR" --track "ours=master.wav" [--start S --dur S]
STEMS_DIR holds WAV / FLAC files; their names choose the lane (vocal*, drum*, bass*, anything else in name order).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy import signal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zumzum import loudness as LD  # noqa: E402

SR = 44100                  # at 22.05 kHz the -14 LUFS gain ignored the K-weighted air (white noise read 3.4 dB low)
BANDS = ((20, 200), (200, 2000), (2000, 16000))
TARGET_LUFS = -14.0
VOICE_FLOOR_DB = -60.0      # frames under this rms (dBFS, after the -14 LUFS gain) are never called voiced
LANE_ORDER = ("vocal", "drum", "bass")


def read(path, start=0.0, dur=None):
    """mono-or-stereo file -> (2, n) float at SR, from start for dur seconds"""
    info = sf.info(str(path))
    a = int(start * info.samplerate)
    b = None if dur is None else a + int(dur * info.samplerate)
    y, sr = sf.read(str(path), start=a, stop=b, always_2d=True, dtype="float64")
    y = y.T if y.shape[1] > 1 else np.repeat(y.T, 2, 0)
    y = y[:2]
    if sr != SR:
        g = np.gcd(int(sr), SR)
        y = signal.resample_poly(y, SR // g, int(sr) // g, axis=1)
    return y


def fit(s, n):
    """a (2, m) stem cut or zero-padded to n samples, so its lane shares the mix's time axis"""
    return s[:, :n] if s.shape[1] >= n else np.pad(s, ((0, 0), (0, n - s.shape[1])))


def native_lufs(path, start=0.0, dur=None):
    """integrated loudness at the file's own rate (resampling first drops the K-weighted top octave)"""
    info = sf.info(str(path))
    a = int(start * info.samplerate)
    y, sr = sf.read(str(path), start=a, stop=None if dur is None else a + int(dur * info.samplerate), always_2d=True)
    return LD.integrated(y.T[:2], sr)


def band_envelopes(y, px):
    """peak envelope of each band (lows, mids, highs) over px pixels"""
    m = y.mean(0)
    out = []
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, min(hi, SR / 2 - 100)], "bandpass", fs=SR, output="sos")
        z = np.abs(signal.sosfiltfilt(sos, m))
        n = len(z) // px * px
        out.append(z[:n].reshape(px, -1).max(1) if n else np.zeros(px))
    return np.array(out)                                   # (3, px)


def rgb_wave(ax, env, ref, t1):
    """draw a mirrored waveform: height = the loudest band's envelope, colour = the band mix"""
    e = env / ref
    h = np.clip(e.max(0), 0, 1)
    col = np.clip(e / (e.max(0, keepdims=True) + 1e-12), 0, 1).T
    col = col * (0.35 + 0.65 * np.clip(h, 0, 1)[:, None])
    x = np.linspace(0, t1, len(h))
    w = x[1] - x[0] if len(x) > 1 else t1
    ax.bar(x, 2 * h, bottom=-h, width=w, color=col, linewidth=0, align="edge")
    ax.set_ylim(-1.02, 1.02); ax.set_xlim(0, t1); ax.set_yticks([])


def yin_pitch(x, fmin=70.0, fmax=900.0, frame=2048, hop=256, thr=0.15):
    """YIN (de Cheveigne & Kawahara 2002): -> times, midi (nan unvoiced), frame rms"""
    n = 1 + (len(x) - frame) // hop
    if n < 1:
        return np.array([]), np.array([]), np.array([])
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx]
    W = frame // 2
    N = 4 * frame
    # d(tau) = sum_{j<W} (x_j - x_{j+tau})^2 = e0 + e(tau) - 2 r(tau), r from the first W samples against the frame
    r = np.fft.irfft(np.conj(np.fft.rfft(fr[:, :W], N, axis=1)) * np.fft.rfft(fr, N, axis=1), N, axis=1)[:, :W]
    E = np.concatenate([np.zeros((n, 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
    tau = np.arange(W)
    d = E[:, W:W + 1] + (E[:, tau + W] - E[:, tau]) - 2 * r
    d = np.maximum(d, 0)
    d[:, 0] = 0                                             # d(0) is 0 by definition; the CMNDF sums from lag 1
    cs = np.cumsum(d, axis=1)
    cm = np.where(cs > 1e-20, d * np.arange(W) / np.maximum(cs, 1e-20), 1.0)  # a silent frame has no period
    cm[:, 0] = 1
    lo, hi = int(SR / fmax), min(W - 2, int(SR / fmin))
    midi = np.full(n, np.nan)
    for i in range(n):
        c = cm[i, lo:hi]
        below = np.flatnonzero(c < thr)
        if len(below):
            k = below[0]
            while k + 1 < len(c) and c[k + 1] < c[k]:
                k += 1
            tau = k + lo
            a, b, g = cm[i, tau - 1], cm[i, tau], cm[i, tau + 1]
            tau = tau + 0.5 * (a - g) / (a - 2 * b + g + 1e-12)
            midi[i] = 69 + 12 * np.log2(SR / tau / 440)
    rms = np.sqrt(np.mean(fr ** 2, 1))
    t = (np.arange(n) * hop + frame / 2) / SR
    return t, midi, rms


def frames_features(y, win=0.5):
    """per 0.5 s: 24 log-band energies + 12 chroma, each block L2-normalised"""
    m = y.mean(0)
    n = int(win * SR)
    k = len(m) // n
    F = np.abs(np.fft.rfft(m[:k * n].reshape(k, n) * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    edges = np.geomspace(40, 10000, 25)
    bands = np.array([F[:, (f >= a) & (f < b)].sum(1) for a, b in zip(edges[:-1], edges[1:])]).T
    bands = np.log10(bands + 1e-10)
    bands -= bands.mean(1, keepdims=True)
    pc = np.round(12 * np.log2(np.maximum(f, 1) / 440)) % 12
    sel = (f > 60) & (f < 4000)
    chroma = np.array([F[:, sel & (pc == c)].sum(1) for c in range(12)]).T
    chroma = chroma / (chroma.sum(1, keepdims=True) + 1e-12)
    X = np.hstack([bands / (np.linalg.norm(bands, axis=1, keepdims=True) + 1e-9),
                   chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def ssm_novelty(X, half=8):
    """cosine self-similarity and Foote's checkerboard novelty (Gaussian-tapered kernel of 2*half frames)"""
    S = X @ X.T
    k = np.arange(-half, half) + 0.5
    g = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / (2 * (half / 2) ** 2))
    K = np.sign(k[:, None]) * np.sign(k[None, :]) * g
    P = np.pad(S, half, mode="edge")
    nov = np.array([(P[i:i + 2 * half, i:i + 2 * half] * K).sum() for i in range(len(S))])
    nov = np.maximum(nov, 0)
    return S, nov / (nov.max() + 1e-12)


def novelty_times(n):
    """nov[i] measures the change between frames i-1 and i: the boundary at the start of frame i (0.5 * i s)"""
    return np.arange(n) * .5


def summary(S, nov):
    """numbers under the matrix: how much repeats, how much changes"""
    n = len(S)
    off = S[~np.eye(n, dtype=bool)] if n > 1 else np.array([1.0])
    pk = signal.find_peaks(nov, height=.3, distance=8)[0]
    return dict(repeat=float(np.mean(off)), contrast=float(np.std(off)), boundaries=int(len(pk)))


def lanes_of(stems_dir):
    if not stems_dir:
        return []
    files = sorted(p for p in Path(stems_dir).iterdir() if p.suffix.lower() in (".wav", ".flac"))
    def rank(p):
        nm = p.stem.lower()
        return next((i for i, k in enumerate(LANE_ORDER) if k in nm), len(LANE_ORDER)), nm
    return sorted(files, key=rank)


def view(out_png, tracks, start=0.0, dur=None):
    cols = []
    for name, mix, stems in tracks:
        y = read(mix, start, dur)
        lk = native_lufs(mix, start, dur)
        g = 10 ** ((TARGET_LUFS - lk) / 20) if lk is not None else 1.0
        y = y * g
        lanes = []
        for p in lanes_of(stems):
            s = fit(read(p, start, dur), y.shape[1]) * g
            lanes.append((p.stem, s))
        cols.append(dict(name=name, y=y, lanes=lanes, t1=y.shape[1] / SR))
    n_lanes = max(len(c["lanes"]) for c in cols)
    has_voice = any(any("vocal" in nm.lower() for nm, _ in c["lanes"]) for c in cols)
    rows = 1 + n_lanes + (1 if has_voice else 0) + 2
    heights = [1.3] + [0.8] * n_lanes + ([1.0] if has_voice else []) + [1.0, 2.6]
    fig, axs = plt.subplots(rows, len(cols), figsize=(7.2 * len(cols), sum(heights) * 1.25 + 0.8),
                            gridspec_kw=dict(height_ratios=heights), squeeze=False)
    px = 900
    envs = [band_envelopes(c["y"], px) for c in cols]
    ref = max(e.max() for e in envs) + 1e-12                # one scale for every column
    T1 = max(c["t1"] for c in cols)                         # and one time axis (seconds per inch)
    feats = [ssm_novelty(frames_features(c["y"])) for c in cols]
    S_lo = min(np.percentile(S, 5) for S, _ in feats)       # and one colour scale for the matrices
    for j, c in enumerate(cols):
        r = 0
        t1 = T1
        rgb_wave(axs[r, j], envs[j], ref, t1)
        axs[r, j].set_title(f"{c['name']}: mix (red lows < 200 Hz, green mids, blue highs > 2 kHz)", fontsize=9)
        r += 1
        for li in range(n_lanes):
            ax = axs[r + li, j]
            if li < len(c["lanes"]):
                nm, s = c["lanes"][li]
                rgb_wave(ax, band_envelopes(s, px), ref, t1)
                ax.set_ylabel(nm[:10], fontsize=8)
            else:
                ax.axis("off")
        r += n_lanes
        if has_voice:
            ax = axs[r, j]
            voc = next((s for nm, s in c["lanes"] if "vocal" in nm.lower()), None)
            if voc is not None:
                t, midi, rms = yin_pitch(voc.mean(0))
                lv = 20 * np.log10(rms + 1e-9)
                ok = np.isfinite(midi) & (lv > max(np.percentile(lv, 95) - 30, VOICE_FLOOR_DB))
                ax.scatter(t[ok], midi[ok], s=1.2, c=lv[ok], cmap="viridis", vmin=np.percentile(lv, 95) - 30)
                ax.set_ylim(40, 84); ax.set_xlim(0, t1)
                ax.set_yticks([48, 60, 72]); ax.set_yticklabels(["C3", "C4", "C5"], fontsize=7)
                ax.set_ylabel("voice pitch", fontsize=8)
            else:
                ax.axis("off")
            r += 1
        ax = axs[r, j]
        y = c["y"]
        mom = LD.block_loudness(y, SR, 0.4, 0.1); st = LD.block_loudness(y, SR, 3.0, 0.1)
        ax.plot(np.arange(len(mom)) * .1 + .2, mom, lw=.5, color="0.6", label="momentary")
        ax.plot(np.arange(len(st)) * .1 + 1.5, st, lw=1.4, color="C3", label="short-term")
        ax.set_ylim(-40, -4); ax.set_xlim(0, t1); ax.set_ylabel("LUFS", fontsize=8)
        n = int(.5 * SR); k = y.shape[1] // n
        mid, side = (y[0] + y[1]) / 2, (y[0] - y[1]) / 2
        wd = 10 * np.log10((side[:k * n].reshape(k, n) ** 2).mean(1) / ((mid[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12) + 1e-12)
        ax2 = ax.twinx(); ax2.plot(np.arange(k) * .5 + .25, wd, lw=1, color="C0"); ax2.set_ylim(-40, 0)
        ax2.set_ylabel("width dB", fontsize=8, color="C0")
        if j == 0:
            ax.legend(fontsize=7, loc="lower right")
        r += 1
        ax = axs[r, j]
        S, nov = feats[j]
        sm = summary(S, nov)
        T = len(S) * .5
        ax.imshow(S, origin="lower", extent=[0, T, 0, T], cmap="magma", vmin=S_lo, vmax=1, aspect="auto")
        ax.plot(novelty_times(len(nov)), nov * T * .18, color="w", lw=1)
        ax.set_xlim(0, t1)
        ax.set_title(f"self-similarity + novelty: repetition {sm['repeat']:.2f}, contrast {sm['contrast']:.2f}, "
                     f"{sm['boundaries']} boundaries", fontsize=9)
        ax.set_xlabel("seconds", fontsize=8)
        c["summary"] = sm
    plt.tight_layout()
    plt.savefig(out_png, dpi=72)
    plt.close(fig)
    return [dict(name=c["name"], **c["summary"]) for c in cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--track", action="append", required=True, help='"NAME=MIX[,STEMS_DIR]"')
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=None)
    a = ap.parse_args()
    tracks = []
    for t in a.track:
        name, rest = t.split("=", 1)
        mix, _, stems = rest.partition(",")
        tracks.append((name, mix, stems or None))
    for s in view(a.out, tracks, a.start, a.dur):
        print(s)


if __name__ == "__main__":
    main()
