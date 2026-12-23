"""One instrument against its reference, hit by hit (review only, never an edit).

A mix comparison says that two records differ; it does not say which part of which sound to change. Here the same moments
of both recordings (every kick, every clap, every note of the bass) are laid over each other and averaged, and the
difference is drawn in milliseconds and Hz:

- `gram`: level per band and millisecond, with short windows high up and longer ones low down, middle and side apart;
- `stack`: the hits cut out of a gram, one below the other, optionally moved so that all notes share one pitch;
- `compare_hits`: the average hit of both, their difference, the time offset between them, and which differences count;
- `regions`: the differences that count, as a list: from-to ms, from-to Hz, how many dB;
- `balance`: the same as a small table of meter readings: level difference per frequency range and part of the sound;
- `changes`: the table as at most three instructions, the most important first;
- `narrow`: a single ringing tone that the table averages away;
- `tone_line`: the frequency of the strongest low tone over time (the falling pitch of a kick or a tom);
- `tone_levels`: the level of given tones: the notes of a chord, the harmonics of a bass note;
- `match_sheet`: all of it in one picture.

The typical hit is the median over the hits, so one loud neighbour does not change it. A difference counts when it is
audible (`audible`: not far under the loudest moment, and not covered by a louder sound close to it), larger than
`min_db`, and larger than chance alone reaches when the hits vary as much as they do (`chance`). That needs at least four
hits (`FEW`): with fewer the sheet shows the numbers in grey and gives no instruction. When a part came
out of a separation program, give `check`: our own mix put through the same program. A difference that disappears there
may be made by the separation and is drawn faint. `likeness` tests first that `check` really is our part.
"""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import fft, interpolate, ndimage, stats  # noqa: E402

from . import sheets, windows  # noqa: E402
from .audio import validate  # noqa: E402

EPS = 1e-14
WIDE = np.complex64                                                        # precision of the wide bands
OVERSAMPLE = 8                                                            # samples of a band's level per Hz of its width
FEW = 4                                                                   # hits needed before a difference can count
CHANCE = .002                                                             # how often chance alone may pass, per field
REF, OURS = "#4fc7b0", "#ffb347"


def _pair(x):
    x = np.atleast_2d(np.asarray(x, float))
    return (x[0], np.zeros(x.shape[1])) if x.shape[0] == 1 else ((x[0] + x[1]) / 2, (x[0] - x[1]) / 2)


def gram(x, sr, fmin=40.0, fmax=16000.0, per_oct=6, rel_bw=0.12, hop_s=0.001, tune_cents=0.0):
    """(centre frequencies, power map [middle/side, band, moment]); column k covers k * hop_s to (k + 1) * hop_s.

    Every band is a Gaussian filter of `rel_bw` times its frequency (standard deviation), so it blurs time by about
    1 / (2 pi rel_bw f): 22 ms at 60 Hz, 0.3 ms at 5 kHz for the default. A full-scale sine reads -3 dB at its band.
    `tune_cents`: how far the recording is tuned from the scale (-30 = 30 cents flat); its bands move along."""
    n_oct = np.log2(min(fmax, sr / 2 / (1 + 3 * rel_bw)) / fmin)
    f = fmin * 2 ** (np.arange(int(n_oct * per_oct + 1e-6) + 1) / per_oct)
    hop = hop_s * sr
    out = []
    for y in _pair(x):
        n = len(y)
        cols = int(n / hop + 1e-6)
        edge = np.round(np.arange(cols + 1) * hop).astype(int)
        nf = fft.next_fast_len(n + int(sr * min(1.0, 4 / (2 * np.pi * rel_bw * fmin))))
        Y = fft.fft(y, nf)[: nf // 2 + 1]
        fr = np.arange(nf // 2 + 1) * sr / nf
        P = np.zeros((len(f), cols), np.float32)
        for i, c in enumerate(f * 2 ** (tune_cents / 1200)):
            a, b = np.searchsorted(fr, [c * (1 - 5 * rel_bw), c * (1 + 5 * rel_bw)])
            z = 2 * Y[a:b] * np.exp(-.5 * ((fr[a:b] - c) / (rel_bw * c)) ** 2)
            m = fft.next_fast_len(max(OVERSAMPLE * (b - a), 64))
            if 2 * m <= nf:                       # a narrow band: its level needs few samples; a curve joins them
                p = np.abs(fft.ifft(z, m)) ** 2 / 2 * (m / nf) ** 2
                C = interpolate.CubicSpline(np.arange(m + 1) * nf / m, np.r_[p, p[0]]).antiderivative()(edge - .5)
            else:
                Z = np.zeros(nf, WIDE)
                Z[a:b] = z
                C = np.r_[0, np.cumsum(np.abs(fft.ifft(Z)[:n]).astype(float) ** 2 / 2)][edge]
            P[i] = np.maximum(np.diff(C), 0) / np.diff(edge)
        out.append(P)
    return f, np.array(out)


def stack(P, f, times, pre_s, post_s, hop_s=0.001, pitches=None, base_hz=None, lengths=None):
    """Hits cut out of a gram: [hit, middle/side, band, moment]. What lies outside the clip is blank.

    `lengths` (s, one per hit): blank from there on, so that the next note is not taken for the tail of this one.

    `pitches` (Hz, one per hit) moves every hit along the frequency axis so that its pitch falls on `base_hz`; bands that
    leave the range are blank."""
    a, b = int(round(pre_s / hop_s)), int(round(post_s / hop_s))
    out = np.full((len(times), 2, len(f), a + b), np.nan, np.float32)
    lf = np.log2(f)
    for k, t in enumerate(times):
        i = int(round(t / hop_s)) - a
        lo, hi = max(0, i), min(i + a + b, P.shape[2])
        if hi <= lo:
            continue
        H = P[:, :, lo:hi]
        if pitches is not None:
            pos = np.interp(lf + np.log2(pitches[k] / base_hz), lf, np.arange(len(f)), left=np.nan, right=np.nan)
            ok = np.isfinite(pos)
            j = np.minimum(pos[ok].astype(int), len(f) - 2)
            w = (pos[ok] - j)[:, None]
            M = np.full_like(H, np.nan)
            M[:, ok] = H[:, j] * (1 - w) + H[:, j + 1] * w
            H = M
        out[k, :, :, lo - i:hi - i] = H
        if lengths is not None:
            out[k, :, :, a + int(round(lengths[k] / hop_s)):] = np.nan
    return out


def _db(p):
    return 10 * np.log10(p + EPS)


def _typical_db(S):
    """The typical hit (dB): the median over the hits; with fewer than four hits the mean of the power."""
    if not len(S):
        return np.full(S.shape[1:], np.nan)
    n = np.isfinite(S).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # cells without any hit stay blank
        M = _db(np.nanmedian(S, axis=0) if n.max() > 3 else np.nanmean(S, axis=0))
    M[n < min(4, n.max())] = np.nan
    return M


def chance(D, p=None):
    """How large (dB) the typical difference of the hits D ([hit, ...]) gets by chance alone, in all but the share `p` of
    the cases, when the hits vary as much as these do: a t test on the mean without the fifth of the hits at either end,
    so that one loud neighbour does not decide it. Infinite with fewer than `FEW` hits."""
    p = CHANCE if p is None else p
    S = np.sort(D, axis=0)                                                 # blank hits go to the end
    count, out = np.isfinite(D).sum(axis=0), np.full(D.shape[1:], np.inf)
    for n in np.unique(count[count >= FEW]):
        m, g = count == n, n // 5
        w = np.clip(S[:n, m], S[g, m], S[n - 1 - g, m])
        out[m] = stats.t.ppf(1 - p / 2, n - 2 * g - 1) * w.std(axis=0, ddof=1) / ((1 - 2 * g / n) * np.sqrt(n))
    return out


def audible(M, f, top, floor_db=45.0, hop_s=0.001):
    """Which cells of one hit (dB, [middle/side, band, moment]) can be heard next to its own louder cells.

    A rough rule, on the careful side. A cell is out when it is `floor_db` under `top`, or 20 dB under what covers it:
    the louder of middle and side in the same band, a band below (minus 30 dB per octave of distance) or above (minus
    60), the same band earlier (minus 0.4 dB per ms) or in the next few ms (minus 1.5 dB per ms)."""
    M = np.nan_to_num(M, nan=-300.0)
    E = M.max(axis=0)
    o = np.log2(f)[:, None] - np.log2(f)[None]                            # octaves from the covering band up to this one
    C = (E[None] - np.where(o >= 0, 30 * o, -60 * o)[:, :, None]).max(axis=1)
    fw, bw = C.copy(), C.copy()
    ms = hop_s * 1000
    for i in range(1, C.shape[1]):
        fw[:, i] = np.maximum(fw[:, i], fw[:, i - 1] - .4 * ms)
        bw[:, -1 - i] = np.maximum(bw[:, -1 - i], bw[:, -i] - 1.5 * ms)
    return (M > top - floor_db) & (M > np.maximum(fw, bw) - 20)


def likeness(a, b, sr):
    """-1 to 1: do two recordings hold the same part? Correlation of their quick level changes in third octaves (what is
    left after a 1 s average is taken away). Separated drums and bass read above 0.9 and a wide synth 0.74; other
    music on the same beat read 0.33, so 0.6 is the limit in `match_sheet`."""
    G = []
    for x in (a, b):
        P = gram(x, sr, fmin=60, per_oct=3, rel_bw=.2, hop_s=.01)[1].sum(axis=0)
        L = _db(np.maximum(P, P.max() * 1e-5))
        G.append(L - ndimage.uniform_filter1d(L, 101, axis=1))
    n = min(g.shape[1] for g in G)
    x, y = (g[:, :n] for g in G)
    return float((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum() + EPS))


def _distance(A, B, top, floor_db, mask=None):
    """Mean difference (dB) over the cells where either is audible; both held at the audible floor."""
    lo = top - floor_db
    m = (np.fmax(A, B) > lo if mask is None else mask) & np.isfinite(A) & np.isfinite(B)
    return float(np.abs(np.maximum(A, lo) - np.maximum(B, lo))[m].mean()) if m.any() else 0.0


def _shift(M, k):
    out = np.full_like(M, np.nan)
    if k >= 0:
        out[..., k:] = M[..., :M.shape[-1] - k]
    else:
        out[..., :k] = M[..., -k:]
    return out


def _confirmed(d, c, min_db):
    """Does the separated copy of our own part show the difference `d` too (`c`)? Same direction, at least half of it, and
    at least two thirds of `min_db`. What the separation takes away more than that may be its own work."""
    d, c = np.nan_to_num(d), np.nan_to_num(c)
    return (np.sign(c) == np.sign(d)) & (np.abs(c) >= np.maximum(np.abs(d) / 2, min_db * 2 / 3))


def compare_hits(R, O, check=None, floor_db=45.0, min_db=3.0, max_shift=30, hop_s=0.001, f=None):
    """R, O: stacks of the same moments in the reference and in ours. Returns a dict:

    `ref`, `ours` (typical hits, dB, [middle/side, band, moment]), `diff` (ours - reference after moving ours by
    `shift_ms`; negative = ours is late and was moved earlier), `heard` (cells that can be heard in either), `counts`
    (which cells of the difference count), `faint` (they would count, but `check` does not confirm them), `distance`,
    `per_hit` (mean difference per hit and band over the cells that can be heard) and `shift_per_hit_ms`.

    With fewer than `FEW` hits in both, or when ours is off by more than `max_shift`, nothing counts: `few` or `off` (by how
    many ms, negative = ours is late; a rough number, since the start may lie outside the picture) says so, and what would count is `faint`. `hit_db`: the mean difference of every hit.
    `start_differs`: the rises lie best over each other when ours is moved, but the sound itself does not (one of the two
    begins softly, for example), so `shift_ms` follows the sound.

    `max_shift` is in ms. The shift lays the rises in level over each other, summed over all bands. Rises are steep where a hit begins, so a
    kick is lined up by its attack and not by the way its pitch falls. `f`: the band centres; without them nothing is
    counted as covered by louder sound."""
    r, o = _typical_db(R), _typical_db(O)
    top = max(np.nanmax(r), np.nanmax(o))
    st = max(1, int(round(.003 / hop_s)))
    max_shift = min(int(round(max_shift * .001 / hop_s)), r.shape[-1] // 3)

    def rise(M):
        H = np.maximum(np.nan_to_num(M, nan=-300.0), top - floor_db)
        return np.maximum(H[..., st:] - H[..., :-st], 0)

    def best(a, b, most=max_shift):
        x, y, n = rise(a), rise(b), a.shape[-1] - st
        ks = np.arange(-most, most + 1)
        sc = np.array([(x[..., max(k, 0):n + min(k, 0)] * y[..., max(-k, 0):n - max(k, 0)]).sum() for k in ks])
        i = int(np.argmax(sc * (1 - .001 * np.abs(ks))))
        near = {int(v) for v in ks[sc > .5 * sc[i]]} | {0}
        return (int(ks[i]), sc[i], near) if sc[i] > 1.03 * sc[most] else (0, sc[most], near)      # no clear gain: on time

    def held(M):
        return np.maximum(M, top - floor_db - 10)

    c, w = int(np.argmax(rise(r).sum(axis=(0, 1)))), int(round(.02 / hop_s))
    start = slice(max(c - w, 0), c + 4 * w)

    def apart(k):
        return _distance(r[..., start], _shift(o, k)[..., start], top, floor_db)

    k, fit, near = best(r, o)
    far, fit2, _ = best(r, o, r.shape[-1] * 2 // 3)
    # the rises alone can slide when one of the two begins softly: a real delay, taken away, also makes the start alike
    q = min(near, key=lambda v: (apart(v), abs(v)))
    slid = abs(q - k) > round(.002 / hop_s) and apart(q) < .8 * apart(k)
    k = q if slid else k
    off = far if abs(far) > max_shift and fit2 > 1.2 * fit and apart(far) < apart(k) else k if max_shift and abs(k) == max_shift else 0
    k = 0 if off else k
    few = int((np.isfinite(R).any(axis=(1, 2, 3)) & np.isfinite(O).any(axis=(1, 2, 3))).sum()) < FEW
    o2 = _shift(o, k)
    d = np.nan_to_num(held(o2) - held(r))
    own = chance(held(_shift(_db(O), k)) - held(_db(R)))
    if f is None:
        aud = np.fmax(r, o2) > top - floor_db
    else:
        aud = audible(r, f, top, floor_db, hop_s) | audible(o2, f, top, floor_db, hop_s)
    cnt = aud & (np.abs(d) >= (min_db if few else np.maximum(min_db, own)))
    cnt &= ndimage.uniform_filter(cnt.astype(float), (1, 3, 5)) > .4          # single specks are noise
    faint = np.zeros_like(cnt)
    if check is not None:
        c = np.nan_to_num(held(_shift(_typical_db(check), k)) - held(r))
        same = _confirmed(d, c, min_db)
        faint, cnt = cnt & ~same, cnt & same
    if few or off:
        faint, cnt = faint | cnt, np.zeros_like(cnt)
    per, sh, hit = [], [], []
    for a, b in zip(R, O):
        if not (np.isfinite(a).any() and np.isfinite(b).any()):
            per.append(np.full((2, r.shape[1]), np.nan)); sh.append(np.nan); hit.append(np.nan)
            continue
        e = held(_shift(_db(b), k)) - held(_db(a))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)               # a band can be blank in this hit
            per.append(np.array([[np.nanmean(e[c][i][aud[c][i]]) if aud[c][i].any() else np.nan
                                  for i in range(e.shape[1])] for c in (0, 1)]))
        sh.append(best(_db(a), _db(b))[0] * hop_s * 1000)
        hit.append(float(np.nanmean(e[aud])) if np.isfinite(e[aud]).any() else np.nan)
    return dict(ref=r, ours=o, diff=d, heard=aud, counts=cnt, faint=faint, top=top, shift_ms=k * hop_s * 1000,
                distance=_distance(r, o2, top, floor_db, aud), per_hit=np.array(per),
                shift_per_hit_ms=np.array(sh), own=own, few=few, off=off * hop_s * 1000, start_differs=slid and not off, hit_db=np.array(hit))


def odd_hits(res, min_db=6.0):
    """Hits that differ much more than the others do: [(index, dB)]. A hit that is missing in ours, or one too many, does not
    move the typical hit, so no table shows it. Needs `FEW` hits."""
    v = res["hit_db"]
    if res["few"] or res["off"]:
        return []
    m = np.nanmedian(v)
    need = max(min_db, 3 * 1.4826 * np.nanmedian(np.abs(v - m)))
    return [(int(i), round(float(v[i]), 1)) for i in np.flatnonzero((np.abs(v - m) >= need) & (np.abs(v) >= min_db))]


def regions(res, f, pre_s, hop_s=0.001, n=8, min_cells=40):
    """The differences that count, largest first: dicts with where (middle / side), ms from-to, Hz from-to, dB."""
    out = []
    for c, nm in enumerate(("middle", "side")):
        for sg in (1, -1):
            lab, k = ndimage.label(res["counts"][c] & (np.sign(res["diff"][c]) == sg))
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                m = lab[sl] == i
                if m.sum() < min_cells:
                    continue
                d = res["diff"][c][sl][m]
                lv = np.fmax(res["ref"][c], _shift(res["ours"][c], int(round(res["shift_ms"] / hop_s / 1000))))[sl][m]
                # inner 90 % of the region, so one thin arm does not stretch the range
                fi, ti = np.nonzero(m)
                f0, f1 = np.percentile(fi, [5, 95]).astype(int) + sl[0].start
                t0, t1 = np.percentile(ti, [5, 95]) + sl[1].start
                out.append(dict(where=nm, ms=[int(round(t0 * hop_s * 1000 - pre_s * 1000)),
                                              int(round((t1 + 1) * hop_s * 1000 - pre_s * 1000))],
                                hz=[int(round(f[f0])), int(round(f[f1]))], at=_heart(m, d, sl), db=round(float(d.mean()), 1),
                                level_db=round(float(lv.max() - res["top"]), 1),
                                weight=float((np.abs(d) * 10 ** ((lv - res["top"]) / 40)).sum())))
    out.sort(key=lambda q: -q["weight"])
    return out[:n]


def _heart(m, d, sl):
    """(moment, band) index of the strongest cell of a region: where its number is written."""
    i = int(np.argmax(np.abs(d)))
    return int(np.nonzero(m)[1][i] + sl[1].start), int(np.nonzero(m)[0][i] + sl[0].start)


RANGES = ((40, 90), (90, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))


def _box(f, lo, hi):
    return (f >= lo * .999) & (f < hi * .999)


def balance(R, O, res, f, pre_s, spans, ranges=RANGES, check=None, hop_s=0.001, min_db=2.0,
            rel_bw=None):
    """Meter readings: ours - reference (dB) per frequency range and part of the sound, middle and side.

    `spans`: the parts, ((from s, to s), ...) after the hit. Returns arrays [middle/side, range, span]: `db` (median over
    the hits, after the time shift), `level` (the louder of the two, dB against the loudest cell of either),
    `counts` (can be heard, at least `min_db`, more than `chance`; nothing when `res` is `few` or `off`) and `faint` (`check` does not confirm it).
    `rel_bw`: the filter width of the gram; low ranges whose filters blur time by more than a span is long (an eighth of it
    before the hit, where the loud attack would leak in) are left out there."""
    k, a = int(round(res["shift_ms"] / hop_s / 1000)), int(round(pre_s / hop_s))
    cut = [slice(a + int(round(x / hop_s)), a + int(round(y / hop_s))) for x, y in spans]
    sel = [_box(f, *b) for b in ranges]
    lo = res["top"] - 55

    def read(S):
        out = np.full(S.shape[:2] + (len(sel), len(cut)), np.nan)
        for i, q in enumerate(sel):
            if q.any():
                p = np.where(np.isnan(S[:, :, q]).all(axis=2), np.nan, np.nansum(S[:, :, q], axis=2))
                for j, c in enumerate(cut):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        out[:, :, i, j] = np.maximum(_db(np.nanmean(p[..., c], axis=-1)), lo)
        return out

    def mid(D):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(D, axis=0) if len(D) > 3 else np.nanmean(D, axis=0)

    ok = np.isfinite(R[:, 0]).any(axis=(1, 2))
    r, o = read(R[ok]), read(_shift(O[ok], k))
    db = mid(o - r)
    heard = np.array([[[res["heard"][c][q][:, t].mean() > .25 if q.any() else False for t in cut] for q in sel] for c in (0, 1)])
    heard &= np.isfinite(db)                                              # one of the two ends before this part, or was moved out of it
    if rel_bw is not None:
        for i, (a, b) in enumerate(ranges):
            for j, (x, y) in enumerate(spans):
                if 1 / (2 * np.pi * rel_bw * np.sqrt(a * b)) > (y - x) * (.12 if x < 0 else 1):
                    heard[:, i, j] = False
    cnt = heard & (np.abs(np.nan_to_num(db)) >= np.maximum(min_db, chance(o - r))) & (not (res["few"] or res["off"]))
    faint = np.zeros_like(cnt)
    if check is not None:
        c = np.nan_to_num(mid(read(_shift(check[ok], k)) - r))
        same = _confirmed(db, c, min_db)
        faint, cnt = cnt & ~same, cnt & same
    return dict(db=db, level=np.fmax(mid(r), mid(o)) - res["top"], heard=heard, counts=cnt, faint=faint, spans=spans,
                ranges=ranges)


def changes(bal, n=3, min_db=3.0):
    """The balance table as at most `n` instructions, most important first: the block of neighbouring fields that agree
    (all count, same direction, at least `min_db`) with the largest sum of dB times loudness (1 at the loudest cell, 0 at
    45 dB under it; more than 12 dB weighs as 12). `db` is the median of the block: what to turn, with the opposite sign.

    Before the hit only sound that ours has too much of is listed (a flam that starts early). What a reference has there
    and ours has not is mostly pre-echo, from coding or from the separation; it stays in the table."""
    W = np.clip(1 + bal["level"] / 45, 0, 1) * np.minimum(np.abs(bal["db"]), 12)
    left = bal["counts"] & (np.abs(np.nan_to_num(bal["db"])) >= min_db)
    for j, t in enumerate(bal["spans"]):
        if t[0] < 0:
            left[:, :, j] &= np.nan_to_num(bal["db"][:, :, j]) > 0
    out = []
    while len(out) < n:
        best = None
        for c in (0, 1):
            for sg in (1, -1):
                ok = left[c] & (np.sign(np.nan_to_num(bal["db"][c])) == sg)
                for i in range(ok.shape[0]):
                    for j in range(i + 1, ok.shape[0] + 1):
                        for s in range(ok.shape[1]):
                            for t in range(s + 1, ok.shape[1] + 1):
                                if not ok[i:j, s:t].all():
                                    break
                                w = float(W[c, i:j, s:t].sum())
                                if best is None or w > best[0]:
                                    best = (w, c, slice(i, j), slice(s, t))
        if best is None:
            break
        w, c, i, s = best
        left[c, i, s] = False
        out.append(dict(where=("middle", "side")[c], ms=[int(round(bal["spans"][s.start][0] * 1000)),
                                                         int(round(bal["spans"][s.stop - 1][1] * 1000))],
                        hz=[bal["ranges"][i.start][0], bal["ranges"][i.stop - 1][1]],
                        db=round(float(np.median(bal["db"][c, i, s])), 1),
                        level_db=round(float(bal["level"][c, i, s].max()), 1)))
    return out


def narrow(res, f, bal, pre_s, hop_s=0.001, min_ms=40, min_db=5.0):
    """A single tone the table averages away: the band whose difference counts longest and loudest, of one direction for
    at least `min_ms`, where the table field around it reads under 3 dB and the bands half an octave away differ by less
    than half as much. A dict like those of `changes`, or None. A low pitch that falls faster or slower in one of the
    recordings (a kick, a tom) reads as a tone too: compare the pitch lines first."""
    best, z = None, int(round(pre_s / hop_s))
    away = max(1, int(round(.5 / np.log2(f[1] / f[0]))))
    for c in (0, 1):
        for i, v in enumerate(f):
            r = [k for k, b in enumerate(bal["ranges"]) if b[0] <= v * 1.001 < b[1]]
            if not r:
                continue
            g = np.where(res["counts"][c, i], np.sign(res["diff"][c, i]), 0)
            for t in (1, -1):
                lab, n = ndimage.label(ndimage.binary_closing(g == t, iterations=3))
                for (sl,) in ndimage.find_objects(lab):
                    a, b = max(sl.start, z), sl.stop
                    if (b - a) * hop_s * 1000 < min_ms:
                        continue
                    d = float(np.median(res["diff"][c, i, a:b]))
                    lv = float(np.max(np.fmax(res["ref"][c, i, a:b], res["ref"][c, i, a:b] + res["diff"][c, i, a:b])) - res["top"])
                    mid = ((a + b) / 2 - z) * hop_s
                    j = [k for k, s in enumerate(bal["spans"]) if s[0] <= mid < s[1]]
                    beside = [t * np.median(res["diff"][c, k, a:b]) for k in (i - away, i + away) if 0 <= k < len(f)]
                    if max(beside) > abs(d) / 2:
                        continue
                    if abs(d) < min_db or not j or abs(np.nan_to_num(bal["db"][c, r[0], j[0]])) >= 3:
                        continue
                    w = (b - a) * min(abs(d), 12) * max(0, 1 + lv / 45)
                    if best is None or w > best[0]:
                        best = (w, dict(where=("middle", "side")[c], ms=[int(round((a - z) * hop_s * 1000)), int(round((b - z) * hop_s * 1000))],
                                        hz=int(round(v)), db=round(d, 1), level_db=round(lv, 1)))
    return best[1] if best else None


def tone_line(M, f, top, fmax=400.0, down_db=25.0):
    """The frequency (Hz) of the strongest band under `fmax` at every moment of one map (dB, [band, moment]), read
    between the bands from the shape of the peak; blank where it is more than `down_db` under `top`."""
    q = np.flatnonzero(f <= fmax)
    if len(q) < 3:
        return np.full(M.shape[1], np.nan)
    A = np.nan_to_num(M[q], nan=-300.0)
    i = np.clip(A.argmax(axis=0), 1, len(q) - 2)
    c = np.arange(A.shape[1])
    a, b, d = A[i - 1, c], A[i, c], A[i + 1, c]
    w = np.clip(.5 * (a - d) / np.minimum(a - 2 * b + d, -1e-6), -.5, .5)
    out = np.exp(np.interp(i + w, np.arange(len(q)), np.log(f[q])))
    out[A.max(axis=0) < top - down_db] = np.nan
    return out


def tone_levels(x, sr, t0, t1, freqs, cents=0.0):
    """Level (dB, a full-scale sine reads -3) of the strongest partial within 40 cents of each frequency, between t0 and
    t1, middle and side added. `cents`: how far this recording is tuned from the scale."""
    a, b = int(t0 * sr), int(t1 * sr)
    if not 0 <= a < b <= np.shape(x)[-1]:
        raise ValueError(f"{t0:.3f} to {t1:.3f} s is not a part of the recording (0 to {np.shape(x)[-1] / sr:.3f} s)")
    w = np.hanning(b - a)
    n = fft.next_fast_len(max(1 << 17, b - a))
    P = sum(np.abs(fft.rfft(y[a:b] * w, n) * 2 / w.sum()) ** 2 / 2 for y in _pair(x))
    e = [np.round(np.asarray(freqs, float) * 2 ** ((cents + d) / 1200) * n / sr).astype(int) for d in (-40, 40)]
    return _db(np.array([P[i:max(j, i) + 1].max() if j < len(P) else 0 for i, j in zip(*e)]))


NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_levels(x, sr, chords, cents=0.0, lo=53, hi=76):
    """Level (dB) of the twelve notes in every chord, octaves lo..hi (MIDI) added: [chord, note from C].

    `chords`: ((from s, to s), ...). A harmonic of one note can read as another note, so compare two recordings of the
    same chord; do not read a chord off one of them."""
    m = np.arange(lo, hi + 1)
    out = []
    for a, b in chords:
        p = 10 ** (tone_levels(x, sr, a, b, 440 * 2 ** ((m - 69) / 12), cents) / 10)
        out.append([p[m % 12 == k].sum() for k in range(12)])
    return _db(np.array(out))


def level_diff(R, O, res, f, hop_s=0.001, above=None):
    """Ours - reference (dB) over the whole hit, middle and side added, median over the hits. `above` (Hz): as a small
    speaker plays it, falling 12 dB per octave under that frequency (200 stands for a laptop)."""
    w = np.ones(len(f)) if above is None else 1 / (1 + (above / f) ** 4)
    O = _shift(O, int(round(res["shift_ms"] / hop_s / 1000)))
    m = np.isfinite(R) & np.isfinite(O)
    a, b = (_db((np.where(m, S, 0) * w[None, None, :, None]).sum(axis=(1, 2, 3))) for S in (R, O))
    ok = m.any(axis=(1, 2, 3))
    return float(np.median((b - a)[ok])) if ok.any() else 0.0


def cells(P, step_s, hop_s=0.001, early_s=0.010, shift_s=0.0, start_s=0.0):
    """A gram averaged over steps of `step_s` (a sixteenth): dB, [middle/side, band, step].

    A step opens `early_s` before its grid time, so a hit that starts a few ms early stays in its own step instead of
    filling the empty one before it. `shift_s` moves the recording first (positive = later). `start_s`: the first step."""
    n = int((P.shape[2] * hop_s - start_s) / step_s + 1e-3)
    e = np.clip(np.round((np.arange(n + 1) * step_s + start_s - early_s - shift_s) / hop_s).astype(int), 0, P.shape[2])
    C = np.concatenate([np.zeros(P.shape[:2] + (1,)), np.cumsum(P, axis=2, dtype=float)], axis=2)
    return _db((C[:, :, e[1:]] - C[:, :, e[:-1]]) / np.diff(e))


def diff_cmap():
    """Blue = ours is too quiet, dark = the same, orange = ours is too loud. 3 dB can be told from 0 on a +-12 scale."""
    return LinearSegmentedColormap.from_list("zz_diff", [(0, "#a8dcff"), (.25, "#3a8ee6"), (.42, "#1f5590"), (.5, "#0d0f14"),
                                                         (.58, "#84481a"), (.75, "#ec8a2a"), (1, "#ffdca0")])


LIM = 12.0                                                                # dB at the ends of the difference colours


def _faxis(ax, f):
    tk = [v for v in (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000) if f[0] <= v <= f[-1]]
    ax.set_yticks([np.interp(np.log2(v), np.log2(f), np.arange(len(f))) for v in tk])
    ax.set_yticklabels([f"{v / 1000:g}k" if v >= 1000 else str(v) for v in tk])


def _hz(v):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _table(ax, bal, c, nm, ref_name, our_name, chg):
    """The balance table of one channel: a number where the difference counts, grey where it does not."""
    sheets._style(ax)
    D = np.nan_to_num(bal["db"][c])
    ax.imshow(np.where(bal["counts"][c], D, 0), origin="lower", aspect="auto", cmap=diff_cmap(), vmin=-LIM, vmax=LIM)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            on = bal["counts"][c, i, j]
            tx = f"{D[i, j]:+.0f}" + ("?" if bal["faint"][c, i, j] else "") if bal["heard"][c, i, j] else "."
            ax.text(j, i, tx, ha="center", va="center", fontsize=15 if on else 10, fontweight="bold" if on else "normal",
                    color="#7c828e" if not on else "#000" if abs(D[i, j]) > 5 else "#fff")
    ms = [f"{x * 1000:.0f} to {y * 1000:.0f}" for x, y in bal["spans"]]
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms); ax.set_xlabel("ms after the hit")
    ax.set_yticks(range(len(bal["ranges"]))); ax.set_yticklabels([f"{_hz(a)}-{_hz(b)}" for a, b in bal["ranges"]])
    for n, q in enumerate(chg, 1):
        if q["where"] == nm.lower():
            i = [k for k, r in enumerate(bal["ranges"]) if q["hz"][0] <= r[0] and r[1] <= q["hz"][1]]
            j = [k for k, t in enumerate(bal["spans"]) if q["ms"][0] <= round(t[0] * 1000) and round(t[1] * 1000) <= q["ms"][1]]
            ax.add_patch(plt.Rectangle((j[0] - .47, i[0] - .47), len(j) - .06, len(i) - .06, fill=False, ec="#fff", lw=2))
            ax.text(j[0] - .4, i[-1] + .38, str(n), color="#fff", fontsize=13, fontweight="bold", ha="left", va="top")
    ax.set_title(f"{nm}: {our_name} minus {ref_name}, dB. Grey = small or unsure, . = not heard, ? = separation",
                 fontsize=10, loc="left", color=sheets.FG)


def _curves(ax, x, ys, title, names):
    sheets._style(ax); ax.grid(color="#262b36", lw=.5)
    for y, col, lab in zip(ys, (REF, OURS), names):
        ax.plot(x, y, color=col, lw=2.2, marker="o" if len(x) < 30 else None, label=lab)
    ax.legend(fontsize=10, facecolor=sheets.BG, labelcolor=sheets.FG, loc="best")
    ax.set_title(title, fontsize=10.5, loc="left", color=sheets.FG)


def match_sheet(path, ref, ours, sr, times, title, check=None, ref_name="reference", our_name="ours", pre_s=0.03,
                post_s=0.25, labels=None, pitches=None, base_hz=None, bpm=None, ref_cents=0.0, floor_db=45.0, bands=None,
                spans=None, lengths=None, chords=None, places=(), hop_s=0.001, bar1_s=0.0, keep=None, **gram_kw):
    """Draw one instrument. `times`: the moments (s) of its hits, the same in both recordings. `labels`: a name per hit.
    `lengths` (s): where each note ends.
    `spans`: the parts of the sound for the table, ((from s, to s), ...). `chords`: ((from s, to s), ...) to compare the
    notes of a synth. `places`: up to three named places to follow through every hit (`windows.measure`): the table cannot
    show a part that lies under a louder one, such as the body of a snare under a kick. `bpm`: also draw the whole clip per sixteenth,
    in bars of four beats from `bar1_s` on. `keep`: an empty dict, given again for every sheet of the SAME recordings: their
    maps are then made once. Other arguments go to `gram`. Returns the numbers.

    Read it from the top: three instructions, the table they come from, then the maps with the same three places marked."""
    for y in (ref, ours, *(() if check is None else (check,))):
        validate(y, sr)
    if not np.isfinite(np.asarray(times, float)).all():
        raise ValueError("a hit time is not a number")
    end = min(np.shape(ref)[-1], np.shape(ours)[-1]) / sr
    if not any(0 <= t < end for t in times):
        raise ValueError(f"none of the {len(times)} hits lies inside both recordings (0 to {end:.2f} s)")
    keep = {} if keep is None else keep

    def once(name, make):
        k = (name, ref_cents, hop_s, *sorted(gram_kw.items()))
        if k not in keep:
            keep[k] = make()
        return keep[k]

    f, PR = once("reference", lambda: gram(ref, sr, tune_cents=ref_cents, hop_s=hop_s, **gram_kw))
    _, PO = once("ours", lambda: gram(ours, sr, hop_s=hop_s, **gram_kw))
    kw = dict(hop_s=hop_s, pitches=pitches, base_hz=base_hz, lengths=lengths)
    R, O = (stack(P, f, times, pre_s, post_s, **kw) for P in (PR, PO))
    like = None if check is None else once("likeness", lambda: likeness(ours, check, sr))
    PC = once("check", lambda: gram(check, sr, hop_s=hop_s, **gram_kw))[1] if check is not None and like >= .6 else None
    Ck = stack(PC, f, times, pre_s, post_s, **kw) if PC is not None else None
    lb = list(labels) if labels is not None else [str(i + 1) for i in range(len(times))]
    res = compare_hits(R, O, Ck, floor_db=floor_db, hop_s=hop_s, f=f)
    seen = windows.measure(places, (ref, ours, check if PC is not None else None), sr, times, lb, ref_cents, res["shift_ms"],
                           not res["off"], res["top"] - floor_db)
    # a hit that only one of the two plays: the typical hit does not show it, nor do the odd hits when half of them are missing
    peak = np.array([_db(np.nan_to_num(S).max(axis=(1, 2, 3), initial=0)) for S in (R, O)])
    there = np.isfinite(R).any(axis=(1, 2, 3)) & np.isfinite(O).any(axis=(1, 2, 3)) & (not res["off"])
    there &= (peak.max(axis=0) > res["top"] - floor_db) & (peak.min(axis=0) < res["top"] - floor_db) & (np.ptp(peak, axis=0) > 20)
    silent = [dict(hit=lb[i], where="ours" if peak[0, i] > peak[1, i] else "reference") for i in np.flatnonzero(there)]
    reg = regions(res, f, pre_s, hop_s, min_cells=max(4, round(.04 / hop_s)))
    if spans is None:
        e = [v for v in (.010, .040, .100) if v < post_s * .8]
        spans = [(-.012, -.002), *zip([0, *e], [*e, post_s])]
    bal = balance(R, O, res, f, pre_s, spans, check=Ck, ranges=[b for b in RANGES if _box(f, *b).any()],
                  hop_s=hop_s, rel_bw=gram_kw.get("rel_bw", .12))
    chg = changes(bal)
    ring = narrow(res, f, bal, pre_s, hop_s) if chords is None and pitches is None else None
    if bands is None:
        bands = [(max(a, f[0]), b) for a, b in ((40, 150), (150, 600), (600, 2500), (2500, 16000)) if _box(f, max(a, f[0]), b).sum() > 2]
    whole, small = level_diff(R, O, res, f, hop_s), level_diff(R, O, res, f, hop_s, above=200.0)
    k = int(round(res["shift_ms"] / hop_s / 1000))
    x = (np.arange(res["ref"].shape[2]) + .5) * hop_s * 1000 - pre_s * 1000
    m = dict(distance_db=round(res["distance"], 1),
             shift_ms=res["shift_ms"],
             level_db=round(whole, 1), level_small_speaker_db=round(small, 1),
             hits_used=int((np.isfinite(R[:, 0]).any(axis=(1, 2)) & np.isfinite(O[:, 0]).any(axis=(1, 2))).sum()),
             too_few_hits=res["few"], too_far_off_ms=res["off"] or None, start_differs=res["start_differs"], odd_hits=[dict(hit=lb[i], db=v) for i, v in odd_hits(res)],
             silent_hits=silent,
             check_likeness=None if like is None else round(like, 2), check_used=Ck is not None, changes=chg,
             narrow_tone=ring, places=seen,
             table=dict(hz=[list(b) for b in bal["ranges"]], ms=[[round(1000 * v) for v in t] for t in spans],
                        **{nm: [[round(float(v), 1) if ok else None for v, ok in zip(a, b)]
                                for a, b in zip(bal["db"][c], bal["heard"][c])] for c, nm in enumerate(("middle", "side"))}),
             regions=[{a: b for a, b in q.items() if a not in ("weight", "at")} for q in reg])

    whole_clip = bpm and min(np.shape(y)[-1] for y in (ref, ours, *(() if check is None else (check,)))) / sr - bar1_s >= 15 / bpm
    H = [4.4, 4.2, 4.2, 3.2, 3.4] + ([4.8] if whole_clip else [])
    add = 3.9 if seen else 0
    tot = sum(H) + 5.8 + add
    fig = plt.figure(figsize=(24, tot), facecolor=sheets.BG)
    gs = fig.add_gridspec(len(H), 12, height_ratios=H, hspace=.36, wspace=.9, left=.04, right=.965, top=1 - (3.1 + add) / tot,
                          bottom=.6 / tot)
    for c, nm in enumerate(("MIDDLE", "SIDE")):
        _table(fig.add_subplot(gs[0, 4 * c:4 * c + 4]), bal, c, nm, ref_name, our_name, chg)
    if seen:
        windows.draw(fig, seen, tot, (REF, OURS, "#b79af8"), 2.0, (ref_name, our_name, f"{our_name}, separated"))
    ax, line = fig.add_subplot(gs[0, 8:]), None
    extra = ""
    if chords is not None:
        A, B = (note_levels(y, sr, chords, ct) for y, ct in ((ref, ref_cents), (ours, 0.0)))
        t = np.maximum(A, B).max(axis=1, keepdims=True)
        D = np.where(np.maximum(A, B) > t - 12, np.maximum(B, t - 20) - np.maximum(A, t - 20), 0)
        sheets._style(ax); ax.imshow(D.T, origin="lower", aspect="auto", cmap=diff_cmap(), vmin=-LIM, vmax=LIM)
        for i, j in zip(*np.nonzero(np.abs(D) >= 3)):
            ax.text(i, j, f"{D[i, j]:+.0f}", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="#000" if abs(D[i, j]) > 5 else "#fff")
        cl = lb if len(lb) == len(chords) else [str(i + 1) for i in range(len(chords))]
        ax.set_xticks(range(len(chords))); ax.set_xticklabels(cl); ax.set_yticks(range(12)); ax.set_yticklabels(NOTES)
        ax.set_title(f"NOTES of every chord: {our_name} minus {ref_name}, dB (blue = missing or soft, orange = extra)", fontsize=10.5,
                     loc="left", color=sheets.FG)
        w = sorted(((abs(D[i, j]), i, j) for i, j in zip(*np.nonzero(np.abs(D) >= 6))), reverse=True)[:7]
        m["notes"] = [dict(chord=cl[i], note=NOTES[j], db=round(float(D[i, j]), 1)) for _, i, j in w]
        extra = "" if res["off"] else "Notes first (one chord each, not tested against chance): " + ("; ".join(f"{q['chord']} {q['note']} {q['db']:+.0f} dB" for q in m["notes"]) or "all within 6 dB")
    elif pitches is not None:
        n = np.arange(1, 13)
        late = -res["shift_ms"] / 1000                                    # a note cut off by an end of the file is left out
        notes = [(t, p, min(.09, q)) for t, p, q in zip(times, pitches, lengths if lengths is not None else [.09] * len(times))
                 if t + min(0, late) + .01 >= 0 and t + max(0, late) + min(.09, q) <= end]
        E = [np.array([tone_levels(y, sr, t + s + .01, t + s + q, p * n, ct) for t, p, q in notes]).reshape(-1, len(n))
             for y, ct, s in ((ref, ref_cents, 0.0), (ours, 0.0, late))]
        L = [np.median(v, axis=0) if len(v) else np.full(len(n), -140.0) for v in E]
        _curves(ax, n, L, "HARMONICS of a typical note, level dB; the number is the difference", (ref_name, our_name))
        top = max(L[0].max(), L[1].max())
        D = [float(d) if notes and v > top - 45 else None for d, v in zip(L[1] - L[0], np.maximum(*L))]      # None: too weak to compare
        for i, d in enumerate(D):
            if d is None:
                continue
            ax.text(n[i], max(L[0][i], L[1][i]) + 2.5, f"{d:+.0f}", ha="center", color=OURS if d > 0 else "#8fd0ff", fontsize=12,
                    fontweight="bold")
        ax.set_ylim(top - 50, top + 7)
        ax.set_xticks(n); ax.set_xlabel("harmonic (1 = the note itself)")
        m["harmonics_db"] = [None if d is None else round(d, 1) for d in D]
        sure = np.full(len(n), np.inf) if res["off"] else np.maximum(3, chance(np.maximum(E[1], top - 60) - np.maximum(E[0], top - 60)))
        m["harmonics_count"] = [i for i, d, s in zip(range(1, 13), D, sure) if d is not None and abs(d) >= s]      # more than chance
        w = [f"{i} is {abs(D[i - 1]):.0f} dB too {'LOUD' if D[i - 1] > 0 else 'QUIET'}" for i in m["harmonics_count"]]
        extra = "Harmonics first (1 = the note itself): " + "; ".join(w) if w else ""
    elif f[0] < 200:
        line = [tone_line(M[0], f, res["top"]) for M in (res["ref"], _shift(res["ours"], k))]
        for v in line:
            v[x < 3] = np.nan
        _curves(ax, x, line, "PITCH: the strongest tone under 400 Hz, Hz over ms", (ref_name, our_name))
        ax.set_yscale("log"); tk = [50, 63, 80, 100, 125, 160, 200, 250, 315]
        ax.set_yticks(tk); ax.set_yticklabels([str(v) for v in tk]); ax.minorticks_off(); ax.set_xlim(0, x[-1]); ax.set_xlabel("ms after the hit")
        at = [v for v in (10, 20, 30, 50, 80) if v < post_s * 1000]
        m["pitch_hz"] = {str(v): [None if not np.isfinite(y[np.argmin(abs(x - v))]) else round(float(y[np.argmin(abs(x - v))]))
                                  for y in line] for v in at}
    else:
        A, B = (_db((10 ** (np.nan_to_num(M[0][:, x > 0], nan=-300) / 10)).mean(axis=1)) for M in (res["ref"], _shift(res["ours"], k)))
        _curves(ax, f, (A - A.max(), B - B.max()), "TONE: typical spectrum of the hit, dB under its own strongest band", (ref_name, our_name))
        ax.set_xscale("log"); tk = [v for v in (250, 500, 1000, 2000, 4000, 8000, 16000) if f[0] <= v <= f[-1]]
        ax.set_xticks(tk); ax.set_xticklabels([_hz(v) for v in tk]); ax.minorticks_off(); ax.set_ylim(-45, 3)

    ext = [-pre_s * 1000, post_s * 1000, -.5, len(f) - .5]
    for c, nm in enumerate(("MIDDLE", "SIDE")):
        for j, (M, lab) in enumerate(((res["ref"][c], ref_name), (_shift(res["ours"][c], k), our_name))):
            ax = fig.add_subplot(gs[1 + c, 4 * j:4 * j + 4]); sheets._style(ax); ax.set_facecolor(sheets.FLOOR)
            im = ax.imshow(M, origin="lower", aspect="auto", extent=ext, cmap=sheets.zz_cmap(), vmin=res["top"] - 60,
                           vmax=res["top"], interpolation="nearest")
            ax.set_title(f"{nm}: {lab}, typical of {int(np.isfinite(R[:, 0]).any(axis=(1, 2)).sum())} hits", fontsize=12, loc="left",
                         color=sheets.FG)
            _faxis(ax, f); ax.axvline(0, color="#fff", lw=.6, alpha=.5)
            if j == 1:
                fig.colorbar(im, ax=ax, pad=.01, fraction=.03).ax.tick_params(colors=sheets.FG, labelsize=8)
        ax = fig.add_subplot(gs[1 + c, 8:]); sheets._style(ax)
        im = ax.imshow(np.where(res["counts"][c], res["diff"][c], np.where(res["faint"][c], res["diff"][c] * .25, 0)),
                       origin="lower", aspect="auto", extent=ext, cmap=diff_cmap(), vmin=-LIM, vmax=LIM, interpolation="nearest")
        ax.set_title(f"{nm}: DIFFERENCE, orange = {our_name} too loud, blue = too quiet", fontsize=12, loc="left", color=sheets.FG)
        _faxis(ax, f); ax.axvline(0, color="#fff", lw=.6, alpha=.5)
        fig.colorbar(im, ax=ax, pad=.01, fraction=.03).ax.tick_params(colors=sheets.FG, labelsize=8)
        for i, q in enumerate(chg, 1):
            if q["where"].upper() == nm:
                y0, y1 = (np.interp(np.log2(v), np.log2(f), np.arange(len(f))) for v in q["hz"])
                ax.add_patch(plt.Rectangle((q["ms"][0], y0), q["ms"][1] - q["ms"][0], y1 - y0, fill=False, ec="#fff", lw=1.6))
                ax.text(q["ms"][1], y1, str(i), color="#fff", fontsize=13, fontweight="bold", ha="center", va="center",
                        bbox=dict(boxstyle="circle,pad=.18", fc="#000", ec="#fff", lw=.8, alpha=.85))
        if ring and ring["where"].upper() == nm:
            y = np.interp(np.log2(ring["hz"]), np.log2(f), np.arange(len(f)))
            ax.annotate("", (ring["ms"][1], y), (ring["ms"][1] + (ext[1] - ext[0]) * .1, y + len(f) * .07),
                        arrowprops=dict(arrowstyle="-|>", color="#fff", lw=2))
    for b, (lo, hi) in enumerate(bands):
        n = 12 // len(bands)
        ax = fig.add_subplot(gs[3, n * b:n * b + n]); sheets._style(ax); ax.grid(color="#262b36", lw=.5)
        sel = (f >= lo) & (f < hi)
        for S, col, lab, s in ((R, REF, ref_name, 0), (O, OURS, our_name, k)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                e = [np.where(np.isnan(S[:, c][:, sel]).all(axis=1), np.nan, _db(np.nansum(S[:, c][:, sel], axis=1))) for c in (0, 1)]
                mid = _shift(np.nanmedian(e[0], axis=0), s)
                side = _shift(np.nanmedian(e[1], axis=0), s)
            ax.plot(x, mid, color=col, lw=1.8, label=f"{lab}, middle")
            ax.plot(x, side, color=col, lw=1, ls=":", label=f"{lab}, side")
        pk = np.nanmax([ln.get_ydata()[np.isfinite(ln.get_ydata())].max(initial=-200) for ln in ax.lines])
        ax.set_ylim(pk - 55, pk + 3); ax.set_xlim(x[0], x[-1]); ax.axvline(0, color="#fff", lw=.6, alpha=.5)
        ax.set_title(f"{lo:.0f}-{hi:.0f} Hz: level (dB) of the typical hit", fontsize=11, loc="left", color=sheets.FG)
        ax.set_xlabel("ms after the grid")
        if b == 0:
            ax.legend(fontsize=8, facecolor=sheets.BG, labelcolor=sheets.FG, loc="lower left", ncol=2)
    for c, nm in enumerate(("middle", "side")):
        ax = fig.add_subplot(gs[4, 6 * c:6 * c + 6]); sheets._style(ax)
        ax.imshow(np.nan_to_num(res["per_hit"][:, c].T), origin="lower", aspect="auto", cmap=diff_cmap(), vmin=-LIM, vmax=LIM,
                  interpolation="nearest")
        _faxis(ax, f); ax.set_xticks(range(len(times)))
        ax.set_xticklabels(lb, rotation=90 if len(times) > 16 else 0, fontsize=8 if len(times) > 30 else 9)
        ax.set_title(f"EVERY HIT, {nm}: difference per band (a row of one colour = the sound itself; one column = one wrong hit)",
                     fontsize=11, loc="left", color=sheets.FG)
    if whole_clip:
        n = min(P.shape[2] for P in (PR, PO, PC) if P is not None)            # the recordings may differ in length
        A, B = (cells(P[:, :, :n], 15 / bpm, hop_s, shift_s=v, start_s=bar1_s) for P, v in ((PR, 0.0), (PO, k * hop_s)))
        top = max(np.percentile(v.max(axis=(0, 1)), 95) for v in (A, B))
        lo = top - floor_db
        D = np.where(np.fmax(A, B) > lo, np.maximum(B, lo - 5) - np.maximum(A, lo - 5), 0)
        if PC is not None:
            c = np.maximum(cells(PC[:, :, :n], 15 / bpm, hop_s, shift_s=k * hop_s, start_s=bar1_s), lo - 5) - np.maximum(A, lo - 5)
            D = np.where(_confirmed(D, c, 3.0), D, D * .25)
        for c, nm in enumerate(("middle", "side")):
            ax = fig.add_subplot(gs[5, 6 * c:6 * c + 6]); sheets._style(ax)
            n = D.shape[2]
            ax.imshow(np.where(np.abs(D[c]) >= (3 if PC is None else .75), D[c], 0), origin="lower", aspect="auto", cmap=diff_cmap(), vmin=-LIM, vmax=LIM,
                      interpolation="nearest", extent=[1, 1 + n / 16, -.5, len(f) - .5])
            for b in range(1, int(n / 16) + 1):
                ax.axvline(b, color="#fff", lw=.5, alpha=.35)
            _faxis(ax, f); ax.set_xticks(range(1, int(n / 16) + 1)); ax.set_xlabel("bar")
            ax.set_title(f"WHOLE PASSAGE of this file (all instruments in it), {nm}: difference per sixteenth", fontsize=11, loc="left",
                         color=sheets.FG)
    fig.text(.04, 1 - .25 / tot, title, color=sheets.FG, fontsize=18, va="top", parse_math=False)
    late = "not lined up" if res["off"] else "on time" if k == 0 else f"{abs(res['shift_ms']):g} ms {'late' if k < 0 else 'early'} (lined up for the pictures)"
    a, b = np.nanpercentile(res["shift_per_hit_ms"], [10, 90])
    if b - a > 6:
        late += ", but not in every hit: unsure"
    if res["start_differs"]:
        late += ", but its start has another shape"
    fig.text(.04, 1 - .72 / tot, f"{our_name} is {late}. Level {whole:+.1f} dB, on small speakers (200 Hz up) {small:+.1f} dB. "
             f"Mean difference {res['distance']:.1f} dB.", color=OURS, fontsize=13, va="top")
    tx = [f"{i}.  {q['where'].upper()}, {_hz(q['hz'][0])}-{_hz(q['hz'][1])} Hz, {q['ms'][0]} to {q['ms'][1]} ms: {our_name} is "
          f"{abs(q['db']):.0f} dB too {'LOUD' if q['db'] > 0 else 'QUIET'}   (its strongest part lies {abs(min(q['level_db'], 0)):.0f} dB "
          f"under the loudest moment)" for i, q in enumerate(chg, 1)] or ["No other difference of 3 dB or more that counts in the table." if extra else "No difference of 3 dB or more that counts."]
    if res["few"]:
        tx = [f"TOO FEW HITS TO KNOW: {m['hits_used']}, at least {FEW} are needed to tell a difference from chance. The numbers are only shown."]
    if res["off"]:
        tx = [f"NOT LINED UP: {our_name} is more than 30 ms {'late' if res['off'] < 0 else 'early'}, too much to line up. "
              "Move it or correct the times, then draw the sheet again."]
    for who, nm in (("reference", ref_name), ("ours", our_name)):
        q = [v["hit"] for v in silent if v["where"] == who]
        if q:
            tx.append(f"Silent in {nm} only: {len(q)} of {len(times)} hits ({', '.join(q[:8])}{' ...' if len(q) > 8 else ''}).")
    if m["odd_hits"]:
        q = m["odd_hits"]
        tx.append("Single hits unlike the others: " + ", ".join(f"{v['hit']} ({v['db']:+.0f} dB)" for v in q[:8])
                  + (f" and {len(q) - 8} more" if len(q) > 8 else "") + ". Missing, extra or covered? See EVERY HIT.")
    if extra:
        tx.insert(0, extra)
    if ring:
        tx.append(f"Also one tone, {ring['where']}, near {ring['hz']} Hz, {ring['ms'][0]} to {ring['ms'][1]} ms: {our_name} is "
                  f"{abs(ring['db']):.0f} dB too {'LOUD' if ring['db'] > 0 else 'QUIET'}   (arrow in the difference map"
                  + ("; if the PITCH lines differ, it is the falling pitch)" if line is not None and ring["hz"] < 400 else ")"))
    if like is not None and Ck is None:
        tx.append(f"WARNING: the separated copy is not this part (likeness {like:.2f}): it was not used.")
    fig.text(.04, 1 - 1.12 / tot, "\n".join(tx), color="#fff", fontsize=15, va="top", linespacing=1.4)
    fig.savefig(path, dpi=80, facecolor=sheets.BG)
    plt.close(fig)
    return m
