"""Display spectrograms and sheets (review output only)."""

import numpy as np

from zumzum import sheets

SR = 44100


def _tone(hz, dur=1.0, amp=1.0):
    t = np.arange(int(dur * SR)) / SR
    return amp * np.sin(2 * np.pi * hz * t)


def test_pretty_spec_shape_and_tone_peak():
    x = _tone(1000) + 1e-4 * np.random.default_rng(0).standard_normal(SR)
    S, f, t = sheets.pretty_spec(x, SR)
    assert S.shape == (len(f), len(t)) and np.isfinite(S).all()
    assert f[0] == 30 and np.all(np.diff(f) > 0)
    prof = S[:, len(t) // 2]
    assert abs(f[np.argmax(prof)] - 1000) < 30
    assert abs(prof.max()) < 3  # medium-window band: a full-scale sine reads about 0 dBFS


def test_band_weights_sum_to_one():
    w = sheets._band_weights(np.geomspace(20, 20000, 200))
    assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all()
    assert w[0, 0] == 1 and w[-1, 2] == 1


def test_short_window_keeps_a_click_sharp():
    x = 1e-4 * np.random.default_rng(1).standard_normal(SR)
    x[SR // 2] = 1.0
    S, f, t = sheets.pretty_spec(x, SR)
    hi = S[f > 5000].mean(axis=0)
    peak = np.argmax(hi)
    assert abs(t[peak] - 0.5) < 0.01
    assert hi[peak] - hi[np.abs(t - 0.5) > 0.03].max() > 20  # sharp in time, not smeared over 100 ms


def test_resample_coarse_keeps_narrow_peak():
    src = np.arange(1000.0)
    D = np.full((1000, 1), -100.0)
    D[501] = 0.0
    out = sheets._resample(D, src, np.arange(0.0, 1000.0, 50.0))
    assert out.max() > -100 + 10  # a single-bin line is averaged into its cell, not skipped


def test_stereo_and_short_input():
    x = np.stack([_tone(440, 0.05), -_tone(440, 0.05)])  # opposite channels must not cancel
    S, f, t = sheets.pretty_spec(x, SR)
    assert np.isfinite(S).all() and S.max() > -10


def test_levels_bottom_tracks_noise_floor():
    rng = np.random.default_rng(2)
    S = -80 + rng.standard_normal((100, 400))
    S[40:42] = -10
    vmin, vmax = sheets.levels(S, range_db=120)
    assert -12 < vmax < -8
    assert -100 < vmin < -95  # floor (about -81) minus the 18 dB margin, not 120 below the top


def test_sheet_writes_png_without_metadata(tmp_path):
    rng = np.random.default_rng(3)
    before = 0.3 * _tone(220, 2.0) + 0.01 * rng.standard_normal(2 * SR)
    after = 0.3 * _tone(220, 2.0)
    p = tmp_path / "s.png"
    sheets.sheet(p, before, after, SR, "costs $5 and $6 $x^2$", "a_$x$.zz", fmax=8000, zoom=(0.5, 1.5, 0, 1000))
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    # nothing beyond matplotlib's own "Software" entry (no title, program or path in the file)
    assert data.count(b"tEXt") == data.count(b"tEXtSoftware") <= 1
    assert b"iTXt" not in data and b"zTXt" not in data


def _words(monkeypatch):
    """Every text of the figures drawn from now on, collected when they are closed."""
    from matplotlib.text import Text
    got, close = [], sheets.plt.close
    monkeypatch.setattr(sheets.plt, "close", lambda fig: (got.extend(t.get_text() for t in fig.findobj(Text)), close(fig)))
    return got


def test_a_sheet_shows_no_results_and_no_folder(tmp_path, monkeypatch):
    """results of checks are text, in the terminal and in the .json; a picture that is passed on tells nobody's folders"""
    import json
    import shutil
    import sys

    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    sys.path.insert(0, str(sheets.Path(__file__).resolve().parents[1]))
    from tools import convert, fix
    from zumzum.audio import save
    folder = tmp_path / "somebody"
    folder.mkdir()
    save(folder / "in.wav", np.atleast_2d(_tone(440, 2.0, 0.3)), SR)
    (folder / "p.zz").write_text("zumzum 0.1\nsel all = time(t_s: 0..2)\nnode g = gain(db: -6)\nlayer main = g\n"
                                 "check louder_one = drop(at: all, min_db: 3)\ncheck same_one = untouched(at: all)\n")
    got = _words(monkeypatch)
    convert.run(folder / "p.zz", folder / "in.wav", folder / "out.wav", folder / "s.png")
    fix.fix("podcast-apple", folder / "in.wav", folder / "fixed")
    assert (folder / "s.png").exists() and list((folder / "fixed").glob("*_sheet.png"))
    assert "program: p.zz" in got
    for word in ("PASS", "FAIL", "louder_one", "same_one", "somebody", "allowed"):
        assert not [t for t in got if word in t], word
    told = json.loads((folder / "out.json").read_text(encoding="utf-8"))
    assert told["program"] == "p.zz" and [c["pass"] for c in told["checks"]] == [True, False]


def test_wave_envelope_keeps_every_sample():
    """the waveform used every step-th sample of the channel mean: a click or a whole 1 kHz tone could vanish"""
    x = np.zeros((2, 60 * SR)); x[:, 1234567] = 0.9                 # one-sample click in 60 s
    _, lo, hi = sheets.wave_envelope(x, SR, 0, 60)
    assert abs(hi.max() - 0.9) < 1e-9
    sine = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(60 * SR) / SR)  # 441-sample step = exactly 10 periods
    _, lo, hi = sheets.wave_envelope(np.vstack([sine, sine]), SR, 0, 60)
    assert hi.min() > 0.49 and lo.max() < -0.49
    _, lo, hi = sheets.wave_envelope(np.vstack([sine, -sine]), SR, 0, 60)  # side only: the mean would be 0
    assert hi.min() > 0.49
    tw, lo, hi = sheets.wave_envelope(x, SR, 10, 20, n=100)
    assert abs(tw[0] - 10) < 1e-9 and hi.max() == 0                # the click at 28 s is outside 10-20 s


def test_sheet_rows_share_one_time_axis(tmp_path):
    """the colorbars shrank only the spectrograms: an event at 2.0 s sat above 2.08 s in the panels below"""
    x = _tone(440, 3.0, 0.3)
    for zoom in (None, (0.5, 1.5, 0, 1000)):
        lay = sheets.sheet(tmp_path / "s.png", x, x, SR, "t", "p.zz", zoom=zoom)
        by_xlim = {}
        for x0, x1, xl in lay:
            by_xlim.setdefault(tuple(round(v, 6) for v in xl), set()).add((x0, x1))
        assert all(len(v) == 1 for v in by_xlim.values()), by_xlim   # every row of a column: same x extent


def test_level_label_matches_the_levels():
    """a -20 dBFS tone reads about +6 dB at 100 Hz and -6 dB at 5 kHz against 1 kHz: the label must say so"""
    rd = {}
    for hz in (100, 1000, 5000):
        S, f, tt = sheets.pretty_spec(_tone(hz, 2.0, 0.1), SR, fmax=8000)
        rd[hz] = S[:, len(tt) // 2].max()
    assert 4 < rd[100] - rd[1000] < 8 and -8 < rd[5000] - rd[1000] < -4
    assert "+6" in sheets.LEVEL_LABEL and "-6" in sheets.LEVEL_LABEL and "dBFS" not in sheets.LEVEL_LABEL


def test_pretty_panel_keeps_a_shorter_after_in_time():
    """a panel drawn on its own grid puts a click at 9 s at 9 s (the README figures used the before's grid)"""
    import matplotlib.pyplot as plt
    x = np.zeros(18 * SR); x[9 * SR] = 1.0
    S, f, tt = sheets.pretty_spec(x, SR)
    fig, ax = plt.subplots()
    sheets.pretty_panel(ax, S, f, tt, S.max(), "after")
    x0, x1 = ax.images[0].get_extent()[:2]
    col = int(np.argmax(np.nanmax(S, 0)))
    assert abs(x0 + (x1 - x0) * col / (S.shape[1] - 1) - 9.0) < 0.05
    plt.close(fig)
