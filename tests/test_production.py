"""zumzum.production: every measure on signals whose answer is known."""

import numpy as np
import pytest

from zumzum import production as PR

SR = 44100


def _kick_train(dur, times, f=55.0):
    y = np.zeros(int(dur * SR))
    t = np.arange(int(.25 * SR)) / SR
    hit = np.sin(2 * np.pi * f * t) * np.exp(-t / .06)
    for a in times:
        i = int(a * SR)
        y[i:i + len(hit)] += hit[:len(y) - i]
    return y


def test_onsets_find_each_kick():
    times = np.arange(.5, 7.5, .5)
    on = PR.onset_times(_kick_train(8, times), SR)
    assert len(on) == len(times)
    assert np.max(np.abs(on - times)) < .015


def test_kicks_are_told_from_snares_with_low_bleed():
    """kicks on the beat, snares on the off-beats with a 180 Hz body and 80 Hz bleed 14 dB under the kick: only the
    kicks are counted"""
    kt = np.arange(.5, 7.5, 1.0)
    st = kt + .5
    y = _kick_train(8, kt)
    rng = np.random.default_rng(11)
    t = np.arange(int(.2 * SR)) / SR
    from scipy.signal import butter, sosfiltfilt
    body = np.sin(2 * np.pi * 180 * t) * np.exp(-t / .04) * .6
    bleed = np.sin(2 * np.pi * 80 * t) * np.exp(-t / .05) * 10 ** (-14 / 20)
    noise = sosfiltfilt(butter(2, 2000, "highpass", fs=SR, output="sos"), rng.standard_normal(len(t))) * np.exp(-t / .05) * .3
    for a in st:
        i = int(a * SR); y[i:i + len(t)] += (body + bleed + noise)[:len(y) - i]
    r = PR.kick_bass(y, .2 * np.sin(2 * np.pi * 62 * np.arange(len(y)) / SR), SR)
    assert r["kicks"] == len(kt)
    assert np.max(np.abs(r["onsets"] - kt)) < .015


def test_kick_bass_reads_a_known_sidechain_dip():
    """a 62 Hz bass whose gain drops 6 dB for 100 ms at each kick (a sidechain duck) reads ~6 dB; without it ~0"""
    times = np.arange(.5, 7.5, .5)
    kick = _kick_train(8, times)
    t = np.arange(len(kick)) / SR
    g = np.ones_like(t)
    for a in times:
        g[(t >= a) & (t < a + .1)] = 10 ** (-6 / 20)
    g = np.convolve(g, np.ones(int(.005 * SR)) / int(.005 * SR), "same")
    bass = .3 * np.sin(2 * np.pi * 62 * t)
    r = PR.kick_bass(kick, bass * g, SR)
    assert abs(r["duck_db"] - 6.0) < 1.0 and r["kicks"] == len(times)
    r0 = PR.kick_bass(kick, bass, SR)
    assert abs(r0["duck_db"]) < 1.0


def test_masking_margin_is_the_level_difference():
    """a lead noise in 1-2 kHz with another part 6 dB under it in the same band: margin ~ +6, nothing masked;
    with the other 12 dB over it: margin ~ -12, all masked"""
    from scipy.signal import butter, sosfiltfilt
    rng = np.random.default_rng(0)
    sos = butter(6, [1100, 1800], "bandpass", fs=SR, output="sos")
    lead = sosfiltfilt(sos, rng.standard_normal(SR * 4))
    other = sosfiltfilt(sos, rng.standard_normal(SR * 4))
    other *= np.sqrt(np.mean(lead ** 2) / np.mean(other ** 2))
    r = PR.masking(lead, [other * 10 ** (-6 / 20)], SR, 1200, 1700)
    assert abs(r["median_db"] - 6.0) < 1.0 and r["masked"] == 0 and r["on_top"] > .95
    r = PR.masking(lead, [other * 10 ** (12 / 20)], SR, 1200, 1700)
    assert abs(r["median_db"] + 12.0) < 1.0 and r["masked"] > .85   # two independent noises: frames scatter ~1.5 dB


def test_space_tells_dry_from_reverberant_and_reads_rt60():
    """clicks every second: dry reads high clarity; through an exponentially decaying noise tail with RT60 = 1.0 s
    (at -20 dB) clarity drops below 3 dB and the tail reads ~1.0 s"""
    rng = np.random.default_rng(1)
    times = np.arange(.5, 9.5, 1.0)
    y = np.zeros(SR * 10)
    for a in times:
        y[int(a * SR)] = 1.0
    dry = PR.space(y + 1e-6 * rng.standard_normal(len(y)), SR)
    t = np.arange(int(1.5 * SR)) / SR
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / 1.0)        # -60 dB at 1.0 s
    ir[0] = 0.0
    from scipy.signal import fftconvolve
    wet = y + .1 * fftconvolve(y, ir)[:len(y)]
    r = PR.space(wet, SR)
    assert dry["clarity_db"] > 20
    assert r["clarity_db"] < 3 and abs(r["tail_rt60_s"] - 1.0) < .2


def test_density_crest_of_known_waveforms():
    t = np.arange(SR * 2) / SR
    s = np.sin(2 * np.pi * 220 * t)
    assert abs(PR.density(s, SR)["crest_db"] - 3.01) < .05             # a sine: sqrt 2
    sq = np.tanh(6 * s)                                                 # hard saturation: nearly square
    assert PR.density(sq, SR)["crest_db"] < 1.0
    n = np.random.default_rng(2).standard_normal(SR * 2)
    assert 9 < PR.density(n, SR)["crest_db"] < 13                       # Gaussian noise, 2205-sample frames


def test_pan_reads_a_constant_power_position():
    n = np.random.default_rng(3).standard_normal(SR * 3)
    for p in (-1.0, -0.5, 0.0, 0.5, 1.0):
        a = (p + 1) * np.pi / 4
        r = PR.pan(np.vstack([n * np.cos(a), n * np.sin(a)]), SR)
        assert abs(r["position"] - p) < .02
    assert PR.pan(np.vstack([n, n]), SR)["width_db"] < -100                    # mono: no side
    m = np.random.default_rng(4).standard_normal(SR * 3)
    assert abs(PR.pan(np.vstack([n, m]), SR)["width_db"]) < .3                # independent L / R: side = mid


def test_sheet_draws_and_returns_the_measures(tmp_path):
    times = np.arange(.5, 7.5, .5)
    kick = _kick_train(8, times)
    t = np.arange(len(kick)) / SR
    bass = .3 * np.sin(2 * np.pi * 62 * t)
    lead = .1 * np.sin(2 * np.pi * 880 * t)
    parts = dict(drums=np.vstack([kick, kick]), bass=np.vstack([bass, bass]), vocals=np.vstack([lead, .5 * lead]))
    res, lay = PR.production_sheet(tmp_path / "p.png", [("a", parts, SR), ("b", parts, SR)], "t")
    assert (tmp_path / "p.png").stat().st_size > 20000
    assert len(res) == 2 and res[0][1]["kick_bass"]["kicks"] == len(times)
    assert res[0][1]["parts"]["vocals"]["position"] < 0              # louder on the left
    for j in (0, 1):                                                  # both time rows of a column: one time axis
        rows = {r: (x0, x1, xl) for r, jj, x0, x1, xl in lay if jj == j and r in ("kick_bass", "masking")}
        assert rows["kick_bass"] == rows["masking"]


def test_map_grid_places_a_burst_at_its_time_and_band():
    """a 1.1-1.8 kHz noise burst from 2.0 to 3.0 s: on the drawn grid the burst's band reaches -6 dB of its peak at
    2.0 and 3.0 s (half the window inside), and the bands below 700 Hz stay 40+ dB under"""
    rng = np.random.default_rng(8)
    # a steady 1.4 kHz tone (band noise fluctuates frame to frame, which moved the -6 dB points 49-76 ms inward), with
    # 5 ms fades (an abrupt edge is a broadband click: it read -26 dB at 300 Hz)
    y = np.zeros(SR * 5)
    burst = .3 * np.sin(2 * np.pi * 1400 * np.arange(SR) / SR)
    ramp = int(.005 * SR)
    burst[:ramp] *= np.linspace(0, 1, ramp); burst[-ramp:] *= np.linspace(1, 0, ramp)
    y[2 * SR:3 * SR] = burst
    t, te, fc, fe, B = PR.map_grid(y, SR)
    assert abs(t[0]) < 1e-9 and np.allclose(np.diff(te), PR.MAP_HOP_S, atol=1e-4)
    k = int(np.argmin(np.abs(fc - 1400)))
    on = t[B[k] > B[k].max() - 6]
    # the -6 dB points (half the window inside) at 2.0 and 3.0 s, within one 25 ms frame, and symmetric
    assert abs(on[0] - 2.0) <= .025 and abs(on[-1] - 3.0) <= .025
    assert abs((on[0] + on[-1]) / 2 - 2.5) <= .0125
    assert B[fc < 700].max() < B[k].max() - 40
    assert np.all((fe[:-1] < fc) & (fc < fe[1:]))


def test_pileup_grid_reads_plus_3_where_two_equal_parts_meet():
    rng = np.random.default_rng(9)
    a, b = np.zeros(SR * 5), np.zeros(SR * 5)
    a[2 * SR:3 * SR] = _band_noise(rng, 1100, 1800, 1)
    b[2 * SR:3 * SR] = _band_noise(rng, 1100, 1800, 1)
    b *= np.sqrt(np.mean(a ** 2) / np.mean(b ** 2))
    g = PR.pileup(dict(a=a, b=b), SR)["grid"]
    k = int(np.argmin(np.abs(g["f"] - 1400)))
    mid = (g["t"] > 2.2) & (g["t"] < 2.8)
    # per cell, the louder of two fluctuating noises sits above their mean, so "sum minus loudest" reads below the
    # long-term 3.0 dB (tested above): about 2.2 with 75 ms smoothing
    assert 1.8 < np.nanmedian(g["map"][k, mid]) < 3.01
    assert np.all(np.isnan(g["map"][:, g["t"] < 1.8]))                   # silence draws as silence


def test_stems_sheet_rows_share_time_and_frequency_axes(tmp_path):
    rng = np.random.default_rng(10)
    parts = dict(a=rng.standard_normal((2, SR * 4)) * .1, b=rng.standard_normal((2, SR * 4)) * .05)
    lay = PR.stems_sheet(tmp_path / "s.png", parts, SR, "t", dur=4.0)["layout"]
    assert len({(x0, x1) for x0, x1, _, _ in lay}) == 1                  # spectrograms + pile-up: one width
    assert all(abs(xl[0]) < 1e-9 and abs(xl[1] - 4.0) < 1e-9 for _, _, xl, _ in lay)
    assert len({tuple(np.round(yl, 6)) for _, _, _, yl in lay}) == 1     # and one log-frequency range


def _band_noise(rng, lo, hi, s=4):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(6, [lo, hi], "bandpass", fs=SR, output="sos"), rng.standard_normal(SR * s))


def test_pileup_reads_one_owner_and_two_equal_parts():
    """two equal noises in the same band combine +3.0 dB over the loudest; a part alone in its band reads 0"""
    rng = np.random.default_rng(5)
    a, b, low = _band_noise(rng, 1100, 1800), _band_noise(rng, 1100, 1800), _band_noise(rng, 110, 180)
    b *= np.sqrt(np.mean(a ** 2) / np.mean(b ** 2))
    r = PR.pileup(dict(a=a, b=b, low=low), SR)
    k1250 = int(np.argmin(np.abs(r["bands"] - 1250)))
    k125 = int(np.argmin(np.abs(r["bands"] - 125)))
    assert abs(r["long_term_db"][k1250] - 3.01) < .2 and r["sharing"][k1250] == 2
    assert abs(r["long_term_db"][k125]) < .2 and r["sharing"][k125] == 1


def test_room_by_band_reads_a_known_decay_in_every_octave():
    """clicks through a noise tail decaying 60 dB in 0.8 s at all frequencies: each octave 250 Hz - 4 kHz ~0.8 s"""
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(6)
    y = np.zeros(SR * 12)
    for a in np.arange(.5, 11.5, 1.0):
        y[int(a * SR)] = 1.0
    t = np.arange(int(1.2 * SR)) / SR
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / .8)
    rm = PR.room_by_band(fftconvolve(y, ir)[:len(y)], SR)
    for c in (250, 500, 1000, 2000, 4000):
        assert abs(rm[c] - .8) < .15, (c, rm[c])


def test_stems_sheet_draws(tmp_path):
    """two independent noises 6 dB apart: the combination is 0.97 dB over the louder (10 log10(1 + 1/4))"""
    rng = np.random.default_rng(7)
    parts = dict(a=rng.standard_normal((2, SR * 3)) * .1, b=rng.standard_normal((2, SR * 3)) * .05)
    res = PR.stems_sheet(tmp_path / "s.png", parts, SR, "t", dur=3.0)
    assert (tmp_path / "s.png").stat().st_size > 20000
    assert abs(res["long_term_pileup_db"][1000] - 0.97) < .3


def test_clip_cut_inside_a_loud_sound():
    """the clip starts mid-sound, dips and is hit again within 60 ms: the hit's -6 dB point is the first sample, and
    taking the filter delay off it gave a time just under 0 s (space() then crashed on an empty slice)"""
    sr = 44100
    t = np.arange(3 * sr) / sr
    env = np.where(t < .010, 1.0, 0.0) + np.where(t >= .040, np.exp(-np.maximum(t - .040, 0) / .08), 0.0)
    x = env * np.sin(2 * np.pi * 2000 * t)
    on = PR.onset_times(x, sr, 60.0, 12000.0, rise_db=10.0)
    assert len(on) and on.min() >= 0
    PR.space(x, sr)


def test_many_parts_and_parts_of_unequal_length_are_drawn(tmp_path):
    rng = np.random.default_rng(12)
    parts = {k: rng.standard_normal((2, SR * 3 - 4000 * i)) * .1 for i, k in enumerate(("drums", "bass", "vocals", "a", "b", "c", "d"))}
    res, _ = PR.production_sheet(tmp_path / "p.png", [("x", parts, SR)], "t")
    assert len(res[0][1]["parts"]) == 7 and res[0][1]["masking"]["median_db"] is not None
    PR.stems_sheet(tmp_path / "s.png", {k: parts[k] for k in ("drums", "bass")}, SR, "t", dur=3.0)


def test_a_silent_lead_is_blank_and_not_covered(tmp_path):
    r = np.random.default_rng(2)
    n = 4 * 44100
    parts = {"vocals": np.zeros((2, n)), "drums": r.normal(0, .1, (2, n)), "bass": r.normal(0, .05, (2, n))}
    out, _ = PR.production_sheet(str(tmp_path / "p.png"), [("a", parts, 44100)], "t")
    assert out[0][1]["masking"] == dict(on_top=None, masked=None, median_db=None)
    assert np.isnan(PR.masking(parts["vocals"], [parts["drums"]], 44100)["grid"]["map"]).all()


@pytest.mark.parametrize("t0", [-1.0, 5.0, 100.0])
def test_a_piece_outside_the_parts_is_refused(tmp_path, t0):
    a = np.random.default_rng(0).normal(0, .1, (2, 4 * 22050))
    with pytest.raises(ValueError, match="does not lie inside every part"):
        PR.stems_sheet(str(tmp_path / "s.png"), {"a": a, "b": a}, 22050, "t", t0=t0)
