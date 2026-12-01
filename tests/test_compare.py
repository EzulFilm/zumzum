"""zumzum.compare: every measurement the comparison sheet draws, on signals whose answer is known."""

import numpy as np

from zumzum import compare as C

SR = 44100


def _tone(hz, dur, amp, start=0.0):
    x = np.zeros(int(dur * SR))
    t = np.arange(int((dur - start) * SR)) / SR
    x[int(start * SR):] = amp * np.sin(2 * np.pi * hz * t)
    return x


def test_band_level_of_a_low_sine_is_exact():
    """a -20 dBFS-peak sine at 63 Hz reads 20 log10(0.1 / sqrt 2) = -23.0 dB in its band, far less in the neighbours
    (with 4096-point bins the low bands were 1-2 bins wide and read up to 15 dB wrong)"""
    fb, lt = C.third_octave_db(_tone(63.0, 8.0, 0.1), SR)
    k = int(np.argmin(abs(fb - 63)))
    assert abs(lt[k] + 23.01) < 0.3
    assert lt[k - 1] < lt[k] - 20 and lt[k + 1] < lt[k] - 20


def test_bands_of_white_noise_rise_1_db_per_third_octave():
    """white noise has equal power per Hz, so each 1/3 octave holds 1 dB more than the one below (10 log10 2^(1/3))"""
    x = np.random.default_rng(0).standard_normal(SR * 30) * 0.1
    fb, lt = C.third_octave_db(x, SR)
    ok = (fb >= 31) & (fb <= 16000)
    d = np.diff(lt[ok])
    assert abs(np.median(d) - 1.0) < 0.05 and np.abs(d - 1.0).max() < 0.6


def test_side_re_mid_reads_a_known_width():
    s = np.random.default_rng(1).standard_normal(SR * 10) * 0.1
    m = np.random.default_rng(2).standard_normal(SR * 10) * 0.1
    side = m * 10 ** (-12 / 20)
    x = np.vstack([s + side, s - side])                     # mid = s, side = 12 dB under it
    _, sd = C.side_re_mid_db(x, SR)
    assert np.nanmedian(np.abs(sd[6:] + 12)) < 0.3


def test_level_curve_time_and_centroid():
    """a 1 kHz tone starting at 2.000 s: the level crosses half way at 2.0 s, and the centroid reads 1 kHz"""
    t, lv, cen = C.level_curve(_tone(1000.0, 4.0, 0.5, start=2.0), SR)
    on = t[np.argmax(lv > lv.max() - 6.02)]                  # half the frame inside the tone = -6 dB in power
    assert abs(on - 2.0) < 1024 / SR
    assert abs(lv[-1] - 20 * np.log10(0.5 / np.sqrt(2))) < 0.05
    assert abs(np.median(cen[t > 2.2]) - 1000) < 5


def test_sheet_rows_share_axes(tmp_path):
    a = np.vstack([_tone(220, 3.0, 0.3)] * 2)
    b = np.vstack([_tone(220, 2.5, 0.2)] * 2)
    lay, nums = C.compare_sheet(tmp_path / "c.png", [("ref", a, SR), ("ours", b, SR)], "t")
    time_rows = [r for r in lay if r[0].startswith("spectrogram") or r[0] in ("level", "brightness")]
    assert len(time_rows) == 4
    assert len({(x0, x1) for _, x0, x1, _ in time_rows}) == 1      # one width for every time row
    assert all(abs(xl[1] - 3.0) < 1e-6 for *_, xl in time_rows)    # the longest track sets the axis
    band_rows = [r for r in lay if r[0] in ("ltas", "side")]
    assert len({(x0, x1, xl) for _, x0, x1, xl in band_rows}) == 1
    assert (tmp_path / "c.png").stat().st_size > 10000 and len(nums) == 2
