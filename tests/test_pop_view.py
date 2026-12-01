"""tools/pop_view.py: the parts that carry meaning are checked on signals whose answer is known."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pop_view as PV  # noqa: E402

SR = PV.SR


def tone(hz, s, amp=.3):
    t = np.arange(int(s * SR)) / SR
    return amp * np.sin(2 * np.pi * hz * t)


def test_yin_reads_a_sung_pitch():
    t, midi, _ = PV.yin_pitch(tone(220.0, 1.0))        # A3 = MIDI 57
    assert abs(np.nanmedian(midi) - 57) < .1


def test_bands_colour_lows_and_highs_apart():
    lo = np.vstack([tone(80, 1), tone(80, 1)])
    hi = np.vstack([tone(5000, 1), tone(5000, 1)])
    e_lo, e_hi = PV.band_envelopes(lo, 50), PV.band_envelopes(hi, 50)
    assert e_lo[0].mean() > 10 * e_lo[2].mean()        # red dominates a bass tone
    assert e_hi[2].mean() > 10 * e_hi[0].mean()        # blue dominates a high tone


def test_novelty_peaks_at_a_section_change():
    rng = np.random.default_rng(0)
    a = 0.2 * rng.standard_normal(int(10 * SR))         # 10 s of noise, then 10 s of a chord
    b = tone(262, 10) + tone(330, 10) + tone(392, 10)
    y = np.vstack([np.r_[a, b], np.r_[a, b]])
    S, nov = PV.ssm_novelty(PV.frames_features(y))
    assert abs(np.argmax(nov) * .5 - 10.0) <= 1.0


def test_view_writes_a_sheet(tmp_path):
    y = np.vstack([np.r_[tone(110, 4), tone(440, 4)]] * 2).T
    f = tmp_path / "a.wav"; sf.write(f, y, SR)
    stems = tmp_path / "stems"; stems.mkdir()
    sf.write(stems / "vocals.wav", tone(220, 8), SR); sf.write(stems / "bass.wav", tone(55, 8), SR)
    out = tmp_path / "v.png"
    res = PV.view(out, [("a", f, stems), ("b", f, None)])
    assert out.exists() and len(res) == 2 and all("repeat" in r for r in res)


def test_short_stem_keeps_its_time():
    """a 5 s stem sounding at 1-2 s, in a 10 s mix, must light pixels 1-2 s of the lane (was stretched to 2-4 s)"""
    st = np.zeros((2, 5 * SR)); st[:, SR:2 * SR] = tone(440, 1)
    env = PV.band_envelopes(PV.fit(st, 10 * SR), 100)       # 0.1 s per pixel
    on = np.flatnonzero(env.max(0) > .5 * env.max())
    assert on[0] in (9, 10) and on[-1] in (19, 20)


def test_yin_finds_no_pitch_in_silence_or_noise():
    """the textbook CMNDF: silence and quiet noise have no pitch (the old d(0) = 1 read MIDI ~82 on both)"""
    _, m0, _ = PV.yin_pitch(np.zeros(SR))
    assert np.isnan(m0).all()
    _, mn, _ = PV.yin_pitch(np.random.default_rng(0).normal(0, 10 ** (-70 / 20), SR))
    assert np.isnan(mn).mean() > .9


def test_yin_reads_quiet_voice():
    for db in (-20, -60):                                   # the old code was 100 % wrong at -60 dBFS
        _, m, _ = PV.yin_pitch(tone(220.0, 1.0, 10 ** (db / 20) * np.sqrt(2)))
        assert abs(np.nanmedian(m) - 57) < .1


def test_loudness_is_read_at_full_band(tmp_path):
    """white noise set to -23 LUFS at 48 kHz reads -23 (was -26.8 after resampling to 22.05 kHz)"""
    from zumzum import loudness as LD
    x = np.random.default_rng(1).normal(0, .05, (48000 * 4, 2))
    g = 10 ** ((-23 - LD.integrated(x.T, 48000)) / 20)
    sf.write(tmp_path / "w.wav", x * g, 48000, subtype="FLOAT")
    assert abs(PV.native_lufs(tmp_path / "w.wav") + 23) < .05


def test_novelty_is_drawn_at_the_boundary():
    """an A-B-A input changing at 10 s and 20 s: the curve's peaks are drawn at 10.0 and 20.0 s (were 10.25, 20.25)"""
    a, b = np.vstack([tone(220, 10)] * 2), np.vstack([tone(3000, 10)] * 2)
    _, nov = PV.ssm_novelty(PV.frames_features(np.hstack([a, b, a])))
    tt = PV.novelty_times(len(nov))
    pk = sorted(tt[np.argsort(nov)[-2:]])
    assert abs(pk[0] - 10) < .51 and abs(pk[1] - 20) < .51
