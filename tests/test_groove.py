"""zumzum.groove: every measure on signals whose answer is known."""

import numpy as np
import pytest

from zumzum import groove as G

SR = 44100
BPM = 120.0  # a beat is 0.5 s, a sixteenth 0.125 s, a bar 2 s


def _ticks(bars, levels, tail=.012, seed=0, floor=0.0):
    """One noise tick per sixteenth, its gain taken from `levels` (16 long); optional steady noise underneath."""
    r = np.random.default_rng(seed)
    y = r.standard_normal(int(bars * 2 * SR)) * floor
    n = int(.1 * SR)
    for i in range(bars * 16):
        a = int(i * .125 * SR)
        y[a:a + n] += (r.standard_normal(n) * np.exp(-np.arange(n) / SR / tail) * levels[i % 16])[:len(y) - a]
    return y


def test_steps_read_the_accents():
    lv = np.full(16, .05); lv[::4] = .5
    L, R = G.steps(_ticks(3, lv), SR, BPM, 3000, 12000)
    assert L.shape == (3, 16)
    m = np.median(L, 0)
    assert abs((m[::4].mean() - np.delete(m, np.s_[::4]).mean()) - 20) < 2
    assert np.isnan(R[0, 0])  # nothing is known before the clip
    assert (R.ravel()[1:] > 9).all()


def test_steps_of_silence_and_of_a_steady_sound_have_no_attacks():
    assert G.steps(np.zeros(4 * SR), SR, BPM, 300, 3000)[1].ravel()[1:].max() == 0
    t = np.arange(4 * SR) / SR
    assert G.steps(np.sin(2 * np.pi * 1000 * t), SR, BPM, 300, 3000)[1][1].max() < 1


def test_fold_finds_the_floor_between_hits():
    lv = np.zeros(16); lv[::4] = .5
    dry, wet = _ticks(8, lv), _ticks(8, lv, floor=.02)
    d, w = (-G.fold(y, SR, BPM, 3000, 12000)[2].min() for y in (dry, wet))
    assert d > 60 and 15 < w < 35


def test_width_map_centre_side_and_known_ratio():
    r = np.random.default_rng(1); a, b = r.standard_normal((2, 2 * SR))
    assert np.nanmax(G.width_map(np.array([a, a]), SR)[2]) == -60
    assert np.nanmin(G.width_map(np.array([a, -a]), SR)[2]) == 60
    m, s = a, b * 10 ** (-6 / 20)
    assert abs(np.nanmedian(G.width_map(np.array([m + s, m - s]), SR)[2]) + 6) < 1


def test_colour_and_lead_over_read_known_levels():
    t = np.arange(2 * SR) / SR
    y = np.sin(2 * np.pi * 100 * t) + .1 * np.sin(2 * np.pi * 700 * t)
    assert abs(np.nanmedian(G.colour(y, SR)[1]) + 20) < .5
    a, b = np.sin(2 * np.pi * 1000 * t), .5 * np.sin(2 * np.pi * 1500 * t)
    assert abs(np.nanmedian(G.lead_over(a, [b], SR)[1]) - 6.02) < .3


def test_texture_tells_noise_from_pitch():
    t = np.arange(2 * SR) / SR
    tone = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 25))
    noise = np.random.default_rng(2).standard_normal(2 * SR)
    a, b = (np.nanmedian(G.texture(y, SR)[1]) for y in (tone, noise))
    assert b > -4 and a < b - 15


def test_fill_map_shows_a_filled_and_an_empty_bar():
    lv = np.zeros(16); lv[::4] = .5
    dry, wet = (G.fill_map(_ticks(6, lv, floor=q), SR, BPM)[2][-6:].min() for q in (0, .05))
    assert dry < -40 and wet > -30


def test_tone_map_strongest_band_is_zero_and_places_a_partial():
    t = np.arange(SR) / SR
    f, _, T = G.tone_map(np.sin(2 * np.pi * 500 * t) + .1 * np.sin(2 * np.pi * 2000 * t), SR)
    assert abs(np.nanmax(T)) < 1e-9
    assert abs(np.nanmedian(T[np.argmin(np.abs(f - 2000))]) + 20) < 1


def test_bar_likeness_finds_the_loop_and_not_the_replayed_bar():
    lv = np.full(16, .3)
    a, b, c = (_ticks(1, lv, tail=.04, seed=s) for s in (1, 2, 3))
    y = np.r_[a, b, a, c] + np.random.default_rng(9).standard_normal(8 * SR) * .003
    R = G.bar_likeness(y, SR, BPM)
    assert R[0, 2] > .8
    assert max(R[0, 1], R[0, 3], R[1, 2], R[1, 3], R[2, 3]) < .3


def _held(freqs, seed):
    """Four bars of held notes, new phases in every bar: nothing is played twice."""
    r, t = np.random.default_rng(seed), np.arange(2 * SR) / SR
    return np.concatenate([sum(np.sin(2 * np.pi * f * t + r.uniform(0, 6.3)) for f in freqs) for _ in range(4)]) * .1


def test_held_notes_and_silence_are_not_called_a_loop(tmp_path):
    for fs in ([330], [330, 415.3, 494], [330, 415.3, 494, 660, 830.6, 988], [220 * h for h in range(1, 12)]):
        R = G.bar_likeness(_held(fs, len(fs)), SR, BPM)
        assert not (R[np.triu_indices(4, 1)] >= .6).any(), (fs, R)
    assert np.isnan(G.bar_likeness(np.zeros((2, 8 * SR)), SR, BPM)).all()
    o = G.groove_sheet(str(tmp_path / "g.png"), [("A", dict(mix=np.array([_held([330, 494], 1)] * 2)), SR)], "t", BPM)
    assert o[0]["looped_bars"] == [] and o[0]["unclear_pairs"] == 6


def test_a_loop_is_found_with_rests_in_it_and_under_a_held_note():
    lv = np.zeros(16); lv[[0, 6]] = .5                                    # two hits per bar, the rest is silence
    a = _ticks(1, lv, tail=.03, seed=4)
    R = G.bar_likeness(np.r_[a, _ticks(1, lv, tail=.03, seed=5), a, _ticks(1, lv, tail=.03, seed=6)], SR, BPM)
    assert R[0, 2] > .9 and max(R[0, 1], R[0, 3], R[1, 2]) < .6            # .6 is the sheet's limit for a loop
    b = _ticks(1, np.full(16, .3), tail=.04, seed=7)
    R = G.bar_likeness(np.r_[b, b, b, b] + _held([330], 2) * .3, SR, BPM)
    assert np.nanmin(R) > .6


def test_sheet_is_drawn_and_reports_its_numbers(tmp_path):
    lv = np.zeros(16); lv[::4] = .5
    y = np.array([_ticks(4, lv, seed=1), _ticks(4, lv, seed=2)])
    t = np.arange(y.shape[1]) / SR
    lead = np.array([np.sin(2 * np.pi * 300 * t)] * 2) * .2
    p = tmp_path / "g.png"
    o = G.groove_sheet(str(p), [("A", dict(mix=y + lead, lead=lead, rest=y), SR), ("B", dict(mix=y, lead=lead, rest=y), SR)],
                       "t", BPM, section=(2, 4))
    assert p.stat().st_size > 20000 and len(o) == 2
    assert o[0]["lead_width_db"] == -60 or np.isnan(o[0]["lead_width_db"])
    G.groove_sheet(str(p), [("A", dict(mix=y), SR)], "mix only", BPM)


def test_bars_outside_the_clip_are_refused(tmp_path):
    y = _ticks(2, np.full(16, .3))
    for kw in (dict(t0=-.05), dict(section=(1, 3)), dict(section=(0, 1)), dict(t0=3.0)):
        with pytest.raises(ValueError, match="inside the clip"):
            G.groove_sheet(str(tmp_path / "g.png"), [("A", dict(mix=y), SR)], "t", BPM, **kw)


def test_a_silent_lead_is_said_and_not_measured(tmp_path):
    y = np.array([_ticks(4, np.full(16, .3), seed=1)] * 2); z = np.zeros_like(y); p = tmp_path / "g.png"
    o = G.groove_sheet(str(p), [("A", dict(mix=y, lead=z, rest=y), SR), ("B", dict(mix=y, lead=y, rest=y), SR)], "t", BPM)
    assert [o[0][k] for k in ("lead_top_db", "lead_width_db", "lead_noise_db", "lead_over_rest_db")] == [None] * 4
    assert abs(o[1]["lead_over_rest_db"]) < .1 and p.stat().st_size > 10000
    G.groove_sheet(str(p), [("B", dict(mix=y, lead=y), SR), ("A", dict(mix=y, lead=z), SR)], "t", BPM)      # silent in the last column
