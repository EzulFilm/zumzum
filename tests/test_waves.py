"""Wave sheets on hits with known answers. No recordings."""
import numpy as np
import pytest

from zumzum import waves as W

SR = 16000
TIMES = .1 + .5 * np.arange(6)


def track(late_ms=0.0, sign=1.0, tone_db=None, gain=1.0):
    x, t = np.zeros(int(3.3 * SR)), np.arange(int(.3 * SR)) / SR
    for t0 in TIMES:
        u = np.arange(len(x)) / SR - t0 - late_ms / 1000
        on = (u > 0) & (u < .3)
        x[on] += gain * sign * .5 * np.sin(2 * np.pi * 60 * u[on]) * np.exp(-u[on] / .08)
        if tone_db is not None:
            on = (u > .03) & (u < .16)
            x[on] += .5 * 10 ** (tone_db / 20) * np.sin(2 * np.pi * 250 * u[on]) * np.sin(np.pi * (u[on] - .03) / .13)
    return x


def test_same_sound_is_alike_and_in_time_at_any_level():
    m = W.measure(track(), track(gain=.5), SR, TIMES)
    assert m["likeness"][:, 0].min() > .999 and abs(m["shift_ms"][:, 0]).max() == 0
    np.testing.assert_allclose(W.level_gaps(m)[0][0], -6.02, atol=.02)


@pytest.mark.parametrize("ms", [1.5, -2.0])
def test_late_and_early_are_read_with_their_sign_and_audio_is_untouched(ms):
    a, b = track(), track(late_ms=ms)
    a0, b0 = a.copy(), b.copy()
    m = W.measure(a, b, SR, TIMES)
    np.testing.assert_allclose(m["shift_ms"][:, 0], ms, atol=.15)
    assert m["likeness"][:, 0].max() < .95 and m["best"][:, 0].min() > .98
    assert np.array_equal(a, a0) and np.array_equal(b, b0)


def test_turned_over_wave_reads_minus_one_and_no_time_difference_is_named():
    m = W.measure(track(), track(sign=-1), SR, TIMES)
    assert m["likeness"][:, 0].max() < -.99 and np.isnan(m["shift_ms"][:, 0]).all()


def test_a_quiet_tone_that_is_missing_shows_in_the_levels_not_in_the_likeness():
    m = W.measure(track(tone_db=-35), track(), SR, TIMES, bands=((35, 650), (180, 350)))
    assert m["likeness"][:, 0].min() > .995
    assert W.level_gaps(m)[0][1, 3] < -15 and W.level_gaps(m)[1][1, 3] < 1


def test_one_wrong_hit_is_seen_alone():
    b = track()
    k = int((TIMES[3] - .02) * SR)
    b[k:k + int(.35 * SR)] *= -1
    like = W.measure(track(), b, SR, TIMES)["likeness"][:, 0]
    assert like[3] < -.9 and np.delete(like, 3).min() > .99


def test_silence_and_mistakes():
    m = W.measure(track(), np.zeros(int(3.3 * SR)), SR, TIMES)
    assert np.isnan(m["likeness"]).all() and np.isnan(m["shift_ms"]).all()
    assert [v["where"] for v in m["missing"]] == ["ours"] * 6
    W.draw(m)
    for bad in ([-.1], [3.25], [], [np.nan]):
        with pytest.raises(ValueError):
            W.measure(track(), track(), SR, bad)
    with pytest.raises(ValueError):
        W.measure(track(), track(), SR, TIMES, bands=((90, 35),))


def test_sheet_is_drawn_without_a_number_for_the_whole(tmp_path):
    m = W.measure(np.stack([track()] * 2), track(1.5), SR, TIMES)
    fig = W.draw(m, tmp_path / "w.png")
    assert (tmp_path / "w.png").stat().st_size > 10000
    said = " ".join(t.get_text() for a in fig.axes for t in [a.title, a.get_title and a._right_title])
    assert "1.5 ms late" in said
    assert not {"score", "overall", "distance", "own"} & set(m)
    with pytest.raises(ValueError):
        W.draw(m, labels=["one"])


def test_the_limit_of_the_search_is_said_instead_of_never(tmp_path):
    m = W.measure(track(), track(late_ms=7), SR, TIMES)
    assert np.isnan(m["shift_ms"][:, 0]).all() and m["reach_ms"][0] == pytest.approx(4, abs=.1) and m["reach_ms"][3] < .8
    assert "not alike within ±4.0 ms" in [a.get_title("right") for a in W.draw(m).axes]


def test_unrelated_noise_stays_in_the_shaded_zone():
    r = np.random.default_rng(3)
    t = .1 + .3 * np.arange(60)
    m = W.measure(r.standard_normal(19 * SR), r.standard_normal(19 * SR), SR, t)
    inside = (abs(m["likeness"]) < m["noise"]).mean(0)
    assert inside.min() > .88 and np.isnan(m["shift_ms"]).mean() > .95


def test_a_level_difference_counts_only_when_the_hits_agree():
    r = np.random.default_rng(5)
    few = W.level_gaps(W.measure(track(), track(gain=.3), SR, TIMES[:3]))
    assert few[0][0, 1] == pytest.approx(-10.5, abs=.1) and np.isinf(few[1][0, 1])
    b = track()
    for k, g in zip(TIMES, 10 ** (np.array([-9, 7, -8, 9, -7, -9]) / 20)):
        b[int((k - .02) * SR):int((k + .4) * SR)] *= g
    gap, luck = W.level_gaps(W.measure(track(), b, SR, TIMES))
    assert abs(gap[0, 1]) > 6 and luck[0, 1] > abs(gap[0, 1])


def test_hits_that_only_one_plays_are_named_and_left_out():
    b = track(gain=.5)
    for k in TIMES[::2]:
        b[int((k - .02) * SR):int((k + .4) * SR)] = 0
    m = W.measure(track(), b, SR, TIMES)
    assert m["missing"] == [dict(hit=i, where="ours") for i in (0, 2, 4)] and np.isnan(m["likeness"][::2]).all()
    np.testing.assert_allclose(W.level_gaps(m)[0][0], -6.02, atol=.02)
    assert any("Silent in copy only: 1.1, 1.3, 1.5" in t.get_text() for t in W.draw(m, names=("a", "copy"), labels=[f"1.{i}" for i in range(1, 7)]).texts)


def test_a_band_that_is_too_quiet_says_nothing():
    m = W.measure(track(), track(), SR, TIMES, bands=((35, 90), (3000, 5000)))
    r = np.random.default_rng(1).standard_normal(int(3.3 * SR)) * 1e-6
    m = W.measure(track() + r, track() + r[::-1], SR, TIMES, bands=((35, 90), (3000, 5000)))
    assert np.isnan(m["likeness"][:, 1]).all() and np.isnan(W.level_gaps(m)[0][1]).all()


def test_dollar_signs_and_empty_spans(tmp_path):
    m = W.measure(track(), track(), SR, TIMES)
    W.draw(m, tmp_path / "d.png", title="$5 and $x_{", names=("$a", "b$_"), labels=["$" + str(i) for i in range(6)])
    for bad in (((20, 20),), ((30, 20),), ((-5, 5),), ()):
        with pytest.raises(ValueError):
            W.measure(track(), track(), SR, TIMES, spans_ms=bad)


def moved(ms):
    """A track whose hits come late by `ms`, one number for each."""
    x, u0 = np.zeros(int(3.3 * SR)), np.arange(int(3.3 * SR)) / SR
    for t0, d in zip(TIMES, ms):
        u = u0 - t0 - d / 1000
        on = (u > 0) & (u < .3)
        x[on] += .5 * np.sin(2 * np.pi * 60 * u[on]) * np.exp(-u[on] / .08)
    return x


@pytest.mark.parametrize("ms, words", [
    ([3, -3, 3, -3, 3, -3], "not sure"),
    ([3, -3, 0, 3, -3, 0], "not sure"),
    ([2.1, -2.7, .9, -.5, -1.8, 1.4], "not sure"),
    ([8, 8, 8, 1, 1, 1], "not sure"),
    ([8, 8, 8, 8, 1, 1], "not alike within ±4.0 ms"),
    ([0, 0, 0, 0, 0, 3], "in time"),
    ([1.5, 1.5, 1.4, 1.6, 1.5, 1.5], "ours 1.5 ms late"),
    ([-1, -1.2, -.9, -1, -1.1, 3], "ours 1.0 ms early"),
])
def test_early_and_late_are_said_only_when_the_hits_say_so(ms, words):
    assert W.time_gap(W.measure(track(), moved(ms), SR, TIMES), 0) == (words, words != "not sure")


def test_a_few_hits_are_listed_and_not_sure():
    m = W.measure(track(), moved([1.5, -2, 9, 0, 0, 0]), SR, TIMES[:3])
    assert W.time_gap(m, 0) == ("1.5 ms late, 2.0 ms early, not alike", False)
    assert W.time_gap(W.measure(track(), track(1.5), SR, TIMES[:1]), 0) == ("1.5 ms late", False)
    W.draw(m)


@pytest.mark.parametrize("a, b", [(0, 0), (1e-10, 1e-9), (0, 1e-6)])
def test_two_silent_recordings_say_nothing(a, b):
    r = np.random.default_rng(2).standard_normal((2, int(3.3 * SR)))
    m = W.measure(a * r[0], b * r[1], SR, TIMES)
    assert np.isnan(m["likeness"]).all() and np.isnan(W.level_gaps(m)[0]).all() and not m["missing"]
    fig = W.draw(m)
    assert "too quiet to compare" in [x.get_title("right") for x in fig.axes]
    assert any("120 of 120 spans are more than 90 dB under full scale" in t.get_text() for t in fig.texts)


def test_background_noise_far_under_the_hits_gives_no_level():
    r = np.random.default_rng(4).standard_normal((2, int(3.3 * SR)))
    m = W.measure(track() + 1e-3 * r[0], track() + 6e-3 * r[1], SR, TIMES)
    assert np.isnan(W.level_gaps(m)[0][3, 1:]).all()                      # the knock of the kick itself is in the first


@pytest.mark.parametrize("wrong", [dict(length_ms=0), dict(length_ms=-5), dict(length_ms=np.inf), dict(max_shift_ms=-1),
                                   dict(max_shift_ms=0), dict(max_shift_ms=np.nan), dict(bands=()), dict(spans_ms=((0, np.inf),)),
                                   dict(floor_db=3), dict(floor_db=0), dict(floor_db=np.nan), dict(floor_db=-200)])
def test_wrong_settings_are_named(wrong):
    with pytest.raises(ValueError):
        W.measure(track(), track(), SR, TIMES, **wrong)


def test_the_floor_is_a_setting_and_the_sheet_says_what_is_left_out():
    a, b = track(tone_db=-52), track()
    m, low = W.measure(a, b, SR, TIMES), W.measure(a, b, SR, TIMES, floor_db=-65)
    assert np.isnan(W.level_gaps(m)[0][2, 3]) and W.level_gaps(low)[0][2, 3] < -10
    left = np.isnan(W.level_gaps(m)[0]).sum() * len(TIMES)
    assert left and any(f"{left} of 120 spans are more than 45 dB under" in t.get_text() for t in W.draw(m).texts)
    assert any("more than 65 dB under" in t.get_text() for t in W.draw(low).texts)
    assert not any("not compared" in t.get_text() for t in W.draw(W.measure(a, b, SR, TIMES, bands=((35, 90),))).texts)
