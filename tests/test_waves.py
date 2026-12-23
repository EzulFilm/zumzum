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
    np.testing.assert_allclose(W.level_gaps(m)[0], -6.02, atol=.02)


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
    assert W.level_gaps(m)[1, 3] < -15


def test_one_wrong_hit_is_seen_alone():
    b = track()
    k = int((TIMES[3] - .02) * SR)
    b[k:k + int(.35 * SR)] *= -1
    like = W.measure(track(), b, SR, TIMES)["likeness"][:, 0]
    assert like[3] < -.9 and np.delete(like, 3).min() > .99


def test_silence_and_mistakes():
    m = W.measure(track(), np.zeros(int(3.3 * SR)), SR, TIMES)
    assert np.isnan(m["likeness"]).all() and np.isnan(m["shift_ms"]).all()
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
