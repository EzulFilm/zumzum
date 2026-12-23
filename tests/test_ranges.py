"""Range sheets on signals with known answers."""
import numpy as np
import pytest
from scipy import signal

from zumzum import ranges as R

SR = 44100
RNG = np.random.default_rng(3)


def noise(s, level=.1):
    return RNG.normal(0, level, (2, int(s * SR)))


def test_tone_adds_up_to_the_whole_and_a_louder_range_reads_louder():
    x = noise(8)
    sos = signal.butter(4, (1400, 4400), "bandpass", fs=SR, output="sos")
    a, b = R.measure(x, SR), R.measure(x + signal.sosfiltfilt(sos, x), SR)          # that range 6 dB up
    i = int(np.argmin(abs(R.THIRDS_HZ - 2520)))
    j = int(np.argmin(abs(R.THIRDS_HZ - 397)))
    gap = lambda m: m["tone_db"][i] - m["tone_db"][j]
    assert abs(gap(b) - gap(a) - 6) < .5
    assert abs(10 * np.log10(sum(10 ** (v / 10) for v in a["tone_db"]))) < .01


def test_width_of_mono_unrelated_and_known_sides():
    m = noise(4)[0]
    assert max(R.measure(np.array([m, m]), SR)["width_db"]) <= -59
    assert abs(np.median(R.measure(noise(4), SR)["width_db"])) < 1                  # two unrelated sides
    s = noise(4)[0] * .1
    assert abs(np.median(R.measure(np.array([m + s, m - s]), SR)["width_db"]) + 20) < 1


def test_sections_of_a_song_with_a_known_step():
    x = noise(60)
    x[:, :30 * SR] *= 10 ** (-6 / 20)
    assert abs(R.measure(x, SR)["sections_lu"] - 6) < .3
    assert R.measure(noise(10), SR)["sections_lu"] is None                         # too short to have sections


def test_a_range_needs_enough_records_and_names_what_is_outside(tmp_path):
    many = [R.measure(noise(3) * g, SR) for g in np.linspace(.5, 1.5, 24)]
    with pytest.raises(ValueError, match="too few"):
        R.spread(many[:19])
    sp = R.spread(many)
    odd = dict(many[0], tone_db=list(many[0]["tone_db"]))
    odd["tone_db"][12] = sp["tone_db"][4][12] + 5
    hz = float(R.THIRDS_HZ[12])
    assert (hz, 5.0) in R.outside(odd, sp, "tone_db")
    rep = R.range_sheet(str(tmp_path / "r.png"), [("odd", odd)], sp, "test")
    assert (hz, 5.0) in rep["odd"]["tone_db"] and (tmp_path / "r.png").stat().st_size > 20000
    with pytest.raises(ValueError, match="fit on a sheet"):
        R.range_sheet(str(tmp_path / "n.png"), [], sp, "test")


def test_a_spread_says_how_many_values_of_its_own_records_lie_outside(tmp_path):
    many = [R.measure(noise(3), SR) for _ in range(40)]
    sp = R.spread(many)
    total = 2 * len(R.THIRDS_HZ)
    mean = np.mean([R.count_outside(m, sp) for m in many])
    assert .06 * total < mean < .14 * total                                        # one in ten, by construction
    assert sp["outside"][0] <= sp["outside"][2] <= sp["outside"][4]
    assert set(sp) == {"n", "tone_db", "width_db", "sections_lu", "outside"}     # nothing of a single record
    rep = R.range_sheet(str(tmp_path / "r.png"), [("a $x$ b", many[0])], sp, "$y$")
    assert rep["a $x$ b"]["outside"] == R.count_outside(many[0], sp)


@pytest.mark.parametrize("n", [20, 50])
def test_the_usual_count_is_true_for_a_record_that_was_not_in_the_range(n):
    r = np.random.default_rng(n)

    def record():                                                                  # bands that move together, as in songs
        return dict(sections_lu=None, **{k: (np.cumsum(r.normal(0, 1, len(h))) * .8 + r.normal(0, 2) + r.normal(0, 1, len(h))).tolist() for k, h in R.BANDED})
    said, new, over = [], [], []
    for _ in range(30):
        sp = R.spread([record() for _ in range(n)])
        c = [R.count_outside(record(), sp) for _ in range(20)]
        said.append(sp["outside"][2]); new += c; over += [v > sp["outside"][4] for v in c]
    assert abs(np.mean(said) - np.median(new)) < 1.5 and np.mean(over) < .11, (np.mean(said), np.median(new), np.mean(over))


def test_what_cannot_be_measured_is_refused(tmp_path):
    x = noise(3)
    for y, sr in ((x[:, :SR], SR), (x, 22050)):
        with pytest.raises(ValueError, match="needs at least"):
            R.measure(y, sr)
    x[0, 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        R.measure(x, SR)
    m = R.measure(noise(3), SR)
    sp = R.spread([R.measure(noise(2), SR) for _ in range(20)])
    with pytest.raises(ValueError, match="same name"):
        R.range_sheet(str(tmp_path / "n.png"), [("a", m), ("a", m)], sp, "test")


def test_whole_songs_get_their_own_row(tmp_path):
    from PIL import Image
    r = np.random.default_rng(4)
    many = [dict(R.measure(noise(2), SR), sections_lu=float(v)) for v in r.uniform(2, 9, 20)]
    sp = R.spread(many)
    assert R.range_sheet(str(tmp_path / "a.png"), [("song", many[0])], sp, "t")["song"]["sections_lu"] == round(many[0]["sections_lu"], 1)
    assert "sections_lu" not in R.range_sheet(str(tmp_path / "b.png"), [("clip", dict(many[0], sections_lu=None))], sp, "t")["clip"]
    for n in "ab":                                                                 # no text runs off the page
        px = np.asarray(Image.open(tmp_path / f"{n}.png").convert("L"), float)
        assert px[:, -12:].max() - px[:, -12:].min() < 8
