import numpy as np
import pytest
from scipy import signal

from zumzum import groove as G
from zumzum import match as M
from zumzum import production as P
from zumzum import windows as W

SR = 22050


def _hits(n=8, f=200.0, amp=.5, late=0.0, tail=.03, gap=.5, seed=0, extra=None):
    x = np.zeros(int((n * gap + .5) * SR))
    t = np.arange(int(.3 * SR)) / SR
    for k in range(n):
        y = amp * np.sin(2 * np.pi * f * t) * np.exp(-t / tail)
        if extra:
            y = y + extra(t)
        i = int((.2 + k * gap + late) * SR)
        x[i:i + len(y)] += y
    return x + np.random.default_rng(seed).standard_normal(len(x)) * 1e-5, [.2 + k * gap for k in range(n)]


def _cmp(a, b, times, **kw):
    f, A = M.gram(a, SR, fmin=60, fmax=8000)
    _, B = M.gram(b, SR, fmin=60, fmax=8000)
    R, O = (M.stack(P, f, times, .03, .2) for P in (A, B))
    return f, M.compare_hits(R, O, **kw)


def test_gram_reads_a_sine_at_its_band_and_level():
    t = np.arange(SR) / SR
    f, P = M.gram(np.sin(2 * np.pi * 480 * t), SR, fmin=60, fmax=8000)
    e = 10 * np.log10(P[0][:, 400:600].mean(1) + 1e-14)
    assert abs(f[e.argmax()] - 480) < 1 and abs(e.max() + 3) < .3


def test_same_sound_has_no_difference_and_a_small_distance():
    a, t = _hits(seed=1); b, _ = _hits(seed=2)
    f, r = _cmp(a, b, t)
    assert r["distance"] < .5 and not r["counts"].any() and r["shift_ms"] == 0


def test_a_late_copy_is_found_and_taken_out():
    a, t = _hits(seed=1); b, _ = _hits(seed=2, late=.008)
    _, r = _cmp(a, b, t)
    assert abs(r["shift_ms"] + 8) <= 1 and r["distance"] < 1


def test_a_missing_layer_is_listed_with_its_place():
    def layer(t):
        return .1 * np.sin(2 * np.pi * 2000 * t) * np.exp(-((t - .08) / .015) ** 2)
    a, t = _hits(seed=1, extra=layer); b, _ = _hits(seed=2)
    f, r = _cmp(a, b, t)
    q = M.regions(r, f, .03)[0]
    assert q["where"] == "middle" and q["db"] < -8 and q["hz"][0] <= 2000 <= q["hz"][1] and q["ms"][0] < 80 < q["ms"][1]


def test_what_the_separation_makes_is_not_counted():
    def layer(t):
        return .1 * np.sin(2 * np.pi * 2000 * t) * np.exp(-((t - .08) / .015) ** 2)
    a, t = _hits(seed=1, extra=layer); b, _ = _hits(seed=2)
    f, A = M.gram(a, SR, fmin=60, fmax=8000)
    _, B = M.gram(b, SR, fmin=60, fmax=8000)
    R, O = (M.stack(P, f, t, .03, .2) for P in (A, B))
    r = M.compare_hits(R, O, check=R)
    assert r["faint"].any() and not r["counts"].any()


def test_notes_of_different_pitch_fall_on_one_pitch():
    a, t = _hits(n=1, f=200, tail=.2); b, _ = _hits(n=1, f=300, tail=.2)
    f, A = M.gram(a, SR, fmin=60, fmax=8000, per_oct=12)
    _, B = M.gram(b, SR, fmin=60, fmax=8000, per_oct=12)
    x = M.stack(A, f, t, .03, .2, pitches=[200], base_hz=100)[0, 0]
    y = M.stack(B, f, t, .03, .2, pitches=[300], base_hz=100)[0, 0]
    k = [f[np.nan_to_num(z[:, 100]).argmax()] for z in (x, y)]
    assert all(abs(np.log2(v / 100)) < 1 / 12 for v in k)


def test_sheet_is_drawn(tmp_path):
    a, t = _hits(seed=1); b, _ = _hits(seed=2, amp=.2)
    m = M.match_sheet(str(tmp_path / "m.png"), a, b, SR, t, "t", bpm=120, fmin=60, fmax=8000)
    assert (tmp_path / "m.png").stat().st_size > 20000 and m["regions"][0]["db"] < -5


def _stacks(a, b, times, sr=SR, **kw):
    f, A = M.gram(a, sr, fmin=60, fmax=8000)
    _, B = M.gram(b, sr, fmin=60, fmax=8000)
    return (f, *(M.stack(P, f, times, .03, .2, **kw) for P in (A, B)))


def _bell(f, at, amp=.1, wide=.015):
    return lambda t: amp * np.sin(2 * np.pi * f * t) * np.exp(-((t - at) / wide) ** 2)


def test_one_loud_neighbour_does_not_change_the_typical_hit():
    a, t = _hits(seed=1); b, _ = _hits(seed=2)
    i = int(t[3] * SR); n = np.arange(int(.1 * SR)) / SR
    a[i:i + len(n)] += np.sin(2 * np.pi * 1000 * n) * np.hanning(len(n))
    _, R, O = _stacks(a, b, t)
    assert not M.compare_hits(R, O)["counts"].any()


def test_a_steady_difference_counts_although_the_hits_vary():
    a, t = _hits(n=16, seed=1, extra=_bell(2000, .08)); b, _ = _hits(n=16, seed=2, extra=_bell(2000, .08, amp=.06))
    g = np.random.default_rng(3).uniform(-15, 15, 16)
    for k, v in enumerate(t):
        for x in (a, b):
            x[int((v - .05) * SR):int((v + .44) * SR)] *= 10 ** (g[k] / 20)
    f, R, O = _stacks(a, b, t)
    r = M.compare_hits(R, O)
    assert r["counts"][0][abs(np.log2(f / 2000)) < .1, 110].all()


def test_a_kick_is_lined_up_by_its_attack_not_by_its_pitch():
    n = np.arange(int(.3 * SR)) / SR

    def kick(fall):
        return lambda t: (.6 * np.sin(2 * np.pi * (50 * t + 120 * fall * (1 - np.exp(-t / fall)))) * np.exp(-t / .12)
                          + .3 * np.sin(2 * np.pi * 3000 * t) * np.exp(-t / .001))
    a, t = _hits(seed=1, amp=0, extra=kick(.035)); b, _ = _hits(seed=2, amp=0, extra=kick(.022))
    f, R, O = _stacks(a, b, t)
    r = M.compare_hits(R, O, f=f)
    assert abs(r["shift_ms"]) <= 1 and len(n)
    x, y = (M.tone_line(r[k][0], f, r["top"])[30 + 25] for k in ("ref", "ours"))
    assert x > y * 1.15                                                   # and its slower fall shows in the pitch line


def test_sound_covered_by_a_louder_one_is_not_counted():
    a, t = _hits(seed=1); b, _ = _hits(seed=2)
    s, _ = _hits(seed=3, amp=.5 * 10 ** (-34 / 20))
    f, R, O = _stacks(np.array([a + s, a - s]), np.array([b, b]), t)
    assert M.compare_hits(R, O)["counts"][1].any() and not M.compare_hits(R, O, f=f)["counts"][1].any()


def test_the_next_note_is_not_part_of_this_one():
    a, t = _hits(seed=1)
    _, R, _ = _stacks(a, a, t, lengths=[.05] * len(t))
    assert np.isfinite(R[0, 0, 5, 79]) and np.isnan(R[0, 0, :, 80:]).all()


def test_an_early_hit_stays_in_its_own_step():
    a, t = _hits(n=4, gap=.5, tail=.02); b, _ = _hits(n=4, gap=.5, tail=.02, late=-.004)
    A, B = (M.cells(M.gram(x, SR, fmin=1000, fmax=8000)[1], .1) for x in (a, b))
    top = A.max()
    assert np.abs(np.maximum(A, top - 45) - np.maximum(B, top - 45))[0].max() < 3


def test_a_wrong_separated_copy_is_refused(tmp_path):
    a, t = _hits(seed=1, extra=_bell(2000, .08)); b, _ = _hits(seed=2)
    other, _ = _hits(seed=3, f=700, gap=.37, n=10)
    other = other[:len(b)] if len(other) >= len(b) else np.pad(other, (0, len(b) - len(other)))
    assert M.likeness(b, b * .5, SR) > .95 and M.likeness(b, other, SR) < .5
    m = M.match_sheet(str(tmp_path / "m.png"), a, b, SR, t, "t", check=other, fmin=60, fmax=8000)
    assert not m["check_used"] and m["check_likeness"] < .5
    q = m["changes"][0]
    assert q["where"] == "middle" and q["db"] < -8 and q["hz"][0] <= 2000 <= q["hz"][1] and q["ms"][0] < 80 < q["ms"][1]


def test_one_ringing_tone_is_named(tmp_path):
    a, t = _hits(f=250, amp=.5, tail=.2); b, _ = _hits(f=250, amp=.5, tail=.2, extra=lambda t: .07 * np.sin(2 * np.pi * 440 * t))
    m = M.match_sheet(str(tmp_path / "m.png"), a, b, SR, t, "t", fmin=60, fmax=8000, post_s=.2)
    assert m["narrow_tone"] and abs(np.log2(m["narrow_tone"]["hz"] / 440)) < .2 and m["narrow_tone"]["db"] > 5


def test_a_missing_note_of_a_chord_is_named():
    n = np.arange(SR) / SR
    s = lambda *m, c=0: sum(.1 * np.sin(2 * np.pi * 440 * 2 ** ((k - 69 + c / 100) / 12) * n) for k in m)  # noqa: E731
    d = (M.note_levels(s(56, 60, 63), SR, [(0, 1)]) - M.note_levels(s(56, 60, 63, 70, c=-32), SR, [(0, 1)], cents=-32))[0]
    assert d[10] < -30 and np.abs(d[[8, 0, 3]]).max() < .5


def test_small_speakers_do_not_play_the_low_end():
    a, t = _hits(f=70, tail=.1, extra=_bell(1000, .05, amp=.4)); b, _ = _hits(f=70, amp=1.0, tail=.1, extra=_bell(1000, .05, amp=.4))
    f, R, O = _stacks(a, b, t)
    r = M.compare_hits(R, O)
    assert M.level_diff(R, O, r, f) > 4 and M.level_diff(R, O, r, f, above=200) < 2


def test_a_hit_near_the_end_is_kept_up_to_the_end():
    a, _ = _hits(n=3)
    f, A = M.gram(a, SR, fmin=60, fmax=8000)
    S = M.stack(A, f, [A.shape[2] * .001 - .05], .03, .2)
    assert np.isfinite(S[0, 0, 0, :80]).all() and np.isnan(S[0, 0, 0, 80:]).all()


def test_separation_that_leaves_a_fifth_of_a_difference_does_not_confirm_it():
    assert not M._confirmed(np.array(-20.), np.array(-4.), 3.0)
    assert M._confirmed(np.array(-20.), np.array(-11.), 3.0) and M._confirmed(np.array(4.), np.array(2.5), 3.0)
    assert not M._confirmed(np.array(4.), np.array(-4.), 3.0)


def test_other_hop_sizes_give_the_same_times(tmp_path):
    ring = lambda t: .15 * np.sin(2 * np.pi * 3000 * t) * np.exp(-((t - .08) / .015) ** 2)  # noqa: E731
    a, t = _hits(seed=1, extra=ring); b, _ = _hits(seed=2)
    m = [M.match_sheet(str(tmp_path / f"{h}.png"), a, b, SR, t, "t", fmin=60, fmax=8000, hop_s=h) for h in (.001, .002)]
    assert all(q["regions"][0]["ms"][0] < 80 < q["regions"][0]["ms"][1] for q in m)
    assert abs(m[0]["regions"][0]["ms"][0] - m[1]["regions"][0]["ms"][0]) <= 6


def test_named_places_show_a_part_under_a_louder_one(tmp_path):
    body = lambda t: .1 * np.sin(2 * np.pi * 900 * t) * np.exp(-t / .03)  # noqa: E731
    a, t = _hits(seed=1, extra=body); b, _ = _hits(seed=2)
    m = M.match_sheet(str(tmp_path / "p.png"), a, b, SR, t, "t", fmin=60, fmax=8000,
                      places=[("Body", "middle", (800, 1000), (5, 60)), ("Two hits", "middle", (150, 260), (0, 60), [0, 2])])
    assert m["places"][0]["median_gap_db"] < -6 and m["places"][0]["same_direction"] == len(t)
    assert abs(m["places"][1]["median_gap_db"]) < 1 and m["places"][1]["labels"] == ["1", "3"]


def test_recordings_of_different_length_share_the_strip_of_the_whole_passage(tmp_path):
    a, t = _hits(); b, _ = _hits(seed=1)
    m = M.match_sheet(str(tmp_path / "x.png"), a, b[:-SR], SR, t[:5], "x", check=b[:-SR // 2], bpm=120)
    assert (tmp_path / "x.png").exists() and m["check_used"] and not m["changes"]


def test_hits_outside_the_recordings_are_refused(tmp_path):
    a, _ = _hits(n=2)
    for times in ([], [50.0, 60.0]):
        with pytest.raises(ValueError, match="inside both recordings"):
            M.match_sheet(str(tmp_path / "m.png"), a, a, SR, times, "t")


def test_a_place_that_cannot_be_measured_is_refused():
    a, t = _hits(n=2)
    for place, hz in (("left", (500, 900)), ("middle", (8000, 30000)), ("middle", (900, 500)), ("middle", (0, 500))):
        with pytest.raises(ValueError, match="place 'x'"):
            W.measure([("x", place, hz, (0, 40))], (a, a), SR, t, ["1", "2"])


def test_every_sheet_refuses_sound_with_a_bad_sample(tmp_path):
    a, t = _hits(n=5)
    p = str(tmp_path / "x.png")
    for v in (np.nan, np.inf):
        b = a.copy(); b[SR] = v
        for draw in (lambda: M.match_sheet(p, a, b, SR, t, "t"), lambda: M.match_sheet(p, a, a, SR, t, "t", check=b),
                     lambda: G.groove_sheet(p, [("A", dict(mix=b), SR)], "t", 120), lambda: P.production_sheet(p, [("A", dict(drums=b, bass=a), SR)], "t"),
                     lambda: P.stems_sheet(p, dict(a=a, b=b), SR, "t")):
            with pytest.raises(ValueError, match="non-finite"):
                draw()


def _claps(seed, n, gap=.5, tail=.05, more=None):
    """n hits of noise, 800 to 6000 Hz, every hit with other noise: the same instrument, never the same sound."""
    r = np.random.default_rng(seed)
    sos = signal.butter(3, [800, 6000], "bandpass", fs=SR, output="sos")
    x, t = np.zeros(int((n * gap + .5) * SR)), np.arange(int(.3 * SR)) / SR
    for k in range(n):
        y = signal.sosfiltfilt(sos, r.standard_normal(len(t))) * np.exp(-t / tail) * .3
        x[int((.2 + k * gap) * SR):][:len(t)] += y if more is None else y + more(t, r)
    return x + r.standard_normal(len(x)) * 1e-5, [.2 + k * gap for k in range(n)]


def _numbers(a, b, times):
    f, A = M.gram(a, SR, fmin=60, fmax=8000)
    _, B = M.gram(b, SR, fmin=60, fmax=8000)
    R, O = (M.stack(P, f, times, .03, .25) for P in (A, B))
    res = M.compare_hits(R, O, f=f)
    return res, M.balance(R, O, res, f, .03, [(-.012, -.002), (0, .01), (.01, .04), (.04, .1), (.1, .25)], rel_bw=.12)


@pytest.mark.parametrize("n,most", [(1, 0), (2, 0), (3, 0), (4, 2), (8, 2)])
def test_other_noise_in_every_hit_is_no_difference(n, most):
    wrong = 0
    for s in range(20):
        a, t = _claps(2 * s, n); b, _ = _claps(2 * s + 1, n)
        res, bal = _numbers(a, b, t)
        wrong += bool(M.changes(bal))
        assert res["few"] == (n < 4) and (n >= 4 or not (res["counts"].any() or bal["counts"].any()))
    assert wrong <= most


def test_a_real_difference_of_noisy_hits_is_still_found():
    def bell(t, r):
        return signal.sosfiltfilt(signal.butter(2, [2000, 4000], "bandpass", fs=SR, output="sos"), r.standard_normal(len(t))) * np.exp(-t / .05) * .3
    found = 0
    for s in range(8):
        a, t = _claps(100 + 2 * s, 12); b, _ = _claps(101 + 2 * s, 12, more=lambda t, r: 2 * bell(t, r))
        c = M.changes(_numbers(a, b, t)[1])
        found += any(q["db"] > 0 and q["hz"][0] <= 2000 and q["hz"][1] >= 4000 for q in c)
    assert found >= 7


def test_chance_is_strict_with_few_hits_and_not_moved_by_one_loud_hit():
    r = np.random.default_rng(5)
    assert np.isinf(M.chance(r.normal(0, 3, (3, 10)))).all()
    D = r.normal(0, 3, (6, 20000))
    wrong = (np.abs(np.median(D, axis=0)) > M.chance(D, .01)).mean()
    assert .003 < wrong < .02                                             # near the share asked for
    E = np.full((10, 1), 6.0) + r.normal(0, .5, (10, 1)); F = E.copy(); F[3] = 60
    assert M.chance(E)[0] < 1.5 and M.chance(F)[0] < 3                     # still well under the 6 dB they share
    G = np.vstack([E, np.full((4, 1), np.nan)])
    assert np.allclose(M.chance(G), M.chance(E))                          # blank hits are left out


@pytest.mark.parametrize("ms,off", [(-50, True), (80, True), (-29, False), (20, False)])
def test_sound_that_is_too_far_off_gets_no_instruction(tmp_path, ms, off):
    def kick(t):
        return np.sin(2 * np.pi * (50 * t + 70 * .02 * (1 - np.exp(-t / .02)))) * np.exp(-t / .08)
    a, t = _hits(amp=0, extra=kick)
    m = M.match_sheet(str(tmp_path / "x.png"), a, np.roll(a, -int(ms * SR / 1000)), SR, t, "x")
    assert m["changes"] == [] and bool(m["too_far_off_ms"]) == off
    if off:
        assert m["too_far_off_ms"] * np.sign(ms) > 30 and m["narrow_tone"] is None and m["odd_hits"] == []
    else:
        assert abs(m["shift_ms"] - ms) <= 1.5


def _bursts(rise=0.0, late=0.0, n=18):
    """Noise that dies away in 40 ms, another burst per hit; `rise`: how loud a soft 10 ms start before it is."""
    x, times = np.zeros(int((n * .3 + .5) * SR)), [.1 + .3 * k for k in range(n)]
    for k, t in enumerate(times):
        g = np.random.default_rng(1000 + k)
        i, m, b = int((t + late) * SR), int(.01 * SR), g.standard_normal(int(.25 * SR))
        x[i:i + len(b)] += .1 * b * np.exp(-np.arange(len(b)) / SR / .04)
        x[i - m:i] += .1 * rise * g.standard_normal(m) * np.linspace(0, 1, m)
    return x, times


@pytest.mark.parametrize("rise", [10 ** (-10 / 20), 10 ** (-20 / 20)])
def test_a_soft_start_is_not_taken_for_a_delay(tmp_path, rise):
    (a, t), (b, _) = _bursts(rise), _bursts()
    m = M.match_sheet(str(tmp_path / "m.png"), a, b, SR, t, "soft start", post_s=.2, fmin=150, fmax=8000)
    assert m["shift_ms"] == 0 and not m["changes"] and not m["too_far_off_ms"]
    late, _ = _bursts(late=.007)                                           # a real delay is still taken out
    m = M.match_sheet(str(tmp_path / "m.png"), a, late, SR, t, "soft start, late", post_s=.2, fmin=150, fmax=8000)
    assert abs(m["shift_ms"] + 7) <= 1 and not m["changes"]


def test_missing_and_extra_hits_are_named(tmp_path):
    a, t = _hits(); b = a.copy()
    for k in (1, 4, 6):
        b[int((t[k] - .05) * SR):int((t[k] + .4) * SR)] = 0
    m = M.match_sheet(str(tmp_path / "x.png"), a, b, SR, t, "x", labels=list("abcdefgh"))
    assert [q["hit"] for q in m["odd_hits"]] == ["b", "e", "g"] and all(q["db"] < -6 for q in m["odd_hits"])
    m = M.match_sheet(str(tmp_path / "x.png"), b, a, SR, t, "x", labels=list("abcdefgh"))
    assert [q["hit"] for q in m["odd_hits"]] == ["b", "e", "g"] and all(q["db"] > 6 for q in m["odd_hits"])
    assert M.match_sheet(str(tmp_path / "x.png"), a, a, SR, t, "x")["odd_hits"] == []


@pytest.mark.parametrize("ms,off", [(0, False), (-8, False), (-20, False), (12, False), (-50, True)])
def test_places_follow_the_lining_up(tmp_path, ms, off):
    def kick(t):
        return np.sin(2 * np.pi * (50 * t + 70 * .02 * (1 - np.exp(-t / .02)))) * np.exp(-t / .08)
    a, t = _hits(amp=0, extra=kick)
    pl = [("Attack", "middle", (40, 200), (0, 15)), ("Tail", "middle", (40, 200), (120, 200))]
    m = M.match_sheet(str(tmp_path / "x.png"), a, np.roll(a, -int(ms * SR / 1000)), SR, t, "x", places=pl,
                      chords=[(.2, .4), (.7, .9)])
    assert bool(m["too_far_off_ms"]) == off
    assert [q["says"] for q in m["places"]] == ([None, None] if off else ["close", "close"])
    assert [q["median_gap_db"] is None for q in m["places"]] == [off, off]
    if not off:
        assert all(abs(q["median_gap_db"]) < .5 for q in m["places"])


@pytest.mark.parametrize("n,most", [(1, 0), (2, 0), (3, 0), (4, 1), (8, 1)])
def test_a_place_with_other_noise_in_every_hit_says_neither_add_nor_reduce(n, most):
    said, t = 0, [.1 + .3 * k for k in range(n)]
    for s in range(20):
        g = np.random.default_rng(300 + s)
        a, b = (np.concatenate([np.zeros(int(.1 * SR))] + [g.standard_normal(int(.3 * SR)) * np.exp(-np.arange(int(.3 * SR)) / SR / .05)
                                                          for _ in t]) for _ in (0, 1))
        w, louder = (W.measure([("p", "middle", (1000, 1400), (0, 15))], (a, y, None), SR, t, [str(k) for k in range(n)])[0]
                     for y in (b, a * 2))
        said += w["says"] in ("add", "reduce")
        assert louder["says"] == ("reduce" if n >= M.FEW else None) and abs(louder["median_gap_db"] - 6) < .1
        assert (w["says"] is None) == (n < M.FEW)
    assert said <= most


def test_the_words_of_a_place_need_its_own_hits_and_the_separated_copy():
    a, t = _hits(); lb = [str(k) for k in range(8)]
    one = lambda ours, check, *ids: W.measure([("p", "middle", (150, 260), (0, 60), *ids)], (a, ours, check), SR, t, lb)[0]["says"]  # noqa: E731
    assert one(a * .5, None) == one(a * .5, a * .5) == "add" and one(a * .5, a) == "check" and one(a, a) == "close"
    assert one(a * .5, None, [0, 2]) is None


def test_a_place_the_wrong_way_round_or_outside_is_refused():
    a, t = _hits()
    for ms, says in (((80, 15), "smaller one"), ((9000, 9100), "outside the recordings")):
        with pytest.raises(ValueError, match=says):
            W.measure([("Body", "middle", (150, 300), ms)], (a, a), SR, t, [str(k) for k in range(8)])


@pytest.mark.parametrize("n,late", [(6, 0.0), (6, .015), (3, 0.0), (6, .05)])
def test_a_harmonic_counts_only_when_it_differs_more_than_chance(tmp_path, n, late):
    r, times, t = np.random.default_rng(3), [.2 + .5 * k for k in range(n)], np.arange(int(.3 * SR)) / SR
    pitch, loud = [80.0, 90.0, 100.0] * (n // 3), 10 ** (r.normal(0, 8, (2, n)) / 20)

    def bass(fourth, sixth, shift):
        x = np.zeros(int((n * .5 + .6) * SR))
        for k, (at, f) in enumerate(zip(times, pitch)):
            i = int((at + shift) * SR)
            x[i:i + len(t)] += sum(g * .2 / h * np.sin(2 * np.pi * f * h * t) for h, g in
                                   ((1, 1), (2, 1), (3, 1), (4, fourth), (5, 1), (6, sixth[k]))) * np.minimum(1, (.3 - t) / .02)
        return x
    m = M.match_sheet(str(tmp_path / "b.png"), bass(1, loud[0], 0), bass(.5, loud[1], late), SR, times, "b", fmin=60, fmax=2000,
                      pitches=pitch, base_hz=90.0, lengths=[.3] * n)
    assert m["harmonics_count"] == ([4] if n >= M.FEW and late < .03 else [])
    if late < .03:
        assert abs(m["harmonics_db"][3] + 6) < .3


def test_a_hit_time_that_is_no_number_is_refused(tmp_path):
    a, t = _hits()
    with pytest.raises(ValueError, match="hit time is not a number"):
        M.match_sheet(str(tmp_path / "x.png"), a, a, SR, [float("nan"), *t], "x")


def test_hits_that_only_one_plays_are_named_even_when_they_are_half_of_them(tmp_path):
    a, t = _hits(); b = a.copy()
    for k in (1, 3, 4, 6):
        b[int((t[k] - .05) * SR):int((t[k] + .4) * SR)] = 0
    lb = list("abcdefgh")
    for x, y, who in ((a, b, "ours"), (b, a, "reference")):
        m = M.match_sheet(str(tmp_path / "x.png"), x, y, SR, t, "x", labels=lb)
        assert m["silent_hits"] == [dict(hit=h, where=who) for h in "bdeg"]
    assert M.match_sheet(str(tmp_path / "x.png"), a, a, SR, t, "x")["silent_hits"] == []


def test_a_place_that_nobody_hears_gets_no_advice(tmp_path):
    r = np.random.default_rng(8)
    a, t = _hits()
    kick = np.array([a, a]) if np.ndim(a) == 1 else np.asarray(a)
    def hiss(db):
        n = r.normal(0, 10 ** (db / 20), kick.shape[-1])
        return kick + np.array([n, -n])
    pl = [("Air", "side", (2000, 6000), (5, 60))]
    q = [M.match_sheet(str(tmp_path / "x.png"), hiss(u), hiss(v), SR, t, "x", places=pl)["places"][0] for u, v in ((-120, -106), (-40, -26))]
    assert [p["says"] for p in q] == ["not heard", "reduce"] and all(abs(p["median_gap_db"] - 14) < 1 for p in q)


def test_a_place_pushed_out_by_the_lining_up_is_blank(tmp_path):
    x = np.zeros(SR); t = [.98 - .001 * i for i in range(4)]
    v = W.measure([("End", "middle", (100, 200), (0, 15))], (x, x), SR, t, list("abcd"), shift_ms=-20.0)[0]
    assert v["labels"] == [] and v["median_gap_db"] is None and v["says"] is None
    with pytest.raises(ValueError, match="outside the recordings"):
        W.measure([("End", "middle", (100, 200), (0, 50))], (x, x), SR, t, list("abcd"))
    for hz, ms, says in (((100, 101), (0, 15), "too narrow"), ((100, 200), (0, .01), "too short")):
        with pytest.raises(ValueError, match=says):
            W.measure([("End", "middle", hz, ms)], (x, x), SR, t, list("abcd"))
    with pytest.raises(ValueError, match="not a part of the recording"):
        M.tone_levels(x, SR, .95, 1.05, [100])


def test_a_part_that_only_one_recording_reaches_has_no_number():
    f = 100 * 2 ** (np.arange(12) / 2)
    R = np.full((2, 2, 12, 100), 1e-3); O = R.copy(); O[..., 60:] = np.nan
    res = M.compare_hits(R, O, f=f)
    bal = M.balance(R, O, res, f, .03, ((0, .02), (.04, .07)), ranges=((90, 400), (400, 2000)))
    assert res["heard"][0, 0, 80] and bal["heard"][0, 0, 0] and not bal["heard"][:, :, 1].any() and np.isfinite(bal["db"][bal["heard"]]).all()
