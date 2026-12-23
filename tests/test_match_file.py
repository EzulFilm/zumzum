import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import fft

from tools import match as tool
from zumzum import match as M
from zumzum import match_file as F
from zumzum.errors import CheckError

FOLDER = Path(__file__).resolve().parents[1] / "examples" / "match"


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("make_sounds", FOLDER / "make_sounds.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    d = tmp_path_factory.mktemp("match")
    make.main(d)
    shutil.copy(FOLDER / "example.match.toml", d)
    return d


def _problems(folder, text, name="x.toml"):
    (folder / name).write_text(text, "utf-8")
    with pytest.raises(CheckError) as e:
        F.load(folder / name)
    return e.value.problems


def _swap(folder, *pairs):
    s = (folder / "example.match.toml").read_text("utf-8")
    for a, b in pairs:
        assert a in s, a
        s = s.replace(a, b, 1)
    return s


def _plain_gram(x, sr, f, rel_bw, hop_s, cents=0.0):
    """The level map as it was first written: every band at the full rate, no shortcut."""
    hop, out = hop_s * sr, []
    for y in M._pair(x):
        n = len(y)
        edge = np.round(np.arange(int(n / hop + 1e-6) + 1) * hop).astype(int)
        nf = fft.next_fast_len(n + int(sr * min(1.0, 4 / (2 * np.pi * rel_bw * f[0]))))
        Y, fr, P = fft.fft(y, nf)[:nf // 2 + 1], np.arange(nf // 2 + 1) * sr / nf, []
        for c in f * 2 ** (cents / 1200):
            Z = np.zeros(nf, complex)
            q = np.abs(fr - c) < 5 * rel_bw * c
            Z[:nf // 2 + 1][q] = 2 * Y[q] * np.exp(-.5 * ((fr[q] - c) / (rel_bw * c)) ** 2)
            C = np.r_[0, np.cumsum(np.abs(fft.ifft(Z)[:n]) ** 2 / 2)]
            P.append(np.diff(C[edge]) / np.diff(edge))
        out.append(P)
    return np.array(out)


@pytest.mark.parametrize("sr,kw", [(44100, {}), (48000, dict(per_oct=12, rel_bw=.06)), (22050, dict(fmin=60, fmax=8000, hop_s=.004)),
                                   (44100, dict(per_oct=3, rel_bw=.2, hop_s=.01, tune_cents=-30))])
def test_the_quick_map_reads_the_same_levels(sr, kw):
    r, t = np.random.default_rng(3), np.arange(int(1.7 * sr)) / sr
    x = r.standard_normal((2, len(t))) * 1e-4
    for k, a in enumerate((.1, .53, 1.2)):                                # clicks, falling tones, a burst of noise
        i = int(a * sr)
        x[:, i] += .5
        x[0, i:] += .4 * np.sin(2 * np.pi * (50 + 40 * k) * np.maximum(t[i:] - a, 0) ** .9) * np.exp(-(t[i:] - a) / .1)
        x[1, i:i + sr // 50] += r.standard_normal(sr // 50) * .1
    f, P = M.gram(x, sr, **kw)
    Q = _plain_gram(x, sr, f, kw.get("rel_bw", .12), kw.get("hop_s", .001), kw.get("tune_cents", 0.0))
    heard = Q > Q.max() * 1e-6
    assert P.shape == Q.shape and np.abs(10 * np.log10(P[heard] / Q[heard])).max() < .1


def test_the_example_finds_the_two_planted_differences(example, tmp_path, capsys):
    assert tool.main([str(example / "example.match.toml"), str(tmp_path)]) == 0
    v = {n: json.loads((tmp_path / f"{n}.json").read_text("utf-8")) for n in ("kick", "kick_found", "kick_times", "bass")}
    assert all((tmp_path / f"{n}.png").stat().st_size > 10000 for n in v)
    assert [h["at"] for h in v["kick"]["hits"]] == ["1.9", "2.1", "2.9", "3.1", "3.9", "4.1", "4.9"]
    assert abs(v["kick"]["places"][0]["median_gap_db"] + 12) < .5 and v["kick"]["check_used"]
    assert [h["at"] for h in v["kick_found"]["hits"]] == [f"{b}.{s}" for b in range(1, 5) for s in (1, 9)]
    assert [h["time_s"] for h in v["kick_times"]["hits"]] == [1.1, 2.1, 3.1, 4.1]
    for n in ("kick", "kick_found", "kick_times"):
        c = v[n]["changes"][0]
        assert c["where"] == "middle" and c["hz"][0] <= 300 <= c["hz"][1] and c["db"] < -6
    assert [h["at"] for h in v["bass"]["hits"]] == ["1.1", "2.1", "3.1", "4.1"] and v["bass"]["places"][0]["labels"] == ["1.1", "3.1"]
    assert abs(v["bass"]["places"][0]["median_gap_db"] + 6) < .7 and abs(v["bass"]["harmonics_db"][3] + 6) < .5
    assert v["bass"]["harmonics_db"][8:] == [None] * 4                    # the example's notes have eight harmonics
    out = capsys.readouterr().out
    assert "Body: -12" in out and "kick: 7 hits" in out and "4 -6.0 dB, 5 -6.0 dB" in out


def test_check_draws_nothing(example, tmp_path, capsys):
    assert tool.main(["--check", str(example / "example.match.toml")]) == 0
    assert "kick: 7 hits: 1.9 2.1" in capsys.readouterr().out and not list(example.rglob("*.png"))


def test_many_long_hits_are_refused_before_they_fill_the_memory(example):
    old = 'length_ms = 200\nhits = { times_s = [1.1, 2.1, 3.1, 4.1] }'
    many = "hits = { times_s = [" + ", ".join(f"{1 + i / 200:.3f}" for i in range(400)) + "] }"
    p = _problems(example, _swap(example, (old, "length_ms = 1001\n" + many)))
    assert len(p) == 1 and "400 hits of 1001 ms are 400.4 s together: at most 400 s" in p[0], p
    (example / "ok.toml").write_text(_swap(example, (old, "length_ms = 1000\n" + many)), "utf-8")
    assert any(len(s["times"]) == 400 for s in F.load(example / "ok.toml")["sheets"])


def test_every_problem_is_in_one_list_and_nothing_is_drawn(example, tmp_path, capsys):
    s = _swap(example, ("bpm = 120", "bpm = 1200"), ("length_ms = 200 ", "lenght_ms = 200 "), ('where = "middle"', 'where = "center"'),
              ('ours = "ours/bass.wav"', 'ours = "ours/none.wav"'), ("loud_db = 12", "loud_db = true"))
    (example / "bad.toml").write_text(s, "utf-8")
    out = tmp_path / "out"
    assert tool.main([str(example / "bad.toml"), str(out)]) == 2 and not out.exists()
    err = capsys.readouterr().err
    for part in ("1200 is not a number from 20 to 400", "unknown key 'lenght_ms'", "not 'center'", "'ours/none.wav' does not exist",
                 "loud_db: True is not a number"):
        assert part in err, part


@pytest.mark.parametrize("old,new,says", [
    ("version = 1", "version = 2", "reads version 1"),
    ("version = 1", "version = 1\nmood = 3", "unknown key 'mood'"),
    ('"ours/drums.wav"', '"/etc/hosts"', "write the path from the match file on"),
    ('"ours/drums.wav"', '"C:/x/drums.wav"', "write the path from the match file on"),
    ('"ours/drums.wav"', "'ours\\drums.wav'", "with / between folders"),
    ('"ours/drums.wav"', '"../drums.wav"', "leaves the folder"),
    ('"ours/drums.wav"', '"ours/../../drums.wav"', "leaves the folder"),
    ('"ours/drums.wav"', '"example.match.toml"', "is not a sound file"),
    ('name = "kick" ', 'name = "../kick" ', "becomes a file name"),
    ('name = "kick_found"', 'name = "KICK"', "another sheet has this name"),
    ('title = "Kick, beats 1 and 3"', 'title = "$x$"', "without $"),
    ('part = "drums"', 'part = "horns"', "is not one of the parts"),
    ('except = ["1.1"]', 'except = ["1.2"]', "1.2 is not one of the hits"),
    ('except = ["1.1"]', "except = [1.1]", 'write "bar.step" in quotes'),
    ("steps = [1, 9]", "steps = [1, 17]", "whole number from 1 to 16"),
    ('bars = ["1-3", "4"]', 'bars = ["3-1"]', "is not a bar such as"),
    ('bars = ["1-3", "4"]', 'bars = ["1-3", "9"]', "outside the recordings"),
    ("times_s = [1.1, 2.1, 3.1, 4.1]", "times_s = [1.1, nan]", "is not a number"),
    ("times_s = [1.1, 2.1, 3.1, 4.1]", 'times_s = [1.1], find_in = "ours"', "in exactly one way"),
    ("hz = [200, 400]", "hz = [400, 200]", "must be the smaller one"),
    ("hz = [200, 400]", "hz = [200, 30000]", "is not a number from"),
    ("ms = [15, 80]", "ms = [15, 900]", "is not a number from"),
    ('only = ["1.1", "3.1"]', 'only = ["1.2"]', "only: '1.2' is not one of the hits"),
    ('{ at = "1.1", length_ms', '{ at = "1.1", time_s = 1, length_ms', "needs either at"),
    ("midi = 41", "midi = 300", "is not a number from 12 to 120"),
    ("[[sheet]]", "[sheet]", "file: "),
    ("bpm = 120", "bpm = 1" + "0" * 400, "is not a number from 20 to 400"),
    ("bpm = 120", "bpm = 0x1" + "0" * 5000, "this value is not a number"),
    ("bpm = 120", "bpm = 1" + "0" * 5000, "not a TOML file that can be read"),
    ('"ours/drums.wav"', '"a\\u0000b"', "cannot be opened"),
    ('"ours/drums.wav"', '"' + "a" * 5000 + '"', "cannot be opened"),
    ('name = "kick" ', 'name = "con" ', "taken by Windows"),
    ('bars = ["1-3", "4"]', 'bars = ["1-9999"]', "at most 400 hits"),
    ("hz = [200, 400]", "hz = [200, 201]", "too narrow: at least 5 % wide"),
    ("ms = [15, 80]", "ms = [15, 15.01]", "too narrow: at least 5 ms"),
    ("hz = [40, 150]", "hz = [40, 40.1]", "too narrow"),
])
def test_a_wrong_line_is_named(example, old, new, says):
    if new == "[sheet]":
        p = _problems(example, "version = 1\n[parts.a]\nreference = 'ours/bass.wav'\nours = 'ours/bass.wav'\n[sheet]\nname = 'a'\n")
        assert any("[[sheet]]" in q for q in p)
        return
    p = _problems(example, _swap(example, (old, new)))
    assert any(says in q for q in p), p
    assert not any(str(example) in q for q in p)                         # no folder of this computer in a message


def test_one_mistake_does_not_hide_the_others(example):
    s = _swap(example, ('bars = ["1-3", "4"]', 'bars = ["7-5"]'), ("ms = [15, 80]", "ms = [80, 15]"), ("hz = [225, 370]", "hz = [370, 225]"),
              ("midi = 41", "midi = 300"), ('name = "kick_times"\n', ""))
    sheets = ("'7-5' is not a bar", "ms: 80 to 15 ms: the first", "hz: 370 to 225 Hz: the first", "midi: 300 is not", "sheet 3: 'name' is missing")
    cases = {"the sheets alone": ((), ()),
             "no such recording": ((('"ours/drums.wav"', '"ours/none.wav"'), ('"ours/bass.wav"', '"ours/none2.wav"')), ("none.wav' does not", "none2.wav' does not")),
             "a wrong grid": ((("bpm = 120", "bpm = 1200"),), ("1200 is not a number",)),
             "a grid without a tempo": ((("bpm = 120", ""),), ("[grid]: 'bpm' is missing",)),
             "a wrong length": ((('title = "Bass, every note"\npart = "bass"\nlength_ms = 200', 'part = "bass"\nlength_ms = -4'),), ("-4 is not a number",))}
    for name, (pairs, more) in cases.items():
        t = s
        for a, b in pairs:
            assert t.count(a) == 1, a
            t = t.replace(a, b)
        p = _problems(example, t)
        for part in (*sheets, *more):
            assert sum(part in q for q in p) == 1, (name, part, p)
        assert not any("needs a [grid]" in q for q in p), (name, p)
    p = _problems(example, re.sub(r'part = "bass"\n', "", s))                # a sheet without its part
    assert not any("part None" in q for q in p) and any("'part' is missing" in q for q in p) and any("hz: 370 to 225" in q for q in p)


def _one_sheet(part, *lines):
    return "version = 1\n[parts.p]\n" + part + "".join(f"[[sheet]]\npart = 'p'\n{q}\n" for q in lines)


DRUMS = "reference = 'reference/drums.wav'\nours = 'ours/drums.wav'\n"


def test_a_link_to_itself_and_a_damaged_file_are_named(example):
    (example / "loop").symlink_to("loop")
    assert any("'loop' cannot be opened" in q for q in _problems(example, _one_sheet("reference = 'loop'\nours = 'ours/drums.wav'\n", "name = 'a'\nhits = { times_s = [1] }")))
    b = (example / "ours/drums.wav").read_bytes()
    (example / "cut.flac").write_bytes(b"fLaC" + b[4:3000])
    assert _problems(example, _one_sheet("reference = 'cut.flac'\nours = 'ours/drums.wav'\n", "name = 'a'\nhits = { times_s = [1] }"))
    x = np.random.default_rng(3).normal(0, .1, (44100, 2))
    sf.write(str(example / "whole.flac"), x, 44100)
    (example / "half.flac").write_bytes((example / "whole.flac").read_bytes()[:60000])
    p = _problems(example, _one_sheet("reference = 'half.flac'\nours = 'ours/drums.wav'\n", "name = 'a'\nhits = { times_s = [0.5] }"))
    assert any("damaged" in q or "ends early" in q for q in p), p


def test_no_name_can_steer_the_terminal(example):
    p = _problems(example, 'version = 1\n"\\u001b[2J" = 1\n[parts."x\\u001b[31m\\ny"]\nreference = "no\\u001b[1m"\nours = "no"\n[[sheet]]\nname = "a"\npart = "p"\n')
    assert len(p) == 5 and all(q.isprintable() for q in p), p
    assert any("x\\x1b[31m\\ny" in q for q in p)


def test_long_files_are_refused_before_they_are_read(example, monkeypatch):
    monkeypatch.setattr(F, "MAX_SAMPLES", 3 * 2 * 8 * 44100)
    monkeypatch.setattr(F.audio, "load", lambda p: pytest.fail("read"))
    p = _problems(example, _swap(example))
    assert any("[parts.drums]: too long" in q for q in p) and not any("[parts.bass]: too long" in q for q in p)


def test_only_one_part_is_in_memory_at_a_time(example, tmp_path, monkeypatch):
    read, real = [], F._sound
    monkeypatch.setattr(F, "_sound", lambda part: read.append(part["files"]["ours"].name) or real(part))
    s = _swap(example, ('part = "bass"\nlength_ms = 200', 'part = "bass"\nlength_ms = 100'))
    head, a, b, c, d = s.split("[[sheet]]")
    (example / "mixed.toml").write_text("[[sheet]]".join((head, a, d + "\n", b)), "utf-8")
    assert list(F.draw(F.load(example / "mixed.toml"), tmp_path)) == ["kick", "bass", "kick_found"]      # as in the file
    assert read == ["drums.wav", "bass.wav"] * 2                          # once to check, once to draw


def test_a_note_cut_off_by_the_end_and_a_place_outside(example, tmp_path):
    end = sf.info(str(example / "ours/drums.wav")).duration
    note = f"notes = [{{ time_s = %s, length_ms = 400, midi = 36 }}, {{ time_s = {end - .05:.3f}, length_ms = 400, midi = 36 }}]"
    (example / "late.toml").write_text(_one_sheet(DRUMS, "name = 'late'\n" + note % 1.1, "name = 'last'\n" + note % f"{end - .06:.3f}"), "utf-8")
    v = F.draw(F.load(example / "late.toml"), tmp_path)
    assert v["late"]["harmonics_db"][0] is not None and v["last"]["harmonics_db"] == [None] * 12
    for t, ms in ((0, "[-30, -1]"), (end - .01, "[0, 50]")):
        q = _one_sheet(DRUMS, f"name = 'a'\nhits = {{ times_s = [{t:.3f}] }}\nplaces = [{{ name = 'x', where = 'middle', hz = [100, 200], ms = {ms} }}]")
        assert any("ms lies outside the recordings for every hit" in p for p in _problems(example, q))


def test_the_command_needs_a_folder_it_can_write_into(example, capsys):
    assert tool.main([str(example / "example.match.toml"), str(example / "ours/drums.wav")]) == 2
    assert "cannot write into this folder" in capsys.readouterr().err


def test_an_empty_except_means_no_exceptions(example):
    (example / "all.toml").write_text(_swap(example, ('except = ["1.1"]', "except = []")), "utf-8")
    kick = F.load(example / "all.toml")["sheets"][0]
    assert kick["labels"] == ["1.1", "1.9", "2.1", "2.9", "3.1", "3.9", "4.1", "4.9"]
    assert any("bars: must be a list of 1 to" in q for q in _problems(example, _swap(example, ('bars = ["1-3", "4"]', "bars = []"))))


def test_bars_need_a_grid_and_times_do_not(example, tmp_path):
    s = re.sub(r"\[grid\].*?(?=\[parts\.drums\])", "", _swap(example), flags=re.S)
    p = _problems(example, s)
    assert any("bars and steps need a [grid]" in q for q in p) and any("needs a [grid]" in q and "note 1" in q for q in p)
    head, sheets = s.split("[[sheet]]", 1)
    (example / "times.toml").write_text(head + "[[sheet]]" + [q for q in sheets.split("[[sheet]]") if "kick_times" in q][0], "utf-8")
    v = F.draw(F.load(example / "times.toml"), tmp_path)["kick_times"]
    assert [h["at"] for h in v["hits"]] == ["1.10", "2.10", "3.10", "4.10"]


@pytest.mark.parametrize("text", ["version = ", "a = " + "[" * 5000, "version = 1", "", "parts = 3\nsheet = 4\nversion = 1",
                                  "version = 1\nnames = 4\ngrid = []\nparts = {a = 1}\nsheet = [3, {name = 4, part = []}]"])
def test_a_broken_file_gives_a_list_of_problems(tmp_path, text):
    assert _problems(tmp_path, text)


def test_files_that_do_not_fit_together_are_refused(example):
    x = np.zeros((48000, 2)); sf.write(str(example / "slow.wav"), x, 48000)
    p = _problems(example, _swap(example, ('"ours/drums.wav"', '"slow.wav"')))
    assert any("different sample rates" in q and "ours 48000 Hz" in q for q in p)
    x[7] = np.nan; sf.write(str(example / "nan.wav"), np.tile(x, (20, 1)), 44100, subtype="FLOAT")
    assert any("non-finite" in q for q in _problems(example, _swap(example, ('"ours/drums.wav"', '"nan.wav"'))))


def test_a_recording_without_hits_says_so(example):
    t = np.arange(8 * 44100) / 44100
    sf.write(str(example / "tone.wav"), .3 * np.sin(2 * np.pi * 80 * t), 44100)
    p = _problems(example, _swap(example, ('"reference/drums.wav"', '"tone.wav"')))
    assert any("no hit found in reference between 40 and 150 Hz" in q for q in p), p


def test_maps_are_made_once_for_sheets_of_one_part(example, tmp_path, monkeypatch):
    calls, real = [], M.gram
    monkeypatch.setattr(M, "gram", lambda *a, **k: calls.append(1) or real(*a, **k))
    s = _swap(example); i = s.index("[[sheet]]                      # notes")
    (example / "drums.toml").write_text(s[:i], "utf-8")
    F.draw(F.load(example / "drums.toml"), tmp_path)
    assert len(calls) == 5                                                # three recordings, and two short maps for the likeness


def test_the_strip_of_the_whole_passage_starts_at_bar_one():
    P = np.full((2, 4, 1000), 1e-6)
    P[:, :, 300:400] = 1.0
    C = M.cells(P, .1, early_s=0.0, start_s=.2)
    assert C.shape[2] == 8 and C[0, 0].argmax() == 1


def test_the_command_says_when_it_cannot_know(example, tmp_path, capsys):
    s = _swap(example, ("times_s = [1.1, 2.1, 3.1, 4.1]", "times_s = [1.1, 2.1]"))
    head, sheets = s.split("[[sheet]]", 1)
    (example / "few.toml").write_text(head + "[[sheet]]" + [q for q in sheets.split("[[sheet]]") if "kick_times" in q][0], "utf-8")
    assert tool.main([str(example / "few.toml"), str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "TOO FEW HITS TO KNOW (2)" in out and "that counts" not in out
