"""Repair record: written inside the file and beside it, verified, re-run bit-exact."""

import shutil
import subprocess

import numpy as np
import pytest

from zumzum import record as R
from zumzum.audio import save

pytestmark = pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")

PROGRAM = "zumzum 0.1\nnode g = gain(db: -3)\nlayer main = g\ncheck p = peak(max_dbfs: -1)\n"


@pytest.fixture
def made(tmp_path):
    x = 0.3 * np.sin(2 * np.pi * 330 * np.arange(44100) / 44100)[None, :]
    save(tmp_path / "in.wav", x, 44100)
    (tmp_path / "p.zz").write_text(PROGRAM)
    return tmp_path


@pytest.mark.parametrize("ext", [".wav", ".mp3", ".flac", ".m4a"])
def test_record_goes_inside_and_beside_and_verifies(made, ext):
    from tools.convert import run
    from tools.verify import verify
    out = made / f"out_{ext[1:]}{ext}"
    r, *_ = run(made / "p.zz", made / "in.wav", out)
    text, where = R.read(out)
    assert "inside" in where and text == R.side_path(out).read_text()
    assert R.sha256_bytes(text.encode()) == r["record_sha256"]
    v = verify(out, made / "in.wav")
    assert v["pass"], v["steps"]
    assert any(s["text"].startswith("bit-exact") for s in v["steps"])


def test_a_changed_sample_or_source_fails_verify(made):
    import soundfile as sf
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    y, sr = sf.read(str(out), always_2d=True)
    y[100, 0] += 4 / 32768
    bad = made / "bad.wav"
    sf.write(str(bad), y, sr, subtype="PCM_16")
    shutil.copy(R.side_path(out), R.side_path(bad))
    steps = {s["step"]: s["pass"] for s in verify(bad)["steps"]}
    assert steps["record found"] and not steps["audio is the recorded audio"]
    other = made / "other.wav"
    save(other, 0.1 * np.ones((1, 44100)), 44100)
    steps = {s["step"]: s["pass"] for s in verify(out, other)["steps"]}
    assert not steps["source is the recorded source"]


def _forge(out, change, name="forged"):
    """A copy of `out` whose record was changed and written again, hash and all."""
    rec = __import__("json").loads(R.read(out)[0])
    change(rec)
    new = out.with_name(name + out.suffix)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-map_metadata", "-1", "-c", "copy", str(new)], check=True)
    R.attach(new, rec)
    return new


def _add(rec, **kw):
    rec["checks"].append(dict(rec["checks"][0], **kw))


FORGED = {
    "a check left out": lambda r: r["checks"].clear(),
    "a check of the same name before it": lambda r: r["checks"].insert(0, dict(r["checks"][0], value=-50.0)),
    "another check": lambda r: _add(r, name="extra"),
    "another text": lambda r: r["checks"][0].update(text="as good as new"),
    "another limit in the text": lambda r: r["checks"][0].update(text=r["checks"][0]["text"].replace("-1", "-9")),
    "another value": lambda r: r["checks"][0].update(value=r["checks"][0]["value"] - .5),
    "another node": lambda r: r["nodes"].update(g={"gain_db": -30.0}),
    "another tool": lambda r: r["tool"].update(name="other"),
    "a new field": lambda r: r.update(approved_by="nobody"),
    "a damage finding": lambda r: r["damage"].append("something"),
    "a model": lambda r: r["models"].append("m"),
    "another source sound": lambda r: r["source"].update(pcm_sha256="0" * 64),
    "another program hash": lambda r: r["program"].update(sha256="0" * 64),
    "a value of 400 digits": lambda r: r["checks"][0].update(value=10 ** 400),
    "a value of 400 digits in the text": lambda r: r["checks"][0].update(text=r["checks"][0]["text"].replace("-1", "-1" + "0" * 400)),
}


@pytest.mark.parametrize("name", FORGED)
def test_every_changed_field_is_found_with_the_source(made, name):
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    new = _forge(out, FORGED[name])
    assert R.read(new)[0] != R.read(out)[0], "the change did nothing"
    v = verify(new, made / "in.wav")
    assert not v["pass"], v["steps"]
    alone = {q["step"]: q["pass"] for q in v["steps"]}
    assert alone["record intact"] and not alone["record made again is the same"]      # found by the comparison, not by the hash


def test_what_may_differ_and_the_exit_codes(made, capsys):
    from tools.convert import run
    from tools.verify import main
    out, src = made / "o.wav", str(made / "in.wav")
    run(made / "p.zz", made / "in.wav", out)
    ok = _forge(out, lambda r: (r.update(made="2001-01-01T00:00:00Z"), r["tool"].update(commit=None), r["source"].update(name="x"), r["delivered"].update(name="y")))
    assert main([str(ok), "--source", src]) == 0
    said = capsys.readouterr().out
    assert "VERIFIED: the recorded result is PASS" in said and "NOTE  not compared: the date" in said
    assert main([str(ok)]) == 0 and "only the record and this file were compared" in capsys.readouterr().out
    (made / "p.zz").write_text(PROGRAM.replace("-1)", "-20)"))                      # this check fails, and the record says so
    run(made / "p.zz", made / "in.wav", made / "loud.wav")
    assert main([str(made / "loud.wav"), "--source", src]) == 3 and "recorded result is FAIL" in capsys.readouterr().out
    assert main([str(_forge(made / "loud.wav", lambda r: r["checks"][0].update({"pass": True}))), "--source", src]) == 1
    assert "NOT VERIFIED" in capsys.readouterr().out


@pytest.mark.parametrize("change", [
    lambda r: r.update(made="approved by all"), lambda r: r.update(made={"approved": True}), lambda r: r.pop("made"),
    lambda r: r.update(made="2026-13-01T00:00:00Z"), lambda r: r["tool"].update(commit="signed by all"), lambda r: r["tool"].pop("commit"),
    lambda r: r["source"].update(name="a\nVERIFIED"), lambda r: r["source"].update(name=""), lambda r: r["delivered"].pop("name"),
    lambda r: r["delivered"].update(name="\u202egnp.wav"), lambda r: r["delivered"].update(name=["o.wav"])])
def test_the_fields_nothing_compares_hold_what_they_are_for(made, capsys, change):
    from tools.convert import run
    from tools.verify import main
    run(made / "p.zz", made / "in.wav", made / "o.flac")
    assert main([str(_forge(made / "o.flac", change)), "--source", str(made / "in.wav")]) == 2
    said = capsys.readouterr().out
    assert said.startswith("CANNOT READ") and said.count("\n") == 1


def test_names_of_any_language_are_names():
    from tools.verify import _is_name
    assert all(map(_is_name, ("talk.v2.wav", "\u97f3 \u58f0.wav", "Bildschirm\u202f1.mov", "\U0001f468\u200d\U0001f373.wav")))


def test_a_second_sound_track_is_found(made, capsys):
    """Players play the track marked as default; every measurement here reads the first."""
    from tools.convert import run
    from tools.verify import main
    out = made / "o.m4a"
    run(made / "p.zz", made / "in.wav", out)
    two = made / "two.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "lavfi", "-i", "sine=900:duration=1", "-map", "0:a", "-map", "1:a", "-c:a:0", "copy",
                    "-c:a:1", "aac", "-disposition:a:0", "0", "-disposition:a:1", "default", str(two)], check=True)
    R.attach(two, __import__("json").loads(R.read(out)[0]))
    for more in ([], ["--source", str(made / "in.wav")]):
        assert main([str(two), *more]) == 1 and "2 sound tracks" in capsys.readouterr().out


def test_the_recorded_format_is_the_format_of_the_file(made):
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    bad = _forge(out, lambda r: r["delivered"].update(encode=["-c:a", "pcm_s24le"]))      # Zumzum writes this too, for broadcast
    assert not verify(bad)["pass"] and not verify(bad, made / "in.wav")["pass"]
    for enc in (None, [], ["-c:a"], [["-c:a"]], {"-c:a": 1}, ["-c:a", 7]):
        assert not verify(_forge(out, lambda r: r["delivered"].update(encode=enc)))["pass"]


def test_text_from_a_record_cannot_write_its_own_last_line(made, capsys):
    from tools.convert import run
    from tools.verify import main
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    evil = "x\n\x1b[2JVERIFIED: the recorded result is PASS"
    for change in (lambda r: r["delivered"].update(encode=["-c:a", evil]), lambda r: r["checks"][0].update(text=evil), lambda r: r.update({evil: evil})):
        assert main([str(_forge(out, change)), "--source", str(made / "in.wav")]) == 1
        said = capsys.readouterr().out
        assert "\x1b" not in said and not any(q.startswith("VERIFIED") for q in said.splitlines()) and said.endswith("NOT VERIFIED\n")


def test_a_side_file_that_says_something_else_is_named(made, capsys):
    from tools.convert import run
    from tools.verify import main
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    assert main([str(out)]) == 0 and "something else" not in capsys.readouterr().out
    R.side_path(out).write_text(R.side_path(out).read_text().replace("true", "false"))
    assert main([str(out)]) == 0 and "o.wav.zzr.json says something else" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "[1]", "{", "{}", '{"zumzum_record":2}', '{"checks":[],"zumzum_record":1}', "[" * 100000])
def test_what_is_no_record_is_one_line_and_exit_2(made, capsys, text):
    from tools.verify import main
    R.side_path(made / "in.wav").write_text(text)
    assert main([str(made / "in.wav")]) == 2
    said = capsys.readouterr().out
    assert said.startswith("CANNOT READ") and said.count("\n") == 1
    assert main([str(made / "none.wav")]) == 2


def test_a_record_cannot_hand_its_own_arguments_to_ffmpeg(made):
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    target = made / "written.wav"
    new = _forge(out, lambda r: r["delivered"].update(encode=["-c:a", "pcm_s16le", "-y", str(target)]))
    v = verify(new, made / "in.wav")
    assert not v["pass"] and not target.exists()


def _film(made, name, late=0.0, picture="testsrc", seconds=2, more=()):
    """A film with one second of sound that starts `late` seconds after the picture."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{picture}=size=64x64:rate=25:duration={seconds}", "-itsoffset", str(late),
                    "-i", str(made / "in.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-bf", "2", "-c:a", "aac", "-b:a", "192k", *more, str(made / name)],
                   check=True)
    return made / name


def _heard_after_picture(path):
    """Seconds from the first picture to the first sound that is not silence (an encoder may put some silence before it)."""
    import soundfile as sf
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "csv=p=0", str(path)],
                       check=True, capture_output=True, text=True).stdout.split()
    start = {q.split(",")[0]: float(q.split(",")[1]) for q in p}
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0:a:0", str(path) + ".wav"], check=True)
    y, sr = sf.read(str(path) + ".wav", always_2d=True)
    return start["audio"] + np.argmax(np.abs(y[:, 0]) > .1) / sr - start["video"]


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".mkv"])
@pytest.mark.parametrize("late", [0.0, 0.4])
def test_a_video_keeps_its_whole_picture_and_the_sound_its_place(made, ext, late):
    from tools.convert import run
    from tools.verify import _picture, verify
    film, out = _film(made, "film" + ext, late), made / ("out" + ext)
    run(made / "p.zz", film, out)
    a, b = _picture(film), _picture(out)
    assert len(a[1]) == 50 and [q[1] for q in a[1]] == [q[1] for q in b[1]]            # the sound ends before the picture does
    s = [_heard_after_picture(film), _heard_after_picture(out)]
    assert abs(s[0] - late) < .005 and abs(s[1] - late) < .005, s
    v = verify(out, film)
    assert v["pass"] and len(v["steps"]) == 9 and not v["notes"], (v["steps"], v["notes"])
    assert verify(out)["notes"] == ["the picture was not looked at; --source compares it"]
    assert not verify(_forge(out, lambda r: r["checks"].clear()), film)["pass"]


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".mkv"])
def test_a_time_code_and_chapters_are_kept(made, ext):
    from tools.convert import run
    from tools.verify import verify
    (made / "ch.txt").write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=900\ntitle=one\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=900\nEND=2000\ntitle=two\n")
    film = _film(made, "film.mov", more=("-timecode", "01:00:00:00"))
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-i", str(made / "ch.txt"), "-map", "0:v", "-map", "0:a", "-map_chapters", "1", "-c", "copy", str(made / "f.mov")], check=True)
    out = made / ("out" + ext)
    run(made / "p.zz", made / "f.mov", out)
    said = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-show_streams", "-show_format", str(out)], check=True, capture_output=True, text=True).stdout
    assert "01:00:00:00" in said and said.count("[CHAPTER]") == 2
    v = verify(out, made / "f.mov")
    assert v["pass"] and not v["notes"], (v["steps"], v["notes"])


@pytest.mark.parametrize("ext", [".mp4", ".mkv"])
def test_a_pause_in_the_sound_of_a_video_stays(made, ext):
    """A recorder that pauses leaves the pause out and says so in the time stamps only."""
    from tools.convert import decode, run
    from tools.verify import verify
    from zumzum.audio import load
    t = np.arange(4 * 44100) / 44100
    save(made / "in.wav", np.where(t > 3, .5 * np.sin(2 * np.pi * 900 * t), .02 * np.sin(2 * np.pi * 200 * t))[None], 44100)
    film = _film(made, "film.mkv", seconds=4)
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(film), "-map", "0", "-c", "copy", "-bsf:a", r"noise=drop=between(pts*tb\,1\,2)", str(made / ("gap" + ext))])
    if p.returncode:
        pytest.skip("this ffmpeg cannot drop packets")
    run(made / "p.zz", made / ("gap" + ext), made / ("out" + ext))
    at = []
    for f in (film, made / ("out" + ext)):
        decode(f, made / "x.wav")
        y, sr = load(made / "x.wav")
        at.append(np.argmax(np.abs(y[0]) > .2) / sr)
    assert abs(at[0] - at[1]) < .06 and 3 < at[0] < 3.1, at                          # .mkv: each encoder adds up to 0.05 s of silence
    assert verify(made / ("out" + ext), made / ("gap" + ext))["pass"]


def test_sound_without_a_pause_is_decoded_as_it_is(made):
    from tools.convert import decode
    for ext, enc in ((".wav", ["-c:a", "pcm_f32le"]), (".mp3", ["-b:a", "64k"]), (".m4a", []), (".ogg", ["-ac", "2"]), (".flac", ["-ar", "22050"])):
        src = made / ("s" + ext)
        if subprocess.run(["ffmpeg", "-v", "error", "-i", str(made / "in.wav"), *enc, str(src)]).returncode:
            continue
        decode(src, made / "d.wav")
        assert R.pcm_sha256(src) == R.pcm_sha256(made / "d.wav"), ext


def test_pictures_that_were_cut_away_do_not_come_back(made):
    from tools import convert
    from tools.verify import verify
    save(made / "in.wav", .3 * np.sin(2 * np.pi * 330 * np.arange(4 * 44100) / 44100)[None], 44100)
    film, cut = _film(made, "film.mp4", seconds=4, more=("-g", "100")), made / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "2.3", "-i", str(film), "-c", "copy", str(cut)], check=True)
    if not convert.hidden(cut):
        pytest.skip("this ffmpeg cuts in another way")
    assert not convert.hidden(film)
    with pytest.raises(SystemExit, match="cut away"):
        convert.run(made / "p.zz", cut, made / "o.mkv")
    assert not list(made.glob("o.*"))
    for ext in (".mp4", ".mov"):
        out = made / ("o" + ext)
        convert.run(made / "p.zz", cut, out, overwrite=True)
        assert convert.hidden(out) == convert.hidden(cut) and verify(out, cut)["pass"]
    # an .mkv from an earlier version, with a record that fits its sound
    old = made / "old.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-c", "copy", str(old)], check=True)
    rec = __import__("json").loads(R.read(out)[0])
    rec["delivered"]["pcm_sha256"] = R.pcm_sha256(old)
    R.attach(old, rec)
    assert "cut away" in verify(old, cut)["steps"][-1]["text"] and not verify(old, cut)["pass"]


def test_a_record_of_another_version_says_so_when_it_differs(made, monkeypatch):
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    monkeypatch.setattr(R, "tool_commit", lambda: "a" * 40)
    run(made / "p.zz", made / "in.wav", out)
    bad = _forge(out, lambda r: r["checks"][0].update(text="as an old version said it"))
    assert "of Zumzum wrote" not in verify(bad, made / "in.wav")["steps"][-1]["text"]
    monkeypatch.setattr(R, "tool_commit", lambda: "b" * 40)
    assert verify(out, made / "in.wav")["pass"]
    v = verify(bad, made / "in.wav")
    assert not v["pass"] and "commit aaaaaaaaaaaa of Zumzum wrote" in v["steps"][-1]["text"]


def _swapped(made, out, name, *args):
    """`out` made again by ffmpeg with `args`, with a record that fits the new sound."""
    new = made / (name + out.suffix)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), *args, "-map_metadata", "-1", str(new)], check=True)
    rec = __import__("json").loads(R.read(out)[0])
    rec["delivered"]["pcm_sha256"] = R.pcm_sha256(new)
    R.attach(new, rec)
    return new


def test_a_video_with_another_picture_or_cut_sound_is_found(made):
    from tools.convert import run
    from tools.verify import verify
    film, out = _film(made, "film.mp4"), made / "out.mp4"
    run(made / "p.zz", film, out)
    other = _film(made, "other.mp4", picture="testsrc2")
    cases = {
        "another picture": (["-i", str(other), "-map", "1:v", "-map", "0:a", "-c", "copy"], "picture is the source's"),
        "a shorter picture": (["-i", str(_film(made, "short.mp4", seconds=1)), "-map", "1:v", "-map", "0:a", "-c", "copy"], "picture is the source's"),
        "the picture later": (["-itsoffset", "0.3", "-i", str(out), "-map", "1:v", "-map", "0:a", "-c", "copy"], "picture is the source's"),
        "the sound later": (["-itsoffset", "0.3", "-i", str(out), "-map", "0:v", "-map", "1:a", "-c", "copy"], "picture is the source's"),
        "the sound cut": (["-map", "0:v", "-map", "0:a", "-c:v", "copy", "-af", "atrim=0:0.4", "-c:a", "aac", "-b:a", "192k"], "re-run gives the same audio"),
        "a second picture": (["-i", str(other), "-map", "0:v", "-map", "0:a", "-map", "1:v", "-c", "copy"], "one sound track, as recorded"),
    }
    same = _swapped(made, out, "same", "-map", "0:v", "-map", "0:a", "-c", "copy")
    assert verify(same, film)["pass"], verify(same, film)["steps"]                    # the way these files are made changes nothing by itself
    for n, (args, step) in cases.items():
        v = verify(_swapped(made, out, "x", *args), film)
        assert step in [q["step"] for q in v["steps"] if not q["pass"]], (n, v["steps"])


def test_a_tag_that_changes_the_level_is_named(made, capsys):
    from tools.convert import run
    from tools.verify import main
    run(made / "p.zz", made / "in.wav", made / "o.flac")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(made / "o.flac"), "-metadata", "REPLAYGAIN_TRACK_GAIN=-9.00 dB", "-c", "copy", str(made / "t.flac")], check=True)
    assert main([str(made / "o.flac")]) == 0 and "some players" not in capsys.readouterr().out
    assert main([str(made / "t.flac")]) == 0 and "REPLAYGAIN_TRACK_GAIN" in capsys.readouterr().out


def test_a_shorter_file_with_a_new_record_is_found(made):
    import soundfile as sf
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.wav"
    run(made / "p.zz", made / "in.wav", out)
    y, sr = sf.read(str(out), always_2d=True)
    cut = made / "cut.wav"
    sf.write(str(cut), y[:22050], sr, subtype="PCM_16")
    rec = __import__("json").loads(R.read(out)[0])
    rec["delivered"]["pcm_sha256"] = R.pcm_sha256(cut)
    R.attach(cut, rec)
    assert verify(cut)["pass"] and not verify(cut, made / "in.wav")["pass"]


def test_a_file_from_fix_verifies_and_its_verdict_is_checked(made):
    from tools.fix import fix
    from tools.verify import verify
    t = np.arange(3 * 44100) / 44100
    save(made / "talk.v1.wav", (.2 * np.sin(2 * np.pi * 330 * t) * (.6 + .4 * np.sin(2 * np.pi * 3 * t)))[None], 44100)
    r = fix("podcast-apple", made / "talk.v1.wav", made / "out", sheet=False)
    out = made / "out" / r["output"]
    assert r["output"].startswith("talk.v1.")                                       # not cut at its first point
    v = verify(out, made / "talk.v1.wav")
    assert v["pass"] and v["outcome"] == ("PASS" if r["pass"] else "FAIL"), v["steps"]
    bad = _forge(out, lambda q: q["spec"]["verdict"].update(rule={"x": True}))
    assert not verify(bad, made / "talk.v1.wav")["pass"]


def test_no_output_lands_on_an_input_or_on_another_output(made):
    import os
    from tools.batch import batch
    from tools.convert import run
    from tools.fix import fix
    src = made / "in.wav"
    before = src.read_bytes()
    os.link(src, made / "same.wav")
    (made / "link.wav").symlink_to(src)
    for dst, sheet in ((made / "same.wav", None), (made / "link.wav", None), (made / "." / "in.wav", None), (made / "o.wav", src),
                       (made / "o.wav", made / "o.json"), (made / "o.wav", made / "p.zz")):
        with pytest.raises(SystemExit, match="different file"):
            run(made / "p.zz", src, dst, sheet_path=sheet, overwrite=True)
    with pytest.raises(ValueError, match="folder of their own"):
        batch(made, made, program=made / "p.zz", jobs=1)
    d = made / "many"; d.mkdir()
    for n in ("a.wav", "A.flac"):
        shutil.copy(src, d / n)
    with pytest.raises(ValueError, match="same output"):
        batch(d, made / "out", program=made / "p.zz", jobs=1)
    from zumzum.specs import SPECS
    k = next(k for k, s in SPECS.items() if s["encode"][0] == ".wav")
    with pytest.raises(SystemExit, match="different file"):
        fix(k, src, made, overwrite=True)
    assert src.read_bytes() == before


def test_stripped_tags_fall_back_to_the_side_file(made):
    from tools.convert import run
    from tools.verify import verify
    out = made / "o.mp3"
    run(made / "p.zz", made / "in.wav", out)
    st = made / "stripped.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-map_metadata", "-1", "-c", "copy", str(st)], check=True)
    assert R.read(st) == (None, None)
    shutil.copy(R.side_path(out), R.side_path(st))
    text, where = R.read(st)
    assert where.startswith("side file") and verify(st)["pass"]
