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


def test_the_audio_of_a_video_is_made_again_too(made):
    from tools.convert import run
    from tools.verify import verify
    film = made / "film.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=1", "-i", str(made / "in.wav"),
                    "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "192k", str(film)], check=True)
    out = made / "out.mp4"
    run(made / "p.zz", film, out)
    v = verify(out, film)
    assert v["pass"] and len(v["steps"]) == 7, v["steps"]
    bad = _forge(out, lambda r: r["checks"].clear())
    assert not verify(bad, film)["pass"]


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
