import json
import shutil
import sys

import numpy as np
import pytest
import soundfile as sf

from tools import measure

SR = 44100


def sound(floor_db=-60.0, level_db=-20.0, dur=6.0):
    """Quiet noise all through, and a 1 kHz tone from 2 to 4 s."""
    t = np.arange(int(dur * SR)) / SR
    x = np.random.default_rng(5).normal(0, 10 ** (floor_db / 20), len(t))
    on = (t >= 2) & (t < 4)
    return (x + on * 10 ** (level_db / 20) * np.sin(2 * np.pi * 1000 * t))[None]


def test_the_numbers_are_the_ones_put_in():
    d = measure.measure(sound(), SR)
    assert abs(d["noise_floor_dbfs"] - -60) < 1
    assert abs(d["floor_under_loud_db"] - 37) < 1.5
    assert max(d["tone_db"], key=d["tone_db"].get) in ("500", "1000") and d["tone_db"]["4000"] < -30
    assert [s for s in d["quiet_spans_s"] if s[0] < .1 and 1.8 < s[1] < 2.05] and [s for s in d["quiet_spans_s"] if s[0] > 3.95]
    assert d["loudest"][0]["dbfs"] == pytest.approx(-20, abs=.5) and 2 <= d["loudest"][0]["t_s"] < 4
    loud = measure.over(sound(), SR, -25)
    assert len(loud) == 1 and loud[0]["t_s"] == pytest.approx([2, 4], abs=.03)
    assert measure.over(sound(), SR, -10) == []
    silent = measure.measure(np.zeros((2, SR)), SR)
    assert silent["lufs"] is None and silent["loudest"] == [] and "it is silent" in measure.lines(silent, names=["a"])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_the_command_prints_two_side_by_side_and_changes_nothing(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "mine.wav", tmp_path / "wanted.wav"
    sf.write(a, sound(-40).T, SR)
    sf.write(b, sound(-60, -14).T, SR)
    before = a.read_bytes(), b.read_bytes()

    def go(*args):
        monkeypatch.setattr(sys, "argv", ["measure.py", *map(str, args)])
        measure.main()
        return capsys.readouterr().out
    out = go(a, b, "--over", -25, "--json", tmp_path / "n.json")
    row = next(q for q in out.splitlines() if q.startswith("noise floor")).split()
    assert float(row[-1]) == pytest.approx(-20, abs=.5) and float(row[-2]) == pytest.approx(-60, abs=1)
    assert "1 moments of mine.wav over -25 dBFS" in out and "score" not in out
    n = json.loads((tmp_path / "n.json").read_text())
    assert set(n) == {"recording", "example"} and len(n["recording"]["over"]) == 1
    assert "example" not in go(a)
    assert (a.read_bytes(), b.read_bytes()) == before
    (tmp_path / "text.mp3").write_text("not a sound")
    for args, words in (((a, "--json", tmp_path / "n.json"), "exists"), ((tmp_path / "no.wav",), "no such file"),
                        ((tmp_path / "text.mp3",), "can't read this as sound")):
        with pytest.raises(SystemExit) as e:
            go(*args)
        assert words in str(e.value.code)


def test_digital_silence_is_no_noise_floor_and_one_tone_is_no_hum():
    x = np.concatenate([sound(), np.zeros((1, 3 * SR))], axis=1)
    d = measure.measure(x, SR)
    assert abs(d["noise_floor_dbfs"] - -60) < 1 and d["digital_silence_s"] == pytest.approx(3, abs=.15)
    assert all(b < 6.2 for _, b in d["quiet_spans_s"]) and "digital silence: " in measure.lines(d, names=["a"])
    assert "digital silence" not in measure.lines(measure.measure(sound(), SR), names=["a"])
    t = np.arange(5 * 8000) / 8000
    tone = .3 * np.sin(2 * np.pi * 440 * t)[None]
    assert measure.measure(tone, 8000)["hum"] is None
    noise = np.random.default_rng(2).normal(0, .003, len(t))
    buzz = (sum(.05 / k * np.sin(2 * np.pi * 50 * k * t) for k in range(1, 8)) + noise)[None]
    assert measure.measure(buzz, 8000)["hum"]["f0_hz"] == pytest.approx(50, abs=.1)
