"""AGENTS.md must work as written: its program and its commands run here on a sound made on the spot."""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tools import convert

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
SR = 22050


def program():
    return next(b for b in re.findall(r"```\n(.*?)```", TEXT, re.S) if b.startswith("zumzum 0.1"))


def talk():
    """Bursts of a gliding buzz with formants for a voice, silent where the program's noise and pause spans are; and hiss."""
    from scipy import signal
    rng, t = np.random.default_rng(9), np.arange(int(16 * SR)) / SR
    pitch = 130 + 25 * np.sin(2 * np.pi * .4 * t)
    x = signal.sawtooth(2 * np.pi * np.cumsum(pitch) / SR)
    v = sum(signal.sosfilt(signal.butter(2, [f / 1.2, f * 1.2], "band", fs=SR, output="sos"), x) for f in (500, 1500, 2500))
    words = np.convolve((np.sin(2 * np.pi * 2.1 * t) > -.4) & (t > 3) & ~((t > 12) & (t < 13.2)), np.ones(400) / 400, "same")
    v = v * words / np.abs(v).max() * .5
    return v, v + rng.normal(0, .012, len(t))


def test_every_file_it_names_is_there():
    for name in set(re.findall(r"\]\((?!http)([^)#]+)\)", TEXT)) | set(re.findall(r"(?:python )(tools/\w+\.py)", TEXT)):
        assert (ROOT / name).exists(), name


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_its_program_takes_the_noise_and_a_noise_span_with_words_fails(tmp_path, monkeypatch, capsys):
    clean, noisy = talk()
    sf.write(tmp_path / "talk.wav", noisy, SR)

    def go(text, name):
        (tmp_path / f"{name}.zz").write_text(text, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["convert.py", str(tmp_path / f"{name}.zz"), str(tmp_path / "talk.wav"),
                                          str(tmp_path / f"{name}.wav"), "--removed", str(tmp_path / f"{name}_removed.wav")])
        with pytest.raises(SystemExit) as e:
            convert.main()
        return e.value.code, capsys.readouterr().out
    code, out = go(program(), "fan")
    assert code == 0 and "PASS noise_down" in out and "PASS voice_kept" in out, out
    gone = sf.read(tmp_path / "fan_removed.wav")[0]
    assert abs(gone @ clean) / (clean @ clean) < .1          # the removed sound holds next to nothing of the voice
    code, out = go(program().replace("0.3..2.7", "3.3..5.7"), "words")
    assert code == 1 and "FAIL voice_kept" in out, out


def test_its_way_to_turn_moments_down_is_a_valid_program():
    from zumzum.checker import check
    lines = ["zumzum 0.1", re.search(r"`(analysis stft\([^`]*)`", TEXT)[1], re.search(r"`(sel p1 = [^`]*)`", TEXT)[1],
             re.search(r"`(node down1 = [^`]*)`", TEXT)[1], "node down2 = gain(db: -2) at p1",
             re.search(r"`(layer main = down1[^`]*)`", TEXT)[1]]
    assert check("\n".join(lines) + "\n").layers == [("main", ["down1", "down2"])]


def test_keep_with_a_noise_judges_the_voice_and_not_the_noise_under_it():
    from zumzum.checker import check
    from zumzum.errors import CheckError
    from zumzum.engine import render
    from zumzum.measure import run_checks
    clean, noisy = talk()

    def result(node, noise=", noise: pause", x=noisy):
        prog = check("zumzum 0.1\nsel pause = time(t_s: 12.3..12.9)\nsel fan = time(t_s: 0.3..2.7)\nsel voice = band(f_hz: 200..4000)\n"
                     f"node a = {node}\nlayer main = a\ncheck k = keep(at: voice, tol_db: 2{noise})\n", duration=len(x) / SR, sr=SR)
        return run_checks(prog, x[None], render(prog, x[None], SR)[0], SR)[0]
    few = np.arange(len(clean)) < 4.5 * SR                          # a few words, then a long stretch of the noise alone
    loud = clean * few + (noisy - clean) * 2
    good = "denoise(mode: logmmse, profile: fan, reduce_db: 15)"
    plain, fair = result(good, "", loud), result(good, x=loud)
    assert abs(plain["value"]) > 2 > abs(fair["value"]) and fair["pass"] and "6 dB or more over the noise in pause (" in fair["text"]
    assert result("gain(db: -3) at voice")["value"] == pytest.approx(-3, abs=.05)      # a loss of the voice itself is seen in full
    assert not result("denoise(mode: logmmse, profile_t_s: 3.3..5.7, reduce_db: 15)")["pass"]
    nothing = result("gain(db: 0)", x=noisy - clean)
    assert not nothing["pass"] or abs(nothing["value"]) < .01       # noise alone: chance cells or none, never a loss
    with pytest.raises(CheckError, match="no sel named"):
        check("zumzum 0.1\nsel v = band(f_hz: 200..400)\nnode a = gain(db: 0)\nlayer main = a\ncheck k = keep(at: v, noise: no)\n")


def test_keep_with_a_noise_says_nothing_to_judge_only_when_it_is_true():
    from zumzum.checker import check
    from zumzum.engine import render
    from zumzum.measure import run_checks
    _, noisy = talk()

    def result(band, node):
        prog = check(f"zumzum 0.1\nsel pause = time(t_s: 12.3..12.9)\nsel v = band(f_hz: {band})\nnode a = {node}\nlayer main = a\n"
                     "check k = keep(at: v, tol_db: 2, noise: pause)\n", duration=len(noisy) / SR, sr=SR)
        return run_checks(prog, noisy[None], render(prog, noisy[None], SR)[0], SR)[0]
    same = result("200..8000", "gain(db: 0)")                       # nothing changed: judged, and fine
    assert same["pass"] and same["value"] == 0 and "nothing" not in same["text"]
    for r in (result("8500..10500", "gain(db: 0)"), result("0..30", "gain(db: -10)")):      # no voice there, or no octave
        assert not r["pass"] and r["value"] is None and "nothing to judge" in r["text"]
