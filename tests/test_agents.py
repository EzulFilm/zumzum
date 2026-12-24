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
