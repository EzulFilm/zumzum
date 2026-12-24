"""What the README shows is what the code does."""
import re
import shutil
from pathlib import Path

import pytest

from zumzum.checker import check

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_program_lines_come_from_the_program():
    src = (ROOT / "examples" / "truck_beep.zz").read_text(encoding="utf-8")
    real = [ln.split("#")[0].rstrip() for ln in src.splitlines()]
    quoted = re.findall(r"^(?:sel|node|check) .*$", README, re.M)
    assert quoted == [ln for ln in real if ln.startswith(("sel", "node", "check"))] and len(quoted) == 6
    assert check(src, duration=12.0, sr=44100).output == "main"


def test_links_and_pictures_exist():
    for link in re.findall(r"\]\(([^)#]+)", README):
        assert link.startswith("https://") or (ROOT / link.split("?")[0]).exists(), link


def test_the_quoted_comparison_is_what_the_example_prints(tmp_path, capsys, monkeypatch):
    import runpy
    import sys
    for p in (ROOT / "examples" / "match").iterdir():
        if p.suffix in (".py", ".toml"):
            shutil.copy(p, tmp_path)
    runpy.run_path(str(tmp_path / "make_sounds.py"))["main"](tmp_path)
    monkeypatch.setattr(sys, "argv", ["match.py", str(tmp_path / "example.match.toml"), str(tmp_path / "out")])
    from tools import match
    match.main()
    quoted = re.search(r"^kick_found: .*\n  middle.*$", README, re.M)[0]
    assert quoted in capsys.readouterr().out


@pytest.mark.skipif(not all((ROOT / "cache" / "audio" / n).exists() for n in ("speech_whitman.ogg", "truck.ogg")),
                    reason="needs the recordings: python tools/fetch_audio.py")
def test_the_quoted_results_are_what_the_first_try_prints():
    from tools.make_examples import build
    from tools.make_readme_figures import beep_tries
    x, sr, _, _ = build("truck_beep", {n: ROOT / "cache" / "audio" / f"{n}.ogg" for n in ("speech_whitman", "truck")})
    _, (_, first, _), (_, second, _) = beep_tries(x, sr)
    assert re.findall(r"^(?:PASS|FAIL) .*$", re.sub(r"\n     (?=allowed)", " ", README), re.M) == first
    assert all(q.startswith("PASS") for q in second) and "went down 25.4 dB" in second[0]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_look_changes_nothing_and_mistakes_are_one_line(tmp_path, monkeypatch, capsys):
    import sys

    import numpy as np
    import soundfile as sf

    from tools import convert
    x = np.random.default_rng(1).uniform(-.5, .5, 44100)
    sf.write(tmp_path / "in.wav", x, 44100, subtype="PCM_16")

    def run(program):
        monkeypatch.setattr(sys, "argv", ["convert.py", str(program), str(tmp_path / "in.wav"), str(tmp_path / "out.wav"),
                                          "--sheet", str(tmp_path / "s.png"), "--overwrite"])
        with pytest.raises(SystemExit) as e:
            convert.main()
        return e.value.code
    assert run(ROOT / "examples" / "look.zz") == 0 and (tmp_path / "s.png").exists()
    assert np.abs(sf.read(tmp_path / "out.wav")[0] - sf.read(tmp_path / "in.wav")[0]).max() < 1e-4
    late = run(ROOT / "examples" / "truck_beep.zz")
    assert "truck_beep.zz, line 5: sel moment: time.t_s starts at 5.28 s, after the end of the audio (1 s)" in late
    assert run(tmp_path / "none.zz").endswith("none.zz: there is no such file")
    monkeypatch.setattr(convert.shutil, "which", lambda name: None)
    assert run(ROOT / "examples" / "look.zz").startswith("ffmpeg is needed")
