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
