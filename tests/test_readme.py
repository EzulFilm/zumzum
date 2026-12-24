"""What the README shows is what the code does."""
import re
from pathlib import Path

import pytest

from zumzum.checker import check

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_check_lines_come_from_the_program():
    src = (ROOT / "examples" / "truck_beep.zz").read_text(encoding="utf-8")
    quoted = re.findall(r"^check .*$", README, re.M)
    assert len(quoted) == 2 and all(q + "\n" in src for q in quoted)
    assert check(src, duration=12.0, sr=44100).output == "main"


def test_links_and_pictures_exist():
    for link in re.findall(r"\]\(([^)#]+)\)", README):
        assert link.startswith("https://") or (ROOT / link).exists(), link


@pytest.mark.skipif(not all((ROOT / "cache" / "audio" / n).exists() for n in ("speech_whitman.ogg", "truck.ogg")),
                    reason="needs the recordings: python tools/fetch_audio.py")
def test_the_quoted_results_are_what_the_first_try_prints():
    from tools.make_examples import build
    from tools.make_readme_figures import beep_tries
    x, sr, _, _ = build("truck_beep", {n: ROOT / "cache" / "audio" / f"{n}.ogg" for n in ("speech_whitman", "truck")})
    _, (_, first, _), (_, second, _) = beep_tries(x, sr)
    assert re.findall(r"^(?:PASS|FAIL) .*$", README, re.M) == first
    assert all(q.startswith("PASS") for q in second)
