"""Compare instruments with a reference, hit by hit: one text file in, one picture and one file of numbers per sheet out.

    python tools/match.py FILE.match.toml OUT_DIR
    python tools/match.py --check FILE.match.toml        # only check the file, its recordings and its hits

The file names the recordings, the hits and the places to follow; docs/guide.md explains it and
examples/match/example.match.toml is a complete one. Everything is checked before the first sheet is drawn. Nothing is
edited: the sheets say what differs, not what is better.
"""

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zumzum import match_file  # noqa: E402
from zumzum.errors import CheckError  # noqa: E402


def lines(v):
    """The numbers of one sheet as a few lines of text."""
    out = [f"{v['name']}: {len(v['hits'])} hits, level {v['level_db']:+.1f} dB, {v['shift_ms']:+g} ms"]
    for q in v["changes"]:
        out.append(f"  {q['where']}, {q['hz'][0]:g}-{q['hz'][1]:g} Hz, {q['ms'][0]} to {q['ms'][1]} ms: {q['db']:+.1f} dB")
    far = [(i, v["harmonics_db"][i - 1]) for i in v.get("harmonics_count", ())]
    if far:
        out.append("  harmonics (1 = the note itself): " + ", ".join(f"{i} {d:+.1f} dB" for i, d in far))
    if v["too_few_hits"]:
        out.append(f"  TOO FEW HITS TO KNOW ({v['hits_used']}): the numbers are only shown")
    elif v["too_far_off_ms"]:
        out.append(f"  NOT LINED UP: ours is more than 30 ms {'late' if v['too_far_off_ms'] < 0 else 'early'}; move it, then draw the sheet again")
    elif not v["changes"]:
        out.append(f"  no {'other ' if far else ''}difference of 3 dB or more that counts in the table")
    for who in ("reference", "ours"):
        at = [q["hit"] for q in v["silent_hits"] if q["where"] == who]
        if at:
            out.append(f"  silent in {who} only: {len(at)} of {len(v['hits'])} hits ({', '.join(at[:8])}{' ...' if len(at) > 8 else ''})")
    if v["odd_hits"]:
        out.append("  single hits unlike the others: " + ", ".join(f"{q['hit']} {q['db']:+.0f} dB" for q in v["odd_hits"][:8]))
    for p in v["places"]:
        if p["median_gap_db"] is None:
            continue
        out.append(f"  {p['name']}: {p['median_gap_db']:+.1f} dB" + (f" ({p['says']})" if p["says"] else "") + ("" if p["checked_gap_db"] is None else f", separated {p['checked_gap_db']:+.1f} dB"))
    if v["check_likeness"] is not None and not v["check_used"]:
        out.append(f"  WARNING: the separated copy is not this part (likeness {v['check_likeness']:.2f}): it was not used")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true", help="only check, draw nothing")
    a = ap.parse_args(argv)
    if (a.out is None) != a.check:
        ap.error("give either OUT_DIR or --check")
    try:
        plan = match_file.load(a.file)
    except CheckError as e:
        print(f"{len(e.problems)} problem(s), nothing was drawn:", *("  " + p for p in e.problems), sep="\n", file=sys.stderr)
        return 2
    if a.check:
        for s in plan["sheets"]:
            print(f"{s['name']}: {len(s['times'])} hits: {' '.join(s['labels'])}")
        return 0
    out = Path(a.out)
    try:
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out):
            pass
    except (OSError, ValueError) as e:
        print(f"{a.out}: cannot write into this folder ({getattr(e, 'strerror', None) or e}). Nothing was drawn.", file=sys.stderr)
        return 2
    match_file.draw(plan, out, say=lambda s, v: print(*lines(v), sep="\n", flush=True))
    print("Numbers are ours minus the reference. Listen before you change anything.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
