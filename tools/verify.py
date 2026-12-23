"""Check a Zumzum output against its repair record, and optionally re-run it from the source.

    python tools/verify.py out.mp3 [--source in.ogg]

1. Finds the record (inside the file, else <out>.zzr.json) and checks it is canonical and matches the hash stored
   next to it (the tag / bext description), when there is one.
2. Decodes the output and compares its PCM hash with the record's: the file holds the audio the record describes.
3. With --source: checks the source's hash, re-runs the program (checker, engine, the recorded encode), compares the
   re-made output with the delivered one (same length and PCM hash; else the difference must be under -90 dB of the
   output), makes the whole record again and compares every field of it.
Without --source the record is only compared with the file: whoever changes both is not found out.

Exit 0: VERIFIED and the recorded result is PASS. 3: VERIFIED, but the recorded result is FAIL. 1: NOT VERIFIED.
2: a file or a record that cannot be read.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from zumzum import record as R  # noqa: E402

MAX_DIFF_DB = -90.0
VALUE_TOL = 0.01
MAX_GAP_S = 0.1                                                           # a decoder may add or drop a few ms at the ends
VIDEO = (".mp4", ".mov", ".mkv")
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?")


class Unreadable(ValueError):
    """A file or a record that cannot be read at all."""


def _tags(path):
    """The tags of a file and of its streams, or None when it cannot be read."""
    p = Path(path)
    probe = subprocess.run(["ffprobe", "-v", "error", *R._local(p), "-show_entries", "format_tags:stream_tags",
                            "-of", "json"], capture_output=True, text=True)
    if probe.returncode:
        return None
    d = json.loads(probe.stdout or "{}")
    tags = dict((d.get("format") or {}).get("tags") or {})
    for s in d.get("streams") or []:
        tags.update(s.get("tags") or {})
    return tags


def _embedded_sha(path):
    for k, v in (_tags(path) or {}).items():
        if k.upper() == R.TAG_SHA:
            return v
        if k.lower() == "comment" and v.startswith("Zumzum repair record "):  # BWF bext description
            return v.split()[-1]
    return None


def _decode(path, tmp, name):
    from tools.convert import ffmpeg, local, probe
    from zumzum.audio import load
    wav = Path(tmp) / f"dec_{name}.wav"
    most, sr0, ch0 = probe(path)
    ffmpeg(*local(path), "-map", "0:a:0", "-vn", "-t", f"{most:.3f}", "-ar", str(sr0), "-ac", str(ch0),
           "-c:a", "pcm_f32le", str(wav))
    return load(wav)


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _same_text(a, b):
    """The same words, and every number the same within one unit of its last digit (another computer may round it the other
    way) or within VALUE_TOL, whichever is more."""
    if a == b:
        return True
    if NUMBER.split(a) != NUMBER.split(b):
        return False
    for x, y in zip(NUMBER.findall(a), NUMBER.findall(b)):
        digit = 10.0 ** -min(len(q.partition(".")[2]) for q in (x, y))
        if x != y and ("." not in x + y or abs(float(x) - float(y)) > max(VALUE_TOL, digit) * 1.001):
            return False
    return True


def differences(a, b, where=""):
    """The places where the recorded value `a` and the one made again `b` differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{where}{k}: only in the {'record' if k in a else 'record made again'}" for k in sorted(set(a) ^ set(b))]
        return out + [d for k in sorted(set(a) & set(b)) for d in differences(a[k], b[k], f"{where}{k}.")]
    at = where.rstrip(".")
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{at}: {len(a)} in the record, {len(b)} made again"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{where}{i + 1}.")]
    if _number(a) and _number(b):
        same = a == b or (a != a and b != b) or abs(a - b) <= max(VALUE_TOL, 1e-6 * abs(b))
    else:
        same = _same_text(a, b) if isinstance(a, str) and isinstance(b, str) else type(a) is type(b) and a == b
    return [] if same else [f"{at}: {str(a)[:60]!r} in the record, {str(b)[:60]!r} made again"]


def _form(rec):
    """What is wrong with the form of a record, or None."""
    if not isinstance(rec, dict) or rec.get("zumzum_record") != R.VERSION:
        return f"not a Zumzum repair record of version {R.VERSION}"
    for k, t in (("source", dict), ("program", dict), ("delivered", dict), ("checks", list), ("damage", list)):
        if not isinstance(rec.get(k), t):
            return f"the record has no usable {k!r}"
    for k, q in (("source", "sha256"), ("program", "text"), ("program", "sha256"), ("delivered", "pcm_sha256")):
        if not isinstance(rec[k].get(q), str):
            return f"the record has no usable {k}.{q}"
    if not all(isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("pass"), bool) for c in rec["checks"]):
        return "the record has a check without a name or a result"
    return None


def _outcome(rec):
    """PASS or FAIL: what the record itself says about the file."""
    v = rec["spec"].get("verdict") if isinstance(rec.get("spec"), dict) else None
    rules = v.get("rule") if isinstance(v, dict) else None
    good = all(rules.values()) if isinstance(rules, dict) else "spec" not in rec
    return "PASS" if good and all(c["pass"] for c in rec["checks"]) and not rec["damage"] else "FAIL"


def verify(out, source=None):
    """-> {"pass", "outcome" (PASS, FAIL or None), "steps", "record"}. Raises Unreadable for what is no record."""
    out = Path(out)
    steps = []

    def step(name, ok, text):
        steps.append({"step": name, "pass": bool(ok), "text": text})
        return ok

    if not out.is_file():
        raise Unreadable(f"{out}: no such file")
    try:
        text, where = R.read(out)
    except (OSError, ValueError) as e:
        raise Unreadable(f"{out}: the record cannot be read ({e})") from None
    if not step("record found", text is not None, where or "no record inside the file and no side file"):
        return {"pass": False, "outcome": None, "steps": steps}
    try:
        rec = json.loads(text)
        wrong = _form(rec)
        same = not wrong and R.canonical(rec) == text
    except (ValueError, RecursionError) as e:
        wrong = f"not JSON ({str(e)[:80]})"
    if wrong:
        raise Unreadable(f"{out}: {wrong}")
    digest = R.sha256_bytes(text.encode("utf-8", "replace"))
    stored = _embedded_sha(out)
    step("record intact", same and (stored is None or stored == digest),
         f"sha256 {digest[:16]}..; " + ("stored hash matches" if stored == digest else
                                         "no stored hash to compare (side file only)" if stored is None
                                         else f"stored hash {stored[:16]}.. DIFFERS"))
    prog = R.sha256_bytes(rec["program"]["text"].encode("utf-8", "replace"))
    step("program is the hashed program", prog == rec["program"]["sha256"], f"sha256 {prog[:16]}..")
    try:
        pcm = R.pcm_sha256(out)
    except subprocess.CalledProcessError:
        raise Unreadable(f"{out}: the audio cannot be decoded") from None
    step("audio is the recorded audio", pcm == rec["delivered"]["pcm_sha256"],
         f"decoded PCM sha256 {pcm[:16]}.. vs recorded {rec['delivered']['pcm_sha256'][:16]}..")
    if source is not None:
        source = Path(source)
        if not source.is_file():
            raise Unreadable(f"{source}: no such file")
        sha = R.sha256_file(source)
        if step("source is the recorded source", sha == rec["source"]["sha256"],
                f"{source.name}: sha256 {sha[:16]}.. vs recorded {rec['source']['sha256'][:16]}.."):
            steps.extend(_rerun(rec, source, out))
    gain = sorted(k for k in _tags(out) or {} if k.upper().startswith(("REPLAYGAIN_", "R128_")))
    return {"pass": all(s["pass"] for s in steps), "outcome": _outcome(rec), "steps": steps, "record": rec, "gain_tags": gain}


def _encode(rec, ext):
    """The recorded encoder arguments when they are ones Zumzum writes for this kind of file, else None: nothing else from a
    record may reach ffmpeg."""
    from tools.convert import AUDIO
    from zumzum.specs import SPECS
    known = [AUDIO[k] for k in AUDIO if k == ext] + [s["encode"][1:] for s in SPECS.values() if s["encode"][0] == ext]
    known += [["-c:a", "aac", "-b:a", "192k"]] if ext in VIDEO else []
    enc = rec["delivered"].get("encode")
    return enc if enc in [list(k) for k in known] else None


def _rerun(rec, source, out):
    from tools.convert import ffmpeg, local
    from zumzum.audio import save
    from zumzum.checker import check
    from zumzum.engine import render
    from zumzum.errors import CheckError
    from zumzum.measure import damage, run_checks
    steps = []
    ext = out.suffix.lower()
    enc = _encode(rec, ext)
    if enc is None:
        return [{"step": "re-run", "pass": False, "text": f"the recorded encoder arguments are not ones Zumzum uses for {ext}"}]
    with tempfile.TemporaryDirectory() as tmp:
        x, sr = _decode(source, tmp, "source")
        try:
            prog = check(rec["program"]["text"], duration=x.shape[1] / sr, sr=sr)
            outs, info = render(prog, x, sr)
        except (CheckError, ValueError) as e:
            return [{"step": "re-run", "pass": False, "text": f"the recorded program does not run: {str(e)[:200]}"}]
        y = outs[prog.output]
        # the audio of a video is made again alone; the video's own length may cut a last part of it
        wav, again = Path(tmp) / "out.wav", Path(tmp) / ("again" + (".m4a" if ext in VIDEO else ext))
        save(wav, y, sr)
        ffmpeg(*local(wav), *enc, str(again))
        if R.pcm_sha256(again) == rec["delivered"]["pcm_sha256"]:
            steps.append({"step": "re-run gives the same audio", "pass": True, "text": "bit-exact (same PCM hash)"})
        else:
            a, sa = _decode(again, tmp, "again")
            b, sb = _decode(out, tmp, "delivered")
            n = min(a.shape[1], b.shape[1])
            alike = a.shape[0] == b.shape[0] and sa == sb and n > 0
            d = 10 * np.log10(max(np.sum((a[:, :n] - b[:, :n]) ** 2), 1e-30) / max(np.sum(b[:, :n] ** 2), 1e-30)) if alike else np.inf
            gap = (b.shape[1] - a.shape[1]) / sa
            fits = abs(gap) <= MAX_GAP_S if ext not in VIDEO else gap <= MAX_GAP_S
            steps.append({"step": "re-run gives the same audio", "pass": bool(alike and fits and d <= MAX_DIFF_DB),
                          "text": f"not bit-exact; difference {d:.1f} dB of the output (allowed <= {MAX_DIFF_DB:g}), "
                                  f"length {gap:+.3f} s" if alike else "another sample rate, channel count or no audio"})
        res = [{k: (bool(v) if k == "pass" else (None if v is None else float(v)) if k == "value" else v) for k, v in r.items()}
               for r in run_checks(prog, x, outs, sr)]
        extra, delivered = {}, {}
        if "spec" in rec:                                                 # written by tools/fix.py
            from zumzum.specs import SPECS, measure_all, verdict
            name = rec["spec"].get("name") if isinstance(rec["spec"], dict) else None
            if name in SPECS:
                delivered = measure_all(*_decode(out, tmp, "measured"))
                extra = {"spec": {"name": name, "rule": SPECS[name]["source"], "verdict": verdict(name, delivered)}}
        new = json.loads(R.canonical(R._plain(R.make(source, rec["program"]["text"], res, damage(x, y, prog, sr), out, enc,
                                                    delivered=delivered, nodes=info, extra=extra))))
    old = json.loads(R.canonical(rec))
    for q in (old, new):                                                  # see NOTE
        q.pop("made", None)
        q["source"].pop("name", None)
        q["delivered"].pop("name", None)
        if isinstance(q.get("tool"), dict):
            q["tool"].pop("commit", None)
    bad = differences(old, new)
    steps.append({"step": "record made again is the same", "pass": not bad,
                  "text": f"every field, {len(res)} checks; numbers within {VALUE_TOL:g}" if not bad
                  else "; ".join(bad[:8]) + (f"; and {len(bad) - 8} more" if len(bad) > 8 else "")})
    return steps


NOTE = {True: "NOTE  not compared: the date, the version of the code, the names of the files",
        False: "NOTE  only the record and this file were compared; with --source the edit is made again and every field checked"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="check a Zumzum output against its repair record")
    ap.add_argument("output")
    ap.add_argument("--source")
    a = ap.parse_args(argv)
    try:
        r = verify(a.output, a.source)
    except (Unreadable, SystemExit, OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"CANNOT READ: {' '.join(str(e).split())}")
        return 2
    for s in r["steps"]:
        print(f"{'PASS' if s['pass'] else 'FAIL'}  {s['step']}: {s['text']}")
    print(NOTE[a.source is not None])
    if r.get("gain_tags"):
        print(f"NOTE  some players change the level by these tags, which Zumzum did not write: {', '.join(r['gain_tags'])}")
    if not r["pass"]:
        print("NOT VERIFIED")
        return 1
    print(f"VERIFIED: the recorded result is {r['outcome']}")
    return 0 if r["outcome"] == "PASS" else 3


if __name__ == "__main__":
    sys.exit(main())
