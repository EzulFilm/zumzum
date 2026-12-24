"""Match sheets from one small text file (TOML): which recordings, which hits, which places. Review only, never an edit.

`load` reads the file and checks everything before anything is drawn. Unknown keys, wrong units and missing files are
reported in one list; when there are none, the hits are compared with the recordings. `draw` then makes one sheet and
one file of numbers per [[sheet]]. The format is explained in docs/guide.md; examples/match/example.match.toml is a
complete one.
"""

import json
import math
import re
import tomllib
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import soundfile as sf

from . import audio, match, production, windows
from .errors import CheckError

MAX_BYTES, MAX_SHEETS, MAX_HITS, MAX_SECONDS = 1_000_000, 40, 400, 600
MAX_SHEET_S = 400                                        # hits x length_ms of one sheet: 5000 ms of 400 hits took 11 GB
MIN_SECONDS = .2
MAX_SAMPLES = 180_000_000                                # of all files of one part: 3 stereo files of 10 minutes at 48 kHz
DEVICES = {"con", "prn", "aux", "nul", *(f"{n}{i}" for n in ("com", "lpt") for i in range(1, 10))}   # no file names on Windows
FINE = dict(per_oct=12, rel_bw=.06)


def _show(v):
    """A value as it stands in a message: short, whatever it is."""
    try:
        t = repr(v)
    except (ValueError, RecursionError):                                  # a whole number of thousands of digits, for example
        return "this value"
    return t if len(t) <= 80 else t[:77] + "..."


class _Reader:
    """Collects problems, each with its place in the file. A value that is wrong reads as None."""

    def __init__(self):
        self.problems = []

    def bad(self, where, text):
        # names and paths come from the file: nothing in them may steer the terminal
        self.problems.append("".join(c if c.isprintable() else repr(c)[1:-1] for c in f"{where}: {text}"))

    def keys(self, t, where, must=(), may=()):
        """Is `t` a table with all of `must` and nothing but `must` and `may`?"""
        if not isinstance(t, dict):
            self.bad(where, "must be a table")
            return False
        for k in t:
            if k not in must and k not in may:
                self.bad(where, f"unknown key {_show(k)} (known: {', '.join((*must, *may))})")
        for k in must:
            if k not in t:
                self.bad(where, f"{k!r} is missing")
        return all(k in t for k in must)

    def number(self, v, where, lo, hi, unit="", whole=False):
        ok = isinstance(v, int if whole else (int, float)) and not isinstance(v, bool) and (isinstance(v, int) or math.isfinite(v))
        if not ok or not lo <= v <= hi:
            self.bad(where, f"{_show(v)} is not a {'whole ' if whole else ''}number from {lo:g} to {hi:g}{unit}")
            return None
        return v

    def pair(self, v, where, lo, hi, unit, least=0.0, ratio=1.0):
        """[from, to], at least `least` apart, `to` at least `ratio` times `from`."""
        if not isinstance(v, list) or len(v) != 2:
            self.bad(where, f"must be two numbers, [from, to] in{unit}")
            return None
        a, b = (self.number(x, where, lo, hi, unit) for x in v)
        if a is None or b is None:
            return None
        if a >= b:
            self.bad(where, f"{a:g} to {b:g}{unit}: the first number must be the smaller one")
            return None
        if b - a < least or b < a * ratio:
            self.bad(where, f"{a:g} to {b:g}{unit} is too narrow: at least " + (f"{least:g}{unit}" if least else f"{(ratio - 1) * 100:.0f} % wide"))
            return None
        return [a, b]

    def text(self, v, where, most):
        if not isinstance(v, str) or not v.strip() or len(v) > most or not v.isprintable() or "$" in v:
            self.bad(where, f"must be a text of 1 to {most} characters on one line, without $")
            return None
        return v

    def items(self, v, where, most, least=1):
        if not isinstance(v, list) or not least <= len(v) <= most:
            self.bad(where, f"must be a list of {least} to {most}")
            return []
        return v


class _Grid:
    def __init__(self, bpm, beats, steps, start_s):
        self.bpm, self.beats, self.steps, self.start = bpm, beats, steps, start_s
        self.step = beats * 60 / bpm / steps

    def time(self, bar, step):
        return self.start + ((bar - 1) * self.steps + step - 1) * self.step

    def label(self, t):
        n = round((t - self.start) / self.step)
        return f"{n // self.steps + 1}.{n % self.steps + 1}"


STAND_IN = _Grid(120, 4, 96, 0)       # for a [grid] that is wrong: the file is refused, but its sheets are still read


def _place(r, v, where, grid):
    """"2.9" = bar 2, step 9, as (2, 9)."""
    if grid is None:
        return r.bad(where, "a place in the bar needs a [grid]")
    m = re.fullmatch(r"([1-9]\d{0,3})\.([1-9]\d?)", v) if isinstance(v, str) else None
    if m is None or int(m[2]) > grid.steps:
        return r.bad(where, f"{_show(v)} is not a place in the bar: write \"bar.step\" in quotes, steps 1 to {grid.steps}")
    return int(m[1]), int(m[2])


def _grid(r, d):
    if "grid" not in d:
        return None
    g = d["grid"]
    if not r.keys(g, "[grid]", ("bpm", "beats", "steps"), ("start_s",)):
        return STAND_IN
    v = (r.number(g["bpm"], "[grid] bpm", 20, 400), r.number(g["beats"], "[grid] beats", 1, 16, whole=True),
         r.number(g["steps"], "[grid] steps", 1, 96, whole=True), r.number(g.get("start_s", 0.0), "[grid] start_s", 0, MAX_SECONDS, " s"))
    return STAND_IN if None in v else _Grid(*v)


def _file(r, base, p, where):
    """A recording inside the match file's own folder: (path, rate, frames, channels)."""
    if not isinstance(p, str) or not p:
        return r.bad(where, "must be the path of a sound file")
    if PurePosixPath(p).is_absolute() or PureWindowsPath(p).drive or "\\" in p:
        return r.bad(where, f"{_show(p)}: write the path from the match file on, with / between folders")
    try:
        q = (base / p).resolve()
        inside, there, loop = q.is_relative_to(base), q.is_file(), q.is_symlink()
    except (OSError, ValueError, RuntimeError):                           # too long, a zero character, a link to itself
        loop = True
    if loop:                                                              # Python 3.13 gives such a link back as it is
        return r.bad(where, f"{_show(p)} cannot be opened")
    if not inside:
        return r.bad(where, f"{_show(p)} leaves the folder of the match file")
    if not there:
        return r.bad(where, f"{_show(p)} does not exist")
    try:
        i = sf.info(str(q))
        audio.check_shape(i.samplerate, i.channels, i.frames)
    except (ValueError, RuntimeError):
        return r.bad(where, f"{_show(p)} is not a sound file that can be read")
    if i.channels > 2 or not MIN_SECONDS <= i.frames / i.samplerate <= MAX_SECONDS:
        return r.bad(where, f"{_show(p)}: one or two channels and {MIN_SECONDS} to {MAX_SECONDS} s")
    return q, i.samplerate, i.frames, i.channels


def _parts(r, base, d):
    out = {}
    if not isinstance(d["parts"], dict) or not d["parts"]:
        r.bad("[parts]", "must name at least one part, as in [parts.drums]")
        return out
    for name, t in d["parts"].items():
        w = f"[parts.{name}]"
        if not r.keys(t, w, ("reference", "ours"), ("check",)):
            continue
        f = {k: _file(r, base, t[k], f"{w} {k}") for k in ("reference", "ours", "check") if k in t}
        if None in f.values():
            continue
        if len({v[1] for v in f.values()}) > 1:
            r.bad(w, "the files have different sample rates: " + ", ".join(f"{k} {v[1]} Hz" for k, v in f.items()))
            continue
        if sum(v[2] * v[3] for v in f.values()) > MAX_SAMPLES:
            r.bad(w, f"too long: its files may hold {MAX_SAMPLES // 1_000_000} million samples together, all channels counted. Cut out a passage")
            continue
        sr = f["reference"][1]
        out[name] = dict(files={k: v[0] for k, v in f.items()}, sr=sr, frames={k: v[2] for k, v in f.items()},
                         end=min(v[2] for v in f.values()) / sr)
    return out


def _sound(part):
    """The recordings of one part, by name. Raises ValueError when one cannot be read to its end."""
    out = {}
    for k, p in part["files"].items():
        try:
            out[k] = audio.load(p)[0]
        except RuntimeError:
            raise ValueError(f"{k}: the file is damaged") from None
        if out[k].shape[-1] != part["frames"][k]:
            raise ValueError(f"{k}: the file ends early or was changed")
    return out


def _hits(r, h, w, grid, sr):
    """What `hits` asks for: dict(at=[(bar, step), ...]), dict(times=[...]) or dict(find=...)."""
    if not isinstance(h, dict):
        return r.bad(w, "must be a table")
    way = [k for k in ("bars", "times_s", "find_in") if k in h]
    if len(way) != 1:
        return r.bad(w, "give the hits in exactly one way: bars and steps, times_s, or find_in")
    if way == ["times_s"]:
        r.keys(h, w, ("times_s",))
        t = [r.number(v, f"{w} times_s", 0, MAX_SECONDS, " s") for v in r.items(h["times_s"], f"{w} times_s", MAX_HITS)]
        return dict(times=sorted(t)) if t and None not in t else None
    if way == ["find_in"]:
        r.keys(h, w, ("find_in",), ("hz", "loud_db", "min_gap_ms"))
        if h["find_in"] not in ("reference", "ours"):
            r.bad(w, f"find_in is 'reference' or 'ours', not {_show(h['find_in'])}")
        v = (r.pair(h.get("hz", [40, 150]), f"{w} hz", 20, sr / 2 - 100, " Hz", ratio=windows.MIN_RATIO), r.number(h.get("loud_db", 30), f"{w} loud_db", 1, 90, " dB"),
             r.number(h.get("min_gap_ms", 80), f"{w} min_gap_ms", 10, 5000, " ms"))
        return None if None in v else dict(find=h["find_in"], hz=v[0], loud_db=v[1], min_gap_s=v[2] / 1000)
    if not r.keys(h, w, ("bars", "steps"), ("except",)):
        return None
    if grid is None:
        r.bad(w, "bars and steps need a [grid]")
        grid = STAND_IN
    bars = set()
    for b in r.items(h["bars"], f"{w} bars", MAX_HITS):
        m = re.fullmatch(r"([1-9]\d{0,3})(?:-([1-9]\d{0,3}))?", str(b)) if isinstance(b, (int, str)) else None
        if m is None or int(m[2] or m[1]) < int(m[1]):
            r.bad(f"{w} bars", f"{_show(b)} is not a bar such as \"4\" or bars such as \"1-3\"")
        else:
            bars |= set(range(int(m[1]), int(m[2] or m[1]) + 1))
        if len(bars) > MAX_HITS:
            return r.bad(f"{w} bars", f"more than {MAX_HITS} bars: at most {MAX_HITS} hits")
    steps = [r.number(s, f"{w} steps", 1, grid.steps, whole=True) for s in r.items(h["steps"], f"{w} steps", grid.steps)]
    skip = {_place(r, e, f"{w} except", grid) for e in (r.items(h["except"], f"{w} except", MAX_HITS, least=0) if "except" in h else ())}
    if None in steps or None in skip or not bars or not steps:
        return None
    at = {(b, s) for b in bars for s in steps}
    for e in sorted(skip - at):
        r.bad(f"{w} except", f"{e[0]}.{e[1]} is not one of the hits")
    return dict(at=sorted(at - skip))


def _notes(r, v, w, grid):
    out = []
    for i, n in enumerate(r.items(v, w, MAX_HITS), 1):
        q = f"{w} {i}"
        if not r.keys(n, q, ("length_ms", "midi"), ("at", "time_s", "offset_ms")):
            continue
        if ("at" in n) == ("time_s" in n):
            r.bad(q, "needs either at (\"bar.step\") or time_s")
            continue
        length, midi = r.number(n["length_ms"], f"{q} length_ms", 20, 60000, " ms"), r.number(n["midi"], f"{q} midi", 12, 120)
        off = r.number(n.get("offset_ms", 0), f"{q} offset_ms", -1000, 1000, " ms")
        if "at" in n:
            p = _place(r, n["at"], f"{q} at", grid)
            t = None if p is None else grid.time(*p)
        else:
            t = r.number(n["time_s"], f"{q} time_s", 0, MAX_SECONDS, " s")
        if None not in (length, midi, off, t):
            out.append((t + off / 1000, length / 1000, 440 * 2 ** ((midi - 69) / 12), n.get("at")))
    return sorted(out, key=lambda x: x[0])


def _places(r, v, w, sr, length_ms, cents):
    out = []
    for i, p in enumerate(r.items(v, w, 3), 1):
        q = f"{w} {i}"
        if not r.keys(p, q, ("name", "where", "hz", "ms"), ("only",)):
            continue
        if p["where"] not in ("middle", "side"):
            r.bad(q, f"where is 'middle' or 'side', not {_show(p['where'])}")
        top = sr / 2 / 2 ** (abs(cents) / 1200) * .98
        name, hz = r.text(p["name"], f"{q} name", 24), r.pair(p["hz"], f"{q} hz", 10, top, " Hz", ratio=windows.MIN_RATIO)
        ms = r.pair(p["ms"], f"{q} ms", -30, length_ms, " ms", least=windows.MIN_MS)
        only = r.items(p["only"], f"{q} only", MAX_HITS) if "only" in p else None
        if None not in (name, hz, ms):
            out.append(dict(name=name, where=p["where"], hz=hz, ms=ms, only=only, at=q))
    return out


def _sheet(r, s, i, parts, grid, cents):
    w = f"sheet {i}"
    if isinstance(s, dict) and isinstance(s.get("name"), str):
        w += f" ({s['name'][:60]!r})"
    if not r.keys(s, w, ("name", "part"), ("title", "length_ms", "hits", "notes", "places", "detail")):
        if not isinstance(s, dict):
            return None
        s = {"name": f"-{i}", "part": None, **s}                          # the missing key is reported; the rest is still read
    if not isinstance(s["name"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", s["name"]):
        r.bad(w, "name becomes a file name: letters, digits, _ and - only, at most 60")
    elif s["name"].lower() in DEVICES:
        r.bad(w, "this name is taken by Windows: choose another")
    title = r.text(s.get("title", s["name"]), f"{w} title", 120)
    length = r.number(s.get("length_ms", 250), f"{w} length_ms", 20, 5000, " ms")
    if s.get("detail", "normal") not in ("normal", "fine"):
        r.bad(w, f"detail is 'normal' or 'fine', not {_show(s['detail'])}")
    if ("hits" in s) == ("notes" in s):
        r.bad(w, "needs either hits or notes")
    if s["part"] is None:
        sr = audio.LIMITS["sr_max"]
    elif not isinstance(s["part"], str) or s["part"] not in parts:
        r.bad(w, f"part {_show(s['part'])} is not one of the parts that can be used ({', '.join(parts) or 'none'})")
        sr = audio.LIMITS["sr_max"]                                       # the rest of the sheet is still read
    else:
        sr = parts[s["part"]]["sr"]
    out = dict(name=s["name"], title=title, part=s["part"], length=length, fine=s.get("detail") == "fine", at=w,
               hits=_hits(r, s["hits"], f"{w} hits", grid, sr) if "hits" in s else None,
               notes=_notes(r, s["notes"], f"{w} note", grid) if "notes" in s else None,
               places=_places(r, s["places"], f"{w} place", sr, length or 5000, cents) if "places" in s else [])
    return out


def _resolve(r, s, part, sound, grid):
    """Turn what a sheet asks for into times and labels; needs the sound when the hits are to be found."""
    if s["notes"] is not None:
        s["times"] = [n[0] for n in s["notes"]]
        s["labels"] = [n[3] or (grid.label(n[0]) if grid else f"{n[0]:.2f}") for n in s["notes"]]
    else:
        h = s["hits"]
        if "at" in h:
            s["times"], s["labels"] = [grid.time(*p) for p in h["at"]], [f"{b}.{x}" for b, x in h["at"]]
        else:
            t = h["times"] if "times" in h else [float(v) for v in production.onset_times(
                sound[h["find"]], part["sr"], *h["hz"], loud_db=h["loud_db"], min_gap_s=h["min_gap_s"])]
            s["times"], s["labels"] = t, [grid.label(v) if grid else f"{v:.2f}" for v in t]
            if not t:
                r.bad(s["at"], f"no hit found in {h['find']} between {h['hz'][0]:g} and {h['hz'][1]:g} Hz")
        if len(s["times"]) > MAX_HITS:
            r.bad(s["at"], f"{len(s['times'])} hits: at most {MAX_HITS}")
        elif not s["times"] and "at" in h:
            r.bad(s["at"], "no hits are left")
    n = len(s["times"])
    if n <= MAX_HITS and n * s["length"] / 1000 > MAX_SHEET_S:
        r.bad(s["at"], f"{n} hits of {s['length']:g} ms are {n * s['length'] / 1000:g} s together: at most {MAX_SHEET_S} s. "
                       "Make length_ms shorter or the hits fewer")
    late = [f"{n} ({t:.2f} s)" for n, t in zip(s["labels"], s["times"]) if not 0 <= t < part["end"]]
    if late:
        r.bad(s["at"], f"outside the recordings (0 to {part['end']:.2f} s): {', '.join(late[:5])}{' ...' if len(late) > 5 else ''}")
    for p in s["places"]:
        if p["only"] is not None:
            for o in p["only"]:
                if o not in s["labels"]:
                    r.bad(p["at"], f"only: {_show(o)} is not one of the hits ({', '.join(s['labels'][:8])}{' ...' if len(s['labels']) > 8 else ''})")
            p["only"] = [i for i, n in enumerate(s["labels"]) if n in p["only"]]
        t = s["times"] if p["only"] is None else [s["times"][i] for i in p["only"]]
        a, b = (v / 1000 for v in p["ms"])
        if t and not late and not any(v + a >= 0 and v + b <= part["end"] - .001 for v in t):
            r.bad(p["at"], f"{p['ms'][0]:g} to {p['ms'][1]:g} ms lies outside the recordings for every hit")


def load(path):
    """Read and check a match file, its recordings and its hits. Raises CheckError with every problem found."""
    path, r = Path(path), _Reader()
    try:
        if path.stat().st_size > MAX_BYTES:
            raise CheckError([f"{path.name}: larger than {MAX_BYTES} bytes"])
        d = tomllib.loads(path.read_text("utf-8"))
    except OSError:
        raise CheckError([f"{path.name}: cannot be read"]) from None
    except (ValueError, RecursionError) as e:                             # also a number of more digits than Python reads
        raise CheckError([f"{path.name}: not a TOML file that can be read: {e}"]) from None
    r.keys(d, "file", ("version", "parts", "sheet"), ("names", "reference_cents", "grid"))
    if "version" in d and (d["version"] != 1 or isinstance(d["version"], bool)):
        r.bad("version", f"{_show(d['version'])}: this program reads version 1")
    if "parts" not in d or "sheet" not in d:
        raise CheckError(r.problems)
    names = d.get("names", {})
    r.keys(names, "names", (), ("reference", "ours"))
    names = [r.text(names.get(k, k) if isinstance(names, dict) else k, f"names {k}", 24) for k in ("reference", "ours")]
    cents = r.number(d.get("reference_cents", 0), "reference_cents", -100, 100, " cents") or 0
    grid, base = _grid(r, d), path.resolve().parent
    parts = _parts(r, base, d)
    sheets = [_sheet(r, s, i, parts, grid, cents) for i, s in enumerate(r.items(d["sheet"], "[[sheet]]", MAX_SHEETS), 1)]
    seen = {}
    for s in sheets:
        if s is not None and isinstance(s["name"], str) and seen.setdefault(s["name"].lower(), s) is not s:
            r.bad(s["at"], "another sheet has this name")
    if r.problems:
        raise CheckError(r.problems)
    for k in {s["part"]: None for s in sheets}:                           # one part at a time in memory
        try:
            sound = _sound(parts[k])
        except ValueError as e:
            r.bad(f"[parts.{k}]", str(e).replace(str(base), "."))
            continue
        for s in sheets:
            if s["part"] == k:
                _resolve(r, s, parts[k], sound, grid)
        del sound
    if r.problems:
        raise CheckError(r.problems)
    return dict(names=names, cents=cents, grid=grid, parts=parts, sheets=sheets)


def draw(plan, out, say=None):
    """Draw every sheet of a checked file into the folder `out`: NAME.png and NAME.json. Returns {name: numbers}. The sheets of
    one part are drawn one after another, so only one part is in memory at a time."""
    out, res = Path(out), {}
    out.mkdir(parents=True, exist_ok=True)
    for k in {s["part"]: None for s in plan["sheets"]}:
        _draw_part(plan, k, out, say, res)
    return {s["name"]: res[s["name"]] for s in plan["sheets"]}


def _draw_part(plan, k, out, say, res):
    P, sr, g, keep = _sound(plan["parts"][k]), plan["parts"][k]["sr"], plan["grid"], {}
    for s in plan["sheets"]:
        if s["part"] != k:
            continue
        kw = dict(FINE) if s["fine"] else {}
        if s["notes"] is not None:
            pitch = [n[2] for n in s["notes"]]
            kw |= dict(lengths=[n[1] for n in s["notes"]], pitches=pitch, base_hz=float(np.exp(np.median(np.log(pitch)))))
        if g is not None:
            if g.beats == 4:
                kw |= dict(bpm=g.bpm, bar1_s=g.start)
        places = [(p["name"], p["where"], p["hz"], p["ms"], *(() if p["only"] is None else (p["only"],))) for p in s["places"]]
        v = match.match_sheet(str(out / (s["name"] + ".png")), P["reference"], P["ours"], sr, s["times"], s["title"], check=P.get("check"),
                              ref_name=plan["names"][0], our_name=plan["names"][1], post_s=s["length"] / 1000, labels=s["labels"],
                              ref_cents=plan["cents"], places=places, keep=keep, **kw)
        v = dict(name=s["name"], title=s["title"], part=k, hits=[dict(at=n, time_s=round(t, 4)) for n, t in zip(s["labels"], s["times"])], **v)
        (out / (s["name"] + ".json")).write_text(json.dumps(v, indent=1, allow_nan=False) + "\n", "utf-8")
        res[s["name"]] = v
        if say:
            say(s, v)
