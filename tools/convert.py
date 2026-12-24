"""Run a Zumzum program on a media file: mp3 in, mp3 out (or wav, flac, m4a; a video keeps its picture untouched).

    python tools/convert.py program.zz input.mp3 output.mp3 [--sheet sheet.png] [--removed removed.wav] [--overwrite]

--removed writes what the program took out: the input minus the output, sample by sample, as mp3, wav, flac or m4a. Listen
to it for parts of what you wanted to keep. If it would clip it is turned down, and a line says by how much.

An existing output (its .json, the sheet or the removed sound) is refused unless --overwrite is given; the input is never overwritten.
ffmpeg (on PATH, not bundled) decodes the sound to 32-bit float WAV at its own rate and channels. Zumzum checks the
program against that sound's length and rate, renders it, and measures its checks and the damage gate. ffmpeg then
encodes the output by its extension: .mp3 as MP3 (LAME, 192 kb/s), .m4a as AAC 192 kb/s, .flac as FLAC, .wav as
16-bit PCM; for .mp4 / .mov / .mkv the input's video stream is copied bit for bit, whole, and the sound is AAC and
starts where it did in the input. Pictures that were cut away without encoding are still in such a file, only hidden: .mp4
and .mov keep them hidden, .mkv would show them again and is refused.
Results go to <output>.json; the repair record goes into the output and <output>.zzr.json (tools/verify.py).
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zumzum.audio import check_shape, load, save  # noqa: E402
from zumzum.checker import check  # noqa: E402
from zumzum.engine import render  # noqa: E402
from zumzum.errors import CheckError  # noqa: E402
from zumzum.measure import damage, run_checks  # noqa: E402
from zumzum.ops import LIMITS  # noqa: E402

AUDIO = {".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"], ".m4a": ["-c:a", "aac", "-b:a", "192k"],
         ".flac": ["-c:a", "flac"], ".wav": ["-c:a", "pcm_s16le"]}
VIDEO = (".mp4", ".mov", ".mkv")
VIDEO_SOUND = ["-c:a", "aac", "-b:a", "192k"]
FORMATS = "wav,flac,mp3,ogg,mov,mp4,matroska,webm,aac"  # input demuxers ffmpeg may use


def ffmpeg(*args, replace=True):
    """replace=False adds -n: ffmpeg fails rather than overwrite a file that appeared after run() checked."""
    subprocess.run(["ffmpeg", "-v", "error", "-y" if replace else "-n", *args], check=True)


def local(path):
    """ffmpeg input options for a local file only: no network or playlist protocols, and only the demuxers of the
    formats Zumzum converts (an .m3u8 or concat file could otherwise make ffmpeg fetch URLs or read other files)."""
    return ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", "file:" + str(Path(path).resolve())]


def probe(src):
    """-> (the most seconds ffmpeg may decode, rate, channels) for the first audio stream (the one run() maps).
    Refuses an input whose header claims an absurd rate, channel count or length, or gives no usable rate or channel
    count, before ffmpeg decodes anything. A header without a duration is allowed: the returned limit bounds the
    decode by itself."""
    out = subprocess.run(["ffprobe", "-v", "error", *local(src),
                          "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels:format=duration",
                          "-of", "json"], check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    if not d.get("streams"):
        raise SystemExit(f"{src}: no audio stream")
    s = d["streams"][0]
    try:
        sr, ch = int(s["sample_rate"]), int(s["channels"])
        if ch < 1:
            raise ValueError(f"{ch} channels")
        dur = d.get("format", {}).get("duration")
        dur = float(dur) if dur not in (None, "", "N/A") else 0.0
        if not math.isfinite(dur) or dur < 0:
            raise ValueError(f"duration {dur} is not usable")
        check_shape(sr, ch, int(dur * sr))
    except (KeyError, ValueError, OverflowError) as e:
        raise SystemExit(f"{src}: refused ({e})") from None
    # one second over what the limits allow, so too long an input is refused by load(), never silently cut
    return min(LIMITS["duration_s"], LIMITS["samples"] / (ch * sr)) + 1, sr, ch


def decode(src, wav):
    """The first audio stream of `src` as a 32-bit float WAV at its own rate and channels. A pause that a recorder left out
    (a gap of more than 0.1 s in the time stamps) becomes silence, so that what follows stays at its time."""
    most, sr, ch = probe(src)  # the decode is bounded by the limits even if the header lied about its length
    ffmpeg(*local(src), "-map", "0:a:0", "-vn", "-af", "aresample=async=1", "-t", f"{most:.3f}", "-ar", str(sr), "-ac", str(ch),
           "-c:a", "pcm_f32le", str(wav))


def hidden(src):
    """How many pictures of a video are in the file but not shown: a cut without encoding leaves them there."""
    p = subprocess.run(["ffprobe", "-v", "error", *local(src), "-select_streams", "V:0", "-show_entries", "packet=flags", "-of",
                        "csv=p=0"], check=True, capture_output=True, text=True).stdout
    return sum("D" in q for q in p.splitlines())


def _late(src):
    """How long after the start of the file its first audio stream begins, in seconds."""
    out = subprocess.run(["ffprobe", "-v", "error", *local(src), "-select_streams", "a:0", "-show_entries",
                          "stream=start_time:format=start_time", "-of", "json"], check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    try:
        t = float(d["streams"][0]["start_time"]) - float(d["format"]["start_time"])
    except (KeyError, IndexError, ValueError):
        return 0.0
    return t if 0 < t < LIMITS["duration_s"] else 0.0


def write(wav, src, dst, encode, replace=True):
    """Encode the sound `wav` into `dst`. A video gets the picture of `src`, copied bit for bit, and the sound starts as
    long after it as in `src`."""
    if Path(dst).suffix.lower() not in VIDEO:
        return ffmpeg(*local(wav), *encode, str(dst), replace=replace)
    ffmpeg(*local(src), "-itsoffset", f"{_late(src):.6f}", *local(wav), "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy",
           *encode, "-movflags", "+faststart", str(dst), replace=replace)


def apart(inputs, outputs):
    """Refuse to write over an input or to write two outputs into one file, also under another name (a link, ./)."""
    files = [(Path(p), k < len(inputs)) for k, p in enumerate((*inputs, *outputs))]
    for i, (a, read) in enumerate(files):
        for b, both in files[max(i + 1, len(inputs)):]:
            if a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b)):
                raise SystemExit(f"{b}: the output must be a different file from the {'input' if read else 'other outputs'}")


def run(program, src, dst, sheet_path=None, title=None, overwrite=False, removed=None):
    src, dst = Path(src), Path(dst)
    ext = dst.suffix.lower()
    if ext not in AUDIO and ext not in VIDEO:
        raise SystemExit(f"unknown output type {ext} (audio: {', '.join(AUDIO)}; video: {', '.join(VIDEO)})")
    if removed and Path(removed).suffix.lower() not in AUDIO:
        raise SystemExit(f"--removed writes sound only ({', '.join(AUDIO)}), not {Path(removed).suffix or removed}")
    outputs = (dst, dst.with_suffix(".json"), Path(str(dst) + ".zzr.json"), *(Path(p) for p in (sheet_path, removed) if p))
    apart((src, program), outputs)
    if not overwrite:
        for p in outputs:
            if p.exists():
                raise SystemExit(f"{p} exists; pass --overwrite to replace it")
    if ext == ".mkv" and hidden(src):
        raise SystemExit(f"{src}: pictures were cut away here but are still in the file, and .mkv would show them again; "
                         "write .mp4 or .mov")
    with tempfile.TemporaryDirectory() as tmp:
        wav_in, wav_out = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        decode(src, wav_in)
        x, sr = load(wav_in)
        prog = check(Path(program).read_text(encoding="utf-8"), duration=x.shape[1] / sr, sr=sr)
        outs, info = render(prog, x, sr)
        y = outs[prog.output]
        res = run_checks(prog, x, outs, sr)
        dmg = damage(x, y, prog, sr)
        save(wav_out, y, sr)
        enc = AUDIO.get(ext, VIDEO_SOUND)
        write(wav_out, src, dst, enc, replace=overwrite)
        down = 0.0
        if removed:
            gone = x - y
            down = max(0.0, 20 * math.log10(max(float(abs(gone).max()), 1e-9)))
            save(Path(tmp) / "removed.wav", gone * 10 ** (-down / 20), sr)
            write(Path(tmp) / "removed.wav", src, removed, AUDIO[Path(removed).suffix.lower()], replace=overwrite)
    checks = [{k: (bool(v) if k == "pass" else (None if v is None else float(v)) if k == "value" else v)
               for k, v in r.items()} for r in res]
    from zumzum import record
    rec = record.make(src, Path(program).read_text(encoding="utf-8"), checks, dmg, dst, enc, nodes=info)
    digest = record.attach(dst, rec)  # the repair record, inside the file and in <output>.zzr.json
    if sheet_path:
        from zumzum.sheets import sheet
        sheet(sheet_path, x, y, sr, title or prog.name, res, str(program), fmax=8000)
    result = {"program": str(program), "input": src.name, "output": dst.name, "sr": sr, "channels": x.shape[0],
              "checks": checks, "damage": dmg, "info": info, "record_sha256": digest}
    if removed:
        result["removed"] = {"file": Path(removed).name, "turned_down_db": round(down, 2)}
    dst.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, x, y, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--sheet")
    ap.add_argument("--removed", help="also write what was taken out (input minus output) to this sound file")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output, its .json, sheet and removed sound")
    a = ap.parse_args()
    for p in (a.program, a.input):
        if not Path(p).is_file():
            raise SystemExit(f"{p}: there is no such file")
    try:
        Path(a.program).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise SystemExit(f"{a.program}: this is not a program (a .zz file is plain UTF-8 text)") from None
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg is needed for this and was not found on your PATH: https://ffmpeg.org/")
    try:
        probe(a.input)
    except subprocess.CalledProcessError:
        raise SystemExit(f"{a.input}: ffmpeg can't read this as sound") from None
    try:
        r, *_ = run(a.program, a.input, a.output, a.sheet, overwrite=a.overwrite, removed=a.removed)
    except CheckError as e:  # a mistake in the program: say each one with its line, and write nothing
        raise SystemExit("\n".join(f"{a.program}, {p}" for p in e.problems)) from None
    for c in r["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'} {c['name']}: {c['text']}")
    for d in r["damage"]:
        print(f"DAMAGE {d}")
    if r.get("removed", {}).get("turned_down_db"):
        print(f"{a.removed} is turned down by {r['removed']['turned_down_db']} dB, or it would clip")
    sys.exit(0 if all(c["pass"] for c in r["checks"]) and not r["damage"] else 1)


if __name__ == "__main__":
    main()
