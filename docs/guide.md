# Zumzum guide

The full walkthrough. For a short introduction see the [README](../README.md); the language is defined in
[spec.md](spec.md).

This started with old recordings, like the 1888 wax cylinder below. We wanted each cleanup written down as a program
we could read again later, with the result measured instead of judged by ear alone. Programs can also be written by
simple keyword rules or by a local AI model; they go through the same checker as a hand-written one. So far it
handles hum, hiss, clicks, short tones such as phone dialling, turning drums down under other music, and bringing a
file to a delivery loudness.

![A Zumzum program beside the 1888 wax cylinder it cleans up, before and after](img/readme_program.png)

The program on the left is [examples/cylinder_denoise.zz](../examples/cylinder_denoise.zz). It learns the noise from
one pause, and the hiss in another pause goes down about 21 dB while the band with the words changes by 0.7 dB.

**Contents:** [A program](#a-program) · [Quick start](#quick-start) · [Your own file](#your-own-file) ·
[Delivery rules](#delivery-rules-fix---spec) · [The repair record](#the-repair-record) ·
[Turning sound down only](#turning-sound-down-only) ·
[Comparing with a reference](#comparing-with-a-reference) · [The examples](#the-examples) ·
[Asking in words](#asking-in-words) · [Limits](#limits)

## A program

```
zumzum 0.1
name "Mains hum under a voice"

sel hum_lines = harmonics(f0_hz: 60, count: 16, width_hz: 50)
sel voice = band(f_hz: 200..4000) and not hum_lines

node h = dehum(f0_hz: 60, harmonics: 16, depth_db: 50, width_hz: 4)
layer main = h

check hum_gone = hum_drop(f0_hz: 60, harmonics: 16, min_db: 30)
check voice_kept = keep(at: voice, tol_db: 1)
check no_clip = peak(max_dbfs: -0.1)
```

Here `voice` is the 200 to 4000 Hz band minus the hum lines. `h` is the only node, and since `main` is the only
layer, it's also the output. With several layers, an `output` line picks one or mixes them with gains in dB. A node
can be limited to a region with `at`, applied partly with `mix`, or switched off with `off`. Besides the three
checks, Zumzum measures each node's own effect inside and outside its region, so you can see which node did what.

Regions are built from `time`, `band`, `box`, `harmonics` and `all`, combined with `and`, `or` and `not`. Units are
part of every parameter name (`_s`, `_ms`, `_hz`, `_db`, `_dbfs`). It's deliberately not a general programming
language: a program can't open files, loop, calculate or use randomness, and its size and cost are limited. The
checker validates every name, unit and range and reports each problem with its line number.

The operations are `gain`, `dehum`, `denoise` (from a noise profile you point at with `profile_t_s`, or from the
quietest frames), `declick` (its region can only be a time span), `heal` (fills a region from the sound around it),
`split_hp` (keeps the harmonic or the percussive part), `loudness` (one gain that brings the whole layer to a
loudness target, capped by a true-peak ceiling) and `attenuate` (see [Turning sound down only](#turning-sound-down-only)). The checks are
`drop`, `change`, `keep`, `untouched`, `hum_drop`, `clicks`, `peak`, `loudness`, `true_peak`, `loudness_range`,
`rms`, `noise_floor`, `attenuated`, and `musical_noise`, which is experimental, not validated and not used by any
example. A damage gate always runs as well: an output with non-finite samples, a peak above 0 dBFS, more than 6 dB
louder than the input (or, with a `loudness` node, more than 1 LU over its target) or more than 40 dB quieter never
counts as done.

The full language is in [docs/spec.md](spec.md), and [zumzum/ops.py](../zumzum/ops.py) has every parameter with
its range and default.

## Quick start

You need Python 3.12 or later. Clone this repository and run these from its folder (on Windows, activate with
`venv\Scripts\activate`):

```
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # no network, GPU or model needed
python tools/fetch_audio.py               # eight recordings into cache/audio/, checked by SHA-256
python tools/make_examples.py             # renders seven examples into out/examples/ (a few minutes)
```

The tests should all pass in a few minutes. `fetch_audio.py` needs a network connection the first time.
`make_examples.py` prints each check as PASS or FAIL, and the first line of each example says `ALL PASS` when every
check passed and the damage gate is clear. `python tools/make_examples.py hum_voice` renders just one. Each example
folder gets `before.wav`, `after.wav`, `removed.wav` (what the edit took out), `results.json` with every check, and
`sheet.png` with the waveform, spectrograms before and after, and a map of what changed.

![The sheet Zumzum writes for the hum example: waveform, spectrograms before and after, a map of what changed](img/readme_sheet.png)

This is the sheet for `hum_voice`. The bright horizontal lines in the top spectrogram are the hum. In the second one
they are together 44 dB lower, and what is left is very faint, most of it at 360 Hz. The bottom map shows in blue what was
removed. The three checks are in the terminal and in `results.json`. The hum check passes in either of two ways: the hum
fell by the amount asked for (30 dB here), or it is gone, which means that its lines together are less than a tenth of
the sound beside them and none of them stands 6 dB or more over its own neighbours.

`width_hz` says how much is cut around each line. The example uses 4 Hz. With the standard 3 Hz this hum falls by
only 26 dB. A wider cut takes more of the voice where it crosses the lines: here the part it takes lies 15 dB under the
voice, with 3 Hz it is 16 dB. The check `voice_kept` doesn't see that, because it looks between the lines.

## Your own file

This needs [ffmpeg](https://ffmpeg.org/) on your PATH (not included; it has its own licence).

```
python tools/convert.py examples/mp3_record.zz input.mp3 output.mp3 --sheet sheet.png
```

The input can be any common audio or video file. The output type follows its extension (`.mp3`, `.m4a`, `.flac`,
`.wav`); for `.mp4`, `.mov` or `.mkv` the picture is copied and only the sound is replaced. The checks are printed
and saved to `output.json`. The exit code is 0 only when every check passes and the damage gate is clear, so it
works in scripts. An existing output, its `.json`, the sheet or the removed sound isn't replaced unless you add
`--overwrite`, and the input is never written over.

Add `--removed removed.wav` to get what was taken out as a sound of its own: the input minus the output. Listen to it
alone. After noise reduction it should hold only noise; words in it are words that your result lost.

To try it on the 1920 record that `fetch_audio.py` downloads:

```
ffmpeg -t 60 -i cache/audio/mp3_sandman_1920.mp3 -c copy sandman_60s.mp3
python tools/convert.py examples/mp3_record.zz sandman_60s.mp3 sandman_clean.mp3 --sheet sandman_sheet.png
```

Each example is tuned to its own recording. Before using one on another file, change its `time(...)`,
`profile_t_s` and band values.

### Long files

`tools/convert.py` holds the whole file in memory. For a simple program (one layer of `dehum` and `gain` nodes, the
gain on a band or on everything, and at most one `loudness` node at the end) there is a path that works the file in
blocks:
```
python tools/fast.py program.zz input.wav output.wav
```
It reads and writes WAV or FLAC, gives the same output as the reference engine, and refuses any other program with
the reason. It also measures the program's `loudness`, `true_peak`, `loudness_range`, `rms`, `hum_drop` and
`mains_hum_drop` checks and the damage gate from the files, in blocks, with the same results as `tools/convert.py`;
the exit code is 0 only when every check passes and the gate finds nothing. For other checks, the sheet and the repair
record, use `tools/convert.py`.

### A voice clean-up preset

```
python tools/clean_up.py input.wav output.wav --target -16
```
It first measures the recording and keeps hum removal (50 or 60 Hz, never both) and a low cut only where its checks find
steady hum or rumble; then one loudness gain. It prints what it measured and chose, the checks and the damage gate.

## Delivery rules: `fix --spec`

Podcast platforms, audiobook stores and broadcasters publish loudness targets, and files miss them every day.
`tools/fix.py` brings a file to a named set of targets and measures the result:

```
python tools/fix.py --list
python tools/fix.py --spec podcast-apple talk.wav out/      # or audiobook-acx, ebu-r128, atsc-a85
python tools/batch.py --spec ebu-r128 programmes/ out/      # every audio file in a folder
```

| name | targets, from the published specification | delivered as |
|---|---|---|
| `podcast-apple` | about -16 LKFS, true peak at most -1 dBFS (Apple Podcasts audio requirements) | MP3 |
| `audiobook-acx` | RMS between -23 and -18 dB, peaks under -3 dB, noise floor at most -60 dB RMS (ACX audio submission requirements) | MP3, 192 kb/s, 44.1 kHz |
| `ebu-r128` | -23.0 LUFS ±0.5 LU, true peak at most -1 dBTP (EBU R 128) | 24-bit WAV |
| `atsc-a85` | -24 LKFS, true peak at most -2 dBTP (ATSC A/85) | 24-bit WAV |

It writes the delivered file, the Zumzum program that ran (`.zz`), the numbers before and after (`.json`), a sheet
and the [repair record](#the-repair-record). The program is one `loudness` node, which sets a single gain, plus the
targets as checks. The gain is capped so the true peak stays under the limit; nothing is limited or compressed. The encoded file is then decoded and measured again,
because an encoder can lower the level or push a peak up; when it did, the program is corrected and run again, up
to three times. The exit code is 0 only when the delivered file meets the targets.

![Level and true peak of 40 delivered files against four sets of delivery targets](img/readme_fix_spec.png)

On 10 public recordings per set (`python tools/spec_run.py`), 26 of 40 delivered files met their targets: all 10
for EBU R 128, all 10 for ATSC A/85, 5 of 10 for Apple Podcasts and 1 of 10 for ACX. Every delivered file stayed
under its true-peak limit. The 14 that missed are the louder targets on speech with high peaks: all 14 needed
limiting (they ended 1 to 18 dB short of the target with one gain), and one of them also had a noise floor over
ACX's limit. The recordings, their authors and licences are listed in
[examples/spec_sources.json](../examples/spec_sources.json).

Three things to know. Results are measured against each specification's published numbers; this is not a
certification, and the platforms run their own checks. `fix` changes the level only: a noisy recording keeps its
noise, only louder, and a noise floor over ACX's limit is reported as a failure, not repaired. And a recording with
high peaks may not reach its target with one gain; `fix` then says it needs limiting and by how much it fell short.
It does not limit.

Not affiliated with or endorsed by Apple, Audible (ACX), the EBU or ATSC; targets are taken from their published
specifications.

## The repair record

Every file that `convert.py`, `fix.py` and `batch.py` write carries a record of what was done to it: the program,
each check's result, hashes of the source and of the delivered audio, and what each node measured. The record is
stored inside the file (WAV, MP3, FLAC, M4A) and next to it as `<output>.zzr.json`, because many services strip
metadata.

```
python tools/verify.py out/talk.mp3 --source talk.wav
```

`verify.py` checks the record's hash and that the file still holds the audio the record describes. Given the source,
it also runs the program again, makes the record again and compares every field. Use the source when it matters:
without it, someone who changes the file and the record together is not found out. The last line says whether the
record is true and whether the recorded result is PASS or FAIL. For a video, the source is also needed to check the
picture. The format and the exit codes are in
[docs/spec.md](spec.md), section 11.

## Turning sound down only

Noise reduction can add things that were not in the recording. The `attenuate` node takes another layer, for
example a `denoise` of the input, and uses it only to decide how much of each small piece of the recording to
keep:

```
node d = denoise(mode: mmse, reduce_db: 15)
node a = attenuate(est: est)
layer est = d
layer main = a
output main
check only_down = attenuated()
```

Everything you hear in `main` comes from your recording; the estimate can only lower parts of it, never add sound.
The `attenuated` check measures this on every run (no part of the output's own analysis more than 1 dB over the
input, by default), and the result is written into the repair record. The full program is
[examples/cylinder_attenuate.zz](../examples/cylinder_attenuate.zz). Turning sound down can still remove something you
wanted, so listen to the result.

## Comparing with a reference

These sheets put your recording next to another one and measure the differences. They are for review: they never
change the sound, and their numbers are not a judgement of how it sounds.

| question | sheet | needs |
|---|---|---|
| Do the mixes differ in tone, level or width? | `compare.compare_sheet` | the mixes |
| How does a song move over time? | `tools/pop_view.py` | the mixes; separated parts are optional |
| Where is my mix unlike many finished ones? | `ranges.range_sheet` | the mix, and 20 or more recordings you chose |
| How do the parts share the space? | `production.production_sheet`, `production.stems_sheet` | separated parts |
| Does the rhythm breathe the same way? Is a bar a loop? | `groove.groove_sheet` | the mix and its tempo; the lead and the rest are optional |
| What should change in one instrument? | `tools/match.py`, `match.match_sheet` | the same part from both, and the times of its hits |
| Do two versions of a hit swing together? | `waves.measure`, `waves.draw` | the same part from both, and the times of its hits |

Zumzum does not separate parts itself. A separation program changes the sound a little, so when the reference is a
separated part, put your own mix through the same program and pass the result as `check`: differences that the
separation may have made are then drawn faint.

A match sheet of one drum, with the hits found in the reference. Both files must start at the same moment and play the
same hits:
```python
import soundfile as sf
from zumzum import match, production

ref, sr = sf.read("reference_kick.wav", always_2d=True)
ours, sr2 = sf.read("our_kick.wav", always_2d=True)
assert sr == sr2, "both files need the same sample rate"
hits = production.onset_times(ref.T, sr)
result = match.match_sheet("kick.png", ref.T, ours.T, sr, hits, "Kick",
                           places=[("Body", "middle", (200, 400), (15, 80))])
for change in result["changes"]:
    print(change)
```

`places` follows a range (Hz) and a moment (ms after the hit) through every hit, after the two are lined up. It says
"add" or "reduce" only when the difference is larger than chance, and "unsure" when it is not. A place more than 45 dB
under the loudest moment in both recordings reads "too soft". With fewer than four hits it only gives the number. For
a part with a pitch, put the ends of the range between two harmonics: one that lies right on an end reads 6 dB too
low. `onset_times` does not find a hit on the very first sample, so start the files a little before it or write the
times yourself. The sheet opens with at most three instructions, such as "middle, 200-500 Hz, 50 to 200 ms: ours is 6
dB too quiet". Read them as a place to listen, then decide by ear.

What a match sheet cannot tell:
- With fewer than four hits it gives no instruction, because noisy sounds such as claps differ from hit to hit anyway.
  With more hits it can still be wrong now and then. It can also miss a real difference, most of all with few hits.
  Look at the grey numbers too, not only at the instructions.
- When yours starts more than 30 ms early or late it says so and stops there. Move your recording, then draw
  the sheet again.
- The typical hit stays the same when a few hits are missing. The sheet names single hits that differ much from the
  others, and hits that only one of the two plays; look at the panel with every hit.
- When one of the two begins softly, it lines them up by the whole sound and says that the start has another shape.

In a groove sheet, bars that hold their notes can't be told from a loop. They stay blank.

### Several sheets from one file

A match file names the recordings, the hits and the places once, and draws all its sheets with one command:
```
python examples/match/make_sounds.py                                   # invented sounds with two known differences
python tools/match.py --check examples/match/example.match.toml        # reads the file and lists the hits it found
python tools/match.py examples/match/example.match.toml out/match      # one .png and one .json per sheet
```
[example.match.toml](../examples/match/example.match.toml) shows every part of the format with a comment:

- `[parts.NAME]`: `reference`, `ours` and, if you have it, `check`. Paths start at the match file and stay in its
  folder. All files of a part start at the same moment and have one sample rate, at most two channels and 10 minutes.
  Three stereo files of 10 minutes at 48 kHz are the most for one part.
- `[grid]`: tempo, beats and steps per bar, and where bar 1 starts. With it a hit can be written as `"bar.step"`, always
  in quotes, and hits found or given in seconds are named by the nearest step. With four beats in a bar the sheet
  also shows the whole passage, a sixteenth at a time.
- `[[sheet]]`: `hits` as `bars` and `steps` (`except` leaves some out), as `times_s`, or found with `find_in`; for a
  part with a pitch, `notes` instead. `length_ms` is how far to look after each hit. `detail = "fine"` uses narrower
  bands.
- `places`: up to three, each at least 5 ms long and 5 % wide. `where`, `hz` and `ms` mean the same as in the
  instructions on a sheet, so you can copy a line from there. `only` keeps some of the hits.

A mistake stops the program before anything is drawn, and the mistakes are listed together with their place in the
file. More can show up after you correct them: an entry with a missing key is not read further, and whether each hit
and place lies inside the recordings is checked last. The exit code is then 2.

### One recording over the range of many

A range sheet draws your recording over a grey range measured from recordings you choose: tone, width, and, for
whole songs, how far loud and quiet parts lie apart.
```python
import soundfile as sf
from zumzum import ranges

def read(path):
    x, sr = sf.read(path, always_2d=True)
    return ranges.measure(x.T, sr)

spread = ranges.spread([read(p) for p in my_files])          # 20 or more, music of the same kind
ranges.range_sheet("range.png", [("my mix", read("mix.wav"))], spread, "My mix")
```

Zumzum has no range of its own, because a range only says something about the music it came from. The grey holds
nine of ten recordings at each point. So most recordings have some points outside it. The sheet tells you how many are
usual: each of your recordings is compared with the range of all the others. A point outside is a place to listen; it
doesn't say that something is wrong.

### Wave sheet: do two versions of a hit swing together?

Two kicks can have the same level in every band and still work differently in a mix, because their waves start at other
moments. The wave sheet compares them hit by hit, one low band at a time:

```python
from zumzum import waves
m = waves.measure(reference, ours, sr, times)     # both start at the same moment; times of the hits in seconds
waves.draw(m, "waves.png", labels=["1.1", "1.3"])
```

- **Left**, the typical wave of both, as they lie. Above it: in time, early or late by so many ms, "not sure" when chance alone
  could make such a difference, or "not alike within ±1.9 ms". That limit is the end of the search: a third of one
  swing, because further away the next swing fits as well. With fewer than four hits it lists them in grey.
- **Middle**, every hit: 1 is the same wave, 0 unrelated, -1 turned over. Unrelated noise also reaches the shaded zone, so
  a value inside it says nothing.
- **Right**, how much louder or softer ours is in short spans after the hit. Look here even when the waves are alike: a tone
  35 dB under a kick can be missing while the likeness reads 0.998. Grey numbers are not sure: chance alone
  could make such a difference, or there are fewer than four hits. A dash is more than 45 dB under the loudest and not
  compared; the sheet says how many. For soft tails, such as a room, give `measure` a lower `floor_db`, for example -60.

Hits that only one recording plays are named and left out. No sound is moved, and there is no number for a whole recording.

What it does not show: anything above about 650 Hz, where waves of different takes are hardly ever alike; the sides, because it
looks at the middle of the stereo image only, so a sound that jumps between left and right is missed; and the typical wave
only makes sense when the hits are meant to be the same sound.

## The examples

![Before and after spectrograms of every example](img/readme_examples.png)

| example | asked for | measured in 0.1 |
|---|---|---|
| [hum_voice.zz](../examples/hum_voice.zz) | remove 60 Hz hum, keep the voice | hum down 44 dB; voice between the hum lines within 0.01 dB |
| [cylinder_denoise.zz](../examples/cylinder_denoise.zz) | less hiss on the 1888 cylinder, keep the words | hiss in a pause down 21 dB; words within 0.7 dB |
| [record_declick.zz](../examples/record_declick.zz) | clicks out of a 1917 78 rpm record | 451 clicks before, 70 after (100 allowed); music within 0.01 dB |
| [phone_heal.zz](../examples/phone_heal.zz) | dial tones and rumble out of a reading | tones down 11.5 dB, rumble down 29 dB; the change elsewhere 66 dB below the sound there (30 dB required) |
| [truck_beep.zz](../examples/truck_beep.zz) | a truck's reversing beep down under a reading, nothing else | beep down 25.4 dB; the rest within 0.01 dB |
| [drums_down.zz](../examples/drums_down.zz) | drums down about 12 dB under a piano | cymbal band down 11.9 dB; piano within 1.5 dB (3 allowed) |
| [voice_loudness.zz](../examples/voice_loudness.zz) | a quiet voice up to broadcast loudness (-24 LKFS) | -39.2 to -24.5 LUFS, as far as its peaks allow with one gain; true peak -1.0 dBTP |
| [mp3_record.zz](../examples/mp3_record.zz) | clicks and hiss out of a 1920 record, mp3 in and out | 200 clicks before, 26 after (60 allowed); hiss in the lead-in down 15.6 dB; band within 1.2 dB |

The first seven come from `tools/make_examples.py`, the mp3 one from `convert.py` as shown above. There's also
[video_denoise.zz](../examples/video_denoise.zz), written for a 1920s newsreel clip that `fetch_audio.py` doesn't
download, so it has no result here; use it as a starting point for your own video.

These numbers tell you whether the requested change happened. They don't tell you whether it sounds right, so
listen to the result too.

The recordings are public domain or CC0 files from Wikimedia Commons, listed with their licences and SHA-256 in
[examples/sources.json](../examples/sources.json). Where a recording had no fault of its own, the example adds one
(hum, clicks, dialling) with a fixed seed, or mixes two recordings.

## Asking in words

`tools/live_run.py` runs the five example inputs with a plain note each, such as "There is a mains hum under the
voice. Remove it, keep the voice as it is." Fixed word rules in [zumzum/notes.py](../zumzum/notes.py) turn the note
into checks, so the goal is measured the same way whoever writes the program. Hum has to drop at least 20 dB, hiss
at least 6 dB, and a kept voice or piano band has to stay within 3 dB. The rules read phrases, not single words:
"buzz" means mains hum only next to words such as mains, electrical or power, and a note about a phone counts
only tones at telephone frequencies. For hum, hiss and drums, a dB amount in the
note replaces the default. `notes.py` has every trigger word and band.

```
ZUMZUM_DRIVER=rules python tools/live_run.py hum_voice
ZUMZUM_DRIVER=openweight ZUMZUM_LLM_URL=http://127.0.0.1:8091/v1 python tools/live_run.py
```

Without names it runs all five (in PowerShell, set the variable first: `$env:ZUMZUM_DRIVER = "rules"`). `rules`
needs no model; `openweight` talks to any OpenAI-compatible chat server running a local model, such as llama.cpp's
`llama-server`. With `ZUMZUM_DRIVER=file` a person or another program plays the model: each prompt is written
to a file under `ZUMZUM_ANSWERS`, and the answer is read from the file next to it. The model never hears the sound. It gets the note and some measurements (levels, noise floor, quiet
spans, hum, click count, steady tones) and answers with a Zumzum program, which is checked like any other. After
each try it gets the failed checks and checker errors back as text, for up to three versions.

Each version ends as `done`, `not_done`, `damaged`, `unmeasurable` (nothing to measure the goal against) or
`unsupported` (no rule understood the note). Results go to `out/llm/<driver>/`.

## Limits

Zumzum 0.1 is a prototype and the language may change. The checks are objective measurements; there are no
perceptual checks yet. Regions are simple shapes in seconds and hertz.

Channels are processed independently, and there are no stereo-aware operations. `split_hp` is signal processing,
not a trained separation model, so "drums down" is approximate.

There's one engine, NumPy on the CPU. Audio can be 8 to 192 kHz, up to 8 channels and up to an hour, and rendering
holds several copies of it in memory.

Planned: time stretch and pitch shift of a region, de-reverb, separation into layers with trained models (with a
residual layer so nothing is lost), perceptual checks calibrated by listening, and faster engines tested against
the reference.

## Contributing

Issues and pull requests are welcome. Please run `python -m pytest -q` before sending a change; the tests also run on
GitHub Actions with Python 3.12 and 3.13. A change to the language goes into [docs/spec.md](spec.md) and
[zumzum/ops.py](../zumzum/ops.py) together. Contributions are accepted under the Apache License 2.0.
