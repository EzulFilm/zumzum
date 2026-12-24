# Changelog

What changed in Zumzum, newest first. The language version stays 0.1 until its first breaking change.

## Not released yet

- The README opens with one example you can run: a truck's beep taken down under a reading
  ([examples/truck_beep.zz](examples/truck_beep.zz)), with three short sounds to compare. Tests hold the results it
  quotes against real runs.
- [examples/look.zz](examples/look.zz) changes nothing and draws the sheet, to find times and pitches before you write
  a program. `convert.py --removed removed.wav` also writes what the program took out, so that you can hear whether
  parts of what you wanted to keep are in it.
- The check `keep` takes `noise: <a pause>`. It then judges only the sound that stands 6 dB or more over that noise. Before,
  noise that lay under a voice and went down counted as a loss of the voice, and good results failed. We tried it on
  readings mixed with noise, where the clean voice is known, half of the results damaged on purpose, with a limit of
  2 dB. On the six readings we set its two numbers with, mixed with two fans, it was right for 24 of 24, and without
  `noise` for 20. On six others, with an air conditioner, the same fans and generated noise, it was right for 22 of 24.
  The two it missed had lost 2.1 and 2.3 dB and read 1.8 and 1.9. Without `noise` it was also 22 there, and its two
  mistakes were good results called damaged.
- `tools/measure.py` prints the numbers of a recording, or of two side by side: loudness, noise floor, quiet spans, level
  per octave and the loudest moments. It changes nothing. Digital silence is named and is not
  taken for the noise floor.
- The before and after sheets of `convert.py`, `fix.py` and the examples no longer show the results of the checks. They
  are in the terminal and in the `.json` file, as before. Of the program, the sheet and the `.json` file of `convert.py`
  show only the file name, so that a picture you pass on doesn't show your folders.
- The checks `hum_drop` and `mains_hum_drop` say that hum is gone only when no single line stands 6 dB or more over the
  sound beside it. Before, they judged all lines together, and a voice beside the high lines could hide a low one: in
  our hum example the line at 60 Hz still stood about 20 dB out, and the check called the hum gone. A program that passed
  that way can fail now. The text of a failed check names the strongest line.
- The hum example cuts 4 Hz around each line instead of 3. The hum falls by 44 dB instead of 26, and the cut takes a
  little more of the voice (15 dB under it instead of 16). The standard width stays 3 Hz. The guide shows the example
  as the program draws it today; its old picture came from an earlier version of `dehum`.
- [AGENTS.md](AGENTS.md) tells an AI chat how to clean a recording with Zumzum, step by step.
- `convert.py` names a mistake in a program with its line, a missing file or a missing ffmpeg, in one line
  each.

## 2026-12-24

- Wave sheets (`zumzum/waves.py`) show whether two versions of a hit swing together, hit by hit in four low bands up to
  650 Hz, and how much louder or softer yours is in short spans after the hit. They only measure; no sound is moved.
- The checks `keep`, `untouched` and `change` name the moment when a tenth of a second stands out, such as a short hole.
  One number for a long selection hid it. What passes stays the same.
- When a record can't be made again in the same words and another version of the code wrote it, `verify.py` names that
  version.
- `tools/verify.py` compares every field of the repair record when you give it the source. Before, a check that was left
  out of the record, a changed text or an extra field still read VERIFIED. It now says whether the recorded result is
  PASS or FAIL (exit code 3 for FAIL), checks the sound and the picture of videos too, and answers with one line when a
  file or a record can't be read. A file with a second sound track is not verified, because a player may choose that one.
  A record can no longer hand its own arguments to ffmpeg.
- `convert.py` keeps the sound of a video in its place. When the sound of the input started later than the picture, it was
  moved to the start, so it came too early. A pause that the recorder left out of the sound was lost in the same way. The
  end of the picture was cut when the sound was shorter; now the whole picture is kept. Outputs with one of these faults
  are no longer verified: make them again.
- Pictures that were cut away from a film without encoding came back when `convert.py` wrote an `.mkv`. It now refuses `.mkv`
  for such a film. In `.mp4` and `.mov` they stay hidden, but they are still in the file.
- `convert.py` no longer stops at a film with a camera's time code or with chapters.
- `convert.py`, `fix.py` and `batch.py` never write over an input, also not under another name of the same file, and
  `batch.py` refuses inputs that would share one output. `fix.py` keeps the whole name of a file such as `talk.v2.wav`.
- `tools/match.py` draws match sheets from one text file (TOML) that names the recordings, the hits and the places to
  follow. The whole file is checked first, and every mistake is listed with its place in it. All hits of one sheet may
  last 400 seconds together, so that a sheet fits into the memory of a laptop. There is an example with invented sounds in
  `examples/match`.
- Match sheets take less time: narrow bands are computed from fewer samples, and the sheets of one part share their
  maps. The strip of the whole passage can start at bar 1 instead of at the start of the file.
- Range sheets (`zumzum/ranges.py`) draw a recording over the range of many finished ones that you choose: tone, width, and
  how far loud and quiet parts lie apart. The sheet says how many points of one record usually lie outside the range of
  the others.
- A named place that is too soft to be heard next to the rest of the hit reads "too soft" and gives no advice. A match
  sheet names the hits that only one of the two recordings plays, even when half of them are missing.
- A match sheet compares the two recordings only with each other. The number for the reference against itself, the band
  around each level curve and the milliseconds of single hits are gone, and so is the argument `kinds`.
- A named place shows no number when the two recordings are not lined up. A silent lead leaves its rows of a groove
  sheet blank. A start past the end and a hit time that is not a number are refused with a clear message.

## 2026-12-23

- We added match sheets (`zumzum/match.py`), to match one instrument to a reference: the same hits of both recordings
  are laid over each other. Each sheet opens with at most three instructions, then a table of dB per frequency range and
  part of the sound, middle and side, and one panel that fits the instrument: pitch over time (kick, toms), harmonics
  (bass), notes (chords) or tone (hats). Maps in ms and Hz show where the differences lie.
- Named places (`zumzum/windows.py`) follow a chosen range and moment through every hit. They show a part that lies
  under a louder one, such as the body of a snare on a kick.
- A separated copy of our own mix can be given as a check. The sheet tests first that it is the right part, and fades
  each difference that the separation may have made.
- A match sheet gives an instruction only for a difference that is larger than chance makes it when the hits vary, and
  only from four hits on. It says so when there are too few hits or when the two recordings are more than 30 ms apart, and
  it names single hits that are missing or unlike the others.

## 2026-12-22

- We added groove sheets (`zumzum/groove.py`), for two records whose average spectra and levels agree but that do not
  sound alike. They show what stays between the hits in every band, which bars are the same recording again (a loop),
  how the lead's tone moves, where it stands between middle and sides, how noisy it is and how far it stands over the
  rest. The measures behind them (accents per sixteenth, bass colour, level through one cycle) can be called alone.
  Held notes and silence are left blank, because they can't be told from a loop.

## 2026-11-30

- We added production sheets (`zumzum/production.py`), which show how the parts of a mix work together. From separated
  parts they measure how far the bass dips at each kick, where the lead is covered by another part, how much sound
  follows each hit, how dense each part is, and where it sits between left and right. `production_sheet` puts several
  records side by side; `stems_sheet` shows the parts of one mix and where they pile up. `onset_times` finds the hits.
- We added compare sheets (`zumzum/compare.py`) and the pop view (`tools/pop_view.py`), which show several recordings
  on the same scales, and corrected how the before and after sheets draw waveforms, time axes and levels.

## 2026-11-12

- The rules driver reads more ways of saying it: a phone in other words (telephone, number pad, push-button keys),
  rumble described as a drone or boom underneath (but not a wanted drone such as bagpipes or a singer), and it writes
  hum removal for only one mains series when one clearly stands higher. Keypad and dial tones are healed in narrow
  boxes around each tone, so less of the voice under them is rebuilt.
- We made `denoise` gentler on old recordings: when no noise sample is given, its noise estimate under 500 Hz is no
  higher than each frequency's steady level, so less of the programme's bass is taken for noise; the rules driver
  uses it only when the request asks for hiss or noise removal, and more gently (mmse, 8 dB, noise_db -3).
- We added a change budget to the damage gate: hum and rumble are steady, so a `dehum` node or a low cut (a gain under
  0 dB on a band that ends at or under 200 Hz) may remove only a fixed amount more than the steady hum or low noise it
  targets; removing more is reported as taking the programme. The steady level of each bin is its power averaged over
  0.4 s, then its quietest tenth over the file.
- We added a voice clean-up preset (`tools/clean_up.py`, `zumzum/preset.py`) that chooses hum removal and a low cut
  only where its checks find steady hum or rumble, then applies one loudness gain.
- We changed `dehum` to a fixed notch: each hum line (f0 and its harmonics) is cut by `depth_db` for the whole file,
  the same in every frame, one bin either side of the line, and the default FFT is now 32768. Before, each cut
  followed the level of the neighbouring bins frame by frame. On 20 new test recordings with hum the fixed notch
  repaired more (median +9.8 dB against +6.4 dB) and left none worse than its input (the old cut left 3).
- We removed the `gate_db` and `gate_release_ms` options from `denoise`.

## 2026-11-11

- We made `tools/fast.py` measure the program's loudness, true-peak, loudness-range, RMS and hum checks and the
  damage gate too, from the files and in blocks, with the same results as the whole-file checks.
- Fixed: when the true-peak ceiling, not the target, decided the loudness gain, the result sat exactly on the
  ceiling, so a `true_peak` check at the same ceiling passed or failed by rounding. `loudness` now stays 0.01 dB under
  its ceiling.
- We added a faster path that uses little memory for simple chains (`tools/fast.py`, `zumzum/stream.py`): hum
  removal, a gain on a band and one loudness gain run from file to file in blocks, with the same output as the
  reference engine.
- The damage gate now refuses a version where `declick` was run on a clipped recording and mostly rewrote the
  clipped peaks. We found that this leaves a file further from the original than it was, while every check stayed
  silent. A few clicks that hit the ceiling on their own are not counted as clipping.

## 2026-11-10

- The rules driver (the loop without a model) now takes its nodes from the same phrase rules that set the checks. We
  added a rule for rumble (a fixed low cut under 75 Hz) and one that removes keypad and dial tones by healing the
  boxes around them. When the mains frequency is unknown it writes both the 50 Hz and the 60 Hz hum nodes.
- We added `loudness`: one gain that brings a layer to a loudness target, capped by a true-peak ceiling. It does not
  limit or compress. New checks: `loudness`, `true_peak`, `loudness_range`, `rms`, `noise_floor`.
- We added `tools/fix.py --spec` and `tools/batch.py`: bring a file, or a folder, to the published delivery targets
  of Apple Podcasts, ACX, EBU R 128 or ATSC A/85, and measure the delivered file (targets from their published
  specifications; not affiliated with or endorsed by Apple, Audible (ACX), the EBU or ATSC). A file that would need
  limiting is reported, not fixed.
- We added the repair record: every output carries the program, the check results and hashes of the source and the
  result, inside the file and beside it. `tools/verify.py` checks it and can run the program again.
- We added `attenuate`, which can only turn parts of a recording down, and the `attenuated` check that measures it.
- The rules that turn a request into checks now read phrases, not single words, and a request about a phone only
  counts tones at telephone frequencies. New report-only checks: `mains_hum_drop`, `filled`.
- We added a file driver for the editing loop (`ZUMZUM_DRIVER=file`): a person or another program writes each
  answer to a file.
- The hum check now says which way it passed. Drawing a sheet for a long file no longer needs tens of gigabytes
  of memory. Time spans and bands in a node's parameters are checked against the file.
- The README is short now; the full walkthrough moved to `docs/guide.md`.

## 2026-11-04

- Review fixes: each goal in a request takes its own amount, downloads and model replies are bounded, requests may
  span several lines, `convert.py` refuses to overwrite its outputs unless asked.

## 2026-10-29

- Zumzum 0.1: the language, the checker, the NumPy reference engine and six operations; limits on input size and a
  safer conversion of media files.
