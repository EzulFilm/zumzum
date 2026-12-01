# Zumzum: open items

Ideas for review, not commitments. Each item says what to build, what exists today and why.

## Layer editing (2026-11-30)

The main idea: processing splits a sound into layers that add back up to the original, so nothing is lost and every
part keeps its own level. Most useful first:

1. **Split into layers that sum to the input.** Today `split_hp` keeps one part; there's no remainder layer.
   - Add `split3`: tonal, transient and residual layers, where residual = input minus the other two.
   - Add a check that the layers add back up to the input.
2. **Extract and merge.** Today layers exist, but no op moves a selection's content between them.
   - Add `extract`: the selection's content goes to a new layer and the rest stays.
   - Add `merge`, with gains. Check the rest with `untouched`.
3. **Transient selection.** Today only `declick`'s detector and `split_hp` find hits.
   - Add a selection `transients(sens, width_ms)` that returns hits as time spans, usable with `gain` (soften a
     kick, lift a snare).
4. **A harmonic selection that follows the pitch.** Today `harmonics` has one fixed f0.
   - Let f0 be a path of t:f points, or a tracked f0, to isolate one sung or played note through its bends.
5. **Keep what was removed as a layer.** Today `denoise` and `attenuate` only subtract.
   - Add an option to output the removed part as a layer. Mixed back at, say, -12 dB, it reduces noise rather than
     deleting it.
6. **Mid/side.** Missing today.
   - Add an `ms` op that gives mid and side layers, plus a mono-compatibility check.
7. **More selection shapes.** Today: `time`, `band`, `box`, `harmonics`, `all`.
   - Add `poly(points)`, `ellipse`, and `wand(seed_t, seed_f, tol_db)` (connected cells near a seed level).
8. **Gain envelope.** Today `gain` is constant over a selection.
   - Allow a curve of t:dB points, checked with `change`.
9. **Heal several layers with one selection.** Today `heal` runs per node and layer.
   - Let one node take a list of layers.
10. **Declip.** Today there's only the `peak` check.
    - Add a `declip` op (AR or cubic interpolation across flat-topped runs) and a `clipped_count` check.
11. **Null-test view.** Today there are before/after sheets.
    - Add a diff sheet: the spectrogram of one layer minus another, with a fixed colour per layer.
12. **View settings that are inspection only.** Today the `stft` block also drives processing.
    - Add a `view` block (min_db, max_db, size) that sheets use and ops never do.
13. **Feather on `harmonics`, with a fade shape.** `time`, `band` and `box` already have feathers.
14. **Batch over files.** Add `zumzum batch program.zz files...`, writing one report per file.
15. **Unmix by example, without a model.** The user gives sample boxes per source, and a soft mask is built from
    their average spectra. Low priority.

Not planned: voice enhance (resynthesis adds content that wasn't recorded), VST plugin chains, shortcut presets.

## Pop view (`tools/pop_view.py`, 2026-11-30)

- Stem lanes need separated stems; separation runs outside Zumzum. Decide whether a `separate` step belongs in tools.
- Add a beat-synchronous self-similarity option (frames on the beat grid instead of every 0.5 s), so the bar-level
  groove grid reads more cleanly.

## Drawing correctness review (2026-11-30)

Every figure was checked on signals with known answers. Fixed: the sheet waveform (decimated, mono-sum), sheet
time-axis alignment, the "dBFS" label, the README after-grid, and four pop_view faults (stem lanes, YIN on silence,
loudness at 22.05 kHz, novelty offset and scales). Still open:
- **Sheet zoom levels:** the linear zoom moves the long-window crossover, so a 280-700 Hz tone reads up to 2 dB
  brighter in the zoom than in the main column on the same colour scale. Keep the crossovers, or say so in the title.
