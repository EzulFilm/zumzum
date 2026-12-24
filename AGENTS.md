# For an AI that uses Zumzum for somebody

You were asked to clean a recording. Zumzum does the sound work: you write a short program, it runs the program and
measures the result. You can't hear, so the numbers and pictures are what you have, and the person listens.

## Rules

- Show the commands you run. Ask before you install something on the computer itself, such as ffmpeg, and before you
  write over a file.
- Never change the original. Write the result beside it under a new name and keep everything else in one work folder.
- Don't send the recording anywhere. Nothing here needs that.
- Say "I measured", never "it sounds".
- Say when a check fails, also when you think it is wrong. PASS means that the measured numbers hold, not that it sounds
  good.

## 1. Ask, then install

If the person hasn't said it, ask what bothers them. A recording can have three faults and they may mind only one. When
nothing needs doing, say so and stop.

Python 3.12 or later, and [ffmpeg](https://ffmpeg.org/) on the PATH.
```
git clone https://github.com/EzulFilm/zumzum
cd zumzum
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

On Windows: `python -m venv venv`, then `venv\Scripts\python -m pip install -r requirements.txt`. Below, `python` is the
one in `venv`. Without git, download the page as a ZIP file.

## 2. Measure and look

Make a folder `work` first. Then:
```
python tools/measure.py talk.m4a
python tools/convert.py examples/look.zz talk.m4a work/same.wav --sheet work/look.png
```

Open `work/look.png`. A steady noise is an even veil or straight lines from left to right; a voice is stacked curved
lines with gaps between the words. A whole recording in one picture hides short faults, so cut out the two or three
seconds in question and draw those too: `ffmpeg -ss 20 -t 3 -i talk.m4a work/part.wav`. `quiet spans` are places where
only the noise may be left. Check them in the picture.

Somebody may give you an example of how it should sound: `python tools/measure.py talk.m4a example.mp3` puts the numbers
side by side. Aim at its loudness, its noise floor and its tone as a whole. Nothing of the example goes into the result.

## 3. Write the program

For a steady noise under a voice, such as a fan, hiss or an air conditioner:
```
zumzum 0.1
name "Fan under a voice"

sel noise = time(t_s: 0.3..2.7)          # only noise, nobody speaks: the program learns it here
sel pause = time(t_s: 12.3..12.9)        # another pause, only measured
sel voice = band(f_hz: 200..8000)        # with the s and t sounds, which are above 4000

node clean = denoise(mode: logmmse, profile: noise, reduce_db: 15)
layer main = clean

check noise_down = drop(at: pause, min_db: 10)
check voice_kept = keep(at: voice, tol_db: 2, noise: pause)
```

Put in your own times. The noise span decides most. A single word inside it is enough, and the program takes the voice
for noise; half a second without speech is better than three seconds with a breath in them. The other settings matter
less: 10 to 20 for `reduce_db` is the usual range, and a little even noise left over sounds better than a watery voice.

`noise: pause` in the last line matters. With it, the check judges only the sound that stands clearly over the noise,
which is the voice. Without it, noise that lies under the voice and goes down counts as a loss of the voice, and a good
result fails. The number reads a little low: in our tests with a known clean voice the true loss was up to a half
larger. So 1.8 with a limit of 2 can be a loss of more than 2: listen, or try a smaller `reduce_db`. The line also says
how much of the selection it judged.

Change one thing at a time and keep the last good version. When two settings change together, nobody knows which one
helped. For a long recording, get the program right on 20 to 30 seconds with a pause in them, then run the whole file.

| Fault | Start from |
|---|---|
| steady noise | the program above |
| hum of the mains, 50 or 60 Hz | [examples/hum_voice.zz](examples/hum_voice.zz) |
| a beep, a whistle, one pitch for a while | [examples/truck_beep.zz](examples/truck_beep.zz) |
| clicks and crackle | [examples/record_declick.zz](examples/record_declick.zz) |

All operations, selections and checks are in [docs/spec.md](docs/spec.md). You don't need to read the source. Echo,
wind, other voices, music and traffic can't be taken out with this.

## 4. Run it and read the result

```
python tools/convert.py work/fan.zz talk.m4a work/talk_clean.m4a --sheet work/sheet.png --removed work/removed.wav
```

Work in `work` and copy only the finished file beside the original.

It prints one line for each check. The exit code is 0 only when all pass and no damage was found.

- PASS is one number for the whole selection. A second of speech can be missing and `keep` still passes. Go through the
  change picture at the bottom of the sheet from left to right. Words that were kept are dark there, and noise that
  went down is an even blue. A bright blue column where the picture "before" shows words is speech that is gone.
- `keep` fails: the voice lost too much. Look first whether somebody speaks in the noise span, then lower `reduce_db`.
  In a loud noise some loss can't be avoided; then say how much it is.
- A line ends with a moment, such as `at 5.24 s it is -13.3 dB`: look there in the sheet. In a gap between two words
  that is the noise going down. In the middle of a word it is damage.
- `drop` fails: the noise in the pause may be another one than in the noise span, such as a fan that turns. Try a span
  closer to it.
- `DAMAGE ... it took programme`: a low cut took more than a steady rumble. It can be the voice, or a rumble that comes
  and goes. Compare the moments with the words, and tell the person about the line either way.

## 5. Loudness, if they want to publish it

`python tools/fix.py --list` shows the targets, `python tools/fix.py --spec podcast-apple work/talk_clean.m4a work/out`
makes the file and checks it after encoding. It uses one gain for everything and doesn't limit peaks. When a few loud
moments leave too little room, it says how far the file fell short. Then:

1. `python tools/measure.py work/talk_clean.m4a --over -7` lists those moments. The limit is the true peak you may have
   (-1) minus the gain you still need.
2. Turn each one down in a program by what it is over, and one more. Start 0.02 s earlier and end 0.02 s later than the
   list says: `sel p1 = time(t_s: 8.30..8.46, feather_ms: 15)` and `node down1 = gain(db: -3) at p1`. Moments with the
   same gain can share one selection: `time(...) or time(...)`. Put `analysis stft(size: 512, overlap: 4)` in the second
   line, or the turn reaches too far around the moment. Several nodes go one after the other:
   `layer main = down1 -> down2`.
3. Run `fix.py` on the result. Two or three rounds are normal.

## 6. Tell the person

- What you took out, by how much, and what the voice lost, in the numbers that were printed.
- Which check failed, if one did.
- Where the files are: the result, the sheet, and `removed.wav`. If words can be heard in `removed.wav`, the program
  took too much.
- Compare before and after at the same loudness, because the louder one usually seems better. Turn a copy of the louder
  one down, never the softer one up: `ffmpeg -i work/talk_clean.m4a -af volume=-5dB work/after_same_level.wav`.
- That you can't hear it, and which two or three moments they should listen to.
- Ask what still bothers them. "Too much fan" means a higher `reduce_db`, "my voice sounds thin" a lower one.
