# Zumzum

Zumzum is a small open-source language for sound repair. A repair is a text file that says what to change in a
recording. It can also say what has to stay as it was, and Zumzum measures both.

For this example we put two real recordings together: somebody reads a poem, and a garbage truck backs up and beeps. The
job is to take the beep down and leave everything else alone. In these pictures time runs from left to right and pitch
from bottom to top. Darker is louder. The beep is red.

Before:

![Twelve seconds of a reading. The words are groups of dark curved lines. In the middle a truck's beep crosses them as a
row of red bars.](docs/img/readme_beep_before.png)

First try, the whole moment turned down:

![The same twelve seconds. In the middle the red bars and the dark lines around them are both pale.](docs/img/readme_beep_first.png)

Second try, only the beep turned down:

![The same twelve seconds. In the middle the red bars are pale and the dark lines around them are as before.](docs/img/readme_beep_second.png)

In [the program](examples/truck_beep.zz) the job is two lines:
```
check beep_down = drop(at: beep, min_db: 20)
check rest_kept = keep(at: rest, tol_db: 1)
```

`rest` is everything except the beep. This is what Zumzum prints after the first try:
```
PASS beep_down: beep went down 30.0 dB (needed >= 20 dB)
FAIL rest_kept: rest changed by -4.44 dB (worst: the octave from 4000 Hz), allowed +-1 dB; at 5.33 s it is -22.8 dB
```

So the rest got softer by 4.44 dB where 1 dB was allowed, and the line says where to listen: at 5.33 seconds. The second
try picks the beep by its moment and its pitch, and both checks pass. The truck's engine is still there, because the
program only asked for the beep.

A pass means that these numbers hold. It doesn't mean that the result sounds good, so listen to it. `keep` compares how
loud each octave is before and after. A change that leaves those levels alone isn't seen.

## Install

You need Python 3.12 or later. On Windows, activate with `venv\Scripts\activate`.
```
git clone https://github.com/EzulFilm/zumzum && cd zumzum
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

Then run the example above. The first line downloads the recordings, about 18 MB:
```
python tools/fetch_audio.py
python tools/make_examples.py truck_beep        # writes out/examples/truck_beep/
```

You get the sound before and after, what was taken out, and a sheet with the pictures and the checks.

## Your own file

This needs [ffmpeg](https://ffmpeg.org/) on your PATH. It is not included.
```
python tools/convert.py my_repair.zz talk.mp3 talk_repaired.mp3 --sheet sheet.png
```

Start from one of the programs in [examples/](examples/) and change its times and pitches, because each one is written
for its own recording. The exit code is 0 only when every check passes and a last test finds no damage, such as
clipping.

To bring a file to a delivery loudness you don't write a program:
```
python tools/fix.py --list                                  # the delivery targets and their numbers
python tools/fix.py --spec podcast-apple talk.wav out/      # or audiobook-acx, ebu-r128, atsc-a85
python tools/verify.py out/talk.mp3 --source talk.wav       # check the repair record
```

The repair record is stored in the delivered file and next to it. It holds the program, each check's result, and hashes
of the source and the result. With the source at hand, `verify.py` runs the program again and compares.

## What it does

- Removes or reduces hum, hiss, clicks and short tones.
- Turns drums down under other music.
- Brings a file to a delivery loudness: Apple Podcasts, ACX, EBU R 128 or ATSC A/85. Results are measured against
  each specification's published numbers. This is not a certification. Not affiliated with or endorsed by Apple,
  Audible (ACX), the EBU or ATSC; targets are taken from their published specifications.
- Can turn sound down only (`attenuate`): everything you hear comes from your recording; it can only lower parts
  of it, never add sound.
- Draws a recording next to a reference, to show where the two differ: the whole mix, its parts, its groove, or one
  instrument hit by hit. These sheets only measure; they never change the sound.

## What it doesn't do

- It does not limit or compress. A file whose peaks leave too little room is reported as "needs limiting", not
  fixed. On our 40 public test recordings, 26 met their targets: all 20 broadcast files, 5 of 10 podcast files
  and 1 of 10 audiobook files.
- It does not remove noise when fixing loudness. A noisy recording keeps its noise.
- In a program you say yourself when the fault happens and at which pitch.
- It is a prototype: the language may change, and there is one engine, which runs on the CPU.

## Read more

- [docs/guide.md](docs/guide.md): the full walkthrough (the language, the examples, comparing with a reference, asking
  in words).
- [docs/spec.md](docs/spec.md): the language definition.
- [CHANGELOG.md](CHANGELOG.md): what changed, and when.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The Apache licence does not license the name "Zumzum";
if you publish a changed version, please give it another name.

The recordings are not part of this repository. They are public domain or CC0, and
[examples/sources.json](examples/sources.json) lists each one with its author and licence.
