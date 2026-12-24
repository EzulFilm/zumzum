# Zumzum

Zumzum is a small open-source language for sound repair. A repair is a text file that says what to change in a
recording. It can also say what has to stay as it was, and Zumzum measures both. It runs from the command line on audio
files. It is not a plug-in and has no window.

For this example we put two real recordings together: somebody reads a poem, and a garbage truck backs up and beeps. The
job is to take the beep down and leave everything else alone. In these pictures time runs from left to right and pitch
from bottom to top. Darker is louder. The beep is red.

Before. For almost three seconds the beep sounds over the words:

![Twelve seconds of a reading. The words are groups of dark curved lines. In the middle a truck's beep crosses them as a
row of red bars.](docs/img/readme_beep_before.png)

First try, the whole moment turned down. In those seconds you hear almost nothing, not even the words:

![The same twelve seconds. In the middle the red bars and the dark lines around them are both pale.](docs/img/readme_beep_first.png)

Second try, only the beep turned down. You hear the words again, with the truck's engine under them:

![The same twelve seconds. In the middle the red bars are pale and the dark lines around them are as before.](docs/img/readme_beep_second.png)

The beep is 25 dB softer in the second try and 30 dB in the first, so its red is pale and not gone. To listen, download
the twelve seconds as MP3: [before](docs/sound/truck_beep_before.mp3?raw=true),
[first try](docs/sound/truck_beep_first.mp3?raw=true), [second try](docs/sound/truck_beep_second.mp3?raw=true).

In [the program](examples/truck_beep.zz) you pick a part of the sound, say what happens to it and then what has to hold:
```
sel moment = time(t_s: 5.28..8.1)
sel beep = moment and band(f_hz: 1215..1295)
sel rest = not beep

node quiet = gain(db: -30) at beep

check beep_down = drop(at: beep, min_db: 20)
check rest_kept = keep(at: rest, tol_db: 1)
```

The first try said `at moment` where the second says `at beep`. Nothing else is different. This is what Zumzum printed
after the first try, with the long line broken in two:
```
PASS beep_down: beep went down 30.0 dB (needed >= 20 dB)
FAIL rest_kept: rest changed by -4.44 dB (worst: the octave from 4000 Hz),
     allowed +-1 dB; at 5.33 s it is -22.8 dB
```

Outside the beep, the octave from 4000 Hz lost 4.44 dB over the whole clip, where 1 dB was allowed. The moment that
stands out most is at 5.33 seconds: 22.8 dB softer. In the second try both checks pass. The engine is still there,
because the program only asked for the beep.

A pass means that these numbers hold. It doesn't mean that the result sounds good, so listen to it. `keep` compares how
loud each octave is before and after. A change that leaves those levels alone isn't seen.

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
  [More below](#compare-your-version-with-a-reference).

## Install

You need Python 3.12 or later.
```
git clone https://github.com/EzulFilm/zumzum
cd zumzum
python3 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
```

On Windows the third line is `python -m venv venv` and the fourth is `venv\Scripts\activate`.

Then run the example above. The first line downloads the recordings, about 19 MB:
```
python tools/fetch_audio.py
python tools/make_examples.py truck_beep        # writes out/examples/truck_beep/
```

You get the sound before and after, what was taken out, and a sheet with the pictures. The results of the checks are
printed, and they are in `results.json`.

## Your own file

This needs [ffmpeg](https://ffmpeg.org/) on your PATH. It is not included.

Measure and look at your recording first. The first line prints its loudness, its noise floor, the quiet spans and the
loudest moments; give it a second recording and you get both side by side. In the second line
[examples/look.zz](examples/look.zz) changes nothing and draws a sheet, with seconds along the bottom and Hz up the side:
```
python tools/measure.py talk.mp3
python tools/convert.py examples/look.zz talk.mp3 same.mp3 --sheet look.png
```

Then copy one of the programs in [examples/](examples/), put in the times and pitches you found, and run your copy:
```
python tools/convert.py my_repair.zz talk.mp3 talk_repaired.mp3 --sheet sheet.png --removed removed.wav
```

Listen to `removed.wav` too. It holds what was taken out, and there should be no words in it.

A mistake in a program is named with its line. The exit code is 0 only when every check passes and a last test finds no
damage, such as clipping.

The whole recording is held in memory: about 10 MB for each second of stereo sound, so five minutes need 3 GB. Cut longer
ones into parts.

Do you work with an AI chat that can run commands? Give it the address of this page and say what bothers you in the
recording. [AGENTS.md](AGENTS.md) tells it how to go on. It runs commands on your computer: read them before
you say yes. What the AI reads, such as numbers and pictures of your sound, goes to the company that runs it.

To bring a file to a delivery loudness you don't write a program:
```
python tools/fix.py --list                                  # the delivery targets and their numbers
python tools/fix.py --spec podcast-apple talk.wav out/      # or audiobook-acx, ebu-r128, atsc-a85
python tools/verify.py out/talk.mp3 --source talk.wav       # check the repair record
```

The repair record is stored in the delivered file and next to it. It holds the program, each check's result, and hashes
of the source and the result. With the source at hand, `verify.py` runs the program again and compares.

## Compare your version with a reference

`tools/match.py` puts one instrument of yours next to the same part in another recording and goes through it hit by hit.
You can try it on two invented drum tracks. In the second one the drum's body is 12 dB softer:
```
python examples/match/make_sounds.py
python tools/match.py examples/match/example.match.toml out/match
```

It draws a sheet for each comparison in that file and prints what differs. For the drum hits it found by itself:
```
kick_found: 8 hits, level -0.1 dB, +0 ms
  middle, 200-500 Hz, 0 to 200 ms: -12.0 dB
```

So your drum is about as loud and on time, and between 200 and 500 Hz it is 12 dB softer. `middle` is what the left and
right channels share. The sheet doesn't say which version is better. Other sheets compare whole mixes, their parts, the
groove or the waves of single hits. They are all in [the guide](docs/guide.md#comparing-with-a-reference).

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

The recordings of the examples are public domain or CC0. [examples/sources.json](examples/sources.json) lists each one
with its author and licence. They are downloaded, not part of this repository, except for the three short MP3 files
above.