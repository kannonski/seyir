<img src="web/public/icon.svg" width="96" alt="">

# seyir

*Seyir*, in Turkish music, is the path a melody takes through its makam.

A DJ app that listens to your music before you play it. seyir finds each
track's beats, bars, sections, key, styles and moods ahead of time, splits
stems live, and helps you go from one track to the next: it suggests where
the night can go, lines the mix up on a phrase, and plays the transition you
picked or drew yourself. It scratches too, on the beat, from pads.

The engine is written in Zig and owns the sound card; the interface is a web
page it serves, on the same computer or on a phone on the same Wi-Fi.

![Two decks with their sections, stem pads on deck B, the master volume on top, the effects rack, a blend armed for bar 97, and the library searched for "house"](docs/screens/mix.png)

## What it does

- **Two decks** with beat grids, a bar 1 you can correct, hot cues, loops,
  key lock (on by default), sync, and a 3-band isolator EQ, filter and trim
  per deck. Each deck's pads switch between cues, sections, stems and
  scratch.
- **Sections** (intro, verse, drop, breakdown…) drawn along each track; a pad
  jumps to one on the beat. You can rename, split and merge them.
- **Stems** split live from where the deck plays (vocals, drums, bass, the
  rest), on pads and in transitions.
- **Scratching**: 22 techniques (baby, chirp, transformer, flares, crab,
  tear, clover, swirl, scribble, autobahn, swing flare…), each written as a
  score against the beat and drawn as turntablists write it. Hold a pad and
  the deck scratches; let go and a playing deck slips back to where its
  track would be. Velocity and length are set per deck. Scratch sounds,
  short files of your own (an "ah", a "fresh"), load onto a deck like a
  track; an empty pad adds one.
- **Transitions**: cut, blend, echo out, stems swap, roll (A rolls 3/4 of a
  beat into the bar B drops on, B at its own tempo), scratch (B's sound
  scratched over A's last beats with the techniques you pick, let go on the
  bar), or your own, drawn in Settings → Transitions as one ramp per control
  and deck, with an effect over part of it at its own beats. Drag where the
  mix starts along the track.
- **Journey**: the next tracks to play from the one playing, steered by where
  the night goes (hold, lift, peak, ease, switch style), key, vocals and
  freshness.
- **Library** of any size, with gigs and crates (a crate from a few words),
  search, history, crates sent to Serato, and crates, playlists, hot cues
  and loops brought in from Serato DJ or rekordbox.
- **18 effects** in a rack of six, on the beat; the rack turns into a
  scratch section with every technique.
- **Master** volume over its level meter in dB, red when it clips.
- **Layouts**: lanes, mix ⇄ dig, a side library, and a mixer on screen
  (trim, EQ, filter, channel faders, crossfader and a pitch fader per deck)
  for playing without a controller.
- **Controllers**: a Rane ONE MKII with its motor platters, or any MIDI
  controller described in a JSON file in [controllers/](controllers/). On
  the Rane, SCRATCH puts up the scratch sounds and SHIFT + SCRATCH the
  techniques, paged with PARAM ◂ ▸; the pitch fader sets their velocity and
  the bend buttons their length. Hold a technique with your hand on the
  record and seyir plays only its fader, read off its score: it cuts your
  strokes where the record is (chirp, flares, stab), pulses on the beat
  (transformer), or adds the shake (scribble, hydroplane). Key lock holds
  while the motor turns the record, so the pitch fader never moves the
  key.
- **Keyboard**: play, cue, sync, hot cues and loops, deck A under the left
  hand and B under the right, on any layout (Settings → Controls, or `?`).
- **Phone**: pair a phone with the code in Settings → Phones, scanned or
  typed; only this computer and the phones paired drive seyir. With a
  names Worker set up ([cloud/](cloud/README.md)), the phone opens seyir
  over HTTPS, by a name of its own with a Let's Encrypt certificate, on
  port 8443. Play from it, and mix a
  blend, stems or your own transition by hand with one fader: seyir moves
  the volumes, lows, stems and tempo where the transition has them. Skip to
  the next phrase on the beat; a light says whether the levels are right.
- **Levels**: each track loaded is trimmed to the one playing, or to
  −10 LUFS, and the incoming track's tone matched during a mix.
- **Recording**: REC records the set to a 24-bit WAV with its tracklist and
  a cue sheet, in Music/seyir Recordings.

The journey: where the night goes, and the tracks that take it there from the
one playing.

![Journey: Hold, Lift, Peak, Ease and Switch above the next tracks, each with its tempo, key, energy, style and mood](docs/screens/journey.png)

A transition of your own, drawn in Settings: one ramp per control and deck,
and an effect over part of it.

<img src="docs/screens/transitions.png" width="600" alt="The transition editor: Reverb wash, eight bars of volume, EQ and a reverb on deck A">

## Platforms

| | macOS (Apple silicon) | Linux | Windows |
|---|---|---|---|
| Decks, mixer, effects, library, the page | yes | builds and plays | builds, untested |
| Beat grid and key | yes | yes | yes |
| Stems, sections, styles, moods (the models) | yes, on the GPU (MLX) | yes, on the CPU (MLX and OpenBLAS built in), or on ONNX Runtime (CUDA) | builds, untested |
| MIDI controllers | yes | yes (ALSA), untested on a controller | builds (WinMM), untested on a controller |
| One binary, nothing to download after | seyir.app ([releases](https://github.com/kannonski/seyir/releases)) | a `.deb` or a tarball ([releases](https://github.com/kannonski/seyir/releases)), or `zig build bundle` | — |

On a Mac with 16 GB everything runs live; with 8 GB stems and beats do,
sections, styles and moods while no deck plays (Settings → Library shows
which).

What is missing on Linux and Windows, and where to start:
[docs/porting.md](docs/porting.md).

## Download

Each [release](https://github.com/kannonski/seyir/releases) has seyir with
the models built in, nothing to download after:

- **Mac** (Apple silicon, macOS 26 or later): `seyir-*-macos-arm64.zip`.
  Unzip seyir.app into Applications. It is not notarized: the first time,
  open it from the right-click menu, or allow it in System Settings →
  Privacy & Security.
- **Linux** (x86-64 with AVX2, or arm64; glibc 2.35 or later: Ubuntu 22.04,
  Debian 12, Fedora 36 and on): a `.deb` or a tarball, then
  http://localhost:8080 in a browser.

```sh
sudo apt install ./seyir_*.deb    # then seyir in the applications menu
tar -xzf seyir-*-linux-*.tar.gz && ./seyir-*/seyir
```

## Build

You need [Zig 0.17.1](https://ziglang.org/download/) and Node.js 22 or later.

```sh
git clone https://github.com/kannonski/seyir && cd seyir
(cd web && npm ci)
zig build run                     # the host, on http://localhost:8080
zig build test                    # the unit tests
```

It plays from `~/Music` until you pick a library folder in Settings;
`zig build run -- --help` lists its options.

With the models, everything in one binary that downloads nothing after:

```sh
scripts/fetch-weights.sh          # the models' weights, about 500 MB, into ~/.cache/seyir
zig build app                     # Mac: zig-out/seyir.app
zig build bundle                  # Linux: zig-out/bundle/seyir, about 600 MB
```

On Linux the bundle links OpenBLAS in, so building it needs its static
library: `sudo apt install libopenblas-dev` (Fedora: `openblas-static`).
The binary is built for this computer's CPU; `-Dcpu=x86_64_v3` builds one
for any x86-64 with AVX2.

Two of the models are for non-commercial use only; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contribute

Controller mappings, transitions, effects and the Linux and Windows ports
are the most welcome. [CONTRIBUTING.md](CONTRIBUTING.md) says where each
goes.

- [docs/controllers.md](docs/controllers.md): add your MIDI controller
- [docs/porting.md](docs/porting.md): Linux and Windows
- [docs/domain.md](docs/domain.md): the words seyir uses
- [zig/README.md](zig/README.md): how the engine works, part by part

## Licence

MIT for seyir's code ([LICENSE](LICENSE)). The libraries, ported code and
model weights keep their own licences
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
