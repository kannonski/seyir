# Porting seyir to Linux and Windows

seyir is played on macOS today. The host builds for Linux and Windows and CI
builds it for both on every push, so a port is about filling in what is
missing, not untangling it. This page lists what is missing and where it
goes.

## Build and test for another OS

From any computer, as Zig cross-compiles:

```sh
zig build -Dtarget=x86_64-linux-gnu      # zig-out/bin/seyir
zig build -Dtarget=aarch64-linux-gnu     # a Raspberry Pi 4 or 5, 64-bit
zig build -Dtarget=x86_64-windows-gnu    # zig-out/bin/seyir.exe
```

On the OS itself, `zig build test` and `zig build run`. `zig build play` plays
one file and prints how the sound card keeps up: the first thing to check on
a new machine.

## Where the differences live

| | File | |
|---|---|---|
| Sound output | `zig/ma_out.c`, `zig/output.zig` | miniaudio: Core Audio, ALSA, PulseAudio, JACK, WASAPI. Works everywhere. |
| Decoding | `zig/decode.zig` | miniaudio for MP3, FLAC and WAV everywhere; M4A and the rest through FFmpeg (built into the bundle, or `ffmpeg` on PATH). M4A streams onto a deck everywhere, its length read from its boxes (`zig/mp4.zig`) off macOS; Ogg and the rest decode whole first. |
| MIDI | `zig/midi.zig`, `zig/midi/*.zig` | one backend per OS behind one interface: CoreMIDI, ALSA's sequencer, WinMM (below). |
| Everything else | `zig/platform.zig` | mapping a file, ending a child process, the computer's name, Ctrl-C. |
| The models | `zig/stems/*.zig` | MLX on Apple GPUs, ONNX Runtime everywhere (below). |
| The app | `zig/app.zig`, `zig/bundle.zig` | the macOS app and its menu bar item. |

## What is missing

### MIDI on Windows and Linux

`zig/midi.zig` says what a backend provides: `Device` (open by a part of
the name, send, close) and `Watch` (devices plugged in and out). The bytes
read go through `midi.Parser`, which handles running status and SysEx.

On Windows, `zig/midi/winmm.zig` is WinMM, written but not yet run on a
Windows computer or a controller: CI only builds it. A controller is an
input and an output there, each found by a part of its name (WinMM keeps
31 characters). Input comes to a callback on WinMM's thread, short messages
and SysEx in four 1 KB buffers handed back as they are read; timestamps are
`Io.Clock.awake`'s (the performance counter). WinMM says nothing of devices
plugged in or out, so `Watch` reads the lists again each time the watcher
asks (four times a second). Another app holding the controller's input
(Serato, say) makes `open` fail with `error.MidiBusy`: WinMM lets one app
open an input at a time. The structs' layout is checked at compile time
against Windows' headers. To try it without a controller, loopMIDI makes a
virtual port, and a mapping whose `match` is its name (docs/controllers.md)
opens it; MIDI-OX shows what seyir sends.

On Linux, `zig/midi/alsa.zig` is ALSA's sequencer, loaded with `dlopen` as
miniaudio loads ALSA (seyir builds without its headers, and starts without
libasound, controllers then unseen). A port's name is its client's and its
own, as `aseqdump -l` lists them; `Watch` hears the sequencer's
announcements, so a controller plugged in joins at once. Its test sends
notes, a control change, pitch bend and SysEx through the kernel's
`Midi Through` port and reads them back; it skips where there is no
sequencer (`/dev/snd/seq`).

### The models on Linux and Windows

Stems, sections, beats and downbeats, styles and moods run on MLX (Apple's
GPU, or the CPU on Linux) or on ONNX Runtime (`zig/stems/ort.zig`): CUDA,
DirectML, Core ML or the CPU. `zig build tools` builds the five tools on any
OS: on Linux with MLX for the CPU built in, unless `-Dmlx=PREFIX` links an
mlx-c instead (one built for CUDA, say); on Windows with ONNX Runtime alone.
Every tool takes `--backend` and `--threads`; `auto`, the default, is the
engine its own model ran fastest on here: where more than one can run it,
the tool times each once and keeps the pick in `~/.cache/seyir/<tool>-engine`
(`zig/stems/engine.zig`). On an 8-core x86 box, beats and styles went to ONNX
Runtime, moods and allin1 to MLX; `seyir-sections --split` splits on
seyir-stems' pick. The host reads `seyir-stems --engine`'s speed and the memory at
start (`zig/spec.zig`): at 3× playback and 16 GB everything runs while a deck
plays, with 8 GB stems and beats only, below that the models run only while
no deck plays. Analysis made ahead is used on any computer.

#### MLX on the CPU

The Linux tools take the same weights as the Mac, nothing exported, and
OpenBLAS at run time (`libopenblas0` on Debian and Ubuntu, or another CBLAS
named by `SEYIR_BLAS`). `zig/bundle/mlx_cpu/blas.c` loads it at first use,
names its kernels from CPUID (OpenBLAS reads some virtual CPUs wrong and
crashes) and keeps it to one thread; `OPENBLAS_CORETYPE` and
`OPENBLAS_NUM_THREADS` win. On the CPU, SCNet runs in float32 (most CPUs
emulate float16) and MLX's compile is off (it would run a C++ compiler at
first use, for nothing).

MLX's CPU backend is written for Apple's; elsewhere its loops are scalar.
`zig/bundle/mlx_cpu/` changes that, applied by the build (which needs
`patch`):

- `vec_simd.h`: MLX's vector type on GCC and Clang vector extensions, as wide
  as the CPU the tools are built for;
- `conv.patch`: depthwise and 1×1 convolutions without MLX's naive loops;
- `copy.patch`: contiguous copies in one go.

Stems come out as MLX makes them on the Mac's CPU (within 99 dB); beats and
sections as ONNX Runtime makes them. Styles (CLAP) run on MLX alone for now:
there is no ONNX graph of it yet, so a Windows build has none. On one core of
a QEMU VM with AVX2, for a 6-minute track:

| | MLX | ONNX Runtime |
|---|---|---|
| Beats | 26 s | 26 s |
| Sections, from kept stems | 90 s | 272 s |
| Stems | 9.5 s a segment (≈ 390 s) | 7.1 s (≈ 290 s) |

CLAP takes six 10 s windows whatever the track's length: 0.4 s on one core
of the M5's CPU (Accelerate), not yet timed on the VM; MAEST, which it
replaced, took 45 s there. The vectors are as wide as the CPU the tools are
built for: `-Dcpu=x86_64_v3` (AVX2) took EffNet's moods from 8.5 s to 4.8 s
against `x86_64_v2`. `zig build tools -Dtarget=x86_64-linux-gnu -Dlevels` builds
them once a level, in `bin/x86-64-v2`, `-v3` and `-v4`; the host starts the
highest this CPU runs.

#### ONNX Runtime

ONNX Runtime is Microsoft's build (its releases, or the `onnxruntime` wheel's
library): beside the tool, in `~/.cache/seyir/onnxruntime/`, or named by
`SEYIR_ORT`. seyir sets `ORT_DISABLE_TELEMETRY`: 1.32's builds
send usage events otherwise.

The graphs it runs, in `~/.cache/seyir`:

| Graph | Made by | From |
|---|---|---|
| `beat_this-final0.onnx` | `scripts/onnx/beatthis.py` | the Beat This! checkpoint |
| `allin1/<fold>.onnx` | `scripts/onnx/allin1.py` | the ten `.pth` folds |
| `scnet_roformer.onnx` | `scripts/onnx/scnet.py` | the SCNet Roformer `.ckpt` and a clone of MSST |

The CPU front ends (spectrograms) are seyir's, the same as on MLX. On the
CPU the results are MLX's: beats identical on 30 tracks in 30, sections
identical (with TF32 off). MLX on the CPU against the GPU, for CLAP: the top
five styles identical on 12 tracks in 12, embeddings at cosine 1.00000, moods
within 0.002.

`scripts/fetch-weights.sh --onnx` gets them all on Linux: the weights from
their authors, Microsoft's ONNX Runtime (checked against its SHA-256) in
`~/.cache/seyir/onnxruntime/`, and the graphs made from the weights by the
scripts above, with uv and git (torch is about 1 GB, once).

On the CPU, the models would take the cores the sound needs. When
seyir-stems' pick runs on the CPU (`--engine` ends with ", on the CPU": ONNX
Runtime's, or MLX built for it), stems and beats at most run while a deck
plays (`zig/spec.zig`), ONNX Runtime on half the cores (`--threads`; MLX
on the CPU keeps to one already): live stems always, beats when they start
while a deck plays. Sections, styles and moods wait
for the decks to stop, as on an 8 GB Mac.

#### On a server

`seyir --analyse DIR` opens no device and serves no page: it finds what the
decks would find ahead for the library in `DIR` (tags, bpm and key, styles
and moods, beats and sections), keeps it in `DIR/.seyir` and stops. It walks
the folder each time it starts, so run it again (from cron, say) for new
tracks. `scripts/image.sh IMAGE:TAG` builds and pushes it as a Linux x86-64
image: seyir, the tools once a CPU level, ONNX Runtime and OpenBLAS, no
weights; `/opt/seyir/fetch-weights.sh` gets them, and the ONNX Runtime
graphs above, put in `~/.cache/seyir` by hand, make each tool pick its
fastest engine.

`seyir --serve DIR` keeps it analysed instead of stopping, and serves it to
every seyir that adds it as a source (docs/domain.md, Library): `GET /v1` (its
name, whether tracks may be downloaded), `GET /v1/sync` (its journal from an
offset, with the embeddings, beats and sections its lines speak of, as
`zig/pack.zig` parts; it waits for news up to `wait` seconds), `GET
/v1/audio?id=N` (with ranges) and `POST /v1/rescan`. All but `/healthz` want
`Authorization: Bearer $SEYIR_TOKEN` when it is set. On Linux it watches the
folder (inotify), and walks it a few seconds after audio files land or
leave; elsewhere, and in case a watch was lost, every `--rescan` minutes.
What a walk adds is followed at once, even while older tracks are analysed.

### Windows details

- `platform.map` reads a file whole instead of mapping it (`MapViewOfFile`
  would save the memory).
- `platform.onQuit` does nothing (`SetConsoleCtrlHandler`).
- `platform.hostName` and `lan.zig` give no name or LAN address, so the
  phone's QR code needs one (`GetComputerNameExW`, `GetAdaptersAddresses`).
- The config folder is `%APPDATA%\seyir`; the caches still follow `HOME`
  or `USERPROFILE`.

### One binary on Linux

`zig build bundle` makes `zig-out/bundle/seyir` on Linux as on a Mac: the
host, the five tools as its subcommands, their weights, MLX for the CPU,
FFmpeg's decoders and OpenBLAS, all in; it needs glibc and nothing else
(libasound, there on any desktop, for sound and MIDI). It runs every model
on MLX unless ONNX Runtime is there too.

- OpenBLAS is the system's static library (`libopenblas-dev`,
  `openblas-static`), or `-Dopenblas=PATH`: building it here would mean
  OpenBLAS's kernel picking by CPU. `zig/bundle/mlx_cpu/blas.c` sets its
  core type and one thread before its constructor reads them.
- FFmpeg is configured per architecture (`zig/bundle/ffmpeg/linux-*`,
  `zig/bundle/ffmpeg_sources_linux.zig`, both made by
  `scripts/ffmpeg-linux.sh`): NEON on arm64, C and inline assembly on
  x86-64 (its NASM files are not built). Its math comes from glibc's libm
  (`zig/bundle/ffmpeg/libm.h`), as in Debian's ffmpeg; tracks keep the ids
  a Mac gives them.
- Analysing a library (`--analyse`) runs styles (4.5 GB) beside stems and
  sections: in a 5 GB container they ran out of memory, in 14 GB not.

### An app

On macOS, seyir.app runs without a Terminal and keeps an item in the menu bar
(`zig/app.zig`). Linux and Windows run the host from a terminal and open
`http://localhost:8080` in a browser; the Linux `.deb`'s desktop file does
both. A tray icon would be welcome.

A `v*` tag builds seyir.app on macOS and the Linux bundle for x86-64 and
arm64 on Ubuntu 22.04 (`.github/workflows/release.yml`), and puts the app's
zip and `scripts/linux-package.sh`'s tarballs and `.deb`s on the release.

## Tell us

Open an issue with the "Port" template: the OS, the machine, the sound card,
what `zig build play` printed, and what worked or didn't.
