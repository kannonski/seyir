# seyir's engine

The mixer, decks and realtime render, the analysis, the host serving the
page, and the tools around the models, part by part. rubato's sinc
resampler and Signalsmith Stretch (key lock) are ported in.

```sh
zig build test     # unit tests
zig build bench    # load and mix timings (ReleaseFast)
zig build          # zig-out/bin/seyir (host) and seyir-play
zig build run -- --device NAME   # host: open the address it logs on the phone
zig build -Dtarget=aarch64-linux-gnu   # same for a Raspberry Pi 4 (64-bit OS)
```

`zig build bundle` makes `zig-out/bundle/seyir`, the host with its tools,
their weights, MLX and FFmpeg in one binary (M1 baseline, about 530 MB);
`zig build app` puts it in `zig-out/seyir.app` (`-Dsign=IDENTITY` signs it
with a keychain identity, ad hoc otherwise). Opened from the Finder it
serves on 8080 without a Terminal, logs to `~/Library/Logs/seyir/seyir.log`,
opens the browser on itself, and keeps ♪ in the menu bar (Open seyir, Quit
seyir); opened again, it opens the browser; if a seyir already serves on
8080, it only opens the browser. Install with
`ditto zig-out/seyir.app /Applications/seyir.app`, and to another Mac with
`rsync -a zig-out/seyir.app other.local:/Applications/` (one sent by
AirDrop needs Privacy & Security, Open Anyway, once: it is not notarized).

`seyir-play --list-devices`, then `seyir-play [--device NAME] [--period
FRAMES] [--exclusive] track.flac`. It prints the callback's render load, the
longest gap between callbacks, gaps longer than the device buffer, and on
Linux the ALSA underrun count and the audio thread's scheduling policy.

`seyir` is the engine host: the control plane (`zig/server.zig`, on
`std.http` and `std.Io`) serves `web/`, embedded in the binary.

It began as a port of a Rust engine, since removed. What it does differently,
and why:

- FFTs use [PFFFT](https://github.com/marton78/pffft) (real transforms, NEON/SSE),
  pinned in `build.zig.zon` and compiled from C by `zig build`.
- A file streams onto its deck (`zig/streamload.zig`): the deck gets the
  first 1.5 s as soon as they decode and plays silence past what is in,
  the rest coming 6 s at a time, resampled on six tasks while the next
  piece decodes and hashed as it comes. Once it is all in, the hash brings
  its saved marks (the deck goes to the saved cue point if nothing moved
  it) and its stems; then the analysis (tempo, beats, key, waveform)
  arrives, and until then the deck has no grid: no sync, quantize or bars.
  A 6.6-minute MP3 is on the deck 2 ms after the request, all in at 200 ms
  and analysed at 330 ms, or at 255 ms when the library found its key in
  the same audio (its audio hash still the file's) and the key network,
  the longest part of the analysis, need not run (M5 Pro; 0.5 s before,
  all of it before the deck got it). M4A (ALAC, AAC, HE-AAC) streams too,
  from ffmpeg's pipe, its length read from the container by Core Audio:
  on the deck in 25 to 33 ms, most of it ffmpeg starting (650 to 780 ms
  whole). Its id is the same as decoded whole, so its marks and stems
  stay. Files with no length known (Ogg, M4A off macOS) and uploads still
  decode whole first; there analysis and
  resampling run concurrently, each stereo channel on its own task.
- The mixer processes both decks' left and right channels as one 4-lane
  vector.
- Seek, load and play/pause go through a command queue; the audio thread owns
  the playhead. The Rust callback writes its playhead back after each block,
  losing a seek or load that arrives mid-block.
- A replaced track goes back to the control side to be freed; the Rust
  callback can drop the last `Arc<Track>` and free it on the audio thread.
- Output goes through [miniaudio](https://miniaud.io) (`zig/ma_out.c`) instead
  of cpal: ALSA directly on Linux (no PulseAudio/PipeWire), realtime thread
  priority requested, the device's own rate by default (`--rate` lets miniaudio
  resample, which the player flags).
- Decoding: WAV, FLAC and MP3 with miniaudio's decoders (dr_libs; MP3 gapless),
  everything else through `ffmpeg` if it is on PATH, instead of symphonia;
  ffmpeg's output is read from the pipe as it comes, so a long AAC or Opus
  file costs its decoded size once. MP4 files go to ffmpeg at once:
  miniaudio would search them for MP3 frames first (13 ms in a 13 MB
  file, 34 ms in 47 MB). NaN and infinite samples decode as silence.
- Resampling keeps timing: seyir trimmed rubato's `output_delay` from output
  that has none, so tracks resampled at load (e.g. 48 kHz files on a
  44.1 kHz device) played early, by 1.3 ms from 48 kHz.
- Varispeed reads through a 32-tap Kaiser-windowed sinc (`zig/interp.zig`)
  instead of linear interpolation: at ±6%, a 10 kHz tone keeps its level and
  everything else is about 85 dB below it (linear: -1.3 dB and -22 dB; at
  16 kHz -3.3 dB and -12 dB). The mix costs 39 ns a frame instead of 19.
- Key lock time-stretches the track instead of pitch-shifting the varispeed
  output: a port of [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch)
  1.4.0 (MIT; `zig/stretch.zig`, without its formant controls), a phase
  vocoder on 120 ms blocks every 30 ms. The Rust engine's shifter crossfades
  two taps of a delay line 23 ms apart, so it doubles transients. The
  stretcher is fed ahead of the playhead by its latency, so key lock stays
  in time with varispeed (within 0.4 ms), and switching it on starts the
  stretcher with the preceding blocks already overlapped. Against the C++ on
  music at rates 0.6-1.5 the output differs by 57-121 dB SNR (the C++ built
  at -O3 against -O2: 69 dB). A key-locked deck costs about 51 ns a frame
  (the C++ with its own FFT: 116); `zig build bench`, with key lock on for
  most of it, mixes at 65 ns a frame instead of 39 (Rust: 47).
  Both decks start with key lock on: at 0 % pitch its output is the
  track's own (102 dB below it on tones and clicks).
- Sync is new (`zig/sync.zig`; commands `sync` and `handover`). A synced
  deck follows the other one's beats, not a tempo: each 256-frame chunk it
  plays at the rate that puts it on the leader's beat at the chunk's end,
  along a curve through the beats whose slope, the tempo, has no jumps. So
  it follows tracks that drift. Two steady click tracks stay within 2
  frames, and so does a leader whose tempo swings 3% every 16 beats. It
  plays half or double time when that is closer.
- When both tracks have bars (seyir-beats), sync lines up bars, not just
  beats (`Track.inBar`, `barSpan`): the follower's bar starts on one of the
  leader's, at half or double time too; bars of 3 against bars of 4 line up
  on beats only. Bar 1 moves a beat at a time (`Marks.bar_shift`, kept with
  the cue points): on the page, tap the beat counter's dot that should be 1;
  on the Rane, SHIFT + PARAM ◂/▸. The follower then lines up anew; the leader
  never jumps.
- Why the fix is needed: on 832 transitions from the DJ mixes below whose
  beats line up, the two tracks' bars line up on 68% with seyir's bars (56%
  with madmom's, chance 25%), 84% and 90% for the two tightest DJs, and
  are half a bar apart on 18%: about one track in six has bar 1 wrong.
  Phrases found from section changes line up on only 47% (8 bars), so sync
  does not line up phrases.
- Once a club track's sections are found, allin1's downbeats (Raveform's,
  kept with the sections where its curve peaks) pick its bar 1: the beat of
  the bar where they are highest on average. On 787 transitions whose beats
  line up, bars line up on 78.9% instead of 69.5% (half a bar apart on 11%
  instead of 19%), no DJ's set worse. Songs keep Beat This's: there
  Raveform's lose bars. Audio cues (chords, bass, kicks, timbre, loudness)
  and Beat This's own margins each lost bars or gained none out of sample.
  A club track's sections kept before this are found again (a song's are
  left), and a deck takes them at its next load.
- The beats it follows are moved onto the kicks at load (a low-band
  envelope of the mix, run beside the analysis, no extra load time): beat
  tracking puts them 13-39 ms before the kicks' starts on many tracks. On
  24 pairs of pilot tracks within 6% of each other, the kicks of the two
  decks (measured on HTDemucs drum stems) land 3.4 ms apart at the median
  instead of 8.8, and over 20 ms apart 13% of the time instead of 22%;
  most of the rest is the two tracks' grooves differing within the bar.
- `handover` glides the tempo from the leader's to the follower's own over
  a number of the leader's beats, both decks locked throughout (eased, at
  most 0.63% a beat for 6.7% over 16), then hands the follower the lead at
  its own tempo, so a set does not stay at the first track's tempo. With
  key lock the glide does not move the pitch.
- Cue points and loops are new (commands `cue`, `hotcue`, `hotcue_clear`,
  `loop`, `loop_scale`, `loop_in`, `loop_out`, `reloop`, `quantize`). The cue button works
  as on a CDJ: playing, back to the cue and stop; stopped, set it (on the
  nearest beat), or play while held. The cue starts on the track's first
  sound. Eight hot cues; auto loops of any number of beats from the beat
  (or part of one) just played; manual loops, whole beats from the loop in
  with quantize; ½ and ×2 scale the loop that plays, auto or manual, from
  its start. On the page, IN, OUT, reloop and the auto loop sit by each
  deck's pads, and the loop shows on both its waves: green while it plays,
  grey when kept for reloop, and from IN to the playhead while OUT is
  awaited. A quantized jump lands as far into its beat as the deck
  was, so the beat goes on, and moves by whole frames, so a deck at rate 1
  still plays its samples as they are.
- The host keeps each track's cue, hot cues and loop between sessions, in a
  JSON file named after a hash of the decoded audio (`zig/marks.zig`), so a
  renamed or retagged file keeps them; changes are saved within half a
  second. `--marks DIR`, default the library's `.seyir/marks`.
- A filter knob per deck is new (command `filter`, -1 to 1): below the
  centre a low-pass closes down to 50 Hz, above it a high-pass opens up to
  10 kHz, 24 dB/octave with a 3.4 dB resonant peak (`mixer.Filter`, two
  state-variable sections each). The two are in series, the one not turned
  resting where it passes everything, so crossing the centre switches
  nothing; at the centre the deck is untouched. The cutoff moves every
  frame, evenly in octaves: swept end to end in half a second over a 100 Hz
  tone, the output bends at most 4.5 times as sharply as the tone itself
  (stepped every 256 frames instead: 28). It costs 5 ns a frame while
  turned, nothing at the centre.
- Effects per deck (`zig/fx.zig`; command `fx` with `fx` one of `echo`,
  `ping`, `dub`, `spiral`, `reverb`, `flanger`, `phaser`, `chorus`, `sweep`,
  `gate`, `pan`, `roll`, `reverse`, `brake`, `pitch`, `crush`, `drive`,
  `noise`, and any of `on`, `value` for the amount, 0-1, and `beats`). They
  keep time with the deck's beats at its tempo, through loops and sync: an
  echo 1/2 beat long at +6% lands within a frame of half a beat.
  - Delays, `beats` apart: echo, each repeat darker; ping, each on the other
    side; dub, a tape echo, saturated in its loop and its delay wobbling,
    so it rings longer; spiral, each repeat a tone higher.
  - Reverb: an eight-line feedback delay network, decaying to -60 dB in
    `beats` (within 2% from 1 to 8 beats), about 3 dB under the dry signal
    at full amount whatever the decay.
  - One sweep every `beats`: flanger, phaser, chorus (three voices 11-21 ms
    late), sweep (a resonant low-pass closing to 150 Hz on the beat at full
    amount, open half a sweep on), pan (one side down, then the other).
    Gate: cuts the second half of every step, from the beat.
  - Repeats, from the chain's last 10 seconds: roll repeats `beats` from the
    beat (or part of one) before it went on; reverse plays each stretch of
    `beats`, from the beat, the one before it backwards; brake slows to a
    stop over `beats`. A roll of `beats` not a whole fraction of one starts
    on the last of the beat's parts that divides it (3/4: a quarter).
  - Pitch, up or down by up to an octave: the deck's key-lock stretcher
    transposes it as it reads ahead, so it stays in time and in tune (on a
    440 Hz tone a delay-line shifter came out at 420); not while the record
    plays the deck. Crush: 16 bits down to 4, the rate down to a sixteenth.
    Drive: up to 25 times into a soft clip, about as loud. Noise: a
    high-passed noise rising over `beats`.
  - They come after the channel fader, so delays and the reverb ring on
    after they are switched off, the fader is down or the deck stopped. The
    chain runs over 256 frames at a time; an effect off and silent costs
    nothing. `zig build bench`, both decks playing, ns a frame: none 14.5
    (13.9 before the chain kept its history); each on both decks, over none:
    echo 4.4, ping 4.5, dub 11, spiral 7.7, reverb 12 (16 before: its lines
    on one write position), flanger 4.6, phaser 19 (6.2 before: its six
    stages in series, the decks no longer run in one loop), chorus 4.0,
    sweep 6.3, gate 3.5, pan 1.7, roll 4.2, reverse 5.8, brake 2.4, crush
    1.7, drive 2.2, noise 6.1; pitch 153, the stretcher's, and nothing more
    while key lock is on. All at once: 249, a frame lasting 22,676.
  - The rack (`zig/rack.zig`), shared by the page and the Rane: six slots,
    each an effect (none twice; picking one in another slot swaps them),
    armed or not. A deck's paddle (`paddle` with `on`) turns the armed
    effects on for it, and off again; arming, disarming or swapping while
    it is on follows. `rack` with `slot` (0-5) sets its `fx`, arms it
    (`on`), its `value` or `beats` on both decks; without `slot`, `value`
    and `step` (beats a step longer, or shorter: 1/32, 1/16, ... 1/2, 3/4,
    1, 2, ... 64, within the effect's range) go to every armed one. The
    slots and those armed are kept in `fx` beside the output device.
- Stems on the deck are new (command `stem` with `stem` one of `drums`,
  `bass`, `vocals`, `other` and `value` 0-1; the state says `stems`:
  none, splitting, ready, failed or unavailable). On load the host asks
  for the track's drums, bass and vocals from its cue point on: from its
  cache (`--stems DIR`, default `~/.cache/seyir/stems`; 16-bit at 44.1 kHz
  under the hash of the audio, the oldest used dropped beyond 20 GB, about
  200 MB for a 6-minute track), else from `seyir-stems --serve`, which runs
  beside the host with the model loaded (`zig build stems`; macOS) and
  splits the track segment by segment from the cue, then from wherever the
  deck jumps (told at most 250 ms later). The deck gets each 85 ms block at
  its rate once the frames around it are in, and mixes stems only where
  every block it reads is in, the track whole elsewhere. M5 Pro, 6.6-minute
  MP3: stems at the cue as the track lands on the deck (0.4 s after it is
  decoded), the whole track in 4.9 s; a jump past what is split gets stems
  there 0.1 s after seyir-stems hears of it. From the cache: at once, whole
  in 0.9 s. The deck plays the track plus each stem times its level less the
  level of `other`, which is the track less the three: at
  full levels it plays the file as it is, sample for sample. Stems are
  held at 16 bits, as cached (scaled to twice the track's loudest sample,
  as stems run louder than their mix: drums by 1.3 times on a loud track):
  half the memory of floats, the rounding 90 dB down, and heard only when a
  stem is turned. Levels move in 10 ms. Under key lock the stretcher is fed 120 ms ahead, so it is fed
  the levels each frame will be heard with, and starts over from the
  playhead (a 5 ms crossfade) when a level is turned: a stem turned off is
  gone in 2 ms, not 120. One deck at +4% with a stem turned (`zig build
  bench`): 40 ns a frame instead of 27 without stems (37 with float stems);
  key-locked, 71 instead of 67.
- Jumps, loop seams, starts and stops fade across 5 ms, also under key lock
  (a second stretcher per deck takes the new stream). A loop fades before
  its end, so the beat at its start plays whole; at a seam that turns a
  tone upside down, no step is larger than the tone's own. Rolling a
  key-locked deck from 1/2 to 1/8 beat costs about 150 ns a frame instead
  of 68 (a stretcher restart each time round); the slowest 256-frame chunk
  takes 0.45 ms.
- Sync counts the beats a deck's loops took it back: a synced deck loops on
  the leader's beats, and a leader's loop of part of a beat does not drag
  the follower, which plays on where the leader's beats would be; out of
  the loop the leader lines up again.
- Tempo, beats and key are new (below).

The port was first checked bit-identical to the Rust engine. It now uses
Zig's own math and the changes above, so outputs differ in the last bits
(mixer within 4e-5, about one 16-bit step).

- The control plane runs on `std.Io` tasks (one per connection, plus one
  pushing state per WebSocket) instead of tokio. Uploads decode from memory.
  JSON numbers are f32 in their shortest form, NaN/inf as null, like
  serde_json. A device switch keeps the decks playing and resamples loaded
  tracks if the rate changes; the Rust engine reopens with the old tracks.
  The page's build stamp is a hash of the embedded web files, not a build
  timestamp.
- The host takes blocks of 1 MB and more straight from the OS's pages, the
  rest from malloc: macOS malloc keeps freed large blocks resident and no
  call hands them back. After analysing a 314-track library with no track
  loaded it held 3.4 GB (now 25 MB); after seven loads with stems, 4.9 GB
  for two decks (now 0.57 GB, what the two tracks and their 16-bit stems
  take). Loads take as long, analyses agree. The tracks the audio thread
  lets go of are freed within 250 ms; they waited for the engine's next
  command, 330 MB of them after a run of loads. The library's analysis mixes each track down in place and
  hands back the rest before analysing it: peak 0.95 GB, 6 tracks at a time.
- Recording the set (`zig/record.zig`): `record` with `on` (and `name`, the
  file's, which the page makes from the date, the time and tonight's gig)
  writes the master as heard, after its fader and soft clip, to a 24-bit WAV in
  `~/Music/seyir Recordings/` (`name 2` and on when taken; the library
  leaves the folder out). The audio thread copies each block into a 6 s ring
  and never waits; a task drains it every 100 ms. A full ring drops the
  block, and the file gets silence as long, so the tracklist keeps time; the
  state's `record.gaps` counts it. The header is made whole each second, so
  a crash loses a second at most; past 4 GiB (6.2 hours at 48 kHz) it is
  RF64. A track goes into `name.txt` (`1:02:03 Artist - Title`) and
  `name.cue` when it is first heard: playing, its fader times the
  crossfader's gain at 0.1 or more. A full disk or another sample rate stops
  it and says why (`record.failed`). Not with the decks split to a mixer in
  hardware (`record.can` false): nothing here hears that mix.

The host logs the page at this computer's IPv4 on the LAN (an Ethernet or
Wi-Fi one first, never a VPN's, `zig/lan.zig`), read again each time
Settings asks. Android browsers don't all resolve `<hostname>.local`, which
macOS and Avahi answer. Not ported yet: WASM build.

Only the page on this computer and the phones paired with it drive seyir
(`zig/guard.zig`); anyone else on the network gets the page and its pairing
screen, and a 401 from the control plane. This computer's page is one
reached over loopback by a loopback name (`localhost`, `127.x`, `[::1]`):
a site that rebinds its own name to 127.0.0.1 is not. Settings › Phones
shows a six-digit code, as a QR code of the page's address with it and as
digits: it pairs one phone, for 3 minutes, and five wrong guesses drop it.
The phone gets a random token in an `HttpOnly`, `SameSite=Lax` cookie;
seyir keeps its SHA-256 in `phones` in the config folder. Forgetting a
phone there closes its page within a second. Any request another site's
page makes (`Sec-Fetch-Site: cross-site`, or an `Origin` not the page's)
is refused, so a site open in a browser here or on a paired phone can't
drive seyir either. The page is plain HTTP: on a network you don't trust,
a phone's cookie can be read off the air.

## Library

The host lists the audio files under the library folder and works out each one's tempo and key in the background, and seyir-styles
(below) its styles and sound. The web page shows the list under the two decks
(its mixer is hidden for now): filter by words (of the file's path under the
folder, case and accents aside), a Camelot key such as `8a` or a style, sort
by a column, click a row to select it, A/B or drag it onto a deck to load it
(refused while that deck plays). Against the deck playing, a tempo within 3% shows green and
within 8% yellow, half and double time included, and a compatible key green.
Up to three style chips a track, scored 0.2 or more, solid from 0.6, lighter
from 0.4, outlined below; green when the deck playing has that style too; a
click on one lists that style's tracks. The list's tempo is the analysis'; a
loaded deck's comes from seyir-beats and can differ by a few tenths. A Mood
column shows the track's mood (the one of happy, sad, aggressive, relaxed,
party it stands out on: a standard deviation or more above the library) and
tone (dark or bright, likewise); hidden on a phone.

Words of the filter that are one thing only: `bpm:120-126` (`bpm:126` is
within 3%, `bpm:118-` has no top), `key:8a` (`key:8a~` with the keys that
mix with it), `mood:happy|sad|aggressive|relaxed|party|dark|bright|vocal|inst`,
`energy:5-7` (1-10), `beats:steady|drifts|4/4|3/4`, `year:1990-1999`
(`year:2010-` has no end; tracks without a year never match) and `kbps:0-128`
(`kbps:lossless` for FLAC, WAV, AIFF and ALAC); they all have to hold. "Filters ▾" by the search writes them from controls, its count the
words in use.

An ⓘ on a deck or a row opens the track's drawer (a sheet on a phone): its
bitrate under the title, its tempo (start→end when it drifts 1% or more), key, bars (meter, steady or
how far its tempo drifts) and its tempo through the track; its Camelot
neighbours, those it mixes with marked; where it stands in the library on
each feel (the share of tracks below it, its mood highlighted), its styles
and energy. Then what the picks match on (sound, BPM, key, beats, style,
mood, energy, kept by each browser), "Show in the list" (the filter words
for those, the sound aside) and "Load on" the deck the picks don't follow
(the other one when the track is already loaded).

In Live, above the list, the tracks that sound most like the deck playing's
and mix with it (tempo within 8%, a compatible key); with both playing, the
one started last's. What they match on is picked in the track drawer: sound
and key by default; with other aspects, each is scored 0 to 1 against the
track, standardized over the tracks within 8%, and summed (the sound
re-scored exactly on the best 1,024), the shown likeness their mean. A click loads one on the other deck. Settings, Display
picks how: Rows (the first two pinned atop the list, in its columns), Chips
(one line of as many as fit, with how alike they sound in bars;
the default) or Sections (the first two with their sections: a tap picks the
track and where it comes in, then load, or ARM in the transition bar, which loads
it too; rows while the other deck plays).

Left of the list, a tree (`zig/lists.zig`, a strip above it on a phone):
the whole library; the history, a list per night of the tracks a deck played
for a minute or more (a new night after six hours without one); gigs and
crates, made with "+ gig" / "+ crate", renamed with a double click, deleted
with × twice. Clicking one lists its tracks, numbered in its order, with the
same filters and sorts; dragging a row onto one adds it, × on a row takes it
out. A mouse drags at once; a finger holds still a third of a second first.
They are kept by path in the library's `.seyir/lists.tsv`, rewritten on each change.
A right click on a gig or crate, "Separate stems", keeps its tracks' stems
ready, those added later too, until "Stop separating stems": one
seyir-sections at full quality (its sections found from them too, while no
deck plays, the sections ahead waiting meanwhile), or a copy of those the
decks split already, into the library's `.seyir/stems`, which the decks look
in first and never empty, so they go with the folder to another Mac. The
row shows how many are done, then the stems sign in green. 4 to 7 s and
100 to 200 MB a track (M5 Pro).

"Send to Serato", in the same menu, writes the list as a crate in Serato
DJ (`zig/serato.zig`): `_Serato_/Subcrates/<name>.crate` on each drive its
tracks are on that has a Serato library (`~/Music/_Serato_` for the Mac's
own), each path from that drive's root; never over one already there.
Serato shows it once it starts again.

Settings › Library › Import brings in what Serato DJ or rekordbox knows
(`zig/import.zig`, `POST /api/import`). From Serato: each library found
(`~/Music/_Serato_`, `/Volumes/*/_Serato_`), its crates ("Parent / Child"
for a crate in a crate) and, from the tags of the tracks its database and
crates name, hot cues, the first loop and the grid's first beat
(`Serato Markers2`, `Serato BeatGrid`, or Serato DJ 3's `Serato Tempo
Map`, of which only the first marker's place is read; ID3 GEOB frames,
FLAC Vorbis comments, MP4 atoms: `tags.serato`). From rekordbox: the
`rekordbox.xml` that File › Export Collection in xml format writes, sent
from the page (`zig/rekordbox.zig`): playlists ("Folder / Playlist"), hot
cues A-H, the first memory cue as the cue, the hot loop first in the pads
else the first memory loop, and the first downbeat of the grid. A track is
matched by its path, else by its file name when only one track in the
library has it (a collection from another computer). Everything goes only
where seyir has nothing: a hot cue into its slot if empty, the cue and the
loop if unset, bar 1 (as `bar_one`, snapped to seyir's beats) only with
`grid=1` and if no bar 1 is set, since an analysed grid there is no better
than seyir's own; a crate of the same name takes the tracks it lacks. A
deck's track takes its marks at once. Importing again brings in only
what is new. The answer counts crates, tracks added to them, tracks
marked, each kind of mark, and tracks not in the library.

A crate from words: the search box's words, ✦, and the list shows the
crate they make, Keep keeps it (`zig/words.zig`, `Library.plan`). "1 h
warm-up, deep house into minimal, mostly instrumental" is two parts, Deep
House then Minimal, both lifting, 12 tracks, instrumental ones first. The
words read, in English or French: the library's styles (any of those
named), parts ("into", "then", "->", "puis", "from … to"), the way the
energy goes (warm-up ↗, peak ▲, closing ↘), moods (`mood:`), decades and
years (`year:`), `126 bpm`, how long (5 minutes a track, 12 tracks
unsaid), instrumental or vocal, keys that mix, never played. The words it
did not read show struck out; so do a part's moods or years when they
left fewer tracks than it needs, and were dropped. The first track is the
first part's at a tempo many of them share, its energy low in the part to
lift, high to ease; each next one the journey's pick among the part's
tracks from the one before, lifting or easing a notch every third track;
a part's first, when none is within 8% of the last, where its own tracks
start. 6 to 21 ms on the pilot's 2,763 tracks.

The folder is picked in Settings, Library: the one open, the ones opened
before with their tracks then, `~/Music`, "not connected" for a disk that
isn't, and "Other folder…" (a folder dialog on the Mac seyir runs on). They
are kept in `~/.config/seyir/libraries` (`$XDG_CONFIG_HOME/seyir/libraries`),
the open one first; `~/Music` until one is picked. seyir was called djinn:
on first start it renames `~/.config/djinn`, `~/.cache/djinn` and
`~/.local/share/djinn` to seyir's, and a library's `.djinn` folder to
`.seyir` when the library is opened, so nothing is found or split again
(`zig/moved.zig`). A server not updated yet still sends `x-djinn-*` headers,
which followers read, and `DJINN_TOKEN` is still read for `--serve`. The output device picked
in Settings, Audio is kept beside them (`device`) and opened at launch
unless `--device` says otherwise, or the Rane is plugged in; the system's
default when it is not plugged in. The waveform, the picks' look, the phase
meter's look and the section open are kept by each browser. Picking another is refused
while a deck plays; seyir then lets everything go (marks saved, the
controller handed back, its tools stopped), starts again in place on the new
folder, and the page reloads once it is back, in about a second.

Under the folders, a card per analysis (BPM & key, Sounds like, Styles,
Beats, Sections) shows how far it is; a tap stops or starts it (Sounds like
and Styles are one run). Stopping ends its tool within a track (the styles'
at once, their unanswered tracks asked again later), so its memory comes
back; the passes stopped are kept in `~/.config/seyir/analysis` for the next
launch.

Under them, the BPM the library shows, 68-135 at first (an octave, as
Rekordbox's and Serato's ranges): a tempo found outside is shown halved or
doubled into it, in the list, its sort and `bpm:` filter, the track drawer
and the picks (`~/.config/seyir/bpm`). Beat This reads 9% of the T7's
tracks at 140 or more, nearly all soul, funk, pop and hip hop at double
time; about 40 are really that fast (drum and bass, dubstep, jungle,
trance). The decks keep the tempo found; sync already matches half and
double time.

Three layouts, Lanes by default, the next one a press of the layout button
on the top line away (Settings, Display, sets it too; each browser keeps its
own). Lanes: each deck in a lane of its own, its name, tempo, key, play and
beat counter left of its wave, its overview under the wave and its pads
right of it, 2 by 4 as on the Rane, A's lane over B's; the transition bar
under them; the library under that. Mix ⇄ Dig: lanes taller, with bigger
pads, that fold into one line each (play, name, tempo, key, overview, time
left) while digging: typing in the search box or turning the Rane's browse
knob digs, a track loaded or a plan armed or started mixes again; Mix and
Dig on the top line switch by hand. Side library: the library a column on
the left, as wide as its edge is dragged, its tree a strip above the list;
the waves on the right, with the transition under them and the decks under
that. The transition bar shows only once there is something to mix into (a
track on the other deck, or a pick): × with an armed plan. With a mouse,
♪ (unless on), ⏏ and a row's load buttons show where it points.

Above the waves, the top line: tonight's gig (the gig whose name has today's day/month, such as
"Rex 19/12"), how long tonight's history has run and its tracks, the energy
of each (1-10, as journey rows show it), the phase meter while both decks
have a track, the clock, the link to seyir, the layout, full screen (where the browser
has it) and the settings. The phase meter shows B's beats against A's, with
how many ms B's come after (+) or before (−) A's, green within 10 ms; as
rows of beats scrolling past now (bars taller), the bar's beats as boxes, or
a needle (Settings, Display).

The transition from the deck playing to the other: cut,
blend, echo, stems or roll and its length, A's sections still ahead (with the time
until each) to start on, then ARM (on that bar), now (on the next bar) or ×.
A roll's length is how long A rolls 3/4 of a beat before the bar; A stops on
it and B starts there at its own tempo, as after a cut. Cancelled, a plan lets
its effect go at once. A transition from Settings may set its effect's beats.
On the phone, a blend, stems or custom transition can be ridden by hand
(`plan_ride`): one fader from A to B; touched, the plan is armed and B starts
on A's next bar; where the finger is, the controls and the tempo are where
the plan has them that far through, held when it lets go, smoothed so that
the whole way takes at least 0.25 s; at the end the plan is done. Run on lets
A's beats take it on from there. The phone's deck playing has a skip to its
next phrase (its next section, or the next 16 bars, at least a bar ahead and
before an armed mix's bar), made on the beat as a pad's jump is; and over the
master, a light for the levels (`docs/domain.md`). The state's `levels.hot`
is the master's peak before its soft clip over the last 3 s, the same for
every page; each deck's `lufs`, its track's loudness.
B comes in on the bar it is cued on, which its pads set, or on the section
of a pick. Each deck: its name, ⓘ, the tempo large (its pitch under it),
the key large (its name under it), ♪ (key lock), the beat counter and ⏏ (`unload`, refused while the deck plays: its marks are
saved, a load on its way dropped); then its overview, play and its sections
as pads. A pad goes to its section's start at once, as the Rane's hot cues
do (`jump` with `now`; without, the deck waits for its next beat and lands
as far into the bar); on a stopped deck it moves the cue. A mouse fires on
press, a finger on lifting, as the row scrolls on a phone. On a 121 BPM
track a pad was heard 28-502 ms after the press when it waited for the next
beat, 10-47 ms at once. The first eight are numbered as the Rane's pads; one
holding the DJ's own hot cue shows "cue" and plays it (`hotcue`). CUES ·
STEMS beside play turns the pads into the deck's stems, shared with the
Rane's STEMS mode (`stem_pads`): 1-4 turn a stem off or back on (`stem`),
5-8 set acapella, instrumental, beat or all (`stem_preset`; a second press,
all back).
Right-click or a long press edits the sections: a name (club or song
labels; the one lit again unnames it), merge with the one before or after,
split at the playhead, or back to the analysis. The edits (`sections` with
`list`, each start in seconds and a label; no list undoes them) are kept
with the track in `<library>/.seyir/sections/<id>.mine`, read before those
found, so they travel to the gig Mac. There is no pitch fader on the page: tempo comes
from sync, a plan or the Rane.

Made for hundreds of thousands of tracks (`zig/library.zig`):

- A library keeps itself in a `.seyir` folder at its root, so it goes where
  the music goes: analyse on one Mac, copy the folder to a drive, play from
  it on another, nothing to do again. In it: `library.journal`, `library.f16`,
  `lists.tsv`, `marks/` and `beats/` (stems stay in `~/.cache/seyir/stems`,
  some 145 MB a track). Paths in it are relative to the root.
- What is learnt is appended to the journal, a line a fact (a track, its
  tempo and key, its styles, a hash of its audio), and each embedding
  written to `library.f16` at its track's offset. A start reads the journal
  and serves at once, then walks the folder in the background (hidden
  folders left out): new files join, those not found are hidden as missing
  and keep what was learnt, those changed since their tags were read (the
  file's date, kept in the journal) have them read again. A
  new file whose audio (tags left out, `tags.audioHash`) is a missing
  track's is that track moved, renamed or retagged: it keeps its analysis
  and its place in gigs and crates. A second seyir on the same library only
  reads it.
- A library may also follow servers (`seyir --serve`, docs/domain.md,
  Library; `zig/follow.zig`): added in Settings → Library or with the + on
  Library in the tree, kept in `.seyir/sources.tsv` (name, address,
  password, shown). Each server's journal is read on from where the home
  left it (`.seyir/sources/<name>.journal`, its copy so far) and made the
  home's: its tracks join as stream tracks, `//<server>/<path there>`, each
  line told with the home's ids; its embeddings go to `library.f16` at
  those ids, its beats and sections, named by the audio, to `beats/` and
  `sections/` unless the home has them. Nothing goes back. The home's own
  workers leave stream tracks alone, and a stream track whose audio a
  folder's track has is not shown: the folder's plays. Reading the same
  lines again changes nothing, so a server whose journal changed is read
  again from the start.
- A stream track loads whole (GET /v1/audio, `Sources.fetch`), the deck
  showing how far it is; a fetch with nothing for 15 s, or another load on
  the deck, ends it. Where the server allows downloads, it is then kept in
  `~/.cache/seyir/audio` by its audio's hash (`zig/audiocache.zig`), the
  least recently played going past 20 GB; else it decodes from memory, and
  a later load fetches it again. A server that does not answer greys out
  its tracks but those in the cache, and the page cannot load them.
- "Download" on a gig or crate (lists.tsv `D`, Library.wantDownloads)
  keeps its servers' tracks in the home's `.seyir/downloads`, by their
  audio's hash, one at a time: from the cache if it has them, else from
  servers that answer and allow it (`Sources.download`). They then play
  without the server (☁✓, `Reach.downloaded`) and travel with the home.
  "Remove download", a list deleted or a track taken out lets go of those
  no other list wants; a file whose hash no server track has stays.
- The first start of a library takes what `~/.cache/seyir` (where seyir
  kept every library's before) knows of its tracks, with their embeddings,
  lists, marks and beats, and leaves it as it was. On the 314 tracks of
  ~/Music: all adopted; a copy elsewhere, with two files moved, started with
  nothing to do but note the moves.
- Up to six analyses at a time (half the cores), two while a deck plays;
  the rows a page shows go first. On an M5 Pro, 314 tracks in 60 s (0.95 GB
  at the peak); styles and moods take about 0.55 s a track on the GPU, from
  one decoding (0.95 s as two runs), and a second seyir-styles at once gains
  nothing. A first pass over 300 000 tracks: some 16 h for tempo and key,
  2 days for styles and moods.
- The engine filters and sorts; the page holds only the rows it shows,
  fetched as it scrolls. On 300 000 generated tracks (empty files, made-up
  analyses and embeddings): ready in 0.2 s, then a 1 s walk; 100 MB resident;
  a filter 3 to 35 ms, a new sort 10 to 15 ms, a window of rows under 1 ms,
  sounds-like 21 ms. Before: 2.2 s to start, 19.5 MB of JSON each time the
  analysis moved on, a page frozen for over 90 s, and the embeddings alone
  would have taken 1.4 GB of memory.

`GET /api/library?q=&sort=i|name|bpm|key|style&desc=0|1&from=&n=[&list=ID]`
answers `{count, from, rows: [[id, number, name, bpm, camelot, key, styles,
mood, tone], …], decks}` and makes that view the one the browse knobs walk;
`POST /api/library?i=ID[&deck=a|b]`;
`GET /api/library/alike?i=ID&bpm=&key=8A[&not=ID][&n=5][&on=sound,bpm,key,beats,style,mood,energy]`
answers up to n (1-20) `[[id, name, bpm, camelot, likeness, styles], …]`;
`GET /api/library/track?i=ID` answers the drawer's `{id, name, title, artist,
album, label, year, kbps, bpm, ends, camelot, key, energy, styles: [[label, score]],
feels, ranks, mood, tone, vocal, meter, steady, tempo, drift}` (`ranks`: each
feel's share of the tracks below it; `tempo`: 48 points through the track;
`drift`: the share of its tempo the middle 80% of them span);
`GET /api/lists` answers `{gen, keeps, lists: [{id, kind, name, n, first,
stems}, …]}` (`stems`: how many of its tracks' stems are kept, null if not
asked for); `POST /api/lists` takes `{"op": "new", "kind": "gig"|"crate", "name"}`,
`{"op": "rename", "list", "name"}`, `{"op": "delete", "list"}`,
`{"op": "add"|"remove", "list", "track"}` or `{"op": "stems", "list", "on"}`.

## Journey

"⇢ Journey" at the top of the tree swaps the list for the tracks to go to
next: the track playing on the left (or, with none playing, a loaded one or
the selected row), its picks fanned out on the right, and above them where
the night goes: Hold, Lift (the energy a notch or two up, the tempo a little),
Peak (towards the library's most energetic), Ease (down) or Switch (another
style); then the key (any, or a Camelot neighbour), vocals (any,
instrumental, vocal), freshness (any, never in a history, played before)
and a style: any, or one picked from the library's (search, the recent ones,
each family's most common first, with their tracks), only tracks with it
among theirs as the list's style filter counts them; the picks then show it.
Clicking a pick goes on from it, the way so far as a trail beside them (click
back along it); A/B or a drag loads one. The choices and the mode are
remembered by the browser.

Picks are within 12% of the tempo (half and double time too), never on a deck,
in tonight's history or already on the trail. The tempo is where the mix
happens: the track's end against each pick's start, the median tempo over 8
beats of the last and first 64 of seyir-beats' beats (each put on the
track's own octave first, so a stretch counted at half time does not pull it
off). On the 13,456 tracks of a 14,256-track library with enough beats, 14%
start and 11% end more than 2% off their one tempo, and 13% end more than 4%
off where they start (live bands speeding up, mostly); kept in the journal
(`R id start end beat`, -1 for too few beats; `beat` the meter, +128 when
steady, 255 for none) and filled in at start for tracks beaten before. A row that drifts 1% or more shows both, start→end. Each is scored on what DJs
weigh going from one track to the next, fitted on the real transitions below
(a conditional logit over the tracks within 8%): how much it sounds like the
track (6.4 × the sounds-like cosine), its tempo (−14 × how far off), how alike
their styles are (2.5 × the cosine of their best three styles' scores, 0.3
for a track not styled yet); the same energy and a compatible key weigh next
to nothing there. With the label model's likeness of the two (below), the
weights are sound 3.4, label 3.2, tempo −6 and style 1.3: the sound's weight
shared, tempo and style counting half as much; a pick with no label yet
counts its sound's likeness for it. Style as shared or not (+0.55, −0.65) found fewer. On top, the intent pushes the energy (in −1..1: kept
within half a standard deviation for Hold, up or down by 0.8 for Lift and
Ease, as the DJs' own lifts and drops go (median 0.85), the library's top for
Peak, never the other way), aims the tempo 2% up or down, costs 1 when it goes more than 2% the other way; Switch halves the
sound and turns the style round. A compatible key, vocals or freshness asked
for add or take up to 1. Each next pick pays for how much it sounds like one
already picked, so five takes of one record never fill a column. Another
version of the same song (same artist, same title before brackets) sinks, and
the same artist twice running a little.

Energy is a track's tempo (folded into 80-160) and its aggressiveness
(seyir-moods), each as z-scores over the library, summed and standardized
again; a track not mooded yet counts as averagely aggressive. Shown 1-10 by
tenths of the library. Of the measures seyir has, these two are the ones the
pilot's DJs keep steadiest from a track to the next (the median step 0.48 of
a random next track's) and raise most over a set (Spearman with the place in
the mix +0.17). The index before, the DJ-mix study's (tempo, onset strength,
kick drive, power below 150 Hz and above 4 kHz from the onset pass), moved
0.79 as much as a random step and +0.08 over a set, its kick and highs next
to chance (0.90, 0.85): on the transitions where the DJs went up, Lift found
their next track less often than Hold did (5.8% against 8.4% in the top 12).
With this one, the picks go where DJs go: on the 464 lifts (up 0.5 or more
on it) Lift finds 18.3% against Hold's 5.6%, on the 435 drops Ease 20.5%
against 6.9%, on the 545 steady ones Hold 28.4%, on the 353 changes of style
(cosine under 0.25) Switch 10.5% against 2.5%
(`~/claude/tmp/journey/intents`).

The 12%: 12.7% of the DJs' next tracks are more than 8% off (8.1% more than
12%), and with key lock on such a jump keeps the key; the tempo's weight
keeps 97% of Hold's picks within 8% all the same.

Vocals, tone, danceability and moods come from seyir-moods' model (see
below), which seyir-styles runs in the background on the audio it has
decoded for the styles, 64 patches a track. Its probabilities sit where the library puts them (on
`~/Music`, brightness 0.40-0.48 for 80% of the tracks, danceability above 0.9
for 75%), so tone, danceability and moods move in the library's standard
deviations of their logits, as energy does; a mood is kept by a track at
least half of one above the mean, or half of one above the track before.
Vocal: a voice probability of 0.5 or more (25% of `~/Music`). Tags
(`zig/tags.zig`: ID3v2/v1 in MP3, WAV and AIFF, FLAC Vorbis comments, MP4
atoms; cover art is never read) give title, artist, album, label and year
(the original release's when tagged); on the 314 tracks of `~/Music`, 305
have tags, 286 a year, 33 a label. Tracks analysed before either are read
again for them once, in the background (tags in under a second for 314).
The bitrate (`tags.kbps`, journal line `K id kbps`, 65535 lossless) is the
MP3's Xing, Info or VBRI counts, else its frame header, and an MP4's audio
bytes over its length; on the 314 it is ffprobe's stream rate for all.

Measured against what DJs really played: of 151 analysed mixes
(`~/claude/tmp/djmix-pilot`), 2,021 transitions between identified tracks,
the real next track ranked among all 2,763 tracks of the mixes:

| picks by | in the top 5 | in the top 12 | median rank |
|---|---|---|---|
| chance | 0.1% | 0.4% | 1353 |
| tempo within 8% and a compatible key, closest tempo first (djay's Match) | 2.7% | 3.5% | 702 |
| sound alone | 5.7% | 10.8% | 200 |
| sound, tempo within 8%, compatible key first | 3.7% | 6.7% | 483 |
| learned weights, the tracks within 8%, style shared or not (cross-validated by mix) | 5.7% | 10.7% | 199 |
| learned weights, the tracks within 8%, style likeness (cross-validated by mix) | 6.4% | 12.4% | 168 |
| the same and the label model's likeness (cross-validated by mix) | 7.5% | 13.8% | 133 |
| `/api/journey`, Hold (11.6% without the label model, 12.9% with the old energy) | 7.0% | 13.5% | |
| `/api/journey`, Hold, key mix (8.2%, 8.5%) | 6.0% | 9.0% | |
| `/api/journey`, Lift / Peak / Ease (7.2-8.2%, 8.2-9.2%) | 4.6-5.6% | 8.4-9.3% | |
| `/api/journey`, Switch (2.0%, 3.1%) | 1.7% | 3.8% | |

These DJs (house and disco, 1988-2020) hardly mix in key: 26% of their next
tracks are in a compatible key, against 21% by chance; 87% are within 8% of
the tempo and 58% within 3%; 47% share the top style. So the key stays a
choice, "any" at first, and sound is what the picks rest on. Squeezed to 64
dimensions (principal components) in int8 with one scale for all, the
embeddings pick as well (5.7%, 10.2%, median 203): 64 bytes a track instead
of 4,608.

So each track also keeps its sound in 64 numbers (f16): its embedding
standardized as 3,077 reference tracks' were (the pilot's and `~/Music`) and
put on their 64 principal axes (`zig/sound64.bin`, 70% of the variance),
centred on the library's mean. Their cosine ranks every candidate, and only
the best 1,024 are scored on the full embeddings, for the journey and for
sounds-like alike. The picks are the same as scoring them all: every one of
1,000 journeys on the pilot's 2,763 tracks and of 400 on 276,300 made from
them (each copy's embedding with noise), and every sounds-like. At 276,300
tracks a journey takes 8 ms instead of 104 and reads about 27 MB instead of
0.8 GB; sounds-like 4 ms instead of 50. The sounds are made as the
embeddings are summed at start (1.4 s for 276,300 tracks, in the
background) and as each track is embedded. What a journey needs of the
whole library (energies, their ranks, the moods' spreads) is kept until
anything changes.

`GET /api/journey?i=ID[&n=5][&go=hold|lift|peak|ease|switch][&key=any|mix][&vocals=vocal|inst][&fresh=new|known][&tempo=near][&not=ID,…]`
(`tempo=near`: only tracks within 4 bpm of ID's, half or double time too)
answers `{root, picks}`, each a row `[id, name, bpm, camelot, energy 1-10 (0
unknown), style, title, artist, year, label, vocal (null unknown),
"dark"/"bright"/"", mood or ""]`; journal line `M id voice bright dance happy
sad aggressive relaxed party`.

## Controller mode (macOS)

`zig/controllers.zig` watches for a controller and plays the decks from the
one plugged in, unless seyir runs with `--no-controllers` (`--no-rane`): a
native one in code (the Rane, below) or a mapping, a JSON file in
controllers/ or the config dir's controllers/ (`zig/mapping.zig`,
docs/controllers.md) whose messages become the page's commands and whose
lights follow the decks. MIDI goes through `zig/midi.zig`, one backend per
OS in zig/midi/; only CoreMIDI is written (docs/porting.md).

A Rane ONE MKII plays the decks while it is plugged in (`zig/rane.zig`).
Plugged in, before or after seyir
starts, its sound card becomes the output (128-frame periods) and seyir takes
control of it; unplugged, the decks pause and the output goes back to the one
before. Quitting hands it back, from the menu bar as well. A process only
hears of a MIDI device plugged in after it started through a client with a
notify proc whose thread runs its run loop (`midi.Watch`; measured: no
other way saw it), and of a sound card only once the HAL runs its
notifications on its own thread (`output.follow`), as only an app runs the
main thread's run loop. Its
protocol is Serato DJ Pro's, read off the wire with MIDI Monitor's spy
driver: the controller is class compliant (USB audio, 14 in and 10 out at
48 kHz, plus USB MIDI, no HID), so everything is MIDI, through CoreMIDI
(`zig/midi.zig`).

- The host takes control with SysEx `F0 00 20 7F 13 F7`, asks for every
  control's position with `…00…`, sends `…05…` every 250 ms, and leaves with
  `…04…` then `…14…`. Serato's 26-byte challenge (`…01 02 01 01…`) is its
  licence check and is not needed.
- The Rane mixes in hardware: deck A plays on USB outputs 1-2, deck B on 3-4
  (`Engine.split`), and its EQs, faders and crossfader only report. The
  output opens with 128-frame periods.
- Platters: about once a millisecond while one turns, a 7-bit step count (CC
  6, 3600 steps a turn) and the 14-bit time of the last step (pitch bend, a
  2.82 MHz clock). `zig/platter.zig` turns them into where the record is and
  how fast it turns, and the deck follows it (`engine.Vinyl`). The step clock
  does not run across a pause (15 ms off after 0.5 s stopped), so after a gap
  over 4 ms a step's time comes from the host clock; read from the stamp, a
  restarted deck crawled at 0.06x.
- A record takes its deck before the track's start or past its end into
  silence, with no limit, and the deck comes back in where the record does
  (`Proc.over`); the page counts the time before the start as negative. Before,
  the deck stopped at 0:00, and a deck at the end did not come back at all.
- The host drives the motors: CC 67 starts, CC 68 stops, CC 106/74 sets the
  speed (14-bit, 8192 = 1x). The motor follows the tempo fader (RANGE cycles
  ±8, 16 and 50%; the pitch bend buttons add ±4% while held), so the deck
  plays at the platter's speed over 2000 steps a second (33⅓). LEDs (each
  control's own note; pads RGB, 2 bits a colour, bit 6 dim) and the BPM
  display (SysEx `F0 00 00 17 53 …`) come from the host, which does all the
  blinking.
- CUE works as on a CDJ; START while CUE is held keeps playing. Stopped on the
  cue, the motor brakes in about 170 ms and the record then springs back
  about 40 ms of audio at under 0.1x: the deck follows neither, only a hand
  (over 0.25x). CUE within 20 ms of the cue point plays from it.
- SYNC: the follower's motor turns at the leader's rate times the ratio of
  the two tracks' tempi, and the deck is nudged up to ±2% on top of the
  record to stay on the leader's beats. A motor set from the local beat grid
  swung 1.03-1.26x on beat trackers' stray beats.
- SHIFT + PARAM ◂/▸ moves bar 1 a beat earlier or later.
- Pads: eight hot cues, lit in their colour. A pad with no cue of the DJ's
  goes to that section at once (the page's pads, numbered the same), lit in
  the section's colour; SHIFT sets a cue there instead, or clears one. An
  auto loop (4 beats to start, halved or doubled by the loop buttons),
  acapella and instrumental stems (lit while the stems are so; a second
  press gives them all back).
- STEMS (pad mode) turns the pads into the deck's stems, as the page's
  STEMS does: 1-4 vocals, melody, bass, drums, each off or back on (dim when
  off), 5-8 acapella, instrumental, beat (drums and bass), all. HOT CUE, or
  any pad mode seyir has not, goes back to cues. The Rane sends its pads on
  the page its pad mode picks (20, 28, 80, 90, 100 and on): all are read,
  all are lit, as Serato does.
- Each deck's browse knob moves the library's cursor through the rows the
  page shows, or through the journey's picks while the page shows those;
  pushing it loads that track onto its deck. Pushed twice within 400 ms, the
  deck doubles the other: the same track, from the same place, playing if it
  plays, at its pitch (the tempo fader takes over once it gets there). The
  double lands once the track is all decoded (about 50 ms); on a stopped
  record the other deck plays on while the motor gets going, so the deck
  jumps to it once the record turns at its speed (`Proc.rejoin`).
- CFX (note 82) lights or puts out its deck's filter; while lit, the
  channel's FILTER knob (CC 26, centre 64) turns it, and it blinks while
  the knob is off centre. The host filters the deck before its USB pair,
  so the Rane's mixer gets it filtered.
- HW/SW FX (note 41 on channel 16, a state: 127 or 0, also in the dump the
  Rane sends on connecting): at 127, taken for SW, the FX section plays the
  rack; at 0 it is the Rane's own and seyir leaves it alone, letting go of
  what the paddles held. The log says which. FX 1-6 (notes 0-5 on channel
  15) arm a slot when let go, lit while armed; turning PARAMETER (CC 3 on
  16, relative) while one is held changes its effect instead. The paddles
  (note 16 on channels 9 and 10; latched or held, the same note) are the
  decks'. DEPTH (CC 4 on 16) sets the armed effects' amount, a millisecond
  later: each paddle move sends it too, as 64, just before its note, and
  that one is dropped. The joystick up and down (notes 81 and 85 on 15)
  step their beats.

## Analysis

`zig build eval` builds `seyir-eval FILE...`, which prints each file's
analysis as TSV (`DJ_BEATS=DIR` also writes its beats, bars, and beats
moved onto the kicks; `DJ_NET=DIR` takes seyir-beats' from DIR). Scored against
madmom on 400 house and disco tracks from DJ mixes; madmom is a reference,
not ground truth, and its models (CC BY-NC-SA) are not used here.

|                                                    | Rust port | now          |
|----------------------------------------------------|-----------|--------------|
| tempo within 2%                                    | 89%       | 93%          |
| bpm error, median, when right                      | 0.07      | 0.002        |
| steady tracks: beats within 20 ms (median)         | 15%       | 99%          |
| steady tracks: fewer than half the beats so        | 83%       | 3%           |
| drifting tracks: beats within 20 ms (median)       | 18%       | 92%          |
| drifting tracks: fewer than half the beats so      | 89%       | 5%           |

- Onsets: positive flux of log band energies, six bands per octave, so a
  kick weighs as much as a hi-hat.
- Tempo: autocorrelation at one, two and four beats under a prior around
  125 bpm (60-200), then the tempo whose beats line the onsets up most
  sharply over the whole track. Most remaining misses are tracks madmom puts
  at 160-210 bpm that come out at half that.
- Grid: where the onsets below 2.5 kHz pile up within the beat; hi-hats
  often sit between beats. When the tempo drifts (played rather than
  sequenced, as in much disco), `beats` follows it (dynamic programming,
  Ellis 2007) and `steady` is false.
- Key: a small network, S-KEY's ChromaNet with S-KEY's own weights
  (Deezer, MIT; `zig/keynet.zig`, 47 k parameters in `zig/keynet.bin`). Its
  front end (torchaudio's resampler, nnAudio's VQT) is ported operation for
  operation: on the 604 GiantSteps Key previews it gives the PyTorch model's
  key on 602, and the other two are ties within 0.001. On their GiantSteps+
  expert labels (596), exact / clashing: 70.3% / 15.4%, against 64.1% / 20.8%
  for the Krumhansl-Schmuckler profiles and 74.3% / 13.3% for madmom. On
  GTZAN (837 clips, Lerch's labels): 65.8% exact, against 64.0% for madmom.
  Weights distilled with madmom as a teacher did better (74.8% / 14.4%, and
  66.7% on GTZAN) but carried its non-commercial licence. Clashing means
  neither the key, a fifth away, nor the relative key. Tracks longer than
  ten minutes are judged on their middle ten.
- A 5-minute track takes about 160 ms on an M5 Pro, most of it the key
  network (60 ms with the profiles).

## Stems (macOS)

`seyir-stems` splits a track into drums, bass, other and vocals with SCNet
Roformer (SCNet, Tong et al. 2024, with RoPE transformers in place of its
LSTMs, as ZFTurbo's Music-Source-Separation-Training trains it on MUSDB18-HQ
and MoisesDB) on the GPU, through Apple's MLX C API (`zig/stems/`). It needs
`brew install mlx-c` and MSST's checkpoint (40 MB, float16), read as is
(`zig/stems/torch.zig` reads torch.save's zip and pickle), in
`~/.cache/seyir`:

```sh
curl -fL --create-dirs -o ~/.cache/seyir/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt \
  https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scformer_fp16_musdb_moises_sdr_9.3759.ckpt
```

```sh
zig build stems                        # zig-out/bin/seyir-stems
seyir-stems [--out DIR] track.mp3      # DIR/<source>.wav, float32 stereo 44.1 kHz
seyir-stems --from 200 track.mp3       # segment by segment from 200 s, as served
seyir-stems --serve                    # for the host: tracks in, pieces out (serve.zig)
```

Served, a track is split one 8 s segment at a time in the order its host
wants, each piece of frames sent once every segment over it is done: the
same stems as the whole-track split, bit for bit (checked on a 5.4-minute
track from 130 s). One segment a pass, 96x real time against 103x; two
tracks (one per deck) take turns until each has the 20 s after its cue,
then the newest goes on. On a deck, a 3.3-minute track has its first stems
after 0.1 s and all of them after 2.1 s. Idle, it holds 0.1 GB.

- It took HTDemucs' place: by ear its vocals are far cleaner, at the same
  speed (HTDemucs 108x on the same track). Stems kept from HTDemucs are
  split again when their track is next loaded.
- Three of the checkpoint's four decoders run (drums, bass, vocals); "other"
  is the track less those, as a deck plays it anyway: a quarter of the
  decoding less.
- Its decoders' convolutions run as matrix products over their shifted
  inputs, and GroupNorm through the layer-norm kernel: 103x real time
  instead of 83x, the same output (MLX's convolution does about 2 TMAC/s
  where its matrix product does 5).
- float16 by default, as the checkpoint is; a segment that overflows (none
  seen so far) is done again in float32. `--float32` forces float32 (63x).
- Output is streamed: each block is written once no later segment overlaps
  it, and the files are renamed into place only when complete. Memory does
  not grow with the track beyond the decoded input.
- Segments are weighted as MSST's demix does (linear fades over a tenth of
  each, none at the track's ends), zero-padded at the end rather than
  reflected. `--overlap` is 0.25: MSST's 0.5 is a third slower (68x) for
  stems 20 to 30 dB below the signal apart; 0.125 would be 119x.

`seyir-sections --split` splits each track this way, then finds its sections
with allin1: 4.3 s a track on club tracks (32 tracks of 5 minutes in 138 s,
103 s of it splitting), 5.1 s where three in four are songs, 1.8 GB resident.
Raveform's two folds run first; a club track takes its sections from them, so
the eight Harmonix folds run only for the others. Each fold is compiled, its
elementwise chains fused (23% faster), and the buffer cache capped at 4 GB;
float16 folds would save 2% and are not used.

Stems only the sections model hears need not be fine, so unless it keeps
them (`--keep-stems`) the host asks for `--speed 1.5 --overlap 0`: the track
is split as it sounds played 1.5 times faster, a third less to split and no
overlap, then drums, bass and vocals are slowed back with a short resampler
and the other is the track less them. On 32 tracks from a DJ's crates (24 of
them songs) the pass takes 126 s instead of 163, the splitting 58 s instead
of 95; 82% of section starts stay within 0.5 s (96% of the strongest), the
label is the same 89% of the time and no track changes between club and
song. On 32 club tracks, 84% and 93%. Which sections are right is
unmeasured: allin1 was trained on HTDemucs stems, and on SCNet's 85% of its
starts stay and 90% of its labels. Twice as fast keeps only 75% of the
labels, and with no stems at all allin1 is lost (34%, 14 of 32 club calls).
Nothing else tried came near it: change peaks in a beat-level spectrogram
put 32% of their cuts on allin1's and CUE-DETR 30%, each about half of them
on a bar line where allin1 puts 90%. A song's sections could also come from
fewer of the eight folds (`--folds`): on the same 32 tracks four keep 94% of
the starts and of the labels for a pass a fifth shorter, two 90% and 92%,
one 84% and 89%. All eight are used.

The host runs two side by side until a deck is loaded (with 16 GB of memory
or more): one finds sections while the other splits, a tenth faster at full
quality (124 s for the 32 club tracks, the same sections); a third gains
nothing, and beside both a deck's own stems would take 10-13 s instead of
6-9. With the faster split, those 32 tracks are analysed whole (tempo, key,
styles, moods, beats, sections) in 113 s instead of 160.

M5 Pro, 5.4-minute track: 103x real time (3.2 s), 1.3 GB on the GPU. Against
MSST's PyTorch model (float32) on one 8 s chunk, the stems differ by 59 dB
(drums), 48 dB (bass) and 33 dB (vocals, near silent there) below the
signal; float16 from float32 by 49-57 dB.

## Beats and downbeats (macOS)

`seyir-beats` finds beats and downbeats with Beat This! (Foscarin, Schlüter
and Widmer 2024, CPJKU, MIT) on the GPU through MLX (`zig/stems/beatthis.zig`),
reading the authors' checkpoint as is. The host runs it on each track it
loads, alongside the analysis, and keeps the result under `--beats`
(default the library's `.seyir/beats`), so only a track's first load waits for it,
about 0.9 s longer: for its grid, as the deck plays it already. Without seyir-beats or its weights, or when it fails,
the analysis' beats are used and there are no bars.

```sh
curl -fL --create-dirs -o ~/.cache/seyir/beat_this-final0.ckpt \
  https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
zig build beats                        # zig-out/bin/seyir-beats
seyir-beats track.mp3 ...              # path, beats, downbeats (s), ms
seyir-beats --out-dir DIR track.mp3 …  # DIR/<name>.beats (--out FILE for one track)
```

- `Analysis.useBeats` makes them the track's beats. They become a constant
  grid when 9 beats in 10 lie within 25 ms of a straight line (the
  analysis' 15 ms plus the 10 ms a 20 ms frame can put a beat off), with a
  bar every 3 or 4 beats from where most downbeats fall. Otherwise the beats
  are kept as found less any squeezed in between two a beat apart, gaps of
  whole periods filled, and the bars follow the downbeats (each on its
  nearest beat): a bar every 3 or 4 beats, their start moving only when
  more downbeats say so than two would (a Viterbi over the start), so the
  half bars Beat This! finds where it slips into double time, a downbeat
  out of place or none in a break leave the bars alone. Either way the
  beats are then moved onto the kicks, as the analysis' are. Bars (`downbeats`, indices into `beats`) reach the web app
  with the track; sync lines them up, loops and cues do not use them yet.
- On the 400 DJ-mix tracks above, against madmom:
  - tempo within 2% on 92% (analysis 93%);
  - a constant grid on 59% (analysis 60%, madmom 70%);
  - the beats the engine plays agree with the analysis' within 10 ms on a
    median 95% of beats, and on all of them where both find a constant grid;
  - a median 90% of madmom's downbeats have a bar start within 70 ms. On
    28% of tracks, fewer than half do, mostly half a bar apart (our bars
    start on madmom's third beat). Which of the two is right is unmeasured.

- Same resampling to 22050 Hz (libsoxr at "HQ" as python-soxr runs it,
  built from source: `zig/soxr.zig`), spectrogram, model, 30 s chunking and
  peak picking as the authors' `File2Beats` (no DBN), and float32 matrix
  products: seyir-beats turns off TF32, MLX's default on M5, which moves
  logits by up to 0.2. On 32 tracks, from the same decoded audio, the grid
  (`useBeats`: tempo, bars, the beats on the kicks) is the authors' on all
  32; with seyir's own resampler it was on 2, with TF32 on 17. From the
  files, seyir's MP3 decoder (miniaudio) and theirs (libsndfile's mpg123)
  differ by a little: 25 grids the same, 3 more but for the tempo's fourth
  decimal, and 4 a bar or a beat apart, tracks that move with any change
  (float16 too). Beats found before (`djbeats1`, journal `B` lines without
  a fifth field `2`) are found again.
- GTZAN (998 clips, Marchand's beat and downbeat annotations, ±70 ms
  F-measure): beats 0.887, downbeats 0.782, tempo neither halved nor doubled
  83%, as in PyTorch; the analysis above scores 0.754 on beats and 71% on
  tempo, and madmom's downbeat tracker 0.857 / 0.643 / 79%. The checkpoint
  was trained without GTZAN.
- M5 Pro: 0.62 s a 5-minute track, decoding excluded (0.48 with TF32): the
  forward pass is compiled and takes one 30 s chunk at a time (uncompiled,
  four at a time, is slower; the same beats on 32 tracks). `small0.ckpt` (2 M parameters instead
  of 20 M) also loads: 0.882 / 0.766 / 83%.
- MLX's buffer cache is capped at 4 GB (by default it grows to the memory
  limit): a run peaks at 8.3 GB instead of 28, about 9% slower.

## Styles (macOS)

`seyir-styles` scores 519 Discogs styles ("Electronic---Dub Techno") with
MAEST (Alonso-Jiménez et al. 2023, MTG) on the GPU through MLX
(`zig/stems/maest.zig`), reading the authors' Hugging Face export as is
(`zig/stems/safetensors.zig`). A track's styles are each style's sigmoid
averaged over its 30 s windows, at most 16 spread over it. The host runs it
over the library in the background, 64 tracks a run so the weights load once.

```sh
for f in config.json model.safetensors; do
  curl -fL --create-dirs -o ~/.cache/seyir/maest-519l/$f \
    https://huggingface.co/mtg-upf/discogs-maest-30s-pw-129e-519l/resolve/main/$f
done                                   # 348 MB
zig build styles                       # zig-out/bin/seyir-styles
seyir-styles track.mp3 ...             # path, Category---Style:score;… (top 5), ms
seyir-styles --embed track.mp3 ...     # also its embedding, base64 float16
seyir-styles --moods 64 track.mp3 ...  # also what seyir-moods --patches 64 gives
```

- Same front end as the authors' feature extractor (16 kHz, 96 Slaney mel
  bands, log10(1 + 10⁴ x), their normalization) and transformers' AST. With
  `MLX_ENABLE_TF32=0` the spectrograms match transformers' within 2e-5 and
  the logits within 4e-5 on the same 16 kHz audio. TF32, MLX's default on
  M5, moves logits by up to 0.07 (a score by under 0.02) and halves the
  time; that default is kept.
- M5 Pro: about 30 ms a window compiled, decoding excluded (0.31 s for a
  5-minute track, 0.40 uncompiled, the same scores and embeddings); with
  `--moods`, 0.55 s a track in all, decoding included.
- Intermediates are released before evaluating and the buffer cache capped
  at 4 GB: a run peaks at 5.6 GB instead of 19.2, as fast.
- On 50 tracks of the library, against their genre tags: for 27 of the 35
  tags more precise than "Electronic", the top three styles include the tag
  or its Discogs name (House, Acid, Psy-Trance for "Psychedelic", Future Jazz
  for "Nu-Jazz"), judged by hand; the misses are neighbours (Techno for a
  "Techhouse" tag). Across the 314: Minimal first on 52, Techno 42, House 30,
  Experimental 25, Electro 23.
- Tracks that sound alike: the embedding the authors give for other tasks
  (after the seventh of 12 layers, CLS and distillation tokens and the
  patches' mean, 2304 values, averaged over the windows), kept as float16;
  likeness is the cosine with each dimension standardized over the library,
  among the tracks that mix (21 ms for 300 000). Measured by how many of a track's
  five nearest come from its own release (chance 0.056): 0.50 for this, 0.47
  for the last layer's patch mean, 0.45 for the classifier's input, 0.35 for
  the 519 style scores; 0.499 from seyir-styles, as from transformers.

## Vocals, timbre and moods (macOS)

`seyir-moods` runs Essentia's EffNet-Discogs (an EfficientNet-B0 trained on
400 Discogs styles, MTG) and eight of Essentia's classifier heads on its
1280-d embedding, on the GPU through MLX (`zig/stems/effnet.zig`). It reads
Essentia's ONNX exports as they are: `zig/stems/onnx.zig` parses the
protobuf and runs the dozen operators these graphs use. A track's score per
head is its positive class's probability averaged over the patches (128
frames, 2 s, every 62 frames), all of them as Essentia does unless
`--patches` caps them.

```sh
base=https://essentia.upf.edu/models
m=discogs-effnet-bsdynamic-1
for e in onnx json; do
  curl -fL --create-dirs -o ~/.cache/seyir/effnet/$m.$e $base/feature-extractors/discogs-effnet/$m.$e
done
for h in voice_instrumental timbre danceability mood_happy mood_sad mood_aggressive mood_relaxed mood_party; do
  for e in onnx json; do
    curl -fL -o ~/.cache/seyir/effnet/$h-discogs-effnet-1.$e $base/classification-heads/$h/$h-discogs-effnet-1.$e
  done
done                                   # 22 MB
zig build moods                        # zig-out/bin/seyir-moods
seyir-moods track.mp3 ...              # path, voice, bright, dance, happy, sad,
                                       # aggressive, relaxed, party, ms (tabs)
seyir-moods --patches 64 track.mp3 ... # at most 64 patches a track
seyir-moods --embed track.mp3 ...      # also the embedding, base64 float16
```

The journey also takes Essentia's Discogs label model
(`discogs_label_embeddings-effnet-bs64-1`, the same EfficientNet trained
contrastively so that tracks of one record label sit together), run on the
same patches in the same pass: `--label` prints its 1280-d embedding (before
the 512-d projection) after the moods, base64 float16, empty without the
model. `zig/stems/onnx.zig` folds its zero Pads into the convolutions and
reads its Reshape as a Flatten. seyir keeps them in `labels.f16` beside
`library.f16` (journal `N id`); tracks with moods but no label have their
moods found again once, with it. On the pilot's transitions, of Essentia's
three contrastive models (artist, label, both), the artist and both models
pick best alone (13.3% and 13.8% in the top 12, MAEST 10.8%), but added to
seyir's score the label model gains most (12.4% to 13.8%, McNemar p=0.007,
69 transitions won and 40 lost); two together gain no more.

```sh
m=discogs_label_embeddings-effnet-bs64-1
curl -fL -o ~/.cache/seyir/effnet/$m.onnx $base/feature-extractors/discogs-effnet/$m.onnx  # 19 MB
seyir-moods --label track.mp3 ...      # also the label embedding
```

- Columns are each head's positive class, found by name in its .json:
  voice (voice_instrumental), bright (timbre: bright or dark), danceable,
  happy, sad, aggressive, relaxed, party.
- Front end as Essentia's TensorflowPredictEffnetDiscogs: 16 kHz mono,
  512-sample frames every 256 starting 256 before the first sample
  (zero-padded; the last is the first whose centre reaches the end), a
  symmetric Hann window, |FFT|², 96 Slaney mel bands (0-8 kHz, unit_tri,
  edges accumulated in f32), log10(1 + 10⁴ x); an incomplete last patch is
  dropped. Within 2.3e-5 of a numpy reimplementation on 3 tracks.
- Against onnxruntime on the same patches (3 tracks, 1383 patches): with
  `MLX_ENABLE_TF32=0` embeddings within 3.3e-6 and head probabilities within
  4.6e-6; with TF32 (MLX's default on M5, kept) within 1.5e-3 and 1.6e-3,
  track scores within 3e-4.
- M5 Pro, 12 tracks of 4.6 min on average: 288 ms a track, decoding and
  resampling 205 of it, mel 16, the network 65 (280 patches, 32 a pass,
  compiled). `--patches 64` brings the network to 21 ms and moves a score by
  at most 0.027 (0.005 on average). 530 MB resident, MLX's peak 300 MB
  (576 MB with `--batch 64`, no faster).
