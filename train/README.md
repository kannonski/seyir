# The CPU stem model

seyir's stems come from SCNet Roformer, about 100× real time on an Apple
GPU but about 1× on one x86 core. This folder trains a model small enough
for the CPU in its place: a band-split transformer
([lite.py](lite.py), after BS-RoFormer) whose masks share each frequency
bin of the mix among the four stems, keeping the mix's phase. `seyir-stems
--lite` runs it in Zig without MLX
([zig/stems/lite.zig](../zig/stems/lite.zig)): one thread, SIMD matrix
products, nothing allocated a segment. It has to run at 10× real time or
more on one core of a laptop Ryzen.

| Step | |
|---|---|
| `uv run train/teacher.py` | each library track split by `seyir-stems` on the GPU, kept as four 16-bit FLACs a track in `~/.cache/seyir/distill` (0.8 GB an hour of music) |
| `uv run train/fma.py` | openly licensed tracks for it (CC0, public domain, CC BY, CC BY-SA) from the Free Music Archive dataset, in `~/.cache/seyir/fma`: 3000 tracks, 202 h (`--tracks`); then `teacher.py ~/.cache/seyir/fma/tracks.tsv OUT` |
| `uv run train/musdb.py` | MUSDB18-HQ's training tracks, their real stems, in the same form in `~/.cache/seyir/musdb-train` (its test tracks stay out) |
| `uv run train/train.py OUT --depth 4 --mult 4 --hidden 128 --level --low 4 --ratio --data ~/.cache/seyir/distill-fma --steps 40000` | the model trained on the GPU with MLX on the FMA tracks (`--extra ~/.cache/seyir/musdb-train`: half its draws from MUSDB's); every 16th track held out, SDR against the teacher on them at each checkpoint |
| `uv run train/evaluate.py OUT/best.safetensors` | SDR on MUSDB18-HQ's test set, as MSST measures it (`--teacher`: SCNet Roformer's) |
| `uv run train/export.py OUT/best.safetensors` | `~/.cache/seyir/lite.safetensors`, as `seyir-stems --lite` reads it |
| `zig build lite-bench`, then `zig-out/bin/seyir-lite-bench 64 4 1 64 4 128 1 1 4` | how fast that shape runs on one core here, no weights needed |

That shape is 3.4 M weights and 1.1 G multiply-adds a second of audio; it
scores 5.1 dB on MUSDB18-HQ's test set. `--level` gives each band its
loudness back, which its normalisation takes away, and `--low 4` splits the
bass below 689 Hz into 4-bin bands instead of 8: without them, and with
`--hidden 384`, the same training scored 4.4 dB.

Training mixes stems from different places and tracks half the time, at
random levels, with a stem silenced now and then; the loss is L1 on the
waveforms and on two spectra (hop 1024 and 256), "other" being the mix
less the three stems as on a deck.

The weights learn from SCNet Roformer, itself trained on MUSDB18 and
MoisesDB, whose terms allow non-commercial use only: fine to use yourself,
not ones to publish.
