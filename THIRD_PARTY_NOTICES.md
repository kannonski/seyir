# Third-party notices

seyir's own code is under the MIT licence (LICENSE). It builds on the work
below, each under its own licence. Libraries are fetched by `zig build` from
`build.zig.zon`; other projects' model weights are not in this repository,
except S-KEY's small key detector. seyir's own weights are, under their own
licence (below).

## Libraries built in

| Library | Use | Licence |
|---|---|---|
| [miniaudio](https://github.com/mackron/miniaudio), David Reid | audio output, decoding | Public domain or MIT No Attribution |
| [PFFFT](https://github.com/marton78/pffft), Julien Pommier, Hayati Ayguen, Dario Mambro | FFTs | BSD-like (FFTPACK licence) |
| [libsoxr](https://sourceforge.net/projects/soxr/) 0.1.3 | resampling for the beat model | LGPL-2.1-or-later |
| [FFmpeg](https://ffmpeg.org) 9.1, built LGPL only (no GPL, no nonfree) | decoding M4A and others, in the bundle | LGPL-2.1-or-later |
| [MLX](https://github.com/ml-explore/mlx) and [mlx-c](https://github.com/ml-explore/mlx-c), Apple Inc. | the models, on Apple GPUs and on the CPU on Linux (with seyir's changes in `zig/bundle/mlx_cpu/`) | MIT |
| [metal-cpp](https://developer.apple.com/metal/cpp/), Apple Inc. | building MLX | Apache-2.0 |
| [JSON for Modern C++](https://github.com/nlohmann/json), Niels Lohmann | building MLX | MIT |
| [{fmt}](https://github.com/fmtlib/fmt), Victor Zverovich and contributors | building MLX | MIT |
| [Svelte](https://svelte.dev), [Vite](https://vite.dev) | the page | MIT |
| [Lucide](https://lucide.dev) 0.460, Lucide Contributors, with parts of Feather by Cole Bemis | the page's icons, as paths in `web/src/lib/icons.ts` | ISC (Feather's parts MIT) |

On Linux, MLX's matrix products use the computer's own BLAS (OpenBLAS,
BSD-3-Clause), loaded at run time and not shipped.

The LGPL libraries are linked into seyir; their sources are at the links
above, and seyir's own sources are in this repository, so anyone can rebuild
seyir with a modified copy.

## Code ported to Zig

| Original | In seyir | Licence |
|---|---|---|
| [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch), © 2022 Geraint Luff / Signalsmith Audio Ltd. | `zig/stretch.zig` (key lock) | MIT |
| [rubato](https://github.com/HEnquist/rubato), Henrik Enquist | `zig/resample.zig` | MIT |
| [S-KEY](https://github.com/deezer/skey), © 2019-present Deezer SA | `zig/keynet.zig` (the ChromaNet architecture), and its weights in `zig/keynet.bin` | MIT |
| [nnAudio](https://github.com/KinWaiCheuk/nnAudio), © 2019 KinWaiCheuk | `zig/keynet.zig` (constant-Q transform) | MIT |
| [torchaudio](https://github.com/pytorch/audio), © 2017 Facebook Inc. | `zig/stems/beatthis.zig`, `zig/keynet.zig` (spectrogram, resampling) | BSD-2-Clause |
| [madmom](https://github.com/CPJKU/madmom), © Department of Computational Perception, JKU Linz | `zig/stems/allin1.zig` (log filterbank); none of its models ship | BSD-2-Clause |
| [Beat This!](https://github.com/CPJKU/beat_this), © 2024 Institute of Computational Perception, JKU Linz | `zig/stems/beatthis.zig` | MIT |
| [All-In-One](https://github.com/mir-aidj/all-in-one), © 2023 Taejun Kim | `zig/stems/allin1.zig` | MIT |
| [Music Source Separation Training](https://github.com/ZFTurbo/Music-Source-Separation-Training), © 2024 Roman Solovyev, and [SCNet](https://github.com/starrytong/SCNet), © 2024 starrytong | `zig/stems/scnet.zig` | MIT |
| [CLAP](https://github.com/LAION-AI/CLAP), LAION | `zig/stems/clap.zig` (its HTSAT-base audio encoder and front end) | CC0-1.0 |
| [Swin Transformer](https://github.com/microsoft/Swin-Transformer), © Microsoft Corporation | `zig/stems/clap.zig` (the shifted-window attention CLAP's encoder is built on) | MIT |
| [torchlibrosa](https://github.com/qiuqiangkong/torchlibrosa), © 2018-2021 Qiuqiang Kong | `zig/stems/clap.zig` (spectrogram and mel bands) | MIT |

## Model weights (downloaded or bundled, not in this repository)

| Weights | Licence | What it allows |
|---|---|---|
| SCNet Roformer (`scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt`), Roman Solovyev | MIT | anything, with the notice |
| Beat This! `final0`, JKU Linz | MIT | anything, with the notice |
| All-In-One folds, Taejun Kim | MIT | anything, with the notice |
| CLAP `music_audioset_epoch_15_esc_90.14`, LAION: its audio half, as `scripts/clap-audio.py` cuts it (kept on seyir's `weights-1` release) | CC0-1.0 | anything |

## seyir's own weights (in this repository)

| Weights | Licence | What it allows |
|---|---|---|
| `zig/stems/clap_heads.bin`, the styles, voice and moods read off CLAP's embedding | CC BY-SA 4.0 | anything, with credit, derivatives under the same licence |
| `zig/sound64.bin`, the 64 axes a track's sound is kept on | CC BY-SA 4.0 | the same |

The key detector's weights, `zig/keynet.bin`, are S-KEY's own (Deezer, MIT,
above), exported unchanged by `scripts/skey-keynet.py`.

Both are made by `scripts/clap-heads.py` from CLAP's embeddings of openly
licensed tracks only (CC0, public domain, CC BY, CC BY-SA): 3,000 from the
Free Music Archive dataset (Defferrard et al., ISMIR 2017; its metadata CC BY
4.0), their genres as styles, credited by `train/fma.py`'s tracks.tsv; and
2,939 from netlabel releases at the Internet Archive, their subject tags as
styles. The voice head learns which of the FMA tracks are sung from SCNet's
vocal stem (above). The moods come from CLAP's own text half, prompts written
for seyir.

## Licence texts

### MIT

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### ISC (Lucide)

```
Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part
of Feather (MIT). All other copyright (c) for Lucide are held by Lucide
Contributors 2022.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

### BSD-2-Clause

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0 ·
LGPL-2.1: https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html ·
CC0-1.0: https://creativecommons.org/publicdomain/zero/1.0/ ·
CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/ ·
CC BY 4.0 (the FMA dataset's metadata): https://creativecommons.org/licenses/by/4.0/
