# Third-party notices

seyir's own code is under the MIT licence (LICENSE). It builds on the work
below, each under its own licence. Libraries are fetched by `zig build` from
`build.zig.zon`; other projects' model weights are not in this repository.
seyir's own weights are, under their own licence (below).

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
| [S-KEY](https://github.com/deezer/skey), © 2019-present Deezer SA | `zig/keynet.zig` (the ChromaNet architecture) | MIT |
| [nnAudio](https://github.com/KinWaiCheuk/nnAudio), © 2019 KinWaiCheuk | `zig/keynet.zig` (constant-Q transform) | MIT |
| [torchaudio](https://github.com/pytorch/audio), © 2017 Facebook Inc. | `zig/stems/beatthis.zig`, `zig/keynet.zig` (spectrogram, resampling) | BSD-2-Clause |
| [madmom](https://github.com/CPJKU/madmom), © Department of Computational Perception, JKU Linz | `zig/stems/allin1.zig` (log filterbank); its key model taught `zig/keynet.bin` (below), and none of its models ship | BSD-2-Clause (code), CC BY-NC-SA 4.0 (models) |
| [Beat This!](https://github.com/CPJKU/beat_this), © 2024 Institute of Computational Perception, JKU Linz | `zig/stems/beatthis.zig` | MIT |
| [All-In-One](https://github.com/mir-aidj/all-in-one), © 2023 Taejun Kim | `zig/stems/allin1.zig` | MIT |
| [Music Source Separation Training](https://github.com/ZFTurbo/Music-Source-Separation-Training), © 2024 Roman Solovyev, and [SCNet](https://github.com/starrytong/SCNet), © 2024 starrytong | `zig/stems/scnet.zig` | MIT |
| [Transformers](https://github.com/huggingface/transformers) Audio Spectrogram Transformer, © The HuggingFace Team | `zig/stems/maest.zig` | Apache-2.0 |

## Model weights (downloaded or bundled, not in this repository)

| Weights | Licence | What it allows |
|---|---|---|
| SCNet Roformer (`scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt`), Roman Solovyev | MIT | anything, with the notice |
| Beat This! `final0`, JKU Linz | MIT | anything, with the notice |
| All-In-One folds, Taejun Kim | MIT | anything, with the notice |
| MAEST `discogs-maest-30s-pw-129e-519l`, MTG, Universitat Pompeu Fabra | CC BY-NC-SA 4.0 | non-commercial use, with credit |
| Essentia EffNet-Discogs, its label model and heads, MTG, Universitat Pompeu Fabra | CC BY-NC-SA 4.0 (the models page; the LICENSE file beside them says CC BY-NC-ND 4.0) | non-commercial use, with credit, unmodified |

The MAEST and Essentia models give seyir its styles, moods and labels. A
build that ships them may be shared for free, not sold; MTG offers a
licence for commercial use.

## seyir's own weights (in this repository)

| Weights | Licence | What it allows |
|---|---|---|
| `zig/keynet.bin`, the key detector's 47 k parameters | CC BY-NC-SA 4.0 | non-commercial use, with credit, derivatives under the same licence |
| `zig/sound64.bin`, the 64 axes a track's sound is kept on | CC BY-NC-SA 4.0 | the same |

seyir trained the key detector: distilled from three key detectors (S-KEY's
weights, MIT; madmom's key model, CC BY-NC-SA 4.0; seyir's earlier weights)
on 4,323 unlabelled tracks, with the labels of GiantSteps MTG Key. As
madmom's model is one of its teachers, it carries that licence, not MIT;
weights trained without it could be MIT.

The sound axes are the principal axes of MAEST's embeddings (CC BY-NC-SA
4.0) over 3,077 reference tracks, with their mean and spread, so they carry
MAEST's licence too; they go with the styles if MAEST is ever replaced.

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
CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
