# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["laion-clap", "numpy<2", "scikit-learn", "torch", "torchvision"]
# ///
"""What seyir reads off a track's CLAP embedding, all linear:

zig/stems/clap_heads.bin, for seyir-styles:
  styles   a logistic regression a style, each learnt from the sources that
           use it (labels.tsv: FMA's genres, the netlabels' subject tags)
  voice    a logistic regression on the share of a track's seconds sung
           (labels.tsv's last column: SCNet's vocal stem over 5% of the mix)
  moods    dance, happy, sad, aggressive, relaxed, party: CLAP's own text
           half, positive prompts' mean less negative ones', standardized on
           the tracks embedded
zig/sound64.bin, for the library: the embeddings' 64 principal axes, after
  standardizing them, as `Basis` reads it (o, then W: a sound is Wᵀx − o).

clap_heads.bin: "SYCH", u32 dim, u32 styles, each style's name (u8 length,
bytes: "Family---Style"), their weights (styles × dim f16) and biases (f32),
then the 7 feels' weights (7 × dim f32, voice then the moods above) and
biases (f32).

usage: uv run scripts/clap-heads.py LABELS.tsv EMBEDDINGS.tsv... --checkpoint PT
       LABELS.tsv: path, group (artist: folds and balance), labels
       ("Family---Style|…"), sung share (empty: unknown).
       EMBEDDINGS.tsv: `seyir-styles --embed`'s output (or path, base64,
       ms), a later file's track over an earlier's; tracks without labels
       count for the moods' and the axes' standardization only.
"""
import argparse, base64, collections, struct
import numpy as np
from sklearn.linear_model import LogisticRegression

MIN = 20
B64 = 1368  # 512 float16s in base64
NOT_STYLES = {"International---French", "International---Europe", "Experimental---Unclassifiable"}  # a language, a region, none
MOODS = {
    "dance": (["danceable music", "dance music with a steady beat", "a club track", "music to dance to"],
              ["ambient music without a beat", "music you cannot dance to", "slow free-time music"]),
    "happy": (["happy music", "cheerful, uplifting music", "joyful music", "a feel-good song"],
              ["sad music", "melancholic music", "dark, gloomy music"]),
    "sad": (["sad music", "melancholic music", "a sorrowful song", "gloomy music"],
            ["happy music", "cheerful music", "uplifting music"]),
    "aggressive": (["aggressive music", "intense, angry music", "hard and heavy music"],
                   ["calm music", "gentle, soft music", "peaceful music"]),
    "relaxed": (["relaxed music", "calm, chilled music", "soothing music", "laid-back music"],
                ["energetic music", "intense music", "aggressive music"]),
    "party": (["party music", "music for a party", "a party anthem", "festive dance music"],
              ["music for a quiet evening", "music for studying", "solemn music"]),
}
SCALE = 1.7  # a standardized mood score into a logit
SOUND_DIMS = 64


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("embeddings", nargs="+")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--heads", default="zig/stems/clap_heads.bin")
    ap.add_argument("--sound", default="zig/sound64.bin")
    ap.add_argument("--prior", type=float, default=0.5, help="how much of each style's rarity the balanced fit gave back")
    a = ap.parse_args()

    emb = {}
    for f in a.embeddings:
        for line in open(f):
            f = line.rstrip("\n").split("\t")
            b64 = next(x for x in f[1:] if len(x) == B64)
            emb[f[0]] = np.frombuffer(base64.b64decode(b64), "<f2").astype(np.float32)
    rows = [l.rstrip("\n").split("\t") for l in open(a.labels)]
    rows = [r for r in rows if r[0] in emb]
    X = np.stack([emb[r[0]] for r in rows])
    src = [r[1].split(":")[0] for r in rows]
    labels = [set(filter(None, r[2].split("|"))) for r in rows]
    vocab = collections.defaultdict(set)
    for s, ls in zip(src, labels):
        vocab[s] |= ls
    count = collections.Counter(g for ls in labels for g in ls)
    names = sorted(g for g, n in count.items() if n >= MIN and g not in NOT_STYLES)
    print(f"{len(rows)} labelled tracks, {len(names)} styles")

    ws, bs = [], []
    for g in names:
        known = np.array([g in vocab[s] for s in src])
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X[known], [g in labels[i] for i in np.flatnonzero(known)])
        ws.append(m.coef_[0])
        pi = np.mean([g in labels[i] for i in np.flatnonzero(known)])
        bs.append(m.intercept_[0] + a.prior * np.log(pi / (1 - pi)))

    sung = [i for i, r in enumerate(rows) if r[3]]
    voice = LogisticRegression(C=1.0, max_iter=2000).fit(X[sung], [float(rows[i][3]) > 0.2 for i in sung])
    fw, fb = [voice.coef_[0]], [voice.intercept_[0]]
    print(f"voice: {len(sung)} tracks, {np.mean([float(rows[i][3]) > 0.2 for i in sung]):.0%} sung")

    import laion_clap, torch
    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    model.load_ckpt(a.checkpoint, verbose=False)
    E = np.stack(list(emb.values()))
    with torch.no_grad():
        for k, (pos, neg) in MOODS.items():
            d = unit(model.get_text_embedding(pos)).mean(0) - unit(model.get_text_embedding(neg)).mean(0)
            s = E @ d
            fw.append(SCALE * d / s.std())
            fb.append(-SCALE * s.mean() / s.std())

    with open(a.heads, "wb") as f:
        f.write(b"SYCH" + struct.pack("<II", X.shape[1], len(names)))
        for g in names:
            b = g.encode()
            f.write(struct.pack("<B", len(b)) + b)
        f.write(np.array(ws, "<f2").tobytes() + np.array(bs, "<f4").tobytes())
        f.write(np.array(fw, "<f4").tobytes() + np.array(fb, "<f4").tobytes())

    mu, sd = E.mean(0), E.std(0)
    _, sv, vt = np.linalg.svd((E - mu) / sd, full_matrices=False)
    W = vt[:SOUND_DIMS].T / sd[:, None]
    o = W.T @ mu
    with open(a.sound, "wb") as f:
        f.write(o.astype("<f4").tobytes() + W.astype("<f2").tobytes())
    print(f"{a.heads}; {a.sound}: {len(E)} tracks, {(sv[:SOUND_DIMS] ** 2).sum() / (sv ** 2).sum():.0%} of the variance")


if __name__ == "__main__":
    main()
