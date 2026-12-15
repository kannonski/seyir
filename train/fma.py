# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = []
# ///
"""Openly licensed tracks from the Free Music Archive dataset (FMA) for
teacher.py: CC0, public domain, CC BY and CC BY-SA only, in genres near a DJ's
(then rock and folk, to make up the number: band music, sung), the most
listened first, a few an artist. Only the chosen MP3s come down, read out of
fma_full.zip by byte range: the whole archive is 944 GB.

usage: uv run train/fma.py [OUT_DIR] [--tracks N] [--dry-run]
       (default ~/.cache/seyir/fma: mp3/, and tracks.tsv: each track's FMA id,
       artist, title, file and licence, teacher.py's input and the credits)
"""
import argparse, bz2, csv, io, json, os, struct, sys, time, urllib.request, zipfile, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HOST = "https://os.unil.cloud.switch.ch/fma"
NEAR = ["Electronic", "Hip-Hop", "Pop", "Soul-RnB", "Jazz", "Funk", "Disco", "Latin", "Brazilian", "Afrobeat", "International"]
WIDER = ["Rock", "Folk", "Blues", "Country"]


def is_open(licence):
    l = licence.lower()
    if "public domain" in l or l.startswith("cc0"):
        return True
    if any(s in l for s in ("noncommercial", "non-commercial", "noderiv", "no deriv")):
        return False
    return "attribution" in l


def tracks(meta):
    """FMA's tracks.csv, a dict a track, its two header rows joined: "track.title"."""
    z = zipfile.ZipFile(meta)
    genres = {r["title"]: int(r["genre_id"]) for r in csv.DictReader(io.TextIOWrapper(z.open("fma_metadata/genres.csv"), "utf-8"))}
    rows = csv.reader(io.TextIOWrapper(z.open("fma_metadata/tracks.csv"), "utf-8", newline=""))
    keys = [f"{g}.{k}" for g, k in zip(next(rows), next(rows))]
    next(rows)
    return genres, [dict(zip(keys, r), id=int(r[0])) for r in rows]


def choose(genres, rows, n, have=None, per_artist=12):
    near, wider = {genres[g] for g in NEAR}, {genres[g] for g in WIDER}
    tier = lambda r: 0 if near & set(json.loads(r["track.genres_all"] or "[]")) else 1 if wider & set(json.loads(r["track.genres_all"] or "[]")) else 2
    ok = [
        r for r in rows
        if is_open(r["track.license"])
        and 120 <= float(r["track.duration"] or 0) <= 600
        and int(r["track.bit_rate"] or 0) >= 192000
        and tier(r) < 2
        and (have is None or name(r["id"]) in have)
    ]
    ok.sort(key=lambda r: (tier(r), -int(r["track.listens"] or 0)))
    picks, artists = [], Counter()
    for r in ok:
        if artists[r["artist.id"]] < per_artist:
            artists[r["artist.id"]] += 1
            picks.append(r)
            if len(picks) == n:
                break
    return picks


def name(id):
    s = f"{id:06d}"
    return f"fma_full/{s[:3]}/{s}.mp3"


def get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if r.status != 206 or len(data) != end - start:
                    raise OSError(f"HTTP {r.status}, {len(data)} of {end - start} bytes")
                return data
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def directory(url, cache):
    """fma_full.zip's files: name -> [local header offset, compressed size, method, crc]."""
    if os.path.exists(cache):
        return json.load(open(cache))
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    tail = get(url, size - 65536, size)
    eocd = tail.rfind(b"PK\x05\x06")
    z64 = struct.unpack_from("<Q", tail, tail.rfind(b"PK\x06\x07", 0, eocd) + 8)[0]
    cd_size, cd_off = struct.unpack_from("<QQ", get(url, z64, z64 + 56), 40)
    cd = get(url, cd_off, cd_off + cd_size)
    files, p = {}, 0
    while cd[p : p + 4] == b"PK\x01\x02":
        method = struct.unpack_from("<H", cd, p + 10)[0]
        crc, csize, usize, nlen, xlen, clen = struct.unpack_from("<IIIHHH", cd, p + 16)
        off = struct.unpack_from("<I", cd, p + 42)[0]
        extra, q = cd[p + 46 + nlen : p + 46 + nlen + xlen], 0
        while q + 4 <= len(extra):
            tag, length = struct.unpack_from("<HH", extra, q)
            if tag == 1:  # ZIP64: the 32-bit fields that overflowed, in this order
                big, r = struct.unpack_from(f"<{length // 8}Q", extra, q + 4), 0
                if usize == 0xFFFFFFFF:
                    r += 1
                if csize == 0xFFFFFFFF:
                    csize, r = big[r], r + 1
                if off == 0xFFFFFFFF:
                    off = big[r]
            q += 4 + length
        files[cd[p + 46 : p + 46 + nlen].decode()] = [off, csize, method, crc]
        p += 46 + nlen + xlen + clen
    json.dump(files, open(cache, "w"))
    return files


def fetch(url, entry, path):
    off, csize, method, crc = entry
    nlen, xlen = struct.unpack_from("<HH", get(url, off, off + 30), 26)
    data = get(url, off + 30 + nlen + xlen, off + 30 + nlen + xlen + csize)
    data = {0: lambda d: d, 8: lambda d: zlib.decompress(d, -15), 12: bz2.decompress}[method](data)
    if zlib.crc32(data) != crc:
        raise OSError(f"{path}: CRC mismatch")
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.expanduser("~/.cache/seyir/fma"))
    ap.add_argument("--tracks", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true", help="only print what would come down")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/mp3", exist_ok=True)
    meta = f"{a.out}/fma_metadata.zip"
    if not os.path.exists(meta):
        with urllib.request.urlopen(f"{HOST}/fma_metadata.zip", timeout=120) as r, open(meta, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    genres, rows = tracks(meta)
    url = f"{HOST}/fma_full.zip"
    have = None if a.dry_run else directory(url, f"{a.out}/fma_full.json")
    picks = choose(genres, rows, a.tracks, have)
    hours = sum(float(r["track.duration"]) for r in picks) / 3600
    gb = sum(float(r["track.duration"]) * int(r["track.bit_rate"]) / 8 for r in picks) / 1e9
    print(f"{len(picks)} tracks, {hours:.0f} h, about {gb:.1f} GB of MP3", flush=True)
    for k, v in Counter(r["track.genre_top"] or "(several)" for r in picks).most_common(12):
        print(f"  {v:5d}  {k}")
    for k, v in Counter(r["track.license"] for r in picks).most_common(8):
        print(f"  {v:5d}  {k}")
    if a.dry_run:
        return

    def one(r):
        path = f"{a.out}/mp3/{r['id']:06d}.mp3"
        if not os.path.exists(path):
            fetch(url, have[name(r["id"])], path)
        return r, path

    done, t0 = [], time.time()
    with ThreadPoolExecutor(8) as pool:
        for i, f in enumerate([pool.submit(one, r) for r in picks]):
            try:
                done.append(f.result())
            except OSError as e:
                print(f"skip: {e}", flush=True)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(picks)} {time.time() - t0:.0f} s in", flush=True)
    clean = lambda s: " ".join(s.split())
    with open(f"{a.out}/tracks.tsv", "w") as f:
        for r, path in done:
            f.write(f"{r['id']}\t{clean(r['artist.name'])}\t{clean(r['track.title'])}\t{path}\t{r['track.license']}\n")
    print(f"{len(done)} tracks in {a.out}/tracks.tsv", flush=True)


if __name__ == "__main__":
    main()
