#!/usr/bin/env bash
# The models' weights `zig build bundle` builds in, from where their authors
# publish them, into ~/.cache/seyir (or $1): about 270 MB. CLAP's audio half
# comes from seyir's weights-1 release, as scripts/clap-audio.py cuts it from
# LAION's 2.35 GB checkpoint; failing that, from LAION's, cut here with uv.
# Licences: THIRD_PARTY_NOTICES.md. `--check` only asks each server the file is
# there. `--onnx` (Linux) then gets Microsoft's ONNX Runtime and makes the
# graphs it runs from these weights (docs/porting.md), with uv and git; torch
# is ~1 GB.
set -euo pipefail

check=0 onnx=0
[ "${1:-}" = "--check" ] && { check=1; shift; }
[ "${1:-}" = "--onnx" ] && { onnx=1; shift; }
dir="${1:-$HOME/.cache/seyir}"

hf=https://huggingface.co
clap_url=https://github.com/kannonski/seyir/releases/download/weights-1/clap-audio.safetensors
clap_sum=477b3383e973053294a4c56f457c4de0aeb881bf99c356ea6f098c29ae2d4e0f
laion=$hf/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt
files=(
  "scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scformer_fp16_musdb_moises_sdr_9.3759.ckpt"
  "beat_this-final0.ckpt https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
)
[ $check = 1 ] && files+=("clap/audio.safetensors $clap_url" "clap/checkpoint.pt $laion")
for f in harmonix-fold0-0vra4ys2 harmonix-fold1-3ozjhtsj harmonix-fold2-gmgo0nsy harmonix-fold3-i92b7m8p \
         harmonix-fold4-1bql5qo0 harmonix-fold5-x4z5zeef harmonix-fold6-x7t226rq harmonix-fold7-qwwskhg6 \
         raveform-fold3-mrkbf2f8 all-fold0-40pa2vpn; do
  files+=("allin1/$f.pth $hf/taejunkim/allinone/resolve/main/$f.pth")
done

failed=0
progress=--progress-bar
[ -t 2 ] || progress=-sS
for entry in "${files[@]}"; do
  name="${entry%% *}" url="${entry#* }"
  if [ $check = 1 ]; then
    code=$(curl -sIL -o /dev/null -w '%{http_code}' "$url")
    [ "$code" = 200 ] && echo "ok   $name" || { echo "$code  $name  $url"; failed=1; }
  elif [ -s "$dir/$name" ]; then
    echo "have $name"
  else
    mkdir -p "$(dirname "$dir/$name")"
    echo "get  $name"
    curl -fL $progress -o "$dir/$name.part" "$url" && mv "$dir/$name.part" "$dir/$name" || { echo "failed $name  $url" >&2; failed=1; }
  fi
done
sha256() { { sha256sum "$1" 2>/dev/null || shasum -a 256 "$1"; } | cut -d' ' -f1; }
clap() {
  local out="$dir/clap/audio.safetensors"
  [ -s "$out" ] && { echo "have clap/audio.safetensors"; return; }
  mkdir -p "$dir/clap"
  echo "get  clap/audio.safetensors"
  if curl -fL $progress -o "$out.part" "$clap_url" && [ "$(sha256 "$out.part")" = "$clap_sum" ]; then
    mv "$out.part" "$out"
    return
  fi
  rm -f "$out.part"
  echo "     not there: LAION's checkpoint instead (2.35 GB), cut with uv" >&2
  command -v uv >/dev/null || { echo "failed clap/audio.safetensors: needs uv" >&2; return 1; }
  curl -fL $progress -o "$dir/clap/checkpoint.pt" "$laion" &&
    uv run -q "$(cd "$(dirname "$0")" && pwd)/clap-audio.py" "$dir/clap/checkpoint.pt" "$out" &&
    rm "$dir/clap/checkpoint.pt"
}
[ $check = 1 ] || clap || failed=1
[ $failed = 0 ] && [ $onnx = 1 ] || exit $failed

ort=1.32.0
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) pkg=linux-x64 sum=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;;
  Linux-aarch64) pkg=linux-aarch64 sum=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
  *) echo "--onnx: Linux x86-64 or arm64 only (macOS runs MLX)" >&2; exit 1 ;;
esac
if [ -s "$dir/onnxruntime/libonnxruntime.so" ]; then
  echo "have onnxruntime"
else
  echo "get  onnxruntime $ort"
  tgz="$dir/onnxruntime-$ort.tgz"
  curl -fL $progress -o "$tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$ort/onnxruntime-$pkg-$ort.tgz"
  echo "$sum  $tgz" | sha256sum -c - >/dev/null
  mkdir -p "$dir/onnxruntime"
  tar -xzf "$tgz" -C "$dir/onnxruntime" --strip-components 2 \
    "onnxruntime-$pkg-$ort/lib/libonnxruntime.so.$ort" "onnxruntime-$pkg-$ort/lib/libonnxruntime_providers_shared.so"
  mv "$dir/onnxruntime/libonnxruntime.so.$ort" "$dir/onnxruntime/libonnxruntime.so"
  rm "$tgz"
fi

command -v uv >/dev/null && command -v git >/dev/null || { echo "--onnx: the graphs need uv and git" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)/onnx"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
py() { uv run -q --no-project --python 3.12 --with torch --with onnx --with onnxruntime --with numpy "$@"; }

[ -s "$dir/beat_this-final0.onnx" ] && echo "have beat_this-final0.onnx" || {
  echo "make beat_this-final0.onnx"
  py --with "beat_this @ git+https://github.com/CPJKU/beat_this@b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c" \
    python "$here/beatthis.py" "$dir/beat_this-final0.ckpt" "$dir/beat_this-final0.onnx"
}
[ -s "$dir/allin1/all-fold0-40pa2vpn.onnx" ] && echo "have allin1/*.onnx" || {
  echo "make allin1/*.onnx"
  py python "$here/allin1.py" "$dir/allin1"
}
[ -s "$dir/scnet_roformer.onnx" ] && echo "have scnet_roformer.onnx" || {
  echo "make scnet_roformer.onnx"
  git clone -q https://github.com/ZFTurbo/Music-Source-Separation-Training "$work/msst"
  git -C "$work/msst" checkout -q 0c0ab10
  py --with einops python "$here/scnet.py" "$dir/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt" "$work/msst" "$dir/scnet_roformer.onnx"
}
