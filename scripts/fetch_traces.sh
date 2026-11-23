#!/usr/bin/env bash
# Download the real traces into data/ (not committed; see .gitignore) and verify them (N2).
#   Bailian: four JSONL traces from GitHub LFS, checked against their LFS sha256.
#   Madsys:  two lcp traces from Hugging Face, checked against the dataset card's sha256.
#            Reading them (trace_io.read_lcp) needs the zstd CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data
mkdir -p "$DATA/bailian" "$DATA/madsys"

fetch() {  # fetch URL DEST SHA256
  local url=$1 dest=$2 want=$3
  if [[ ! -f "$dest" ]]; then
    echo "downloading $dest"
    # resume a partial download; give up on a stalled connection so the retry can take over
    curl -fL --retry 10 --retry-delay 5 -C - --speed-time 30 --speed-limit 10000 \
      -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  local got
  got=$(sha256sum "$dest" | cut -d' ' -f1)
  if [[ "$got" != "$want" ]]; then
    echo "checksum mismatch for $dest: got $got, want $want (delete it and rerun)" >&2
    exit 1
  fi
  echo "ok $dest"
}

BAILIAN=https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/raw/main
fetch "$BAILIAN/qwen_traceA_blksz_16.jsonl" "$DATA/bailian/qwen_traceA_blksz_16.jsonl" \
  07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17
fetch "$BAILIAN/qwen_traceB_blksz_16.jsonl" "$DATA/bailian/qwen_traceB_blksz_16.jsonl" \
  68e3f98e2d601d60d0abf4b89bc8a3654372abab7b1cde6373a13d0054379d59
fetch "$BAILIAN/qwen_thinking_blksz_16.jsonl" "$DATA/bailian/qwen_thinking_blksz_16.jsonl" \
  41ac36d9d1b54d084eeb6b05e9d142ba9d02f8bf79cfc9fff418d8ab7cdee906
fetch "$BAILIAN/qwen_coder_blksz_16.jsonl" "$DATA/bailian/qwen_coder_blksz_16.jsonl" \
  3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff

MADSYS=https://huggingface.co/datasets/harvardMadsys/2026_prefixcache/resolve/main
fetch "$MADSYS/freeinference.lcp.zst" "$DATA/madsys/freeinference.lcp.zst" \
  39f75bbba1ce912546517802719ef7742d0db7fa53dcbc66681bba090aa5d1f7
fetch "$MADSYS/chutes.lcp.zst" "$DATA/madsys/chutes.lcp.zst" \
  da57f89c74db817c121d24d3d6e4bc415eb7dd54aa72548c6971a991bd99970b
