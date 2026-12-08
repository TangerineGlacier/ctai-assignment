#!/usr/bin/env bash
# Download the four Mooncake (Kimi, FAST '25) traces into data/mooncake/ and verify them.
# Source: https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release (about 13 MB in all).
# Use these, not the Hugging Face re-upload: that one rounds timestamps and remaps hash ids.
# The checksums are of the files as downloaded on 2026-12-08; a mismatch means upstream changed.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=data/mooncake
mkdir -p "$DATA"
BASE=https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fetch() {  # fetch REMOTE_PATH SHA256
  local dest="$DATA/$(basename "$1")" want=$2
  if [[ ! -f "$dest" ]]; then
    echo "downloading $dest"
    curl -fL --retry 5 -o "$dest.part" "$BASE/$1"
    mv "$dest.part" "$dest"
  fi
  local got
  got=$(sha256 "$dest")
  if [[ "$got" != "$want" ]]; then
    echo "checksum mismatch for $dest: got $got, want $want (delete it and rerun)" >&2
    exit 1
  fi
  echo "ok $dest"
}

fetch traces/conversation_trace.jsonl b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df
fetch traces/toolagent_trace.jsonl    48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71
fetch traces/synthetic_trace.jsonl    bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131
fetch arxiv-trace/mooncake_trace.jsonl b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711
