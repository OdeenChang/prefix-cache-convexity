#!/usr/bin/env bash
set -euo pipefail
mkdir -p data

echo "[1/4] Downloading Mooncake conversation_trace.jsonl (3.0 MB)..."
curl -fL -o data/conversation_trace.jsonl \
  "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl"

echo "[2/4] Downloading Mooncake toolagent_trace.jsonl (4.4 MB)..."
curl -fL -o data/toolagent_trace.jsonl \
  "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl"

echo "[3/4] Downloading Harvard 2026_prefixcache freeinference.lcp.zst (73 MB)..."
curl -fL -o data/freeinference.lcp.zst \
  "https://huggingface.co/datasets/harvardMadsys/2026_prefixcache/resolve/main/freeinference.lcp.zst"

echo "[4/4] Downloading Harvard 2026_prefixcache chutes.lcp.zst (222 MB)..."
curl -fL -o data/chutes.lcp.zst \
  "https://huggingface.co/datasets/harvardMadsys/2026_prefixcache/resolve/main/chutes.lcp.zst"

echo "All 4 production traces downloaded into ./data/"
ls -lh data/
