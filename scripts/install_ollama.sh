#!/usr/bin/env bash
set -euo pipefail

# Register a local Wishsmith-GameCoder GGUF checkpoint into Ollama.
# Supports both single-file GGUFs and multi-part `.part00/.part01` GitHub Release chunks.
# Usage:
#   ./scripts/install_ollama.sh 4b-v05 ./wishsmith-gamecoder-4b-v0.5-Q3_K_M.gguf
#   ./scripts/install_ollama.sh 2b-v1.1 ./wishsmith-qwen35-2b-v1.1-Q4_K_M.gguf
#   ./scripts/install_ollama.sh 7b-v05 ./wishsmith-gamecoder-7b-v0.5-Q4_K_M.gguf

SIZE="${1:-4b-v05}"
GGUF_PATH="${2:-./wishsmith-gamecoder-${SIZE}-Q4_K_M.gguf}"
TAG="wishsmith-gamecoder:${SIZE}"

if [[ ! -f "$GGUF_PATH" && -f "${GGUF_PATH}.part00" ]]; then
  echo "Reassembling multi-part GGUF from ${GGUF_PATH}.part*..."
  cat "${GGUF_PATH}".part* > "$GGUF_PATH"
fi

if [[ ! -f "$GGUF_PATH" ]]; then
  echo "Error: GGUF file not found at '$GGUF_PATH'" >&2
  echo "Download or build the GGUF checkpoint first (see README.md)." >&2
  exit 1
fi

WORK_DIR="$(cd "$(dirname "$GGUF_PATH")" && pwd)"
GGUF_BASE="$(basename "$GGUF_PATH")"
TMP_MODELFILE="${WORK_DIR}/.Modelfile.wishsmith.${SIZE}"

if [[ "$SIZE" == 2b* ]]; then
  cat > "$TMP_MODELFILE" <<EOF
FROM ./${GGUF_BASE}
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0.2
PARAMETER top_k 20
PARAMETER top_p 0.95
PARAMETER num_ctx 8192
EOF
else
  cat > "$TMP_MODELFILE" <<EOF
FROM ./${GGUF_BASE}
TEMPLATE """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{- end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.2
PARAMETER num_ctx 8192
EOF
fi

echo "Registering Ollama model '${TAG}' from '${WORK_DIR}/${GGUF_BASE}'..."
(cd "$WORK_DIR" && ollama create "$TAG" -f "$(basename "$TMP_MODELFILE")")
rm -f "$TMP_MODELFILE"
echo "Done! Try: ollama run ${TAG}"
