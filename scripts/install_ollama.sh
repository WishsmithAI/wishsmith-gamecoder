#!/usr/bin/env bash
set -euo pipefail

# Register a local Wishsmith-GameCoder GGUF checkpoint into Ollama.
# Usage:
#   ./scripts/install_ollama.sh 4b-v04 /path/to/wishsmith-gamecoder-4b-v0.4-Q4_K_M.gguf
#   ./scripts/install_ollama.sh 7b     /path/to/wishsmith-gamecoder-7b-Q4_K_M.gguf
#   ./scripts/install_ollama.sh 14b    /path/to/wishsmith-gamecoder-14b-Q4_K_M.gguf

SIZE="${1:-7b}"
GGUF_PATH="${2:-./wishsmith-gamecoder-${SIZE}-Q4_K_M.gguf}"
TAG="wishsmith-gamecoder:${SIZE}"

if [[ ! -f "$GGUF_PATH" ]]; then
  echo "Error: GGUF file not found at '$GGUF_PATH'" >&2
  echo "Download or build the GGUF checkpoint first (see README.md)." >&2
  exit 1
fi

WORK_DIR="$(cd "$(dirname "$GGUF_PATH")" && pwd)"
GGUF_BASE="$(basename "$GGUF_PATH")"
TMP_MODELFILE="${WORK_DIR}/.Modelfile.wishsmith.${SIZE}"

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

echo "Registering Ollama model '${TAG}' from '${WORK_DIR}/${GGUF_BASE}'..."
(cd "$WORK_DIR" && ollama create "$TAG" -f "$(basename "$TMP_MODELFILE")")
rm -f "$TMP_MODELFILE"
echo "Done! Try: ollama run ${TAG}"
