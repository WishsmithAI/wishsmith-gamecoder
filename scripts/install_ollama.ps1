# Register a local Wishsmith-GameCoder GGUF checkpoint into Ollama (Windows PowerShell).
# Usage:
#   .\scripts\install_ollama.ps1 -Size 3b-v03 -GgufPath .\wishsmith-gamecoder-3b-v0.3-Q4_K_M.gguf
#   .\scripts\install_ollama.ps1 -Size 7b     -GgufPath .\wishsmith-gamecoder-7b-Q4_K_M.gguf
param(
  [ValidateSet("3b", "3b-v03", "7b", "14b")]
  [string]$Size = "3b-v03",
  [string]$GgufPath = ""
)

$ErrorActionPreference = "Stop"
if (-not $GgufPath) { $GgufPath = ".\wishsmith-gamecoder-$Size-Q4_K_M.gguf" }
if (-not (Test-Path $GgufPath)) {
  Write-Error "GGUF file not found at '$GgufPath'. Download or build it first (see README.md)."
  exit 1
}

$full = (Resolve-Path $GgufPath).Path
$workDir = Split-Path -Parent $full
$ggufBase = Split-Path -Leaf $full
$tag = "wishsmith-gamecoder:$Size"
$tmpMf = Join-Path $workDir ".Modelfile.wishsmith.$Size"

@"
FROM ./$ggufBase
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
"@ | Set-Content -Path $tmpMf -Encoding utf8

Push-Location $workDir
try {
  Write-Host "Registering Ollama model '$tag' from '$full'..."
  ollama create $tag -f (Split-Path -Leaf $tmpMf)
} finally {
  Pop-Location
  Remove-Item -Force -ErrorAction SilentlyContinue $tmpMf
}
Write-Host "Done! Try: ollama run $tag"
