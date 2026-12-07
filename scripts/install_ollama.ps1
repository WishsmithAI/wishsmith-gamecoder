# Register a local Wishsmith-GameCoder GGUF checkpoint into Ollama (Windows PowerShell).
# Supports both single-file GGUFs and multi-part `.part00/.part01` GitHub Release chunks.
# Usage:
#   .\scripts\install_ollama.ps1 -Size 4b-v05 -GgufPath .\wishsmith-gamecoder-4b-v0.5-Q3_K_M.gguf
#   .\scripts\install_ollama.ps1 -Size 2b-v1.1 -GgufPath .\wishsmith-qwen35-2b-v1.1-Q4_K_M.gguf
#   .\scripts\install_ollama.ps1 -Size 7b-v05 -GgufPath .\wishsmith-gamecoder-7b-v0.5-Q4_K_M.gguf
param(
  [ValidateSet("2b-v1.1", "2b-v1.1-q3", "4b", "4b-v04", "4b-v05", "7b", "7b-v05", "14b", "14b-v05")]
  [string]$Size = "4b-v05",
  [string]$GgufPath = ""
)

$ErrorActionPreference = "Stop"
if (-not $GgufPath) { $GgufPath = ".\wishsmith-gamecoder-$Size-Q4_K_M.gguf" }
if (-not (Test-Path $GgufPath) -and (Test-Path "$GgufPath.part00")) {
  Write-Host "Reassembling multi-part GGUF from $GgufPath.part*..."
  $outStream = [System.IO.File]::Create((Join-Path (Get-Location) $GgufPath))
  try {
    Get-ChildItem "$GgufPath.part*" | Sort-Object Name | ForEach-Object {
      $inStream = [System.IO.File]::OpenRead($_.FullName)
      try { $inStream.CopyTo($outStream) } finally { $inStream.Dispose() }
    }
  } finally { $outStream.Dispose() }
}
if (-not (Test-Path $GgufPath)) {
  Write-Error "GGUF file not found at '$GgufPath'. Download or build it first (see README.md)."
  exit 1
}

$full = (Resolve-Path $GgufPath).Path
$workDir = Split-Path -Parent $full
$ggufBase = Split-Path -Leaf $full
$tag = "wishsmith-gamecoder:$Size"
$tmpMf = Join-Path $workDir ".Modelfile.wishsmith.$Size"

if ($Size -like "2b*") {
@"
FROM ./$ggufBase
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER temperature 0.2
PARAMETER top_k 20
PARAMETER top_p 0.95
PARAMETER num_ctx 8192
"@ | Set-Content -Path $tmpMf -Encoding utf8
} else {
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
}

Push-Location $workDir
try {
  Write-Host "Registering Ollama model '$tag' from '$full'..."
  ollama create $tag -f (Split-Path -Leaf $tmpMf)
} finally {
  Pop-Location
  Remove-Item -Force -ErrorAction SilentlyContinue $tmpMf
}
Write-Host "Done! Try: ollama run $tag"
