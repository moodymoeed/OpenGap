param(
    [int]$NodePieceEpochs = 300,
    [switch]$RefreshSources
)

$ErrorActionPreference = "Stop"
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$cli = Join-Path $repoRoot ".venv\Scripts\opengap-kg.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing .venv. Follow thinh/TECHNICAL_README.md setup first."
}
$env:PYSTOW_HOME = Join-Path $repoRoot ".cache\pystow"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"

Push-Location $repoRoot
try {
    if ($RefreshSources) {
        & $cli download
        & $cli download-genes
    }
    & $cli build
    & $cli validate
    & $cli nodepiece --epochs $NodePieceEpochs --device auto
    & $cli ultra --device auto --batch-size 64
    & $cli report
    & $python -m pytest thinh\tests
}
finally {
    Pop-Location
}
