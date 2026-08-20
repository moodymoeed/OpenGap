param(
    [string]$Destination = "..\..\.cache\ULTRA"
)

$ErrorActionPreference = "Stop"
$repository = "https://github.com/DeepGraphLearning/ULTRA.git"
$commit = "427966ad8ed60420eef034063d44f3153addff90"
$resolved = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Destination))

if (-not (Test-Path -LiteralPath $resolved)) {
    git clone $repository $resolved
}
git -C $resolved fetch origin $commit --depth 1
git -C $resolved checkout --detach $commit
Write-Host "ULTRA ready at $resolved ($commit)"
