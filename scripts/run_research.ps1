# Runs the core research workflow (research/README.md steps 1-5).
# Usage: .\scripts\run_research.ps1 [-Gpux .\build\rtx40\Release\gpux.exe] [-Repeats 5]
param([string]$Gpux = "gpux", [int]$Repeats = 5)
$ErrorActionPreference = "Stop"
$Out = "research\results\" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force -Path $Out | Out-Null
& $Gpux research env | Out-File -Encoding utf8 "$Out\environment.json"
& $Gpux doctor;            if ($LASTEXITCODE -ne 0) { throw "gpux doctor failed" }
& $Gpux research validate; if ($LASTEXITCODE -ne 0) { throw "validation failed" }
& $Gpux research run --all --repeats $Repeats --out "$Out\main"
& $Gpux research ablation --all --repeats $Repeats --out "$Out\ablation"
& $Gpux compare --all --reference --format csv | Out-File -Encoding utf8 "$Out\compare.csv"
Write-Host "Results written to $Out"
