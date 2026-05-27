# 克隆后冒烟检查：依赖、权重、run6_ml、UCAS val
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

$checks = @(
    @{ Name = "checkpoint"; Path = "checkpoints/run6-e2-best/model.safetensors" },
    @{ Name = "train.jsonl"; Path = "data/processed/run6_ml/train.jsonl" },
    @{ Name = "val.jsonl"; Path = "data/processed/run6_ml/val.jsonl" },
    @{ Name = "ucas_val"; Path = "data/ucas/UCAS_AISAD_TEXT-val.csv" },
    @{ Name = "ucas_label"; Path = "data/ucas/UCAS_AISAD_TEXT-val_label.csv" }
)

$ok = $true
foreach ($c in $checks) {
    if (Test-Path $c.Path) { Write-Host "[OK] $($c.Name)" }
    else { Write-Host "[MISSING] $($c.Name) -> $($c.Path)"; $ok = $false }
}

& $Py -c "import torch, transformers, pandas, openpyxl; print('imports OK')"
if ($LASTEXITCODE -ne 0) { $ok = $false }

if ($ok) {
    Write-Host "`nRelease bundle looks complete. Try: .\scripts\run_ucas_pipeline.ps1"
} else {
    Write-Host "`nSome items missing. See README.md."
    exit 1
}
