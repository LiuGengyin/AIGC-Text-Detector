# UCAS 一键预测 + 验证集评估（Run6-E2）
# 用法: .\scripts\run_ucas_pipeline.ps1 -TeamName "你的队名"
# 课程 CSV 默认放在项目根目录

param(
    [string]$TeamName = "AIGC-Run6-E2",
    [string]$ModelPath = "checkpoints/run6-e2-best",
    [int]$BatchSize = 16,
    [string]$ValCsv = "data/ucas/UCAS_AISAD_TEXT-val.csv",
    [string]$TestCsv = "UCAS_AISAD_TEXT-test1.csv",
    [string]$ValLabel = "data/ucas/UCAS_AISAD_TEXT-val_label.csv",
    [string]$ResultRoot = "results/ucas_run6_e2"
)

$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

New-Item -ItemType Directory -Force -Path $ResultRoot, "$ResultRoot/test1" | Out-Null
Copy-Item $ValLabel "$ResultRoot\" -Force -ErrorAction SilentlyContinue

Write-Host "Model: $ModelPath"
Write-Host "== Val prediction =="
& $Py prediction.py --your-team-name $TeamName --data-path $ValCsv --model-type run1 --model-path $ModelPath --result-path "$ResultRoot/" --batch-size $BatchSize

Write-Host "== Val evaluation =="
& $Py evaluate.py --submit-path "$ResultRoot/" --gt-name ([System.IO.Path]::GetFileNameWithoutExtension($ValLabel))

Write-Host "== Test1 prediction =="
& $Py prediction.py --your-team-name $TeamName --data-path $TestCsv --model-type run1 --model-path $ModelPath --result-path "$ResultRoot/test1/" --batch-size $BatchSize

Write-Host "Done. Val: $ResultRoot\$TeamName.xlsx | Test1: $ResultRoot\test1\$TeamName.xlsx"
