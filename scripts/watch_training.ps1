# 实时查看训练进度（读取 outputs/<run>/training_progress.json）
# 用法:
#   .\scripts\watch_training.ps1 outputs\run6_xlmr_e2
#   .\scripts\watch_training.ps1 outputs\run6_xlmr_e2\training_progress.json

param(
    [Parameter(Mandatory = $true)]
    [string]$Path
)

$ProgressFile = $Path
if (Test-Path $Path -PathType Container) {
    $ProgressFile = Join-Path $Path "training_progress.json"
}

if (-not (Test-Path $ProgressFile)) {
    Write-Host "等待进度文件: $ProgressFile"
}

Write-Host "监视: $ProgressFile (Ctrl+C 退出)`n"

while ($true) {
    if (Test-Path $ProgressFile) {
        try {
            $j = Get-Content $ProgressFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $pct = "{0:N1}" -f $j.progress_pct
            $loss = if ($null -ne $j.loss) { "{0:N4}" -f $j.loss } else { "-" }
            $f1 = if ($null -ne $j.best_f1) { "{0:N4}" -f $j.best_f1 } else { "-" }
            Clear-Host
            Write-Host "=== 训练进度 ==="
            Write-Host "更新: $($j.updated_at)"
            Write-Host "状态: $($j.status)  |  Epoch $($j.epoch)/$($j.num_epochs)"
            Write-Host "步数: $($j.micro_step) / $($j.micro_steps_total)  ($pct%)"
            Write-Host "global_step: $($j.global_step)  |  loss: $loss  |  best_f1: $f1"
            if ($j.message) { Write-Host "说明: $($j.message)" }
        } catch {
            Write-Host "读取中..."
        }
    } else {
        Write-Host "尚无进度文件，训练可能尚未启动..."
    }
    Start-Sleep -Seconds 3
}
