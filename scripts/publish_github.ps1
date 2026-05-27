# 将本仓库推送到你的 GitHub（需先登录：gh auth login）
# 用法:
#   .\scripts\publish_github.ps1 -RepoName AIGC-Text-Detector -Visibility public
#   .\scripts\publish_github.ps1 -RepoName AIGC-Text-Detector -Visibility private

param(
    [string]$RepoName = "AIGC-Text-Detector",
    [ValidateSet("public", "private")]
    [string]$Visibility = "public"
)

$gh = "${env:ProgramFiles}\GitHub CLI\gh.exe"
if (-not (Test-Path $gh)) { $gh = "gh" }

$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

& $gh auth status
if ($LASTEXITCODE -ne 0) {
    Write-Host "请先运行: gh auth login"
    exit 1
}

$git = "${env:ProgramFiles}\Git\cmd\git.exe"
& $git lfs install
& $git branch -M main 2>$null

$remote = & $git remote get-url origin 2>$null
if (-not $remote) {
    Write-Host "创建远程仓库并推送..."
    & $gh repo create $RepoName --$Visibility --source=. --remote=origin --push
} else {
    Write-Host "已有 remote: $remote"
    & $git push -u origin main
}

Write-Host "完成。请在 README 中将 <your-repo-url> 替换为:"
& $gh repo view --json url -q .url
