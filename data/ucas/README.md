# UCAS 验证集（本仓库已捆绑）

本发布包包含 **验证集** 及真值，用于复现 `evaluate.py` 指标（**不含 test1**，test1 请从课程渠道获取后自行放置）。

| 文件 | 说明 |
|------|------|
| `UCAS_AISAD_TEXT-val.csv` | 12,000 条，`prompt` + `text` |
| `UCAS_AISAD_TEXT-val_label.csv` | 真值，`label`：0=machine，1=human |

一键评估：

```powershell
.\scripts\run_ucas_pipeline.ps1 -TeamName AIGC-Run6-E2
```

训练仍**禁止**使用 M4/HC3；上述文件仅用于评估。
