# UCAS 评估与提交结果（Run6-E2）

使用模型：`checkpoints/run6-e2-best/`（等价于 `outputs/run6_xlmr_e2/best/`）

| 集合 | 文件 | 说明 |
|------|------|------|
| 验证集预测 | `ucas_run6_e2/AIGC-Run6-E2.xlsx` | 12,000 条，`text_prediction` = P(human) |
| 验证集评估 | `ucas_run6_e2/LeaderBoard.xlsx` | 官方 `evaluate.py` 生成 |
| Test1 提交 | `ucas_run6_e2/test1/AIGC-Run6-E2.xlsx` | 24,000 条，无标签 |

## 验证集指标（队名 AIGC-Run6-E2）

| 指标 | 值 |
|------|-----|
| **AUC** | **0.8662** |
| F1 | 0.8209 |
| Precision | 0.7984 |
| Recall | 0.8447 |

复现评估（真值 CSV 需放在同目录）：

```powershell
python evaluate.py --submit-path results/ucas_run6_e2/ --gt-name UCAS_AISAD_TEXT-val_label
```

复现预测：

```powershell
python prediction.py --your-team-name AIGC-Run6-E2 --data-path UCAS_AISAD_TEXT-val.csv --model-path checkpoints/run6-e2-best --result-path results/ucas_run6_e2/ --batch-size 16
```
