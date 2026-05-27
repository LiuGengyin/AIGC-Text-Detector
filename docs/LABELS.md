# 标签与提交分数约定

## UCAS 官方（验证 / 测试 / 真值）

| 值 | 含义 |
|----|------|
| `0` | machine_text（机器生成） |
| `1` | human_text（人类撰写） |

提交列 **`text_prediction`**：人类撰写的**概率**，越大越像人类。

## 本项目训练数据（`prepare_data.py` / JSONL）

| 值 | 含义 |
|----|------|
| `0` | 人类 |
| `1` | AI |

## 模型输出 → UCAS 提交

`AIGCDetector` 的 `id2label` 为 `0=human`, `1=ai`，softmax 第 0 维即为 **P(human)**，直接写入 `text_prediction`，**不要**对分数做 `1-x` 翻转。

`utils/model_utils.adjust_prediction_score` 仅在 pipeline 返回 `label=ai` 时将置信度转为 P(human)（`1 - score`）。

## 自检

在验证集上应满足：

- `mean(text_prediction | label=1)` **大于** `mean(text_prediction | label=0)`
- `roc_auc_score(label, text_prediction)` **大于** `roc_auc_score(label, 1 - text_prediction)`
