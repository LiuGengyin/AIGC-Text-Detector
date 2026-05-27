# 数据说明

本仓库**不包含**处理后的 JSONL（体积大）。请按根目录 [README.md](../README.md) 生成 **`data/processed/run6_ml/`**。

## Run6 发布数据（`run6_ml`）

| 文件 | 约规模 | 说明 |
|------|--------|------|
| `run6_ml/train.jsonl` | 80,923 | 训练 |
| `run6_ml/val.jsonl` | 10,115 | 验证 |
| `run6_ml/test.jsonl` | 10,116 | 测试 |

语种粗统计（train）：英文为主；俄文 ~2,800；中文 ~1,600；阿拉伯文 ~640。

每行：

```json
{"text": "...", "label": 0}
```

- `0` = 人类，`1` = AI

## 生成流程（摘要）

1. `python scripts/prepare_data.py --dedup` → `data/processed/`（英文五源）
2. 追加 `llmtrace`、`coat_ru` → `run5_ml`
3. 追加 `anxforever_zh`（过滤 HC3）、`kfupm_ar` → **`run6_ml`**

详见 `private/项目详细说明.md`（本地，不提交 Git）。

## 禁止用于训练

- **M4**、**HC3**（课程要求；`anxforever_zh` 加载器会跳过 `hc3_*` 来源）
