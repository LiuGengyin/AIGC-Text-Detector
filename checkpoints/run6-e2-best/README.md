# Run6-E2 发布权重（推荐）

UCAS 课程提交与本地推理请使用本目录。

| 项目 | 值 |
|------|-----|
| 骨干 | [xlm-roberta-base](https://huggingface.co/xlm-roberta-base) |
| 训练数据 | `data/processed/run6_ml`（英文五源 + 俄/中/阿多语言补充，**不含 M4/HC3**） |
| 训练阶段 | Epoch1：`outputs/run6_xlmr/best` → Epoch2 微调 → 本目录 |
| 自建验证 F1 | **0.9302**（`run6_ml/val.jsonl`） |
| UCAS 验证 AUC | **0.8662**（M4/HC3 域，见 `results/ucas_run6_e2/`） |

文件：`config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、`eval_metrics.txt`。

Git 推送大文件请使用 **Git LFS**（见根目录 `.gitattributes`）。
