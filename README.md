# AIGC-Text-Detector

基于 **XLM-RoBERTa** 的多语言文本二分类器，判断文本为人类撰写或 AI 生成。面向 [UCAS AI_Text Detection](https://github.com/UCASAISecAdv/TextGenAdvTrack-2025Spring/tree/main/AI_Text%20Detection) 课程提交（`prediction.py` / `evaluate.py`），训练数据**不含 M4/HC3**。

**推荐权重**：[`checkpoints/run6-e2-best/`](checkpoints/run6-e2-best/)（自建验证 F1 **0.930**；UCAS 验证 AUC **0.866**）

### 标签约定

| 场景 | 0 | 1 | 提交字段 |
|------|---|---|----------|
| **本项目训练** | 人类 | AI | — |
| **UCAS 官方真值** | machine_text | human_text | `text_prediction` = **P(human)** |

详见 [docs/LABELS.md](docs/LABELS.md)。

---

## 特性

- 骨干：[xlm-roberta-base](https://huggingface.co/xlm-roberta-base)（多语言）
- 训练数据：英文五源（CHEAT、MGTBench、TuringBench、TweepFake、DeepfakeText）+ 俄/中/阿小规模补充
- 训练：FP16、梯度累积、验证 F1 早停、`training_progress.json` 实时进度
- UCAS：批量推理 → `<队名>.xlsx`；官方 AUC 评估脚本

---

## 项目结构

```
AIGC-Text-Detector/
├── checkpoints/run6-e2-best/    # 发布权重（Run6 Epoch2）
├── configs/
│   ├── train_config_run6_stage1.yaml   # XLM-R 初训 2 epoch
│   └── train_config_run6_e2.yaml       # Epoch2 微调（发布流程）
├── data/processed/run6_ml/      # 训练 JSONL（需自行生成）
├── results/ucas_run6_e2/        # UCAS 预测与 LeaderBoard
├── prediction.py / evaluate.py
├── utils/                       # UCAS 检测器封装
├── scripts/
│   ├── prepare_data.py          # 数据合并（禁止 M4/HC3）
│   ├── run_ucas_pipeline.ps1    # UCAS 一键脚本
│   └── watch_training.ps1       # 监视 training_progress.json
└── src/                         # 训练与模型
```

历史 Run1（DistilRoBERTa）权重仍可在 `checkpoints/run1-best/`（若已下载）。

---

## 运行环境

| 项目 | 要求 |
|------|------|
| **Python** | 3.10 / 3.11（推荐） |
| **GPU** | 训练建议 ≥8GB；Run6 在 GTX 4070 8GB 上约 35–40 分钟/epoch |
| **磁盘** | 数据缓存 2–5GB；XLM-R checkpoint 约 **1.1GB** |
| **UCAS 提交环境** | Python 3.8 + `requirements-aisad.txt`（见下） |

---

## 快速开始

本仓库**已捆绑** Run6 训练数据（`data/processed/run6_ml/`）、发布权重（`checkpoints/run6-e2-best/`）与 UCAS **验证集**（`data/ucas/`）。克隆后可直接推理与评估，无需重新训练。

```powershell
git lfs install
git clone https://github.com/LiuGengyin/AIGC-Text-Detector/ AIGC-Text-Detector
cd AIGC-Text-Detector
.\scripts\verify_release.ps1   # 检查权重与数据是否完整
```

### 1. 环境与依赖

```powershell
git clone <your-repo-url> AIGC-Text-Detector
cd AIGC-Text-Detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# GPU（CUDA 12.1 示例）
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### 2. 准备训练数据 `run6_ml`（可选，仓库已包含）

若 `data/processed/run6_ml/train.jsonl` 已存在，可跳过。需从零重建时：

```powershell
python scripts/prepare_data.py --dedup --output_dir data/processed
python scripts/prepare_data.py --reuse-jsonl-dir data/processed --datasets llmtrace coat_ru --include-multilingual --dedup --output_dir data/processed/run5_ml
python scripts/prepare_data.py --reuse-jsonl-dir data/processed/run5_ml --datasets anxforever_zh kfupm_ar --include-multilingual --dedup --output_dir data/processed/run6_ml
```

> `anxforever_zh` 会自动过滤 HC3 来源样本。

### 3. 训练（两阶段）

```powershell
# Stage1：XLM-R 初训（2 epoch）→ outputs/run6_xlmr/best
python -m src.train --config configs/train_config_run6_stage1.yaml

# Stage2：Epoch2 微调（1 epoch）→ outputs/run6_xlmr_e2/best
python -m src.train --config configs/train_config_run6_e2.yaml

# 监视进度（另开终端）
.\scripts\watch_training.ps1 outputs/run6_xlmr_e2
```

发布权重已置于 `checkpoints/run6-e2-best/`（与 `outputs/run6_xlmr_e2/best` 等价）。

### 4. 本地推理

```powershell
python scripts/inference.py --model_path checkpoints/run6-e2-best --text "待检测文本"
```

### 5. UCAS 预测与评估

验证集 CSV 已放在 `data/ucas/`。一键脚本（复现 LeaderBoard 指标）：

```powershell
pip install -r requirements.txt
.\scripts\run_ucas_pipeline.ps1 -TeamName "AIGC-Run6-E2"
```

Test1 需自行从课程渠道获取 `UCAS_AISAD_TEXT-test1.csv` 后：

```powershell
python prediction.py --your-team-name AIGC-Run6-E2 --data-path UCAS_AISAD_TEXT-test1.csv --model-path checkpoints/run6-e2-best --result-path results/ucas_run6_e2/test1/ --batch-size 16
```

或分步：

```powershell
python prediction.py --your-team-name AIGC-Run6-E2 --data-path UCAS_AISAD_TEXT-val.csv --model-path checkpoints/run6-e2-best --result-path results/ucas_run6_e2/ --batch-size 16

Copy-Item UCAS_AISAD_TEXT-val_label.csv results/ucas_run6_e2/
python evaluate.py --submit-path results/ucas_run6_e2/ --gt-name UCAS_AISAD_TEXT-val_label

python prediction.py --your-team-name AIGC-Run6-E2 --data-path UCAS_AISAD_TEXT-test1.csv --model-path checkpoints/run6-e2-best --result-path results/ucas_run6_e2/test1/ --batch-size 16
```

提交文件：`results/ucas_run6_e2/test1/AIGC-Run6-E2.xlsx`。

---

## Run6-E2 结果摘要

| 项目 | 值 |
|------|-----|
| 骨干 | xlm-roberta-base |
| 训练集 | `run6_ml` ≈ 101k 条（含 zh/ru/ar 补充） |
| 自建 val F1 | **0.9302** |
| UCAS val **AUC** | **0.8662**（F1 0.8209，域与训练集不同） |
| 权重 | `checkpoints/run6-e2-best/` |

详见 [results/README.md](results/README.md)。

---

## Git LFS

`model.safetensors`（约 1.1GB）请用 Git LFS：

```powershell
git lfs install
git lfs track "*.safetensors"
```

见 [.gitattributes](.gitattributes)。

---

## 许可证

代码见 [LICENSE](LICENSE)。模型与数据请遵守各上游许可（XLM-R、Hugging Face 数据集等）。
