"""
UCAS AI_Text Detection 提交脚本（接口与官方仓库一致）。

用法示例::

    python prediction.py ^
        --your-team-name TeamName ^
        --data-path D:/UCAS_AISAD_TEXT/test1/test.csv ^
        --model-type run1 ^
        --result-path results/

可选::

    --model-path checkpoints/run1-best
    --batch-size 32
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils.model_utils import adjust_prediction_score
from utils.ucas_detector import load_run1_detector

PROJECT_ROOT = Path(__file__).resolve().parent


def get_opts() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UCAS AISAD 文本检测提交预测")
    parser.add_argument(
        "--your-team-name",
        type=str,
        required=True,
        help="队伍名称，输出文件名为 <队名>.xlsx",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="待预测 CSV 路径（含 prompt, text 列）",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["run1", "distilroberta-run1"],
        default="run1",
        help="检测模型类型（当前均为 Run1 DistilRoBERTa）",
    )
    parser.add_argument(
        "--result-path",
        type=str,
        required=True,
        help="xlsx 结果保存目录",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="本地 checkpoint 目录，默认 checkpoints/run6-e2-best",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="批量推理 batch 大小",
    )
    parser.add_argument(
        "--use-single-loop",
        action="store_true",
        help="逐条 pipeline 推理（慢，仅调试用）",
    )
    return parser.parse_args()


def get_dataset(data_path: str) -> pd.DataFrame:
    print(f"Loading dataset from {data_path}...")
    data = pd.read_csv(data_path)
    if "text" not in data.columns:
        raise ValueError(f"CSV 缺少 text 列，当前列: {list(data.columns)}")
    if "prompt" not in data.columns:
        data["prompt"] = ""
    dataset = data[["prompt", "text"]].copy()
    dataset["text"] = dataset["text"].fillna("").astype(str)
    dataset["prompt"] = dataset["prompt"].fillna("").astype(str)
    print(f"Prepared dataset with {len(dataset)} samples")
    return dataset


def get_model(opts: argparse.Namespace):
    print(f"Loading {opts.model_type} detector model...")
    if opts.model_type not in ("run1", "distilroberta-run1"):
        raise ValueError(f"不支持的 model-type: {opts.model_type}")
    model = load_run1_detector(
        model_path=opts.model_path,
        batch_size=opts.batch_size,
    )
    print(f"Model loaded from {opts.model_path or 'checkpoints/run1-best'}")
    return model


def run_prediction(model, dataset: pd.DataFrame, model_type: str, use_single_loop: bool):
    print("Starting prediction process...")
    prompts = dataset["prompt"].tolist()
    texts = dataset["text"].tolist()
    text_predictions = []

    start_time = pd.Timestamp.now()

    if use_single_loop:
        print("Processing texts (single-loop)...")
        for text in tqdm(texts, desc="Text predictions"):
            try:
                prediction = model(text)
                pred_label = prediction[0]["label"]
                pred_score = prediction[0]["score"]
                final_score = adjust_prediction_score(pred_label, pred_score, model_type)
                text_predictions.append(final_score)
            except Exception as e:
                print(f"Error processing text: {str(e)[:100]}...")
                text_predictions.append(None)
    else:
        print("Processing texts (batched)...")
        try:
            text_predictions = model.human_probabilities_batch(texts)
        except Exception as e:
            print(f"Batch inference failed ({e}), falling back to single-loop.")
            text_predictions = []
            for text in tqdm(texts, desc="Text predictions"):
                try:
                    text_predictions.append(model.human_probability(text))
                except Exception as ex:
                    print(f"Error: {str(ex)[:100]}...")
                    text_predictions.append(None)

    end_time = pd.Timestamp.now()
    processing_time = (end_time - start_time).total_seconds()

    results = {
        "predictions_data": {
            "prompt": prompts,
            "text_prediction": text_predictions,
        },
        "time": processing_time,
    }
    print(f"Predictions completed in {processing_time:.2f} seconds")
    return results


def save_results(opts: argparse.Namespace, results: dict) -> str:
    os.makedirs(opts.result_path, exist_ok=True)
    out_file = os.path.join(opts.result_path, opts.your_team_name + ".xlsx")
    writer = pd.ExcelWriter(out_file, engine="openpyxl")

    prediction_frame = pd.DataFrame(data=results["predictions_data"])
    prediction_frame = prediction_frame.dropna()

    time_frame = pd.DataFrame(
        data={
            "Data Volume": [len(prediction_frame)],
            "Time": [results["time"]],
        }
    )

    prediction_frame.to_excel(writer, sheet_name="predictions", index=False)
    time_frame.to_excel(writer, sheet_name="time", index=False)
    writer.close()
    print(f"Results saved to {out_file}")
    return out_file


if __name__ == "__main__":
    opts = get_opts()
    dataset = get_dataset(opts.data_path)
    model = get_model(opts)
    results = run_prediction(
        model,
        dataset,
        opts.model_type,
        use_single_loop=opts.use_single_loop,
    )
    save_results(opts, results)
