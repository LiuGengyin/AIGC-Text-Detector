"""
UCAS AI_Text Detection 官方评估脚本（与课程仓库一致）。

用法::

    python evaluate.py ^
        --submit-path results/ ^
        --gt-name UCAS_AISAD_TEXT-val_label

说明:
    - ``--submit-path`` 目录内需包含各队 ``<队名>.xlsx`` 与 ``<gt-name>.csv``
    - 真值 CSV 仅含 ``label`` 列：0=machine_text，1=human_text
    - 预测 xlsx 的 ``text_prediction`` 为 P(human)，越高越像人类文本
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def eval_func(gt_name: str = "ground_truth", path: str = "") -> dict:
    """
    评估 submit-path 下各队伍 xlsx，生成指标字典。

    Args:
        gt_name: 真值文件名（不含扩展名）
        path: 含提交 xlsx 与真值 csv 的目录

    Returns:
        队名 -> 指标字典
    """
    ret = {}
    teams = os.listdir(path)

    gt_csv = gt_name + ".csv"
    if gt_csv in teams:
        teams.remove(gt_csv)
    if "LeaderBoard.xlsx" in teams:
        teams.remove("LeaderBoard.xlsx")

    gts = pd.read_csv(os.path.join(path, gt_csv))
    print(f"Found {len(teams)} team/method submissions to evaluate")

    for team in teams:
        try:
            data = pd.read_excel(
                os.path.join(path, team),
                sheet_name="predictions",
                engine="openpyxl",
            )
            predictions = data["text_prediction"].values
            ground_truth = gts["label"].values

            binary_pred = (predictions >= 0.5).astype(int)
            auc = roc_auc_score(ground_truth, predictions)
            f1 = f1_score(ground_truth, binary_pred)
            precision = precision_score(ground_truth, binary_pred)
            recall = recall_score(ground_truth, binary_pred)
            tn, fp, fn, tp = confusion_matrix(ground_truth, binary_pred).ravel()
            accuracy = accuracy_score(ground_truth, binary_pred)

            time_data = pd.read_excel(
                os.path.join(path, team),
                sheet_name="time",
                engine="openpyxl",
            )
            mean_time = time_data["Time"][0] / time_data["Data Volume"][0]

            ret[team.split(".")[0]] = {
                "auc": auc,
                "accuracy": accuracy,
                "f1": f1,
                "fn": fn,
                "fp": fp,
                "precision": precision,
                "recall": recall,
                "mean_time": mean_time,
            }
            print(
                f"Evaluated {team}: AUC={auc:.4f}, F1={f1:.4f}, "
                f"Prec={precision:.4f}, Rec={recall:.4f}"
            )
        except Exception as e:
            print(f"Error processing {team}: {e}")
            continue

    return ret


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "--submit-path",
        type=str,
        default="results",
        help="提交结果目录（含 xlsx 与真值 csv）",
    )
    arg.add_argument(
        "--gt-name",
        type=str,
        default="UCAS_AISAD_TEXT-val_label",
        help="真值文件名（不含扩展名）",
    )
    opts = arg.parse_args()

    results = eval_func(gt_name=opts.gt_name, path=opts.submit_path)

    writer = pd.ExcelWriter(
        os.path.join(opts.submit_path, "LeaderBoard.xlsx"),
        engine="openpyxl",
    )

    leaderboard_data = {
        "Team/Method": list(results.keys()),
        "AUC": [res["auc"] for res in results.values()],
        "Acc": [res["accuracy"] for res in results.values()],
        "F1": [res["f1"] for res in results.values()],
        "Avg Time (s)": [res["mean_time"] for res in results.values()],
    }

    leaderboard_df = pd.DataFrame(data=leaderboard_data)
    leaderboard_df["Weighted Score"] = (
        0.6 * leaderboard_df["AUC"]
        + 0.3 * leaderboard_df["Acc"]
        + 0.1 * leaderboard_df["F1"] / 100
    )
    leaderboard_df = leaderboard_df.sort_values(by="Weighted Score", ascending=False)
    leaderboard_df.to_excel(writer, index=False)
    writer.close()

    print(
        f"Leaderboard saved to "
        f"{os.path.join(opts.submit_path, 'LeaderBoard.xlsx')}"
    )
