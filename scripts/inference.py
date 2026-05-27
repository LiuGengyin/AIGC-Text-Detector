"""
AIGC 文本检测推理脚本。

加载训练好的 ``AIGCDetector``，支持交互式单条预测或从 txt 文件批量预测。

用法（在项目根目录）::

    python scripts/inference.py --model_path checkpoints/run6-e2-best
    python scripts/inference.py --model_path checkpoints/run6-e2-best --text "待检测文本"
    python scripts/inference.py --model_path checkpoints/run6-e2-best --input_file texts.txt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# 保证从项目根目录可导入 src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DEFAULT_MAX_LENGTH
from src.model import AIGCDetector, DEFAULT_MODEL_NAME

LABEL_NAMES = {0: "人类生成", 1: "AI生成"}


@dataclass
class PredictionResult:
    """单条预测结果。"""

    text: str
    label_id: int
    label_name: str
    confidence: float
    prob_human: float
    prob_ai: float


def load_predictor(
    model_path: Path,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: Optional[str] = None,
) -> Tuple[AIGCDetector, PreTrainedTokenizerBase, torch.device]:
    """加载模型与分词器。"""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_path}")

    dev = torch.device(device) if device else None
    detector = AIGCDetector.load_model(model_path, device=dev)
    resolved_device = detector.device

    tokenizer_path = model_path
    if not (tokenizer_path / "tokenizer_config.json").exists():
        tokenizer_path = Path(DEFAULT_MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    return detector, tokenizer, resolved_device


def predict_one(
    text: str,
    model: AIGCDetector,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> PredictionResult:
    """对单条文本预测类别与置信度。"""
    text = text.strip()
    if not text:
        raise ValueError("输入文本为空")

    encoded = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    preds, probs = model.predict(
        input_ids,
        attention_mask,
        return_probs=True,
    )
    label_id = int(preds[0].item())
    prob_human = float(probs[0, 0].item())
    prob_ai = float(probs[0, 1].item())
    confidence = prob_ai if label_id == 1 else prob_human

    id2label = getattr(model.config, "id2label", None) or {}
    label_name = id2label.get(label_id, id2label.get(str(label_id), LABEL_NAMES[label_id]))

    return PredictionResult(
        text=text,
        label_id=label_id,
        label_name=str(label_name),
        confidence=confidence,
        prob_human=prob_human,
        prob_ai=prob_ai,
    )


def format_result(result: PredictionResult, verbose: bool = True) -> str:
    """格式化预测结果为可读字符串。"""
    lines = [
        f"判定: {result.label_name}",
        f"置信度: {result.confidence:.2%}",
    ]
    if verbose:
        lines.append(f"  P(人类): {result.prob_human:.2%}  P(AI): {result.prob_ai:.2%}")
    return "\n".join(lines)


def read_texts_from_file(path: Path) -> List[str]:
    """从 txt 读取文本，每行一条（跳过空行）。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在: {path}")
    texts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def run_batch(
    texts: List[str],
    model: AIGCDetector,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    output_path: Optional[Path] = None,
) -> List[PredictionResult]:
    """批量预测并可选写入结果文件。"""
    results: List[PredictionResult] = []
    out_lines: List[str] = []

    for idx, text in enumerate(texts, start=1):
        result = predict_one(text, model, tokenizer, max_length=max_length)
        results.append(result)
        header = f"[{idx}/{len(texts)}]"
        block = f"{header}\n文本: {result.text[:80]}{'...' if len(result.text) > 80 else ''}\n{format_result(result)}"
        print(block)
        print("-" * 40)
        out_lines.append(
            f"{result.label_name}\t{result.confidence:.4f}\t"
            f"{result.prob_human:.4f}\t{result.prob_ai:.4f}\t{result.text}"
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            f.write("label\tconfidence\tprob_human\tprob_ai\ttext\n")
            f.write("\n".join(out_lines) + "\n")
        print(f"批量结果已写入: {output_path.resolve()}")

    return results


def run_interactive(
    model: AIGCDetector,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> None:
    """交互式命令行：逐条输入文本并输出预测。"""
    print("AIGC 文本检测（交互模式）")
    print("输入待检测文本，回车得到结果；输入 quit / exit / q 退出。")
    print("-" * 40)

    while True:
        try:
            user_input = input("\n请输入文本> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("已退出。")
            break

        try:
            result = predict_one(user_input, model, tokenizer, max_length=max_length)
            print(format_result(result))
        except Exception as exc:
            print(f"预测失败: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIGC 文本检测推理")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path("outputs/run1/best"),
        help="训练保存的模型目录（含 config.json 与权重）",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="单条待检测文本（指定后非交互）",
    )
    parser.add_argument(
        "--input_file",
        type=Path,
        default=None,
        help="批量输入 txt，每行一条文本",
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default=None,
        help="批量预测结果输出路径（TSV）",
    )
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="推理设备，默认自动选择",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model_path
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    print(f"加载模型: {model_path}")
    model, tokenizer, device = load_predictor(
        model_path,
        max_length=args.max_length,
        device=args.device,
    )
    print(f"设备: {device}")

    if args.text is not None:
        result = predict_one(args.text, model, tokenizer, max_length=args.max_length)
        print(format_result(result))
        return

    if args.input_file is not None:
        input_path = args.input_file
        if not input_path.is_absolute():
            input_path = PROJECT_ROOT / input_path
        texts = read_texts_from_file(input_path)
        if not texts:
            print("输入文件中没有有效文本行。")
            return
        output_path = args.output_file
        if output_path is not None and not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        run_batch(texts, model, tokenizer, args.max_length, output_path=output_path)
        return

    run_interactive(model, tokenizer, args.max_length)


if __name__ == "__main__":
    main()
