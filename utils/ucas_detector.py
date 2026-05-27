"""
将本项目 ``AIGCDetector`` 封装为官方 ``prediction.py`` 可用的调用接口。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Union

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DEFAULT_MAX_LENGTH
from src.model import AIGCDetector

DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "run6-e2-best"


class Run1Detector:
    """
    兼容 HuggingFace ``pipeline`` 返回格式，并支持批量推理。

    ``__call__(text)`` 返回 ``[{"label": "human"|"ai", "score": float}, ...]``。
    """

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_CHECKPOINT,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_length = max_length
        self.batch_size = batch_size
        self.detector = AIGCDetector.load_model(self.model_path, device=device)
        self.device = self.detector.device
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            str(self.model_path)
            if (self.model_path / "tokenizer_config.json").exists()
            else "distilroberta-base"
        )

    def human_probability(self, text: str) -> float:
        """单条文本的人类撰写概率。"""
        text = (text or "").strip()
        if not text:
            return 0.5
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        _, probs = self.detector.predict(
            encoded["input_ids"],
            encoded["attention_mask"],
            return_probs=True,
        )
        return float(probs[0, 0].item())

    def human_probabilities_batch(self, texts: List[str]) -> List[float]:
        """批量计算 P(human)，保持与输入相同顺序。"""
        cleaned = [(t or "").strip() for t in texts]
        scores: List[float] = []
        for start in range(0, len(cleaned), self.batch_size):
            chunk = cleaned[start : start + self.batch_size]
            if not chunk:
                continue
            encoded = self.tokenizer(
                chunk,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                _, probs = self.detector.predict(
                    encoded["input_ids"],
                    encoded["attention_mask"],
                    return_probs=True,
                )
            for i in range(len(chunk)):
                if not chunk[i]:
                    scores.append(0.5)
                else:
                    scores.append(float(probs[i, 0].item()))
        return scores

    def __call__(self, text: str) -> List[dict]:
        """pipeline 风格单条推理。"""
        prob_human = self.human_probability(text)
        prob_ai = 1.0 - prob_human
        if prob_human >= prob_ai:
            return [{"label": "human", "score": prob_human}]
        return [{"label": "ai", "score": prob_ai}]


def load_run1_detector(
    model_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
) -> Run1Detector:
    """加载 Run1 最佳 checkpoint。"""
    path = Path(model_path) if model_path else DEFAULT_CHECKPOINT
    if not path.exists():
        raise FileNotFoundError(
            f"未找到模型目录: {path}\n"
            "请确认 checkpoints/run6-e2-best/ 存在，或通过 --model-path 指定。"
        )
    return Run1Detector(model_path=path, batch_size=batch_size)
