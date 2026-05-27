"""
模型定义模块。

基于 ``transformers.AutoModelForSequenceClassification`` 加载 ``distilroberta-base``，
进行二分类（0=人类，1=AI）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

DEFAULT_MODEL_NAME: str = "distilroberta-base"
DEFAULT_NUM_LABELS: int = 2
DEFAULT_ID2LABEL: Dict[int, str] = {0: "human", 1: "ai"}
DEFAULT_LABEL2ID: Dict[str, int] = {"human": 0, "ai": 1}
PROBLEM_TYPE: str = "single_label_classification"


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """解析目标设备；未指定时优先使用 CUDA。"""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokenizer(
    model_name_or_path: str = DEFAULT_MODEL_NAME,
    **tokenizer_kwargs: Any,
) -> PreTrainedTokenizerBase:
    """加载与骨干网络匹配的分词器。"""
    return AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)


def build_classifier(
    model_name_or_path: str = DEFAULT_MODEL_NAME,
    num_labels: int = DEFAULT_NUM_LABELS,
    id2label: Optional[Dict[int, str]] = None,
    label2id: Optional[Dict[str, int]] = None,
    **model_kwargs: Any,
) -> PreTrainedModel:
    """
    构建序列分类模型。

    使用 ``AutoModelForSequenceClassification``，并设置
    ``problem_type="single_label_classification"``。
    """
    if id2label is None:
        id2label = dict(DEFAULT_ID2LABEL)
    if label2id is None:
        label2id = dict(DEFAULT_LABEL2ID)

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        problem_type=PROBLEM_TYPE,
        **{
            k: v
            for k, v in model_kwargs.items()
            if k in ("cache_dir", "revision", "token")
        },
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
        **{
            k: v
            for k, v in model_kwargs.items()
            if k not in ("cache_dir", "revision", "token")
        },
    )
    model.config.problem_type = PROBLEM_TYPE
    return model


class AIGCDetector(nn.Module):
    """
    AIGC 文本二分类检测器。

    封装 ``AutoModelForSequenceClassification``，自动选择 GPU（若可用），
    提供训练前向 ``forward``、推理 ``predict`` 以及模型存取接口。
    """

    def __init__(
        self,
        backbone: PreTrainedModel,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.backbone: PreTrainedModel = backbone
        self.backbone.config.problem_type = PROBLEM_TYPE
        self.device: torch.device = resolve_device(device)
        self.to(self.device)

    @property
    def config(self) -> Any:
        """底层 HuggingFace 配置。"""
        return self.backbone.config

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播（训练 / 验证）。

        Args:
            input_ids: ``(batch, seq_len)``
            attention_mask: 与 ``input_ids`` 同形状
            labels: 可选，``(batch,)`` 整型标签

        Returns:
            含 ``logits``；若提供 ``labels`` 则含 ``loss``。
        """
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if labels is not None:
            labels = labels.to(self.device)

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        result: Dict[str, torch.Tensor] = {"logits": outputs.logits}
        if outputs.loss is not None:
            result["loss"] = outputs.loss
        return result

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_probs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        推理：返回预测类别 ID（0=人类，1=AI）。

        Args:
            input_ids: 分词后的 token ID
            attention_mask: 注意力掩码
            return_probs: 为 ``True`` 时额外返回各类别 softmax 概率

        Returns:
            ``preds`` 形状 ``(batch,)``；若 ``return_probs=True`` 则
            ``(preds, probs)``，``probs`` 形状 ``(batch, num_labels)``。
        """
        was_training = self.training
        self.eval()
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
        )
        logits = outputs["logits"]
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        if was_training:
            self.train()
        if return_probs:
            return preds, probs
        return preds

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_MODEL_NAME,
        num_labels: int = DEFAULT_NUM_LABELS,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any,
    ) -> "AIGCDetector":
        """从 HuggingFace 预训练权重或本地 checkpoint 加载检测器。"""
        path = Path(model_name_or_path)
        if path.exists() and (path / "config.json").exists():
            backbone = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path
            )
            backbone.config.problem_type = PROBLEM_TYPE
        else:
            backbone = build_classifier(
                model_name_or_path=model_name_or_path,
                num_labels=num_labels,
                **kwargs,
            )
        return cls(backbone=backbone, device=device)

    def save_model(self, save_directory: Union[str, Path]) -> None:
        """将模型权重与配置保存到目录。"""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(str(save_directory))

    def save_pretrained(self, save_directory: Union[str, Path]) -> None:
        """兼容 HuggingFace 命名：同 ``save_model``。"""
        self.save_model(save_directory)

    @classmethod
    def load_model(
        cls,
        model_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "AIGCDetector":
        """
        从已训练 checkpoint 目录加载模型（用于推理或继续训练）。

        Args:
            model_path: 含 ``config.json`` 与权重文件的目录。
            device: 目标设备；默认自动选择 GPU（若可用）。
        """
        model_path = Path(model_path)
        backbone = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        backbone.config.problem_type = PROBLEM_TYPE
        detector = cls(backbone=backbone, device=device)
        detector.eval()
        return detector

    @classmethod
    def load_for_inference(
        cls,
        model_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "AIGCDetector":
        """``load_model`` 的别名，加载后处于 ``eval`` 模式。"""
        return cls.load_model(model_path, device=device)


# 向后兼容训练脚本中的旧类名
AIGCTextClassifier = AIGCDetector


def _demo_main() -> None:
    """加载模型并打印配置与一次随机前向的形状。"""
    detector = AIGCDetector.from_pretrained()
    print(f"device: {detector.device}")
    print(f"problem_type: {detector.config.problem_type}")
    print(f"num_labels: {detector.config.num_labels}")

    batch, seq = 2, 32
    input_ids = torch.randint(0, 1000, (batch, seq))
    attention_mask = torch.ones(batch, seq, dtype=torch.long)
    labels = torch.tensor([0, 1], dtype=torch.long)

    out = detector(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    print(f"loss: {out['loss'].shape if 'loss' in out else None}")
    print(f"logits: {tuple(out['logits'].shape)}")

    preds, probs = detector.predict(
        input_ids, attention_mask, return_probs=True
    )
    print(f"preds: {tuple(preds.shape)}, probs: {tuple(probs.shape)}")


if __name__ == "__main__":
    _demo_main()
