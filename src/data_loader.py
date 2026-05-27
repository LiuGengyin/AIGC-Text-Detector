"""
数据加载与预处理：从 JSONL 构建 PyTorch Dataset / DataLoader。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# 标签约定：0 = 人类撰写，1 = AI 生成
LABEL_HUMAN: int = 0
LABEL_AI: int = 1

DEFAULT_MODEL_NAME: str = "distilroberta-base"
DEFAULT_MAX_LENGTH: int = 512
# 分词前字符上限，避免极长文本拖慢 __getitem__（训练集曾出现 80 万+ 字符样本）
MAX_TEXT_CHARS: int = 32_000


@dataclass
class DataConfig:
    """数据相关超参数与路径配置。"""

    train_path: Path = field(default_factory=lambda: Path("data/processed/train.jsonl"))
    val_path: Path = field(default_factory=lambda: Path("data/processed/val.jsonl"))
    test_path: Optional[Path] = field(default_factory=lambda: Path("data/processed/test.jsonl"))
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = 16
    num_workers: int = 0  # Windows 下建议保持 0，避免多进程问题
    text_column: str = "text"
    label_column: str = "label"


def load_raw_samples(
    path: Union[str, Path],
    *,
    max_samples: Optional[int] = None,
    text_column: str = "text",
    label_column: str = "label",
) -> List[Dict[str, Any]]:
    """
    从 JSONL 加载样本列表。

    期望每行::

        {"text": "...", "label": 0}

    Args:
        path: 数据文件路径。
        max_samples: 最多读取条数（``None`` 表示全部）。
        text_column: 文本字段名。
        label_column: 标签字段名。

    Returns:
        样本字典列表；文件不存在时返回空列表。
    """
    path = Path(path)
    if not path.exists():
        logger.warning("数据文件不存在: %s", path)
        return []

    samples: List[Dict[str, Any]] = []
    suffix = path.suffix.lower()

    if suffix not in (".jsonl", ".json"):
        raise ValueError(f"暂不支持的文件格式: {suffix}，请使用 .jsonl")

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if max_samples is not None and len(samples) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 解析失败 {path}:{line_no}: {exc}") from exc

            if text_column not in row or label_column not in row:
                raise ValueError(
                    f"第 {line_no} 行缺少字段 {text_column!r} 或 {label_column!r}: {row.keys()}"
                )
            samples.append(row)

    return samples


class AIGCDataset(Dataset):
    """
    AIGC 文本二分类数据集。

    从 JSONL 读取 ``text`` / ``label``，使用 HuggingFace 分词器编码为
    ``input_ids``、``attention_mask`` 与 ``labels``。
    """

    def __init__(
        self,
        jsonl_path: Union[str, Path],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = DEFAULT_MAX_LENGTH,
        text_column: str = "text",
        label_column: str = "label",
        max_samples: Optional[int] = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column
        self.samples = load_raw_samples(
            self.jsonl_path,
            max_samples=max_samples,
            text_column=text_column,
            label_column=label_column,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.samples[index]
        text = str(row[self.text_column]).strip()
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
        label = int(row[self.label_column])

        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# 向后兼容旧名称
TextClassificationDataset = AIGCDataset


def build_datasets(
    config: DataConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> Tuple[AIGCDataset, Optional[AIGCDataset]]:
    """
    根据配置构建训练集与验证集。

    Returns:
        ``(train_dataset, val_dataset)``；验证集路径不存在时 val 为 ``None``。
    """
    train_ds = AIGCDataset(
        jsonl_path=config.train_path,
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_column=config.text_column,
        label_column=config.label_column,
    )

    val_ds: Optional[AIGCDataset] = None
    if config.val_path.exists():
        val_ds = AIGCDataset(
            jsonl_path=config.val_path,
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_column=config.text_column,
            label_column=config.label_column,
        )

    return train_ds, val_ds


def create_dataloader(
    dataset: Union[AIGCDataset, Dataset],
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    *,
    jsonl_path: Optional[Union[str, Path]] = None,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_samples: Optional[int] = None,
) -> DataLoader:
    """
    创建 PyTorch ``DataLoader``。

    可直接传入已构建的 ``dataset``，或通过 ``jsonl_path`` + ``tokenizer``
    自动实例化 ``AIGCDataset``。

    Args:
        dataset: 源数据集；若同时提供 ``jsonl_path`` 则忽略此参数并重新构建。
        batch_size: 批大小。
        shuffle: 是否打乱。
        num_workers: 加载进程数。
        jsonl_path: JSONL 路径（与 ``tokenizer`` 一起使用时自动建数据集）。
        tokenizer: 分词器（与 ``jsonl_path`` 一起使用）。
        max_length: 最大序列长度。
        max_samples: 最多加载样本数（仅 ``jsonl_path`` 模式）。

    Returns:
        配置好的 ``DataLoader``，批次字段为 ``input_ids``、``attention_mask``、``labels``。
    """
    if jsonl_path is not None:
        if tokenizer is None:
            raise ValueError("使用 jsonl_path 创建 DataLoader 时必须提供 tokenizer")
        dataset = AIGCDataset(
            jsonl_path=jsonl_path,
            tokenizer=tokenizer,
            max_length=max_length,
            max_samples=max_samples,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def preprocess_text(text: str) -> str:
    """单条文本预处理（去首尾空白）。"""
    return text.strip()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _demo_main() -> None:
    """加载小样本并打印单条 / 批次张量形状。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    train_path = _project_root() / "data" / "processed" / "train.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(
            f"未找到 {train_path}，请先运行: python scripts/prepare_data.py --dedup"
        )

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME)
    dataset = AIGCDataset(
        jsonl_path=train_path,
        tokenizer=tokenizer,
        max_length=DEFAULT_MAX_LENGTH,
        max_samples=4,
    )
    print(f"数据集大小: {len(dataset)} (max_samples=4)")
    print(f"JSONL: {train_path}")

    sample = dataset[0]
    print("\n单条样本:")
    for key, tensor in sample.items():
        print(f"  {key}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")

    loader = create_dataloader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    print("\n批次 (batch_size=2):")
    for key, tensor in batch.items():
        print(f"  {key}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


if __name__ == "__main__":
    _demo_main()
