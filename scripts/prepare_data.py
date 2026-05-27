"""
数据收集与预处理入口。

从多个公开基准中加载**英文**人类 / ChatGPT（或等价）文本，统一为::

    {"text": "...", "label": 0}   # 人类
    {"text": "...", "label": 1}   # AI（ChatGPT 或该基准指定的 LLM 生成）

默认选用的数据集（不含 M4、HC3）：

| 名称 | Hugging Face / 来源 | 英文子集说明 |
|------|---------------------|--------------|
| CHEAT | ``acmc/cheat`` | IEEE 英文摘要；人类 vs ChatGPT |
| MGTBench | ``jonathanli/reuters-essay-llm`` | Reuters/Essay；``human`` + ``ChatGPT`` 列 |
| TuringBench | ``jana4/turingbench-humanized`` | ``human`` vs ``gpt3``（该基准无 ChatGPT，用 GPT-3 作 AI 侧） |
| TweepFake | GitHub ``tizfa/tweepfake_deepfake_text_detection`` | 英文推文；``account.type`` 人类 vs 机器人 |
| DeepfakeText-Dataset | Google Drive（jmpu BERT-Defense 等 jsonl） | GROVER 风格 human/machine 新闻体英文 |

下载较慢时可设置镜像::

    set HF_ENDPOINT=https://hf-mirror.com
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# 路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# 标签
LABEL_HUMAN = 0
LABEL_AI = 1

# 默认选用的数据集（用户要求排除 M4、HC3）
SELECTED_DATASETS: Tuple[str, ...] = (
    "cheat",
    "mgtbench",
    "turingbench",
    "tweepfake",
    "deepfake_text",
)

# 小规模多语言补充（非 M4/HC3；避免 MAGE/RAID 全量流式扫描）
MULTILINGUAL_DATASETS: Tuple[str, ...] = (
    "llmtrace",
    "coat_ru",
    "anxforever_zh",
    "kfupm_ar",
)

# 各多语言源默认上限（未指定 --max_per_dataset 时生效）
MULTILINGUAL_DEFAULT_CAPS: Dict[str, int] = {
    "llmtrace": 2000,
    "coat_ru": 1500,
    "anxforever_zh": 2000,
    "kfupm_ar": 800,
}

# 脚本检测（优先于 langdetect，便于抓取中文/俄文等）
SCRIPT_DETECTORS: Dict[str, re.Pattern[str]] = {
    "zh": re.compile(r"[\u4e00-\u9fff]"),
    "ru": re.compile(r"[\u0400-\u04ff]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
    "ko": re.compile(r"[\uac00-\ud7af]"),
    "ja": re.compile(r"[\u3040-\u30ff]"),
    "de": re.compile(r"[äöüßÄÖÜ]"),
    "es": re.compile(r"[¿¡ñÑ]"),
    "fr": re.compile(r"[œæŒÆ]"),
}

# TweepFake 含正文的分割文件（论文作者仓库，非 Kaggle 元数据版）
TWEEPFAKE_SPLIT_URLS: Dict[str, str] = {
    "train.csv": (
        "https://raw.githubusercontent.com/tizfa/tweepfake_deepfake_text_detection/"
        "master/data/splits/train.csv"
    ),
    "validation.csv": (
        "https://raw.githubusercontent.com/tizfa/tweepfake_deepfake_text_detection/"
        "master/data/splits/validation.csv"
    ),
    "test.csv": (
        "https://raw.githubusercontent.com/tizfa/tweepfake_deepfake_text_detection/"
        "master/data/splits/test.csv"
    ),
}

# jmpu DeepfakeTextDetection Drive 中可直链的 BERT-Defense jsonl（GROVER 风格）
DEEPFAKE_GDRIVE_FILES: Dict[str, str] = {
    "BERT-Defense_train.jsonl": "1IZJF-bLbpIVsjdqfR4ENzwbJnEztAAPz",
    "BERT-Defense_test.jsonl": "17TgqRL16n5kC_cSEy6W04xX6tWnvtbIv",
}

# Hugging Face 镜像提示
HF_MIRROR_HINT = (
    "若 Hugging Face 下载缓慢，可在运行前设置镜像：\n"
    "  Windows PowerShell:  $env:HF_ENDPOINT='https://hf-mirror.com'\n"
    "  Linux/macOS:         export HF_ENDPOINT=https://hf-mirror.com"
)


@dataclass
class Sample:
    """单条训练样本。"""

    text: str
    label: int
    source: str = ""


@dataclass
class DatasetSpec:
    """数据集加载器元信息。"""

    key: str
    display_name: str
    hf_id: str
    loader: Callable[..., List[Sample]]
    english_note: str = ""


def get_hf_resolve_base() -> str:
    """
    用于 ``/datasets/.../resolve/main/...`` 直链的 Hub 根地址。

    文件下载建议走官方 ``huggingface.co``；``hf-mirror`` 对部分数据集
    的 ``resolve`` 会 308 跳转后找不到文件。
    """
    return "https://huggingface.co"


def setup_hf_mirror() -> None:
    """在首次访问 Hub 前提示镜像用法。"""
    endpoint = os.environ.get("HF_ENDPOINT", "")
    if endpoint and "hf-mirror" in endpoint:
        logger.warning(
            "已设置 HF_ENDPOINT=%s。datasets 加载若失败，请取消该环境变量后重试，"
            "仅对直链文件使用官方 huggingface.co。",
            endpoint,
        )
    elif "HF_ENDPOINT" not in os.environ:
        logger.info(
            "%s\n（未设置 HF_ENDPOINT 时 load_dataset 走官方 Hub）",
            HF_MIRROR_HINT,
        )


# 与 src.data_loader.MAX_TEXT_CHARS 对齐，避免 JSONL 写入超长正文
_MAX_TEXT_CHARS = 32_000


def preprocess_text(text: str) -> str:
    """清洗空白与不可见字符。"""
    if not text:
        return ""
    text = str(text).replace("\x00", " ")
    text = " ".join(text.split()).strip()
    if len(text) > _MAX_TEXT_CHARS:
        text = text[:_MAX_TEXT_CHARS]
    return text


def is_english(text: str, min_len: int = 30) -> bool:
    """
    判断文本是否为英文（用于过滤多语言基准中的非英文部分）。

    优先使用 ``langdetect``；失败时用 ASCII 比例启发式。
    """
    text = preprocess_text(text)
    if len(text) < min_len:
        return False
    # 排除常见 CJK / 韩文
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text):
        return False
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect(text) == "en"
    except Exception:
        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
        return ascii_ratio >= 0.85


def _as_str_list(value: Any) -> List[str]:
    """将字段转为非空字符串列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item)
        return out
    return [str(value)] if str(value).strip() else []


def samples_from_qa_fields(
    row: Dict[str, Any],
    source: str,
    *,
    human_key: str = "human_answers",
    chatgpt_key: str = "chatgpt_answers",
    english_only: bool = True,
    max_per_row: Optional[int] = None,
) -> List[Sample]:
    """
    从含 ``human_answers`` / ``chatgpt_answers`` 的样本行展开为多条 ``Sample``。

    Args:
        row: 原始字典行。
        source: 数据来源标识。
        human_key: 人类回答字段名。
        chatgpt_key: ChatGPT 回答字段名。
        english_only: 是否仅保留英文。
        max_per_row: 每行每类最多取几条（用于限流）。

    Returns:
        展开后的样本列表。
    """
    samples: List[Sample] = []
    humans = _as_str_list(row.get(human_key))
    chatgpts = _as_str_list(row.get(chatgpt_key))

    if max_per_row is not None:
        humans = humans[:max_per_row]
        chatgpts = chatgpts[:max_per_row]

    for text in humans:
        text = preprocess_text(text)
        if not text:
            continue
        if english_only and not is_english(text):
            continue
        samples.append(Sample(text=text, label=LABEL_HUMAN, source=source))

    for text in chatgpts:
        text = preprocess_text(text)
        if not text:
            continue
        if english_only and not is_english(text):
            continue
        samples.append(Sample(text=text, label=LABEL_AI, source=source))

    return samples


def samples_from_paired_columns(
    row: Dict[str, Any],
    source: str,
    human_col: str,
    ai_col: str,
    *,
    english_only: bool = True,
) -> List[Sample]:
    """从 ``human`` + ``ChatGPT`` 等成对列构造样本（等价于 QA 字段）。"""
    pseudo = {
        "human_answers": _as_str_list(row.get(human_col)),
        "chatgpt_answers": _as_str_list(row.get(ai_col)),
    }
    return samples_from_qa_fields(pseudo, source, english_only=english_only)


# ---------------------------------------------------------------------------
# 各数据集加载器
# ---------------------------------------------------------------------------


def load_cheat(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """
    CHEAT：ChatGPT 撰写摘要检测基准。

    HF: ``acmc/cheat``。``generated=False`` 为人类摘要；
    ``generated=True`` 且 ``model=chatgpt`` 为 AI 摘要。
    """
    from datasets import load_dataset

    logger.info("加载 CHEAT (acmc/cheat) ...")
    ds = load_dataset("acmc/cheat", split="train")
    samples: List[Sample] = []
    for row in ds:
        text = preprocess_text(row.get("text", ""))
        if not text:
            continue
        if english_only and not is_english(text):
            continue
        if row.get("generated"):
            if str(row.get("model", "")).lower() != "chatgpt":
                continue
            label = LABEL_AI
        else:
            label = LABEL_HUMAN
        samples.append(Sample(text=text, label=label, source="cheat"))
        if max_samples and len(samples) >= max_samples:
            break
    logger.info("CHEAT 英文样本数: %d", len(samples))
    return samples


def load_mgtbench(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """
    MGTBench：Essay / Reuters 等域的人类 vs ChatGPT 文本对。

    HF: ``jonathanli/reuters-essay-llm``（含 human、ChatGPT 列，对应 MGTBench CSV 格式）。
    """
    from datasets import load_dataset

    logger.info("加载 MGTBench (jonathanli/reuters-essay-llm) ...")
    ds = load_dataset("jonathanli/reuters-essay-llm", split="train")
    samples: List[Sample] = []
    for row in ds:
        batch = samples_from_paired_columns(
            row,
            source="mgtbench",
            human_col="human",
            ai_col="ChatGPT",
            english_only=english_only,
        )
        samples.extend(batch)
        if max_samples and len(samples) >= max_samples:
            samples = samples[:max_samples]
            break
    logger.info("MGTBench 英文样本数: %d", len(samples))
    return samples


def load_turingbench(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """
    TuringBench：新闻体英文生成文本检测。

    HF: ``jana4/turingbench-humanized``。
    取 ``label=human`` 与 ``label=gpt3``（该基准无 ChatGPT 标签，GPT-3 作 AI 侧）。
    """
    from datasets import load_dataset

    logger.info("加载 TuringBench (jana4/turingbench-humanized) ...")
    ds = load_dataset("jana4/turingbench-humanized", split="train")
    samples: List[Sample] = []
    for row in ds:
        label_name = str(row.get("label", "")).lower()
        if label_name == "human":
            label = LABEL_HUMAN
        elif label_name == "gpt3":
            label = LABEL_AI
        else:
            continue
        text = preprocess_text(row.get("Generation", row.get("generation", "")))
        if not text:
            continue
        if english_only and not is_english(text):
            continue
        samples.append(Sample(text=text, label=label, source="turingbench"))
        if max_samples and len(samples) >= max_samples:
            break
    logger.info("TuringBench 英文样本数 (human/gpt3): %d", len(samples))
    return samples


def _download_file_url(url: str, dest: Path) -> None:
    """从 HTTP 直链下载到本地。"""
    from urllib.request import urlretrieve

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    logger.info("下载 %s -> %s", url, dest)
    urlretrieve(url, dest)


def load_tweepfake(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """
    TweepFake：Twitter 深度伪造推文（含正文）。

    从论文作者 GitHub 下载 ``data/splits/*.csv``（分号分隔，含 ``text`` 列）。
    也可将同名文件放入 ``data/raw/tweepfake/`` 或 ``data/cache/tweepfake/``。
    """
    import pandas as pd

    cache = CACHE_DIR / "tweepfake"
    raw_dir = PROJECT_ROOT / "data" / "raw" / "tweepfake"
    csv_paths: List[Path] = []

    for name, url in TWEEPFAKE_SPLIT_URLS.items():
        for base in (raw_dir, cache):
            local = base / name
            if local.exists() and local.stat().st_size > 0:
                csv_paths.append(local)
                break
        else:
            dest = cache / name
            _download_file_url(url, dest)
            csv_paths.append(dest)

    if not csv_paths:
        raise FileNotFoundError("未能获取 TweepFake 分割文件")

    logger.info("加载 TweepFake（%d 个分割文件）...", len(csv_paths))
    samples: List[Sample] = []
    for csv_path in csv_paths:
        logger.info("读取 TweepFake: %s", csv_path)
        df = pd.read_csv(
            csv_path, sep=";", encoding="utf-8", on_bad_lines="skip", low_memory=False
        )
        text_col = _guess_column(df.columns, candidates=("text", "tweet", "status_text"))
        label_col = _guess_column(
            df.columns, candidates=("account.type", "account_type", "label")
        )
        if text_col is None:
            logger.warning("跳过无正文列的文件: %s（列: %s）", csv_path, list(df.columns))
            continue

        for _, row in df.iterrows():
            text = preprocess_text(row[text_col])
            if not text:
                continue
            if english_only and not is_english(text):
                continue
            if label_col is not None:
                label = _parse_binary_label(row[label_col])
            else:
                label = None
            if label is None:
                continue
            samples.append(Sample(text=text, label=label, source="tweepfake"))
            if max_samples and len(samples) >= max_samples:
                break
        if max_samples and len(samples) >= max_samples:
            break

    logger.info("TweepFake 英文样本数: %d", len(samples))
    return samples


def _load_deepfake_jsonl(path: Path) -> List[Sample]:
    """读取 jmpu BERT-Defense 等 ``{text, label}`` jsonl。"""
    rows: List[Sample] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = preprocess_text(obj.get("text", ""))
            label = _parse_binary_label(obj.get("label"))
            if not text or label is None:
                continue
            rows.append(Sample(text=text, label=label, source="deepfake_text"))
    return rows


def load_deepfake_text(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = None,
) -> List[Sample]:
    """
    DeepfakeText-Dataset（jmpu et al., IEEE S&P 2023）。

    下载 Drive 上的 BERT-Defense train/test jsonl（GROVER 风格 human/machine）。
    In-the-wild AI-Writer 等需填表申请，不在此自动下载范围内。
    """
    cache = CACHE_DIR / "deepfake_text"
    cache.mkdir(parents=True, exist_ok=True)

    for fname, file_id in DEEPFAKE_GDRIVE_FILES.items():
        dest = cache / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        logger.info("下载 DeepfakeText: %s ...", fname)
        try:
            import gdown

            gdown.download(id=file_id, output=str(dest), quiet=False)
        except Exception as exc:
            logger.warning(
                "DeepfakeText 下载 %s 失败: %s。可手动放入 %s",
                fname,
                exc,
                dest,
            )

    jsonl_files = sorted(cache.glob("*.jsonl"))
    if not jsonl_files:
        logger.warning(
            "DeepfakeText：未找到 jsonl。请将 BERT-Defense_*.jsonl 放入 %s",
            cache,
        )
        return []

    samples: List[Sample] = []
    for path in jsonl_files:
        logger.info("读取 DeepfakeText: %s", path.name)
        for sample in _load_deepfake_jsonl(path):
            if english_only and not is_english(sample.text):
                continue
            samples.append(sample)
            if max_samples and len(samples) >= max_samples:
                break
        if max_samples and len(samples) >= max_samples:
            break

    logger.info("DeepfakeText 英文样本数: %d", len(samples))
    return samples


def load_llmtrace(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 2000,
) -> List[Sample]:
    """
    LLMTrace：英文 + 俄文 AI 生成文本检测（``iitolstykh/LLMTrace_detection``）。

    标签 ``human`` / ``ai``；跳过 ``mixed``。非 M4/HC3。
    """
    from datasets import load_dataset

    logger.info("加载 LLMTrace (iitolstykh/LLMTrace_detection) ...")
    ds = load_dataset("iitolstykh/LLMTrace_detection", split="train")
    samples: List[Sample] = []
    for row in ds:
        label_name = str(row.get("label", "")).lower()
        if label_name == "mixed":
            continue
        if label_name == "human":
            label = LABEL_HUMAN
        elif label_name == "ai":
            label = LABEL_AI
        else:
            continue
        text = preprocess_text(row.get("text", ""))
        if not text or len(text) < 30:
            continue
        if english_only and not is_english(text):
            continue
        samples.append(Sample(text=text, label=label, source="llmtrace"))
        if max_samples and len(samples) >= max_samples:
            break
    logger.info("LLMTrace 样本数: %d", len(samples))
    return samples


def load_coat_ru(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 1500,
) -> List[Sample]:
    """
    CoAT 俄文人机文本检测子集（RussianNLP/coat, binary）。

    binary 标签映射：
        0 -> human
        1 -> machine
    对齐到本项目标签：0=human, 1=AI。非 M4/HC3。
    """
    from datasets import load_dataset

    logger.info("加载 CoAT 俄文子集 (RussianNLP/coat, binary) ...")
    # 仅取小切片，避免网络抖动与缓存压力。
    ds = load_dataset("RussianNLP/coat", "binary", split="train[:12000]")

    samples: List[Sample] = []
    for row in ds:
        text = preprocess_text(row.get("text", ""))
        if len(text) < 30:
            continue
        # 确保是俄文文本，避免掺入其他语种噪声。
        if not re.search(r"[\u0400-\u04ff]", text):
            continue

        raw = row.get("label")
        if raw is None:
            continue
        raw_i = int(raw)
        if raw_i == 0:
            label = LABEL_HUMAN
        elif raw_i == 1:
            label = LABEL_AI
        else:
            continue

        samples.append(Sample(text=text, label=label, source="coat_ru"))
        if max_samples and len(samples) >= max_samples:
            break

    logger.info("CoAT 俄文样本数: %d", len(samples))
    return samples


def load_anxforever_zh(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 2000,
) -> List[Sample]:
    """
    AnxForever 中文 AI 文本检测数据集（``AnxForever/chinese-ai-detection-dataset``）。

    共 ~52K 条，含多种来源。**过滤掉 HC3 来源**（比赛禁止使用 HC3 训练）。
    标签：0=human, 1=AI（已与本项目对齐）。
    """
    from datasets import load_dataset

    logger.info("加载 AnxForever 中文 AI 检测 (AnxForever/chinese-ai-detection-dataset) ...")
    ds = load_dataset("AnxForever/chinese-ai-detection-dataset", split="train")

    samples: List[Sample] = []
    skipped_hc3 = 0
    for row in ds:
        source_tag = str(row.get("source", "") or "").lower()
        if "hc3" in source_tag:
            skipped_hc3 += 1
            continue

        text = preprocess_text(row.get("text", ""))
        if len(text) < 20:
            continue

        raw_label = row.get("label")
        if raw_label is None:
            continue
        label = int(raw_label)
        if label not in (LABEL_HUMAN, LABEL_AI):
            continue

        samples.append(Sample(text=text, label=label, source="anxforever_zh"))
        if max_samples and len(samples) >= max_samples:
            break

    logger.info(
        "AnxForever 中文样本数: %d (已过滤 HC3: %d 条)",
        len(samples), skipped_hc3,
    )
    return samples


def load_kfupm_ar(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 800,
) -> List[Sample]:
    """
    KFUPM 阿拉伯文 AI 生成社交媒体帖子（``KFUPM-JRCAI/Arabic-Generated-Social-Media-Posts``）。

    宽格式：每行含 ``original_post``（人类）和 4 列 AI 生成文本。
    展平为独立样本。非 M4/HC3。
    """
    from datasets import load_dataset

    logger.info("加载 KFUPM 阿拉伯文 (KFUPM-JRCAI/Arabic-Generated-Social-Media-Posts) ...")
    ds = load_dataset("KFUPM-JRCAI/Arabic-Generated-Social-Media-Posts", split="train")

    ai_cols = [
        "allam_generated_post",
        "jais_generated_post",
        "llama_generated_post",
        "openai_generated_post",
    ]

    samples: List[Sample] = []
    for row in ds:
        if max_samples and len(samples) >= max_samples:
            break
        human_text = preprocess_text(row.get("original_post", ""))
        if human_text and len(human_text) >= 20:
            samples.append(Sample(text=human_text, label=LABEL_HUMAN, source="kfupm_ar"))
        for col in ai_cols:
            if max_samples and len(samples) >= max_samples:
                break
            ai_text = preprocess_text(row.get(col, ""))
            if ai_text and len(ai_text) >= 20:
                samples.append(Sample(text=ai_text, label=LABEL_AI, source="kfupm_ar"))

    logger.info("KFUPM 阿拉伯文样本数: %d", len(samples))
    return samples


def load_raid_multilingual(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 1200,
    per_script_cap: int = 300,
    row_slice: int = 8000,
) -> List[Sample]:
    """
    RAID 非英文子集（**仅前 ``row_slice`` 行**，避免全量下载/扫描）。

    ``model=human`` 为人类，其余为 AI。非 M4/HC3。
    """
    from datasets import load_dataset

    logger.info(
        "加载 RAID 多语言子集 (liamdugan/raid, train[:%d]) ...", row_slice
    )

    def label_fn(row: Dict[str, Any]) -> Optional[int]:
        model = str(row.get("model", "")).lower()
        if model == "human":
            return LABEL_HUMAN
        if model in ("", "none"):
            return None
        return LABEL_AI

    ds = load_dataset("liamdugan/raid", "raid", split=f"train[:{row_slice}]")
    samples = collect_with_script_caps(
        ds,
        text_key="generation",
        label_fn=label_fn,
        source="raid_ml",
        per_script_cap=per_script_cap,
        max_total=max_samples,
        max_scan=None,
    )
    logger.info("RAID 多语言样本数: %d", len(samples))
    return samples


def load_mage_multilingual(
    *,
    english_only: bool = True,
    max_samples: Optional[int] = 4000,
    per_script_cap: int = 800,
    max_scan: int = 200000,
) -> List[Sample]:
    """
    MAGE 非英文子集：``yaful/MAGE``。

    原始 ``label``：1=human，0=machine → 本项目 0=human，1=AI。
    """
    from datasets import load_dataset

    logger.info("加载 MAGE 多语言子集 (yaful/MAGE) ...")

    def label_fn(row: Dict[str, Any]) -> Optional[int]:
        raw = row.get("label")
        if raw is None:
            return None
        if int(raw) == 1:
            return LABEL_HUMAN
        if int(raw) == 0:
            return LABEL_AI
        return None

    stream = load_dataset("yaful/MAGE", "default", split="train", streaming=True)
    samples = collect_with_script_caps(
        stream,
        text_key="text",
        label_fn=label_fn,
        source="mage_ml",
        per_script_cap=per_script_cap,
        max_total=max_samples,
        max_scan=max_scan,
    )
    logger.info("MAGE 多语言样本数: %d", len(samples))
    return samples


def _guess_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    """在 DataFrame 列名中猜测目标列。"""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def detect_script(text: str) -> Optional[str]:
    """按书写系统粗判语言（用于多语言子集采样）。"""
    for script, pattern in SCRIPT_DETECTORS.items():
        if pattern.search(text):
            return script
    return None


def collect_with_script_caps(
    rows: Iterable[Dict[str, Any]],
    *,
    text_key: str,
    label_fn: Callable[[Dict[str, Any]], Optional[int]],
    source: str,
    target_scripts: Sequence[str] = ("zh", "ru", "ar", "ko", "ja", "de", "es", "fr"),
    per_script_cap: int = 1200,
    max_total: Optional[int] = None,
    min_len: int = 40,
    max_scan: Optional[int] = None,
) -> List[Sample]:
    """从流式数据中按书写系统配额采样（跳过英文为主文本）。"""
    caps = {s: per_script_cap for s in target_scripts}
    counts = {s: 0 for s in target_scripts}
    samples: List[Sample] = []
    scanned = 0

    for row in rows:
        scanned += 1
        if max_scan is not None and scanned > max_scan:
            break
        text = preprocess_text(row.get(text_key, ""))
        if len(text) < min_len:
            continue
        script = detect_script(text)
        if script is None or script not in caps:
            continue
        if counts[script] >= caps[script]:
            continue
        label = label_fn(row)
        if label is None:
            continue
        samples.append(Sample(text=text, label=label, source=source))
        counts[script] += 1
        if max_total and len(samples) >= max_total:
            break
        if all(counts[s] >= caps[s] for s in target_scripts):
            break

    logger.info("%s 多语言采样: %s", source, dict(counts))
    return samples


def _parse_binary_label(value: Any) -> Optional[int]:
    """将多种标签编码解析为 0/1。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return LABEL_AI if int(value) == 1 else LABEL_HUMAN
    s = str(value).strip().lower()
    if s in ("1", "ai", "bot", "fake", "machine", "generated", "chatgpt", "true", "yes"):
        return LABEL_AI
    if s in ("0", "human", "real", "genuine", "false", "no"):
        return LABEL_HUMAN
    return None


# 注册表
LOADER_REGISTRY: Dict[str, DatasetSpec] = {
    "cheat": DatasetSpec(
        key="cheat",
        display_name="CHEAT",
        hf_id="acmc/cheat",
        loader=load_cheat,
        english_note="IEEE 英文摘要",
    ),
    "mgtbench": DatasetSpec(
        key="mgtbench",
        display_name="MGTBench",
        hf_id="jonathanli/reuters-essay-llm",
        loader=load_mgtbench,
        english_note="Reuters/Essay 英文，human + ChatGPT 列",
    ),
    "turingbench": DatasetSpec(
        key="turingbench",
        display_name="TuringBench",
        hf_id="jana4/turingbench-humanized",
        loader=load_turingbench,
        english_note="human vs gpt3（英文新闻体）",
    ),
    "tweepfake": DatasetSpec(
        key="tweepfake",
        display_name="TweepFake",
        hf_id="GitHub: tizfa/tweepfake_deepfake_text_detection",
        loader=load_tweepfake,
        english_note="英文推文，account.type 人类 vs 机器人",
    ),
    "deepfake_text": DatasetSpec(
        key="deepfake_text",
        display_name="DeepfakeText-Dataset",
        hf_id="Google Drive (jmpu BERT-Defense jsonl)",
        loader=load_deepfake_text,
        english_note="BERT-Defense GROVER 风格 human/machine",
    ),
    "llmtrace": DatasetSpec(
        key="llmtrace",
        display_name="LLMTrace",
        hf_id="iitolstykh/LLMTrace_detection",
        loader=load_llmtrace,
        english_note="俄文/英文；human vs ai（跳过 mixed）",
    ),
    "coat_ru": DatasetSpec(
        key="coat_ru",
        display_name="CoAT (RU subset)",
        hf_id="RussianNLP/coat (binary)",
        loader=load_coat_ru,
        english_note="俄文 human vs machine，小切片采样",
    ),
    "anxforever_zh": DatasetSpec(
        key="anxforever_zh",
        display_name="AnxForever Chinese AI Detection",
        hf_id="AnxForever/chinese-ai-detection-dataset",
        loader=load_anxforever_zh,
        english_note="中文 human vs AI（已过滤 HC3 来源）",
    ),
    "kfupm_ar": DatasetSpec(
        key="kfupm_ar",
        display_name="KFUPM Arabic Social Media Posts",
        hf_id="KFUPM-JRCAI/Arabic-Generated-Social-Media-Posts",
        loader=load_kfupm_ar,
        english_note="阿拉伯文 human vs AI（4 种 LLM 生成）",
    ),
    "raid_ml": DatasetSpec(
        key="raid_ml",
        display_name="RAID (multilingual subset)",
        hf_id="liamdugan/raid",
        loader=load_raid_multilingual,
        english_note="非英文书写系统配额采样；human vs LLM",
    ),
}


def _cap_for_dataset(key: str, max_per_dataset: Optional[int]) -> Optional[int]:
    """解析单源采样上限。"""
    if max_per_dataset is not None:
        return max_per_dataset
    return MULTILINGUAL_DEFAULT_CAPS.get(key)


def load_samples_from_jsonl_dir(jsonl_dir: Path) -> List[Sample]:
    """从已有 train/val/test.jsonl 复用样本（用于追加多语言，无需重下英文源）。"""
    samples: List[Sample] = []
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        path = jsonl_dir / name
        if not path.exists():
            logger.warning("复用目录缺少 %s，已跳过", path)
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = preprocess_text(obj.get("text", ""))
                if not text:
                    continue
                label = int(obj.get("label", -1))
                if label not in (LABEL_HUMAN, LABEL_AI):
                    continue
                samples.append(Sample(text=text, label=label, source="reused"))
    logger.info("从 %s 复用 %d 条", jsonl_dir.resolve(), len(samples))
    return samples


def load_all_selected(
    dataset_keys: Sequence[str],
    *,
    english_only: bool = True,
    max_per_dataset: Optional[int] = None,
    skip_on_error: bool = True,
) -> List[Sample]:
    """按名称加载并合并多个数据集。"""
    all_samples: List[Sample] = []
    for key in dataset_keys:
        spec = LOADER_REGISTRY.get(key)
        if spec is None:
            raise ValueError(f"未知数据集: {key}，可选: {list(LOADER_REGISTRY)}")
        try:
            # 多语言 loader 需关闭「仅英文」过滤
            use_english_only = (
                english_only if key not in MULTILINGUAL_DATASETS else False
            )
            batch = spec.loader(
                english_only=use_english_only,
                max_samples=_cap_for_dataset(key, max_per_dataset),
            )
            all_samples.extend(batch)
        except Exception as exc:
            if skip_on_error:
                logger.error("加载 %s 失败，已跳过: %s", spec.display_name, exc)
            else:
                raise
    return all_samples


def deduplicate_samples(samples: List[Sample]) -> List[Sample]:
    """按文本去重。"""
    seen: set[str] = set()
    unique: List[Sample] = []
    for s in samples:
        if s.text in seen:
            continue
        seen.add(s.text)
        unique.append(s)
    logger.info("去重: %d -> %d", len(samples), len(unique))
    return unique


def split_dataset(
    samples: List[Sample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """随机划分 train / val / test。"""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")

    rng = random.Random(seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = shuffled[:n_train]
    val = shuffled[n_train : n_train + n_val]
    test = shuffled[n_train + n_val :]
    return train, val, test


def print_split_stats(name: str, samples: List[Sample]) -> None:
    """打印集合规模与标签分布。"""
    counter = Counter(s.label for s in samples)
    human_n = counter.get(LABEL_HUMAN, 0)
    ai_n = counter.get(LABEL_AI, 0)
    total = len(samples)
    logger.info(
        "[%s] 样本数=%d | 人类(0)=%d (%.1f%%) | AI(1)=%d (%.1f%%)",
        name,
        total,
        human_n,
        100.0 * human_n / total if total else 0.0,
        ai_n,
        100.0 * ai_n / total if total else 0.0,
    )


def write_jsonl(samples: List[Sample], path: Path) -> None:
    """写入 JSONL（仅 text / label）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(
                json.dumps({"text": s.text, "label": s.label}, ensure_ascii=False)
                + "\n"
            )
    logger.info("已写入 %d 条 -> %s", len(samples), path)


def create_demo_data(output_dir: Path, num_per_class: int = 50) -> None:
    """生成演示数据（无需下载）。"""
    human_templates = [
        "I think the weather is nice today, good for a walk.",
        "This article has an interesting point worth reading again.",
    ]
    ai_templates = [
        "In summary, this paper systematically analyzes the causes and solutions.",
        "Notably, the above method has good scalability and robustness in theory.",
    ]

    samples: List[Sample] = []
    for i in range(num_per_class):
        samples.append(
            Sample(
                text=f"{human_templates[i % len(human_templates)]} [#{i}]",
                label=LABEL_HUMAN,
            )
        )
        samples.append(
            Sample(
                text=f"{ai_templates[i % len(ai_templates)]} [#{i}]",
                label=LABEL_AI,
            )
        )

    train, val, test = split_dataset(samples, 0.7, 0.15, 0.15)
    write_jsonl(train, output_dir / "train.jsonl")
    write_jsonl(val, output_dir / "val.jsonl")
    write_jsonl(test, output_dir / "test.jsonl")
    print_split_stats("train", train)
    print_split_stats("val", val)
    print_split_stats("test", test)


def print_selected_datasets_info(keys: Sequence[str]) -> None:
    """打印本次选用的数据集说明。"""
    logger.info("=" * 60)
    logger.info("本次选用的数据集（已排除 M4、HC3）：")
    for key in keys:
        spec = LOADER_REGISTRY[key]
        logger.info(
            "  - %s | 来源: %s | 英文子集: %s",
            spec.display_name,
            spec.hf_id,
            spec.english_note,
        )
    logger.info("=" * 60)


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="从多个 AIGC 检测基准加载英文人类/ChatGPT 文本并导出 JSONL"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROCESSED_DIR,
        help="输出目录",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(SELECTED_DATASETS),
        choices=list(LOADER_REGISTRY.keys()),
        help="要加载的数据集（默认全部选用项）",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dedup", action="store_true", help="按文本去重")
    parser.add_argument(
        "--max_per_dataset",
        type=int,
        default=None,
        help="每个数据源最多采样条数（调试用，默认不限制）",
    )
    parser.add_argument(
        "--no_english_filter",
        action="store_true",
        help="不过滤非英文（默认仅保留英文）",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="生成本地演示数据，不下载远程数据集",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="任一数据集加载失败则终止（默认跳过失败项）",
    )
    parser.add_argument(
        "--include-multilingual",
        action="store_true",
        help="在默认五源之外并入小规模多语言数据（llmtrace, raid_ml, mage_ml）",
    )
    parser.add_argument(
        "--multilingual-only",
        action="store_true",
        help="仅下载多语言补充集（调试）",
    )
    parser.add_argument(
        "--reuse-jsonl-dir",
        type=Path,
        default=None,
        help="复用该目录下已有 train/val/test.jsonl，仅追加 --include-multilingual 数据源",
    )
    args = parser.parse_args()

    setup_hf_mirror()

    if args.demo:
        create_demo_data(args.output_dir)
        return

    if args.reuse_jsonl_dir:
        base_samples = load_samples_from_jsonl_dir(args.reuse_jsonl_dir)
        ml_keys = list(MULTILINGUAL_DATASETS)
        if args.datasets != list(SELECTED_DATASETS):
            ml_keys = [k for k in args.datasets if k in MULTILINGUAL_DATASETS]
        print_selected_datasets_info(ml_keys)
        english_only = not args.no_english_filter
        ml_samples = load_all_selected(
            ml_keys,
            english_only=english_only,
            max_per_dataset=args.max_per_dataset,
            skip_on_error=not args.strict,
        )
        samples = base_samples + ml_samples
        src_counter = Counter(s.source for s in samples)
        logger.info("合并后各来源样本数: %s", dict(src_counter))
    else:
        dataset_keys = list(args.datasets)
        if args.multilingual_only:
            dataset_keys = [k for k in MULTILINGUAL_DATASETS if k in LOADER_REGISTRY]
        elif args.include_multilingual:
            for key in MULTILINGUAL_DATASETS:
                if key not in dataset_keys:
                    dataset_keys.append(key)

        print_selected_datasets_info(dataset_keys)

        english_only = not args.no_english_filter
        samples = load_all_selected(
            dataset_keys,
            english_only=english_only,
            max_per_dataset=args.max_per_dataset,
            skip_on_error=not args.strict,
        )

    if not samples:
        logger.error(
            "未加载到任何样本。请检查网络、镜像、Kaggle 凭据或添加 --demo。"
        )
        return

    # 按来源统计
    src_counter = Counter(s.source for s in samples)
    logger.info("各数据源贡献样本数: %s", dict(src_counter))

    if args.dedup:
        samples = deduplicate_samples(samples)

    train, val, test = split_dataset(
        samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    write_jsonl(train, args.output_dir / "train.jsonl")
    write_jsonl(val, args.output_dir / "val.jsonl")
    write_jsonl(test, args.output_dir / "test.jsonl")

    logger.info("-" * 40)
    logger.info("划分结果统计（8:1:1 或自定义比例）:")
    print_split_stats("train", train)
    print_split_stats("val", val)
    print_split_stats("test", test)
    logger.info("数据已保存至 %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
