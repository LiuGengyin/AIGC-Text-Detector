"""
AIGC 文本二分类训练脚本。

支持命令行参数与 YAML 配置文件；混合精度、梯度累积、按验证 F1 保存最佳模型；
CUDA OOM 时自动减小 batch size。

用法（项目根目录）::

    python -m src.train --config configs/train_config.yaml
    python -m src.train --train_path data/processed/train.jsonl --output_dir outputs/run1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# 支持 ``python src/train.py`` 从项目根目录直接运行
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast  # type: ignore[attr-defined]
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from src.data_loader import DataConfig, build_datasets, create_dataloader
from src.model import (
    DEFAULT_MODEL_NAME,
    DEFAULT_NUM_LABELS,
    AIGCDetector,
    load_tokenizer,
)

class _FlushingStreamHandler(logging.StreamHandler):
    """重定向到文件时也尽量即时落盘。"""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()
        stream = getattr(self, "stream", None)
        if stream is not None and hasattr(stream, "fileno"):
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[_FlushingStreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger(__name__)

PROGRESS_FILENAME = "training_progress.json"

PROJECT_ROOT = _PROJECT_ROOT


@dataclass
class TrainConfig:
    """训练超参数（可由 YAML 或命令行填充）。"""

    model_name: str = DEFAULT_MODEL_NAME
    num_labels: int = DEFAULT_NUM_LABELS
    train_path: Path = field(default_factory=lambda: Path("data/processed/train.jsonl"))
    val_path: Path = field(default_factory=lambda: Path("data/processed/val.jsonl"))
    output_dir: Path = field(default_factory=lambda: Path("outputs/default"))
    max_length: int = 512
    batch_size: int = 8
    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 2
    use_amp: bool = True
    eval_steps: int = 0
    seed: int = 42
    num_workers: int = 0
    use_wandb: bool = False
    wandb_project: str = "AIGC-Text-Detector"
    wandb_run_name: Optional[str] = None
    min_batch_size: int = 1
    # 验证 F1 连续 N 个 epoch 不提升则停止；0 表示不早停
    early_stopping_patience: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """转为可序列化字典（用于 wandb / 保存 YAML）。"""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        return d

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "TrainConfig":
        """从 YAML 文件加载配置。"""
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        """从字典构造，忽略未知键。"""
        path_fields = {"train_path", "val_path", "output_dir"}
        kwargs: Dict[str, Any] = {}
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        for key, value in data.items():
            if key not in field_names or value is None:
                continue
            if key in path_fields:
                kwargs[key] = Path(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)


def write_training_progress(
    path: Path,
    *,
    status: str,
    epoch: int,
    num_epochs: int,
    micro_step: int,
    micro_steps_total: int,
    global_step: int = 0,
    loss: Optional[float] = None,
    best_f1: Optional[float] = None,
    message: str = "",
) -> None:
    """
    写入可实时查看的进度文件（原子替换，避免读到半截 JSON）。

    另开终端执行 ``Get-Content outputs/.../training_progress.json -Wait`` 即可刷新。
    """
    payload: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "status": status,
        "epoch": epoch,
        "num_epochs": num_epochs,
        "micro_step": micro_step,
        "micro_steps_total": micro_steps_total,
        "progress_pct": round(100.0 * micro_step / max(micro_steps_total, 1), 2),
        "global_step": global_step,
        "loss": loss,
        "best_f1": best_f1,
        "message": message,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def set_seed(seed: int) -> None:
    """固定随机种子，保证实验可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """优先使用 CUDA（如 GTX 4070）。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def is_cuda_oom(exc: BaseException) -> bool:
    """判断异常是否为 CUDA 显存不足。"""
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in msg or "cuda error: out of memory" in msg
    )


def empty_cuda_cache() -> None:
    """释放未使用的 GPU 缓存。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(
    model: AIGCDetector,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, float]:
    """
    在验证集上计算损失与分类指标。

    Returns:
        eval_loss, accuracy, precision, recall, f1
    """
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    total_loss = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="验证中", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with autocast(
            device.type,
            enabled=use_amp and device.type == "cuda",
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        total_loss += float(outputs["loss"].item())
        num_batches += 1
        preds = torch.argmax(outputs["logits"], dim=-1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy().tolist())

    return {
        "eval_loss": total_loss / max(num_batches, 1),
        "accuracy": float(accuracy_score(all_labels, all_preds)),
        "precision": float(
            precision_score(all_labels, all_preds, average="binary", zero_division=0)
        ),
        "recall": float(
            recall_score(all_labels, all_preds, average="binary", zero_division=0)
        ),
        "f1": float(f1_score(all_labels, all_preds, average="binary", zero_division=0)),
    }


def log_metrics(prefix: str, metrics: Dict[str, float], epoch: Optional[int] = None) -> None:
    """实时打印指标（中文）。"""
    ep = f"Epoch {epoch} " if epoch is not None else ""
    logger.info(
        "%s%s| loss=%.4f acc=%.4f precision=%.4f recall=%.4f f1=%.4f",
        ep,
        prefix,
        metrics.get("eval_loss", 0.0),
        metrics.get("accuracy", 0.0),
        metrics.get("precision", 0.0),
        metrics.get("recall", 0.0),
        metrics.get("f1", 0.0),
    )


def wandb_log(metrics: Dict[str, float], step: int, prefix: str = "eval") -> None:
    """将指标写入 Weights & Biases。"""
    import wandb

    wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=step)


def save_checkpoint(
    model: AIGCDetector,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: Path,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    """保存模型权重、分词器与验证指标文本。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    if metrics is not None:
        with (output_dir / "eval_metrics.txt").open("w", encoding="utf-8") as f:
            for k, v in metrics.items():
                f.write(f"{k}: {v}\n")
    logger.info("已保存 checkpoint -> %s", output_dir.resolve())


def build_optimizer_and_scheduler(
    model: AIGCDetector,
    train_loader: DataLoader,
    config: TrainConfig,
) -> Tuple[AdamW, LRScheduler]:
    """构建 AdamW 与线性 warmup 学习率调度器。"""
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = max(
        len(train_loader) // max(config.gradient_accumulation_steps, 1), 1
    )
    total_steps = steps_per_epoch * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_steps, 1),
    )
    logger.info(
        "学习率调度: total_steps=%d, warmup_steps=%d (ratio=%.2f)",
        total_steps,
        warmup_steps,
        config.warmup_ratio,
    )
    return optimizer, scheduler


def train_one_epoch(
    model: AIGCDetector,
    train_loader: DataLoader,
    optimizer: AdamW,
    scheduler: LRScheduler,
    device: torch.device,
    config: TrainConfig,
    scaler: GradScaler,
    epoch: int,
    global_step: int,
    val_loader: Optional[DataLoader] = None,
    progress_path: Optional[Path] = None,
    best_f1: float = -1.0,
) -> Tuple[int, float]:
    """
    训练单个 epoch。

    Returns:
        (global_step, 本 epoch 平均训练损失)
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)

    accum_steps = max(config.gradient_accumulation_steps, 1)
    epoch_loss_sum = 0.0
    epoch_loss_count = 0
    micro_loss_accum = 0.0

    # 后台/重定向 stdout 时 tqdm 每条 batch 刷新，易导致管道阻塞或日志停在 ~50% 处看似卡死
    disable_tqdm = os.environ.get("DISABLE_TQDM", "").lower() in ("1", "true", "yes")
    if not disable_tqdm:
        try:
            disable_tqdm = not sys.stdout.isatty()
        except Exception:
            disable_tqdm = True
    log_every = max(len(train_loader) // 20, 500)
    progress_file_every = max(len(train_loader) // 200, 50)
    micro_total = len(train_loader)

    if progress_path is not None:
        write_training_progress(
            progress_path,
            status="training",
            epoch=epoch + 1,
            num_epochs=config.num_epochs,
            micro_step=0,
            micro_steps_total=micro_total,
            global_step=global_step,
            best_f1=best_f1 if best_f1 >= 0 else None,
            message="epoch started",
        )

    progress = tqdm(
        train_loader,
        desc=f"训练 Epoch {epoch + 1}/{config.num_epochs}",
        leave=True,
        disable=disable_tqdm,
        miniters=max(len(train_loader) // 100, 100),
    )

    for step, batch in enumerate(progress):
        # 1) 将 batch 搬到 GPU（或 CPU）
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        # 2) 前向 + FP16：autocast 在 CUDA 上用半精度算子，降低显存、提高吞吐
        with autocast(
            device.type,
            enabled=config.use_amp and device.type == "cuda",
        ):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            # 3) 损失按累积步数缩放，使多步累积后的梯度等价于更大 batch
            loss = outputs["loss"] / accum_steps

        # 4) 反向传播（AMP 路径用 GradScaler 防止半精度下溢）
        if config.use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
        else:
            loss.backward()

        step_loss = float(outputs["loss"].item())
        micro_loss_accum += step_loss
        epoch_loss_sum += step_loss
        epoch_loss_count += 1

        # 5) 每 accum_steps 步才真正更新参数（梯度累积）
        if (step + 1) % accum_steps != 0:
            continue

        if config.use_amp and device.type == "cuda":
            scaler.unscale_(optimizer)
            # 6) 梯度裁剪，防止梯度爆炸导致 loss NaN
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

        # 7) 线性 warmup 调度：每个优化步更新一次学习率
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        progress.set_postfix(loss=f"{micro_loss_accum / accum_steps:.4f}")
        micro_loss_accum = 0.0

        if global_step % log_every == 0 or global_step == 1:
            logger.info(
                "训练进度 epoch=%d step=%d/%d (%.1f%%) loss=%.4f",
                epoch + 1,
                step + 1,
                len(train_loader),
                100.0 * (step + 1) / max(len(train_loader), 1),
                step_loss,
            )

        if progress_path is not None and (
            (step + 1) % progress_file_every == 0 or step + 1 == micro_total
        ):
            write_training_progress(
                progress_path,
                status="training",
                epoch=epoch + 1,
                num_epochs=config.num_epochs,
                micro_step=step + 1,
                micro_steps_total=micro_total,
                global_step=global_step,
                loss=step_loss,
                best_f1=best_f1 if best_f1 >= 0 else None,
            )

        if config.use_wandb:
            import wandb

            wandb.log(
                {"train/loss": step_loss, "train/lr": scheduler.get_last_lr()[0]},
                step=global_step,
            )

        # 8) 可选：训练中途按步数验证（eval_steps=0 时跳过）
        if (
            val_loader is not None
            and config.eval_steps > 0
            and global_step % config.eval_steps == 0
        ):
            mid_metrics = evaluate(model, val_loader, device, use_amp=config.use_amp)
            log_metrics("中途验证 ", mid_metrics)
            model.train()
            if config.use_wandb:
                wandb_log(mid_metrics, global_step)

    avg_epoch_loss = epoch_loss_sum / max(epoch_loss_count, 1)
    return global_step, avg_epoch_loss


class Trainer:
    """封装完整训练流程，含 OOM 自动降 batch 与最佳模型保存。"""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.device = get_device()
        self.tokenizer: Optional[PreTrainedTokenizerBase] = None
        self.model: Optional[AIGCDetector] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.optimizer: Optional[AdamW] = None
        self.scheduler: Optional[LRScheduler] = None
        self.scaler: Optional[GradScaler] = None
        self.current_batch_size = config.batch_size

    def _resolve_path(self, p: Path) -> Path:
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p

    def _resolve_model_name(self) -> str:
        """将相对路径解析为项目根下的 checkpoint 目录。"""
        name = self.config.model_name
        path = Path(name)
        if path.is_absolute():
            return str(path)
        candidate = PROJECT_ROOT / path
        if candidate.exists() and (candidate / "config.json").exists():
            return str(candidate)
        return name

    def setup_data(self) -> None:
        """加载数据集并构建 DataLoader。"""
        cfg = self.config
        cfg.train_path = self._resolve_path(cfg.train_path)
        cfg.val_path = self._resolve_path(cfg.val_path)
        cfg.output_dir = self._resolve_path(cfg.output_dir)

        self.tokenizer = load_tokenizer(cfg.model_name)
        data_config = DataConfig(
            train_path=cfg.train_path,
            val_path=cfg.val_path,
            max_length=cfg.max_length,
            batch_size=self.current_batch_size,
            num_workers=cfg.num_workers,
        )
        train_ds, val_ds = build_datasets(data_config, self.tokenizer)

        if len(train_ds) == 0:
            raise FileNotFoundError(
                f"训练集为空，请检查路径或先运行 prepare_data.py: {cfg.train_path}"
            )

        self.train_loader = create_dataloader(
            train_ds,
            batch_size=self.current_batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
        )
        self.val_loader = None
        if val_ds is not None and len(val_ds) > 0:
            self.val_loader = create_dataloader(
                val_ds,
                batch_size=self.current_batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
            )

        logger.info(
            "数据就绪 | train=%d batch_size=%d | val=%s",
            len(train_ds),
            self.current_batch_size,
            len(val_ds) if val_ds else "无",
        )

    def setup_model(self) -> None:
        """加载预训练分类模型并放到目标设备。"""
        cfg = self.config
        model_name = self._resolve_model_name()
        logger.info("加载模型权重: %s", model_name)
        self.model = AIGCDetector.from_pretrained(
            model_name_or_path=model_name,
            num_labels=cfg.num_labels,
            device=self.device,
        )
        self.scaler = GradScaler(
            self.device.type,
            enabled=cfg.use_amp and self.device.type == "cuda",
        )
        self.optimizer, self.scheduler = build_optimizer_and_scheduler(
            self.model, self.train_loader, cfg
        )

    def rebuild_after_oom(self) -> bool:
        """
        CUDA OOM 后将 batch_size 减半并重建 DataLoader。

        Returns:
            是否成功降级（False 表示已到下限仍 OOM）。
        """
        if self.current_batch_size <= self.config.min_batch_size:
            return False
        new_bs = max(self.current_batch_size // 2, self.config.min_batch_size)
        if new_bs >= self.current_batch_size:
            return False

        self.current_batch_size = new_bs
        empty_cuda_cache()
        logger.warning(
            "检测到 CUDA 显存不足 (OOM)，已将 batch_size 降为 %d。"
            "若仍 OOM，请减小 max_length 或关闭其他占显存程序。",
            self.current_batch_size,
        )
        self.setup_data()
        if self.model is not None and self.optimizer is not None:
            self.optimizer, self.scheduler = build_optimizer_and_scheduler(
                self.model, self.train_loader, self.config
            )
        return True

    def run(self) -> Dict[str, float]:
        """执行训练；OOM 时自动减小 batch 并重试当前 epoch。"""
        cfg = self.config
        set_seed(cfg.seed)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        with (cfg.output_dir / "train_config_used.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)

        logger.info("设备: %s | AMP(FP16): %s", self.device, cfg.use_amp and self.device.type == "cuda")
        logger.info(
            "超参 | batch=%d accum=%d (等效=%d) lr=%g epochs=%d early_stop=%d",
            self.current_batch_size,
            cfg.gradient_accumulation_steps,
            self.current_batch_size * cfg.gradient_accumulation_steps,
            cfg.learning_rate,
            cfg.num_epochs,
            cfg.early_stopping_patience,
        )

        if cfg.use_wandb:
            import wandb

            wandb.init(
                project=cfg.wandb_project,
                name=cfg.wandb_run_name,
                config=cfg.to_dict(),
            )

        self.setup_data()
        self.setup_model()

        assert self.model is not None
        assert self.train_loader is not None
        assert self.optimizer is not None
        assert self.scheduler is not None
        assert self.scaler is not None

        global_step = 0
        best_f1 = -1.0
        epochs_without_improve = 0
        final_metrics: Dict[str, float] = {}

        progress_path = cfg.output_dir / PROGRESS_FILENAME
        epoch = 0
        while epoch < cfg.num_epochs:
            try:
                global_step, avg_loss = train_one_epoch(
                    model=self.model,
                    train_loader=self.train_loader,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    device=self.device,
                    config=cfg,
                    scaler=self.scaler,
                    epoch=epoch,
                    global_step=global_step,
                    val_loader=self.val_loader if cfg.eval_steps > 0 else None,
                    progress_path=progress_path,
                    best_f1=best_f1,
                )
                logger.info(
                    "Epoch %d/%d 训练结束 | 平均 loss=%.4f",
                    epoch + 1,
                    cfg.num_epochs,
                    avg_loss,
                )
                write_training_progress(
                    progress_path,
                    status="validating",
                    epoch=epoch + 1,
                    num_epochs=cfg.num_epochs,
                    micro_step=len(self.train_loader),
                    micro_steps_total=len(self.train_loader),
                    global_step=global_step,
                    loss=avg_loss,
                    best_f1=best_f1 if best_f1 >= 0 else None,
                    message="running validation",
                )

                if self.val_loader is not None:
                    final_metrics = evaluate(
                        self.model, self.val_loader, self.device, use_amp=cfg.use_amp
                    )
                    log_metrics("验证 ", final_metrics, epoch=epoch + 1)

                    if cfg.use_wandb:
                        wandb_log(final_metrics, global_step, prefix="eval")

                    current_f1 = final_metrics.get("f1", 0.0)
                    if current_f1 > best_f1:
                        best_f1 = current_f1
                        epochs_without_improve = 0
                        save_checkpoint(
                            self.model,
                            self.tokenizer,
                            cfg.output_dir / "best",
                            metrics=final_metrics,
                        )
                        logger.info("新的最佳模型 (F1=%.4f) 已写入 best/", best_f1)
                    else:
                        epochs_without_improve += 1
                        if (
                            cfg.early_stopping_patience > 0
                            and epochs_without_improve >= cfg.early_stopping_patience
                        ):
                            logger.info(
                                "早停触发：验证 F1 已连续 %d 个 epoch 未超过最佳 %.4f",
                                epochs_without_improve,
                                best_f1,
                            )
                            epoch = cfg.num_epochs
                            break

                epoch += 1

            except RuntimeError as exc:
                if is_cuda_oom(exc):
                    if self.rebuild_after_oom():
                        continue
                    logger.error("batch_size 已降至下限仍 OOM，请手动减小 max_length 或 batch_size。")
                raise

        save_checkpoint(
            self.model,
            self.tokenizer,
            cfg.output_dir / "last",
            metrics=final_metrics,
        )
        write_training_progress(
            progress_path,
            status="finished",
            epoch=cfg.num_epochs,
            num_epochs=cfg.num_epochs,
            micro_step=len(self.train_loader),
            micro_steps_total=len(self.train_loader),
            global_step=global_step,
            best_f1=best_f1 if best_f1 >= 0 else None,
            message="training complete",
        )
        logger.info("训练完成 | 最佳验证 F1=%.4f | 输出目录: %s", best_f1, cfg.output_dir)

        if cfg.use_wandb:
            import wandb

            wandb.finish()

        return final_metrics


def parse_args() -> TrainConfig:
    """解析命令行；若提供 --config 则先加载 YAML，再由 CLI 覆盖。"""
    parser = argparse.ArgumentParser(description="AIGC 文本二分类训练")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML 配置文件路径（见 configs/train_config.yaml）",
    )
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--num_labels", type=int, default=None)
    parser.add_argument("--train_path", type=Path, default=None)
    parser.add_argument("--val_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", "--epochs", type=int, default=None, dest="num_epochs")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--min_batch_size", type=int, default=None)
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=None,
        help="验证 F1 连续 N 轮不提升则停止，0 为关闭",
    )
    parser.add_argument("--no_amp", action="store_true", help="禁用 FP16 混合精度")
    parser.add_argument("--use_wandb", action="store_true", help="启用 Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    args = parser.parse_args()

    if args.config is not None:
        config = TrainConfig.from_yaml(args.config)
    else:
        config = TrainConfig()

    overrides = {
        "model_name": args.model_name,
        "num_labels": args.num_labels,
        "train_path": args.train_path,
        "val_path": args.val_path,
        "output_dir": args.output_dir,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "eval_steps": args.eval_steps,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "min_batch_size": args.min_batch_size,
        "early_stopping_patience": args.early_stopping_patience,
        "wandb_project": args.wandb_project,
        "wandb_run_name": args.wandb_run_name,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)

    if args.no_amp:
        config.use_amp = False
    if args.use_wandb:
        config.use_wandb = True

    return config


def run_training(config: TrainConfig) -> Dict[str, float]:
    """训练入口（供外部脚本调用）。"""
    return Trainer(config).run()


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # 重定向到 train.log 时避免整块缓冲；等价于 python -u
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    config = parse_args()
    run_training(config)


if __name__ == "__main__":
    main()
