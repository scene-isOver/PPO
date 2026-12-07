"""Small shared helpers (metrics, JSON, AMP, latency)."""
from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


# ===================== 指标计算 =====================
# 全项目唯一的指标入口：传入 0/1 预测和标签，返回 Acc / Prec / Rec / F1 / FNR / FPR。
# 单分类器、PPO-CIS、各静态基线的准确率都最终走这里，保证口径一致。
def compute_metrics(preds, labels) -> Dict[str, float]:
    # 统一转成 int 数组，避免 list / numpy 标量 / torch 张量混用时比较出错。
    preds = np.asarray(preds).astype(int)
    labels = np.asarray(labels).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        # binary 口径：标签 1 为正类（toxic）；zero_division=0 避免分母为 0 时报错。
        "precision": float(precision_score(labels, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="binary", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="binary", zero_division=0)),
        # FNR = 漏报率：真阳被误判为 0 的比例；分母 max(...,1) 防止无正类时除零。
        "fnr": float(((preds == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1)),
        # FPR = 误报率：真阴被误判为 1 的比例；同样做除零保护。
        "fpr": float(((preds == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1)),
    }


# JSON 落盘 / 读取：metrics.json 与 results.json 都用这一对函数。
def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)   # 目标目录不存在时自动创建
    with open(path, "w", encoding="utf-8") as f:
        # ensure_ascii=False 保留中文原文，indent=2 便于人工查看与 git diff。
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)      # 直接返回解析后的 Python 对象


# 统一前向入口：五个分类器的调用签名一致，有 knowledge ids 时一并传入。
def forward_classifier(model, batch, device) -> torch.Tensor:
    """Run a classifier on one batch, forwarding knowledge ids when present."""
    kwargs = {}
    # 只有 batch 里带知识 id 才传：普通分类器不该收到这两个关键字参数。
    if "toxic_ids" in batch:
        kwargs["toxic_ids"] = batch["toxic_ids"].to(device)
    if "stance_ids" in batch:
        kwargs["stance_ids"] = batch["stance_ids"].to(device)
    # input_ids / attention_mask 搬到目标设备后前向，返回 logits。
    return model(batch["input_ids"].to(device),
                 batch["attention_mask"].to(device), **kwargs)


# ===================== 设备 / 混合精度 =====================
# get_device 解析 auto/cuda/cpu；amp_context 与 grad_scaler 只在 CUDA 下真正生效。
def get_device(name: Optional[str] = None) -> torch.device:
    # 显式指定且不是 auto 时直接采用；否则自动挑 CUDA，挑不到就回 CPU。
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_context(device: torch.device):
    # CUDA 下启用 fp16 autocast；CPU 用 nullcontext 占位，调用方无需写分支。
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def grad_scaler(device: torch.device):
    if device.type != "cuda":
        return None      # CPU 训练不需要 GradScaler
    try:
        return torch.amp.GradScaler("cuda")     # torch >= 2.3 的新接口
    except (AttributeError, TypeError):     # torch < 2.3
        return torch.cuda.amp.GradScaler()  # 旧接口兜底


# 单模型延迟/吞吐测量：先预热 3 个 batch，再最多计时 20 个 batch，
# 最后按样本数摊薄成单样本延迟（即 metrics.json 里的 latency_sec / throughput）。
def measure_latency(model, loader, device: torch.device,
                    max_batches: int = 20, warmup_batches: int = 3) -> Dict[str, float]:
    """Measure single-sample latency and throughput with the real batch size."""
    model.eval()        # 切到推理模式，关闭 dropout 与 BN 统计更新
    # 只有 CUDA 的 kernel 是异步的，需要 synchronize 才能测到真实耗时。
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    with torch.no_grad():
        # 预热：前几个 batch 会触发显存分配 / kernel 编译，不计入计时。
        for i, batch in enumerate(loader):
            with amp_context(device):
                forward_classifier(model, batch, device)
            if i + 1 >= warmup_batches:
                break
        sync()
        start = time.perf_counter()
        n_samples = 0
        # 正式计时：最多算 max_batches 个 batch，累加真实样本数（末批可能不满）。
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            with amp_context(device):
                forward_classifier(model, batch, device)
            n_samples += batch["input_ids"].size(0)
        sync()
        elapsed = time.perf_counter() - start

    latency = elapsed / max(n_samples, 1)     # 摊薄到单样本，n_samples=0 时防除零
    return {
        "latency_sec": float(latency),
        "latency_ms": float(latency * 1000),
        "throughput": float(1.0 / max(latency, 1e-12)),   # 每秒可处理样本数
        "measured_samples": int(n_samples),
    }
