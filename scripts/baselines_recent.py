"""近几年的三个级联基线（独立脚本，不改动主流程）。

本脚本只读 ``artifacts/scores/<split>.npz``，**不加载分类器、不重新推理、不重训**，
因此对现有实验没有任何副作用；不想要了直接删掉本文件即可。

实现的三个基线（均在同样的 5 个冻结分类器上运行，输出 pred / 调用数 / 延迟）：

1. 熵阈值级联（Entropy-threshold cascade）
   出处：UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing,
         arXiv:2605.18796, 2026（该文把熵阈值作为对照方法之一）。
   做法：已调用模型的融合概率 p̄ 若使二元熵低于阈值 h，就直接判定；否则继续调
         下一个模型；第一阶段耗尽仍不确定则升级。h 在验证集上网格搜索。

2. 共形级联（Conformal Cascade）
   出处：Conformal Cascade: Distribution-Free Accuracy Guarantees for
         Multi-Tier LLM Inference, arXiv:2607.25018, 2026。
   做法：用验证集按 (阶段, 调用个数) 校准非一致性分数 1-p(真实类) 的
         ⌈(n+1)(1-α)⌉/n 分位 q̂；测试时若预测集坍缩为单标签则接受，否则继续/升级。
         q̂ 由分位数给出，不需要手工阈值。

3. 学习型 deferral 策略（Online Cascade Learning 的简化版）
   出处：Online Cascade Learning for Efficient Inference over Streams, ICML 2024。
   做法：用验证集以模仿学习训练一个 3 类策略（继续调用 / 判有毒 / 判无毒），
         特征与 PPOEnv.obs 完全一致（β + 阶段位 + 7 个不确定性统计量），
         推理时在合法动作里取 argmax。用于回答“监督学习能否替代强化学习”。

用法（在仓库根目录，先跑过 train_ppo 生成 scores）：
    python scripts/baselines_recent.py
    python scripts/baselines_recent.py --calib_split ppo_dev --test_split test
    python scripts/baselines_recent.py --epochs 300

输出：
    终端打印对比表；另存 ``artifacts/reports/baselines_recent.json``（不动原有报告文件）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_cis.config import REPORT_DIR, SCORE_DIR, default_classifier_specs, stage_indices
from ppo_cis.utils import compute_metrics


# ---------------------------------------------------------------- 工具 -----

def load_scores(split: str) -> Dict[str, np.ndarray]:
    """读取打分缓存；缺失时给出明确提示，而不是静默返回空数据。"""
    path = SCORE_DIR / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"缺少打分缓存 {path}。先在训练机上跑一次 `python -m ppo_cis.train_ppo`，"
            f"它会对 ppo_train / ppo_dev / test 三个 split 打分并缓存。")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in ("probs", "labels", "latencies")}


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """二元熵，按 log2 归一化到 [0, 1]；p 越接近 0.5 熵越大。"""
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return -(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))


def metrics_of(preds: np.ndarray, labels: np.ndarray, latencies: np.ndarray,
               calls: np.ndarray) -> Dict[str, float]:
    """与 pipeline._metrics 同口径：分类指标 + 平均调用 + 平均延迟 + 吞吐。"""
    out = compute_metrics(preds, labels)
    out["avg_classifiers"] = float(np.mean(calls))
    out["avg_latency_ms"] = float(np.mean(latencies) * 1000.0)
    out["throughput"] = float(len(labels) / max(np.sum(latencies), 1e-9))
    return out


def mean_of(probs_row: np.ndarray, cols: Sequence[int]) -> float:
    """已调用模型的平均 p(toxic)；cols 为空时返回 0.5（中性）。"""
    if not cols:
        return 0.5
    return float(np.mean(probs_row[list(cols)]))


# ------------------------------------------------------- 基线 1：熵阈值 -----

def run_entropy_cascade(probs: np.ndarray, lat: np.ndarray,
                        s1: Sequence[int], s2: Sequence[int], h: float
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """熵阈值级联：融合概率的熵低于 h 就出口，否则继续调/升级。"""
    n = probs.shape[0]
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)

    for i in range(n):
        called_s1: List[int] = []
        decided = False
        # ---- 第一阶段：只允许“判无毒出口”，不确定就继续调小模型 ----
        for j in s1:
            called_s1.append(j)
            calls[i] += 1
            latency[i] += lat[j]
            p = mean_of(probs[i], called_s1)
            if binary_entropy(p) < h:
                if p < 0.5:
                    preds[i] = 0          # 高置信无毒 -> 出口
                    decided = True
                break                     # 高置信有毒 -> 立即升级，不再调剩余小模型
        if decided:
            continue

        # ---- 第二阶段：熵低于 h 直接判定，否则继续调大模型 ----
        called_s2: List[int] = []
        for j in s2:
            called_s2.append(j)
            calls[i] += 1
            latency[i] += lat[j]
            p = mean_of(probs[i], called_s2)
            if binary_entropy(p) < h:
                preds[i] = int(p >= 0.5)
                decided = True
                break
        if not decided:                   # 大模型用尽仍不确定：均值兜底
            preds[i] = int(mean_of(probs[i], s2) >= 0.5)

    return preds, calls, latency


# --------------------------------------------------------- 基线 2：共形 -----

def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """split conformal 的分位数 ⌈(n+1)(1-α)⌉/n，取“偏保守”的经验分位。"""
    n = len(scores)
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    idx = min(max(int(math.ceil(level * n)) - 1, 0), n - 1)
    return float(np.sort(scores)[idx])


def calibrate_conformal(probs: np.ndarray, labels: np.ndarray,
                        s1: Sequence[int], s2: Sequence[int], alpha: float
                        ) -> Dict[Tuple[int, int], float]:
    """按 (阶段, 已调用个数) 校准阈值；只用已调用模型的融合概率。"""
    qhat: Dict[Tuple[int, int], float] = {}
    for stage, cols in ((1, s1), (2, s2)):
        for k in range(1, len(cols) + 1):
            use = list(cols[:k])
            fused = probs[:, use].mean(axis=1)
            # 非一致性分数：真实标签上的 1-p，标签为 1 用 p，为 0 用 1-p
            p_true = np.where(labels == 1, fused, 1.0 - fused)
            qhat[(stage, k)] = _conformal_quantile(1.0 - p_true, alpha)
    return qhat


def run_conformal_cascade(probs: np.ndarray, lat: np.ndarray,
                          s1: Sequence[int], s2: Sequence[int],
                          qhat: Dict[Tuple[int, int], float]
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """共形级联：预测集坍缩为单标签才接受，否则继续。"""
    n = probs.shape[0]
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)

    for i in range(n):
        decided = False
        # ---- 第一阶段 ----
        for k, j in enumerate(s1, start=1):
            calls[i] += 1
            latency[i] += lat[j]
            p = float(probs[i, list(s1[:k])].mean())
            q = qhat[(1, k)]
            has1, has0 = (1.0 - p) <= q, p <= q       # 预测集成员
            if has1 and not has0:                      # 只含“有毒”-> 升级
                break
            if has0 and not has1:                      # 只含“无毒”-> 出口
                preds[i] = 0
                decided = True
                break
        if decided:
            continue

        # ---- 第二阶段 ----
        for k, j in enumerate(s2, start=1):
            calls[i] += 1
            latency[i] += lat[j]
            p = float(probs[i, list(s2[:k])].mean())
            q = qhat[(2, k)]
            has1, has0 = (1.0 - p) <= q, p <= q
            if has1 != has0:                           # 恰好坍缩成单标签
                preds[i] = 1 if has1 else 0
                decided = True
                break
        if not decided:
            preds[i] = int(float(probs[i, list(s2)].mean()) >= 0.5)

    return preds, calls, latency


# --------------------------------------------- 基线 3：学习型 deferral -----

K_ACTIONS = 4          # 0=调用本阶段下一个模型, 1=升级(仅第一阶段), 2=判有毒, 3=判无毒
CONTINUE, ESCALATE, TOXIC, NONTOXIC = 0, 1, 2, 3


def state_vector(p_row: np.ndarray, used: np.ndarray, stage: int) -> np.ndarray:
    """与 PPOEnv.obs 完全一致的 13 维状态：β(K) + 阶段位 + 7 个统计量。

    未调用位置填 -1；统计量只算已调用模型，保证与 PPO 看到的信息严格相同。
    """
    p = np.where(used, p_row, -1.0)
    cnt = float(used.sum())
    safe = max(cnt, 1.0)

    mean = float((np.clip(p, 0.0, None) * used).sum() / safe)
    if cnt > 0:
        max_p = float(np.clip(p[used].max(), 0.0, 1.0))
        min_p = float(np.clip(p[used].min(), 0.0, 1.0))
    else:
        max_p = min_p = 0.0
    rng = max(max_p - min_p, 0.0)
    entropy = float(binary_entropy(p[used]).sum() / safe) if cnt > 0 else 0.0
    if cnt >= 2:
        vals = p[used]
        diff = np.abs(vals[:, None] - vals[None, :])
        n_pairs = cnt * (cnt - 1.0)
        disagreement = float(diff.sum() / n_pairs)
    else:
        disagreement = 0.0
    used_ratio = cnt / float(len(p))

    return np.array([*p, 1.0 if stage == 2 else 0.0,
                     mean, max_p, min_p, rng, entropy, disagreement, used_ratio],
                    dtype=np.float32)


def collect_imitation_data(probs: np.ndarray, labels: np.ndarray,
                           s1: Sequence[int], s2: Sequence[int]
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """按“最早能正确判定”的专家规则生成 (状态, 动作) 样本。

    专家规则与真实环境的结构约束一致：第一阶段调用过模型后才能出口或升级，
    第二阶段调用过模型后才能判毒/判无毒；升级后“本阶段调用数”重置为 0。
    """
    states: List[np.ndarray] = []
    actions: List[int] = []
    max_len = 2 * (len(s1) + len(s2)) + 2      # 防御性上限，避免死循环

    for i in range(probs.shape[0]):
        y = int(labels[i])
        used = np.zeros(probs.shape[1], dtype=bool)
        stage, called = 1, 0

        for _ in range(max_len):
            cols = s1 if stage == 1 else s2
            uncalled = [j for j in cols if not used[j]]
            sv = state_vector(probs[i], used, stage)

            if called > 0:
                if stage == 2:                 # 第二阶段：直接给出真实标签
                    states.append(sv)
                    actions.append(TOXIC if y == 1 else NONTOXIC)
                    break
                if y == 0:                     # 第一阶段：真无毒 -> 出口
                    states.append(sv)
                    actions.append(NONTOXIC)
                    break
                # 第一阶段且真有毒：尽早升级，交给大模型判
                states.append(sv)
                actions.append(ESCALATE)
                stage, called = 2, 0
                continue

            if not uncalled:                   # 本阶段已无可调模型
                states.append(sv)
                if stage == 1:
                    actions.append(ESCALATE)
                    stage, called = 2, 0
                    continue
                actions.append(TOXIC if y == 1 else NONTOXIC)
                break

            states.append(sv)                  # 继续调本阶段的下一个模型
            actions.append(CONTINUE)
            used[uncalled[0]] = True
            called += 1

    return np.stack(states), np.asarray(actions, dtype=np.int64)


class DeferralPolicy(nn.Module):
    """3 类 deferral 策略：继续调用 / 判有毒 / 判无毒。"""

    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, K_ACTIONS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_imitation(states: np.ndarray, actions: np.ndarray, epochs: int,
                    lr: float, seed: int) -> DeferralPolicy:
    torch.manual_seed(seed)
    policy = DeferralPolicy(states.shape[1])
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    x = torch.from_numpy(states)
    y = torch.from_numpy(actions)
    # 类不平衡（“继续”远多于判定）时用逆频率权重，避免策略一味继续调用
    counts = np.bincount(actions, minlength=K_ACTIONS).astype(np.float64)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (K_ACTIONS * np.maximum(counts, 1)), 1.0),
                     dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(policy(x), y)
        loss.backward()
        opt.step()
    policy.eval()
    return policy


@torch.no_grad()
def run_learned_policy(policy: DeferralPolicy, probs: np.ndarray, lat: np.ndarray,
                       s1: Sequence[int], s2: Sequence[int]
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按学到的策略逐样本执行；与 PPOEnv 一样用结构约束屏蔽非法动作。"""
    n = probs.shape[0]
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)
    max_len = 2 * (len(s1) + len(s2)) + 2

    for i in range(n):
        used = np.zeros(probs.shape[1], dtype=bool)
        stage, called = 1, 0
        decided = False

        for _ in range(max_len):
            cols = s1 if stage == 1 else s2
            uncalled = [j for j in cols if not used[j]]
            sv = torch.from_numpy(state_vector(probs[i], used, stage)).unsqueeze(0)
            logits = policy(sv).squeeze(0).clone()
            # 结构约束：没有可调模型 -> 不能继续；未调用过 -> 不能判定；
            # 升级只在第一阶段且已调用过模型时合法；判有毒只在第二阶段合法
            if not uncalled:
                logits[CONTINUE] = -1e9
            if stage != 1 or called == 0:
                logits[ESCALATE] = -1e9
            if stage == 1:
                logits[TOXIC] = -1e9
            if called == 0:
                logits[TOXIC] = -1e9
                logits[NONTOXIC] = -1e9
            act = int(torch.argmax(logits).item())

            if act == NONTOXIC:
                preds[i] = 0
                decided = True
                break
            if act == TOXIC:
                preds[i] = 1
                decided = True
                break
            if act == ESCALATE:
                stage, called = 2, 0
                continue
            if not uncalled:                 # 兜底：本阶段调完只能升级
                stage, called = 2, 0
                continue
            used[uncalled[0]] = True
            calls[i] += 1
            latency[i] += lat[uncalled[0]]
            called += 1

        if not decided:
            preds[i] = int(float(probs[i, list(s2 if stage == 2 else s1)].mean()) >= 0.5)

    return preds, calls, latency


# ------------------------------------------------------------- 主流程 -----

def main() -> None:
    parser = argparse.ArgumentParser(description="近几年级联基线（只读打分缓存）")
    parser.add_argument("--calib_split", default="ppo_dev",
                        help="用于搜阈值/校准/训练策略的 split（默认 ppo_dev）")
    parser.add_argument("--test_split", default="test", help="评估用 split（默认 test）")
    parser.add_argument("--epochs", type=int, default=300, help="模仿学习训练轮数")
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="baselines_recent.json")
    args = parser.parse_args()

    specs = default_classifier_specs()
    s1, s2 = stage_indices(specs)
    print(f"Stage 1 列号: {s1}  Stage 2 列号: {s2}")

    calib = load_scores(args.calib_split)
    test = load_scores(args.test_split)
    print(f"校准集 {args.calib_split}: {len(calib['labels'])} 条；"
          f"测试集 {args.test_split}: {len(test['labels'])} 条")

    probs_c, labels_c = calib["probs"], calib["labels"]
    probs_t, labels_t, lat_t = test["probs"], test["labels"], test["latencies"]

    results: Dict[str, Dict[str, float]] = {}
    chosen: Dict[str, float] = {}

    # ---- 基线 1：熵阈值（在验证集上搜 h，F1 优先、调用数少者次之）----
    best = None
    for h in np.arange(0.10, 0.96, 0.05):
        preds, calls, latency = run_entropy_cascade(probs_c, calib["latencies"], s1, s2, float(h))
        m = metrics_of(preds, labels_c, latency, calls)
        key = (m["macro_f1"], -m["avg_classifiers"])
        if best is None or key > best[0]:
            best = (key, float(h))
    chosen["entropy_h"] = best[1]
    preds, calls, latency = run_entropy_cascade(probs_t, lat_t, s1, s2, best[1])
    results["entropy_cascade"] = metrics_of(preds, labels_t, latency, calls)

    # ---- 基线 2：共形级联（在验证集上选 α）----
    best = None
    for alpha in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        qhat = calibrate_conformal(probs_c, labels_c, s1, s2, alpha)
        preds, calls, latency = run_conformal_cascade(probs_c, calib["latencies"], s1, s2, qhat)
        m = metrics_of(preds, labels_c, latency, calls)
        key = (m["macro_f1"], -m["avg_classifiers"])
        if best is None or key > best[0]:
            best = (key, alpha)
    chosen["conformal_alpha"] = float(best[1])
    qhat = calibrate_conformal(probs_c, labels_c, s1, s2, best[1])
    preds, calls, latency = run_conformal_cascade(probs_t, lat_t, s1, s2, qhat)
    results["conformal_cascade"] = metrics_of(preds, labels_t, latency, calls)

    # ---- 基线 3：学习型 deferral（模仿学习，验证集训练、测试集评估）----
    states, actions = collect_imitation_data(probs_c, labels_c, s1, s2)
    policy = train_imitation(states, actions, args.epochs, args.lr, args.seed)
    preds, calls, latency = run_learned_policy(policy, probs_t, lat_t, s1, s2)
    results["learned_deferral"] = metrics_of(preds, labels_t, latency, calls)
    chosen["imitation_samples"] = float(len(actions))

    # ---- 打印 ----
    header = (f"{'Method':<22s}{'Acc':>8s}{'MacF1':>8s}{'OffF1':>8s}"
              f"{'NonF1':>8s}{'Calls':>7s}{'Lat(ms)':>10s}{'Thr':>9s}")
    print("\n" + header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<22s}{m.get('accuracy', 0):>8.4f}{m.get('macro_f1', 0):>8.4f}"
              f"{m.get('f1', 0):>8.4f}{m.get('non_f1', 0):>8.4f}"
              f"{m.get('avg_classifiers', 0):>7.2f}{m.get('avg_latency_ms', 0):>10.2f}"
              f"{m.get('throughput', 0):>9.1f}")

    payload = {"config": {"calib_split": args.calib_split, "test_split": args.test_split,
                          "imitation_epochs": args.epochs, "seed": args.seed},
               "chosen": chosen, "results": results}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / args.out
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
