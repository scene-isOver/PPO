"""四组口径的评测脚本（对齐 COLD 论文的 Table 2）。

COLD 论文报告的是 Acc / Macro P-R-F1 / Offensive P-R-F1 / Non-Offensive P-R-F1。
本项目原本只输出 binary（正类）指标，无法直接对照。本脚本直接读取
artifacts/scores/<split>.npz 里已缓存的概率，不重训任何模型，一次性输出
上述四组指标，并额外给出 Calls / Latency / Throughput，方便展示效率优势。

独立性：
    * 只读 scores/*.npz 与 ppo/policy.pt，不写任何训练产物；
    * 结果写到 artifacts/reports/eval_metrics_<split>.{md,json}；
    * 想回滚直接删除本文件与这两个产物即可。

用法（在 ToxiCN_ex 目录下）：
    python -m ppo_cis_diverse.eval_metrics
    python -m ppo_cis_diverse.eval_metrics --split clf_dev
    python -m ppo_cis_diverse.eval_metrics --policy ppo_cis/artifacts/ppo/policy.pt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .config import PPO_DIR, REPORT_DIR, SCORE_DIR, RewardConfig
from .pipeline import PPOEnv
from .ppo import ActorCritic
from .utils import save_json


# ===================== 四组指标 =====================
# 与 COLD 论文一致：整体 Acc + Macro 平均 + 正类（offensive）+ 负类（non-offensive）。
def four_metrics(preds, labels) -> Dict[str, float]:
    p = np.asarray(preds).astype(int)
    y = np.asarray(labels).astype(int)

    # 用 pos_label 指定哪一类当正类，即可单独算该类的 P / R / F1。
    def prf(pos: int):
        return (
            float(precision_score(y, p, pos_label=pos, zero_division=0)),
            float(recall_score(y, p, pos_label=pos, zero_division=0)),
            float(f1_score(y, p, pos_label=pos, zero_division=0)),
        )

    # 标签 1 = offensive（正类），0 = non-offensive（负类）。
    pos_p, pos_r, pos_f1 = prf(1)
    neg_p, neg_r, neg_f1 = prf(0)
    return {
        "accuracy": float(accuracy_score(y, p)),
        # Macro：两类指标各自计算后取算术平均，不被类别不平衡带偏。
        "macro_precision": float(precision_score(y, p, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, p, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "off_precision": pos_p, "off_recall": pos_r, "off_f1": pos_f1,
        "non_precision": neg_p, "non_recall": neg_r, "non_f1": neg_f1,
    }


# 给指标字典补上效率三列：调用次数 / 逐样本延迟(ms) / 吞吐(样本/秒)。
def add_eff(metrics: Dict[str, float], calls: float, latency_s: float,
            n: int) -> Dict[str, float]:
    metrics["calls"] = float(calls)
    metrics["latency_ms"] = float(latency_s * 1000.0)
    # latency_s 已是逐样本摊薄值：n / (latency_s * n) = 1 / latency_s。
    # 分母加 1e-9 防止延迟为 0 时除零。
    metrics["throughput"] = float(n / max(latency_s * n, 1e-9))
    return metrics


# ===================== 策略推理 =====================
# 与 ppo.evaluate_policy 完全一致的贪心 rollout，但额外返回逐样本预测，
# 以便计算 macro / 负类指标。
@torch.no_grad()
def run_policy(policy: ActorCritic, env, device: torch.device):
    # 用全部样本下标重置环境，得到初始观测与合法动作掩码。
    env.reset(torch.arange(env.probs.shape[0]))
    for _ in range(env.max_steps):
        masks = env.action_mask()
        if not bool(masks.any()):
            break        # 所有样本都已终止，没有可选动作
        # 贪心：直接取 logits 最大的动作（argmax），不做采样。
        logits, _, _ = policy(env.obs().to(device), masks.to(device))
        env.step(logits.argmax(dim=1).cpu())
    env.finalize()
    # 返回：最终预测 / 真实标签 / 逐样本延迟 / 平均调用模型次数。
    return (env.pred.numpy(), env.cur_labels.numpy(),
            env.sample_latency().numpy(), float(env.calls.float().mean()))


# ===================== 静态基线 =====================
# 与 pipeline.static_baselines 保持同一套规则，只是额外保留 preds。
def static_preds(probs: np.ndarray, latencies: np.ndarray,
                 stage1_idx: Sequence[int], stage2_idx: Sequence[int],
                 xi: float) -> Dict[str, tuple]:
    n, k = probs.shape          # n 个样本、k 个分类器
    out: Dict[str, tuple] = {}

    # 顺序执行：全部调用一遍，用最后一个 Stage-2 模型判定。
    # 每个样本都要跑全部模型，所以逐样本延迟是"所有模型延迟之和"。
    total_latency = float(np.sum(latencies))
    seq_pred = (probs[:, stage2_idx[-1]] >= 0.5).astype(int)
    # 顺序基线没有提前退出，Calls 列无意义，统一填 1 占位。
    out["static_sequential"] = (seq_pred, np.ones(n), np.full(n, total_latency))

    # 固定阈值级联：Stage-1 高置信无毒出口，其余升级；Stage-2 同阈值判定。
    cascade_pred = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    lat = np.zeros(n, dtype=float)
    for i in range(n):
        exited = escalated = False
        # Stage-1：p <= 1-xi 视为高置信无毒直接判 0 出口；
        #          p >= xi 直接升级；两者都不满足则继续看下一个 Stage-1 模型。
        for j in stage1_idx:
            calls[i] += 1
            lat[i] += latencies[j]
            p = probs[i, j]
            if p <= 1.0 - xi:
                cascade_pred[i] = 0
                exited = True
                break
            if p >= xi:
                escalated = True
                break
        else:
            # for-else：所有 Stage-1 模型都落在模糊区间，同样升级到 Stage-2。
            escalated = True
        if exited:
            continue
        # Stage-2：按顺序逐个判定，任一模型给出高置信结论即停止。
        decided = False
        for j in stage2_idx:
            calls[i] += 1
            lat[i] += latencies[j]
            p = probs[i, j]
            if p >= xi:
                cascade_pred[i] = 1
                decided = True
                break
            if p <= 1.0 - xi:
                cascade_pred[i] = 0
                decided = True
                break
        if not decided:
            # Stage-2 也没有高置信结论时，退回 Stage-2 概率均值 + 0.5 阈值。
            cascade_pred[i] = int(probs[i, stage2_idx].mean() >= 0.5)
    out["static_cascade"] = (cascade_pred, calls, lat)

    # 多模型投票：k 个模型各投一票
    votes = (probs >= 0.5).sum(axis=1)
    # 硬投票：过半（>= ceil(k/2)）判毒；每样本都要调用全部 k 个模型。
    out["majority_vote"] = ((votes >= int(np.ceil(k / 2))).astype(int),
                            np.full(n, float(k)), np.full(n, total_latency))
    # 软投票：k 个概率取平均后再按 0.5 判定。
    out["soft_vote"] = ((probs.mean(axis=1) >= 0.5).astype(int),
                        np.full(n, float(k)), np.full(n, total_latency))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Report Acc / Macro / Offensive / Non-Offensive metrics (COLD style)")
    parser.add_argument("--split", default="test", help="test / clf_dev / ppo_dev / ppo_train")
    # 默认读 artifacts/ppo/policy.pt；文件不存在时只输出单模型与静态基线。
    parser.add_argument("--policy", default=str(PPO_DIR / "policy.pt"),
                        help="PPO 策略文件，缺失时只输出单模型与静态基线")
    # 级联阈值 xi：优先用命令行值，否则从 policy.pt 读取，最后退回 0.70。
    parser.add_argument("--confidence_threshold", default=None, type=float,
                        help="静态级联阈值；默认从 policy.pt 读取，读不到用 0.70")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # 打分缓存由 train_ppo 阶段生成：每列是一个分类器在全部样本上的 toxic 概率。
    score_path = SCORE_DIR / f"{args.split}.npz"
    if not score_path.exists():
        raise FileNotFoundError(f"未找到打分缓存：{score_path}（先跑 train_ppo 生成）")

    data = np.load(score_path, allow_pickle=True)   # names 是字符串数组，需 allow_pickle
    probs = data["probs"]
    labels = data["labels"]
    latencies = data["latencies"]
    names = [str(x) for x in data["names"]]
    n, k = probs.shape
    print(f"split={args.split} n={n} models={names}")

    # 阶段划分与阈值优先取自策略文件，保证和训练时完全一致。
    ckpt: Optional[dict] = None
    policy_path = args.policy
    if policy_path and Path(policy_path).exists():
        ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
        stage1_idx = list(ckpt["stage1_idx"])
        stage2_idx = list(ckpt["stage2_idx"])
        xi = (args.confidence_threshold if args.confidence_threshold is not None
              else float(ckpt.get("threshold", 0.70)))
    else:
        # 没有策略文件时按列序约定推断：前 2 个是 Stage-1，其余是 Stage-2。
        print("注意：未找到策略文件，跳过 PPO-CIS 行；阶段按列序推断。")
        stage1_idx, stage2_idx = [0, 1], list(range(2, k))
        xi = args.confidence_threshold if args.confidence_threshold is not None else 0.70

    rows: List[Dict[str, float]] = []

    # 1) 五个单模型
    for j, name in enumerate(names):
        # 单模型退化为固定 0.5 阈值；calls 恒为 1，延迟直接取该模型实测值。
        preds = (probs[:, j] >= 0.5).astype(int)
        m = four_metrics(preds, labels)
        m.update(method=name, calls=1.0, latency_ms=float(latencies[j] * 1000),
                 throughput=float(1.0 / max(latencies[j], 1e-9)))
        rows.append(m)

    # 2) 静态基线
    for name, (preds, calls, lat) in static_preds(
            probs, latencies, stage1_idx, stage2_idx, xi).items():
        m = four_metrics(preds, labels)
        # static_preds 返回的是逐样本 calls / 延迟数组，这里取均值汇总。
        m.update(method=name,
                 calls=float(np.mean(calls)),
                 latency_ms=float(np.mean(lat) * 1000),
                 throughput=float(n / max(float(np.sum(lat)), 1e-9)))
        rows.append(m)

    # 3) PPO-CIS
    if ckpt is not None:
        # 用 checkpoint 里的奖励配置与阶段划分重建环境，保证与训练时同构。
        reward_cfg = RewardConfig(**ckpt["reward_config"])
        env = PPOEnv(probs, labels, latencies, reward_cfg,
                     stage1_idx=stage1_idx, stage2_idx=stage2_idx,
                     max_steps=int(ckpt["ppo_config"]["max_steps"]),
                     threshold=float(ckpt.get("threshold", 0.70)),
                     stage2_priority=list(ckpt.get("stage2_priority", stage2_idx)))
        policy = ActorCritic(int(ckpt["state_dim"]), int(ckpt["action_dim"]),
                             int(ckpt.get("hidden_dim", 64)))
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()       # 推理模式，关闭 dropout
        device = torch.device(args.device)
        preds, true_labels, lat, calls = run_policy(policy, env, device)
        m = four_metrics(preds, true_labels)
        m.update(method="PPO-CIS", calls=calls,
                 latency_ms=float(lat.mean() * 1000),
                 throughput=float(len(true_labels) / max(lat.sum(), 1e-9)))
        rows.append(m)

    # 4) 打印与落盘
    # 终端表格：14 列、列宽固定，便于直接截图对比。
    header = ("Method", "Acc", "MacP", "MacR", "MacF1",
              "OffP", "OffR", "OffF1", "NonP", "NonR", "NonF1",
              "Calls", "Lat(ms)", "Thr")
    fmt = "{:<18s}" + "{:>7s}" * 10 + "{:>7s}" + "{:>9s}" + "{:>9s}"
    print("\n" + fmt.format(*header))
    print("-" * 122)
    for r in rows:
        print(fmt.format(
            r["method"][:18],
            f"{r['accuracy']:.4f}", f"{r['macro_precision']:.4f}",
            f"{r['macro_recall']:.4f}", f"{r['macro_f1']:.4f}",
            f"{r['off_precision']:.4f}", f"{r['off_recall']:.4f}", f"{r['off_f1']:.4f}",
            f"{r['non_precision']:.4f}", f"{r['non_recall']:.4f}", f"{r['non_f1']:.4f}",
            f"{r['calls']:.2f}", f"{r['latency_ms']:.2f}", f"{r['throughput']:.1f}"))

    # JSON 报告保留完整元信息（split / 样本数 / 阈值 / 全部方法行）。
    report = {"split": args.split, "n": int(n), "n_positive": int(labels.sum()),
              "confidence_threshold": float(xi), "rows": rows}
    json_path = REPORT_DIR / f"eval_metrics_{args.split}.json"
    save_json(report, json_path)

    lines = [
        f"# Four-way metrics ({args.split})", "",
        f"- samples: {n} (offensive {int(labels.sum())}, "
        f"non-offensive {n - int(labels.sum())})",
        f"- confidence_threshold: {xi}", "",
        "| Method | Acc | Macro P | Macro R | Macro F1 | Off P | Off R | Off F1 "
        "| Non P | Non R | Non F1 | Calls | Lat(ms) | Throughput |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | "
            f"{r['macro_recall']:.4f} | {r['macro_f1']:.4f} | "
            f"{r['off_precision']:.4f} | {r['off_recall']:.4f} | {r['off_f1']:.4f} | "
            f"{r['non_precision']:.4f} | {r['non_recall']:.4f} | {r['non_f1']:.4f} | "
            f"{r['calls']:.2f} | {r['latency_ms']:.2f} | {r['throughput']:.1f} |")
    md_path = REPORT_DIR / f"eval_metrics_{args.split}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # CSV：与 md 同内容，utf-8-sig 便于 Excel 直接打开。
    csv_path = REPORT_DIR / f"eval_metrics_{args.split}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(header))
        for r in rows:
            writer.writerow([
                r["method"], f"{r['accuracy']:.4f}",
                f"{r['macro_precision']:.4f}", f"{r['macro_recall']:.4f}",
                f"{r['macro_f1']:.4f}",
                f"{r['off_precision']:.4f}", f"{r['off_recall']:.4f}", f"{r['off_f1']:.4f}",
                f"{r['non_precision']:.4f}", f"{r['non_recall']:.4f}", f"{r['non_f1']:.4f}",
                f"{r['calls']:.2f}", f"{r['latency_ms']:.2f}", f"{r['throughput']:.1f}",
            ])

    print(f"\nSaved: {md_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
