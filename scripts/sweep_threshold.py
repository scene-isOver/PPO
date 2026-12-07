"""扫 PPO-CIS 的置信阈值 τ，打印整张表，用来观察 τ 对准确率与吞吐的影响。

脚本只读 ``policy.pt`` 和 ``scores/<split>.npz``，不加载分类器、不重训 PPO。
只输出扫表，不自动挑 τ：样本量下准确率的标准误约 0.8~1.3pp，相邻 τ 的
差异大多落在噪声里，正式结果仍用 checkpoint 中事先固定的 τ。

用法（在 ToxiCN_ex 目录下，先跑过 train_ppo）：
    python -m ppo_cis.sweep_threshold
    python -m ppo_cis.sweep_threshold --grid 0.55:0.85:0.05
    python -m ppo_cis.sweep_threshold --select_split clf_dev --report_split test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_cis.config import PPO_DIR, RewardConfig, SCORE_DIR
from ppo_cis.pipeline import PPOEnv
from ppo_cis.ppo import ActorCritic, evaluate_policy
from ppo_cis.utils import get_device

# 最终完整指标表的字段顺序，与 evaluate_policy 返回的键保持一致。
METRIC_KEYS = ("accuracy", "precision", "recall", "f1",
               "avg_classifiers", "avg_latency_ms", "throughput")


def load_scores(split: str) -> Dict[str, np.ndarray]:
    """直接读打分缓存，不触发任何模型推理。"""
    path = SCORE_DIR / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"缺少打分缓存 {path}。先跑一次 train_ppo（会生成 ppo_train/test），"
            f"或运行 fit_temperature 生成 clf_dev。"
        )
    data = np.load(path, allow_pickle=True)   # npz 内 names 为 object 数组
    # 只取扫描需要的三个数组，names 不参与阈值评估。
    return {"probs": data["probs"], "labels": data["labels"],
            "latencies": data["latencies"]}


def parse_grid(text: str) -> List[float]:
    """解析 ``low:high:step`` 形式的阈值网格。"""
    low, high, step = (float(x) for x in text.split(":"))
    values = []
    v = low
    # +1e-9 抵消浮点累加误差，否则 0.85 可能因 0.849999... 被漏掉。
    while v <= high + 1e-9:
        values.append(round(v, 4))     # 去掉 0.7000000001 这类浮点尾数
        v += step
    return values


def build_env(scores: Dict[str, np.ndarray], reward_cfg: RewardConfig,
              threshold: float, ckpt: Dict) -> PPOEnv:
    s1 = ckpt["stage1_idx"]
    s2 = ckpt["stage2_idx"]
    # 用 checkpoint 中冻结的 stage 索引 / max_steps 重建环境，保证动作空间与训练时一致；
    # 只替换 threshold，这样不同 τ 的评估结果才可直接比较。
    return PPOEnv(scores["probs"], scores["labels"], scores["latencies"],
                  reward_cfg, stage1_idx=s1, stage2_idx=s2,
                  max_steps=ckpt["ppo_config"].get("max_steps", 8),
                  threshold=threshold,
                  stage2_priority=ckpt.get("stage2_priority") or s2)


def print_header(title: str) -> None:
    print("\n" + title)
    # 固定列宽，输出可直接粘进论文或终端对比表。
    print("{:>6s}{:>9s}{:>9s}{:>9s}{:>9s}{:>8s}{:>11s}{:>12s}".format(
        "tau", "Acc", "Prec", "Rec", "F1", "Calls", "Lat(ms)", "Thr"))


def print_row(label: str, metrics: Dict[str, float]) -> None:
    print("{:>6s}{:>9.4f}{:>9.4f}{:>9.4f}{:>9.4f}{:>8.2f}{:>11.2f}{:>12.1f}".format(
        label, metrics["accuracy"], metrics["precision"], metrics["recall"],
        metrics["f1"], metrics["avg_classifiers"], metrics["avg_latency_ms"],
        metrics["throughput"]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep the PPO-CIS confidence threshold on a validation split")
    parser.add_argument("--policy", default=str(PPO_DIR / "policy.pt"))
    parser.add_argument("--select_split", default="clf_dev",
                        help="第一个扫表使用的 split（默认 clf_dev，不参与 PPO 训练）")
    parser.add_argument("--report_split", default="test",
                        help="最终报告结果的 split")
    parser.add_argument("--grid", default="0.55:0.85:0.05",
                        help="阈值网格，格式 low:high:step")
    parser.add_argument("--ppo_device", default="cpu")
    args = parser.parse_args()

    device = get_device(args.ppo_device)
    # weights_only=False：ckpt 里除 state_dict 外还有 config / 索引等 Python 对象。
    ckpt = torch.load(args.policy, map_location="cpu", weights_only=False)

    # 用 ckpt 记录的网络维度重建 ActorCritic，再严格加载权重；eval() 固定为推理模式。
    policy = ActorCritic(ckpt["state_dim"], ckpt["action_dim"], ckpt["hidden_dim"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.to(device).eval()

    # 奖励参数与默认 τ 都从 checkpoint 恢复，避免扫描时用了不同的口径。
    reward_cfg = RewardConfig(**ckpt["reward_config"])
    default_tau = float(ckpt.get("threshold", 0.70))

    select_scores = load_scores(args.select_split)
    report_scores = load_scores(args.report_split)

    # 只打印整张扫表，不做自动挑选：2411/960 条样本上准确率的标准误约 0.8/1.3pp，
    # 网格内相邻 τ 的差异大多落在噪声里，靠表挑“最优 τ”并不可靠。
    grid = parse_grid(args.grid)
    print_header(f"阈值扫描（选择集 {args.select_split}, "
                 f"N={len(select_scores['labels'])}）")
    for tau in grid:
        # 每个 τ 都重建环境（清空内部状态），再用同一策略做贪心评估。
        env = build_env(select_scores, reward_cfg, tau, ckpt)
        print_row("{:.2f}".format(tau), evaluate_policy(policy, env, device))

    print_header(f"阈值扫描（报告集 {args.report_split}, "
                 f"N={len(report_scores['labels'])}）")
    for tau in grid:
        # 报告集只做展示；用它挑 τ 会造成选择偏差，结论仍以 checkpoint 的 τ 为准。
        env = build_env(report_scores, reward_cfg, tau, ckpt)
        print_row("{:.2f}".format(tau), evaluate_policy(policy, env, device))

    # 单独跑一遍 checkpoint 默认 τ，打印完整字段，便于和论文表格逐项核对。
    env = build_env(report_scores, reward_cfg, default_tau, ckpt)
    final = evaluate_policy(policy, env, device)
    print("\ncheckpoint 默认 τ={:.2f} 在 {} 上的完整指标：".format(
        default_tau, args.report_split))
    for key in METRIC_KEYS:
        print("  {:<16s}{:.4f}".format(key, final[key]))
    print("\n* 若要让报告采用其它 τ，重跑 train_ppo 时加 --threshold <tau>")


if __name__ == "__main__":
    main()
