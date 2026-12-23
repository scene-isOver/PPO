"""One-command pipeline: train classifiers -> train PPO-CIS -> evaluate -> plot.

Usage (from the ToxiCN_ex directory):
    python -m ppo_cis_diverse.run_all
    python -m ppo_cis_diverse.run_all --step classifiers --only electra_small albert_small
    python -m ppo_cis_diverse.run_all --step ppo
    python -m ppo_cis_diverse.run_all --step plot
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TOXICN_EX_DIR = Path(__file__).resolve().parent.parent  # 仓库根目录 ToxiCN_ex/，也是子进程的 cwd


# 用当前 Python 解释器执行 `python -m 模块`，工作目录固定在 ToxiCN_ex。
def _run(module: str, extra: list) -> None:
    cmd = [sys.executable, "-m", module] + extra  # 与父进程同一解释器，保证依赖/环境一致
    print("$ " + " ".join(cmd))                  # 回显完整命令，便于复现和排查
    # check=True：子进程返回非零时立即抛异常，阻止后续阶段在坏结果上继续
    subprocess.run(cmd, cwd=str(TOXICN_EX_DIR), check=True)


# ===================== 主流程 =====================
# 按 --step 依次调度三个阶段：train_classifiers → train_ppo → plot_results，
# 公共参数（模型路径、max_len）透传给子进程。
def main():
    parser = argparse.ArgumentParser(description="Run the full PPO-CIS pipeline")
    parser.add_argument("--step", choices=["all", "classifiers", "ppo", "plot"],
                        default="all")                          # all=完整流水线，其余只跑单个阶段
    parser.add_argument("--bert_model", default=None)           # 五个模型路径默认 None，
    parser.add_argument("--electra_model", default=None)        # 由子进程回落到 config / 环境变量
    parser.add_argument("--albert_model", default=None)
    parser.add_argument("--macbert_model", default=None)
    parser.add_argument("--roformer_model", default=None)
    parser.add_argument("--device", default="auto")             # 分类器训练设备，auto 自动选 cuda / cpu
    parser.add_argument("--ppo_device", default="cpu")          # PPO 网络很小，默认 CPU 即可
    parser.add_argument("--max_len", default=96, type=int)      # 与 config.DataConfig.max_len 对齐
    parser.add_argument("--epochs", default=10, type=int, help="PPO epochs")  # PPO 遍历轮数
    parser.add_argument("--time_budget", default=0.0015, type=float,
                        help="u in the time reward, seconds (1.5 ms reference budget)")  # 时间预算（秒）
    parser.add_argument("--time_theta", default=0.5, type=float)          # 线性时间惩罚斜率
    parser.add_argument("--throughput_scale", default=0.0, type=float,
                        help="Eq.(6) bonus weight; 0 keeps it report-only")  # 吞吐奖励权重
    parser.add_argument("--aux_coef", default=0.10, type=float)          # 辅助分类头权重
    parser.add_argument("--entropy_coef", default=0.05, type=float)      # 熵正则权重
    parser.add_argument("--explore_decide", default=0.10, type=float)    # 强制提前判定比例
    parser.add_argument("--threshold", default=0.70, type=float)         # 静态级联基线阈值 xi
    parser.add_argument("--only", nargs="*", default=None)              # 只训练指定分类器
    parser.add_argument("--force", action="store_true")                 # 覆盖已有权重 / 重算打分缓存
    args = parser.parse_args()

    shared = ["--max_len", str(args.max_len)]  # 三个子命令共用的基础参数
    # 只有显式提供了模型路径才透传，否则让子进程自己用 config 默认值
    if args.bert_model:
        shared += ["--bert_model", args.bert_model]
    if args.electra_model:
        shared += ["--electra_model", args.electra_model]
    if args.albert_model:
        shared += ["--albert_model", args.albert_model]
    if args.macbert_model:
        shared += ["--macbert_model", args.macbert_model]
    if args.roformer_model:
        shared += ["--roformer_model", args.roformer_model]

    # 1) 训练五个分类器（--only 可只训部分，--force 覆盖已有权重）
    if args.step in ("all", "classifiers"):
        extra = shared + ["--device", args.device]  # 分类器训练只需要 device
        if args.only:
            extra += ["--only"] + args.only
        if args.force:
            extra.append("--force")                 # 已存在的权重也重新训练
        _run("ppo_cis_diverse.train_classifiers", extra)

    # 2) 训练 PPO 策略并输出对比表；--force 会转成 --force_scores 重算打分缓存
    if args.step in ("all", "ppo"):
        # PPO 阶段还需透传策略 / 奖励相关超参
        extra = shared + [
            "--device", args.device,
            "--ppo_device", args.ppo_device,
            "--epochs", str(args.epochs),
            "--time_budget", str(args.time_budget),
            "--time_theta", str(args.time_theta),
            "--throughput_scale", str(args.throughput_scale),
            "--aux_coef", str(args.aux_coef),
            "--entropy_coef", str(args.entropy_coef),
            "--explore_decide", str(args.explore_decide),
            "--threshold", str(args.threshold),
        ]
        if args.force:
            extra.append("--force_scores")          # 复用分类器权重但重算打分缓存
        _run("ppo_cis_diverse.train_ppo", extra)      # 输出对比表 CSV/MD/JSON 与对比图 PNG

    # 3) 单独重新绘图（结果表已存在时用）
    if args.step == "plot":
        _run("ppo_cis_diverse.plot_results", [])


if __name__ == "__main__":
    main()
