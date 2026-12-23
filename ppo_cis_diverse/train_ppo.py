"""Score with frozen classifiers, train the two-stage PPO-Clip policy, compare.

The output directory ``ppo_cis/artifacts/reports`` receives, after a run:
    ppo_cis_diverse_results.csv    machine-readable comparison table
    ppo_cis_diverse_results.md     Markdown table (readable result file)
    ppo_cis_diverse_results.json   full payload incl. PPO training history
    ppo_cis_diverse_comparison.png F1 / latency / call-count bar chart

Usage (from the ToxiCN_ex directory, after train_classifiers):
    python -m ppo_cis_diverse.train_ppo
    python -m ppo_cis_diverse.train_ppo --ppo_device cpu --epochs 10
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .config import (
    CLASSIFIER_DIR, DataConfig, PPO_DIR, PPOConfig, REPORT_DIR, RewardConfig,
    StaticConfig, default_classifier_specs, stage_indices,
    validate_classifier_models,
)
from .data import build_splits, print_split_stats
from .pipeline import PPOEnv, score_split, static_baselines
from .ppo import evaluate_policy, train_ppo
from .plot_results import make_plots
from .utils import get_device, load_json, save_json

# 与 COLD 论文对齐：整体 Acc + Macro + 有毒类（Off）+ 无毒类（Non），再加效率三列。
# 其中 precision / recall / f1 三个旧字段仍然表示“有毒类”，保持与画图、阈值脚本兼容。
METHOD_COLUMNS = [
    "accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "precision", "recall", "f1",
    "non_precision", "non_recall", "non_f1",
    "avg_classifiers", "avg_latency_ms", "throughput",
]


# 打印对比表：Acc / Macro / Off / Non / 调用数 / 延迟 / 吞吐。
# 终端宽度不够时数字会折行，完整表格见 ppo_cis_diverse_results.md。
def print_table(results: Dict[str, Dict[str, float]]) -> None:
    # 固定各列宽度让数字对齐，与方法名长短无关。
    header = ("{:<22s}{:>8s}{:>8s}{:>8s}{:>8s}{:>7s}{:>7s}{:>7s}"
              "{:>8s}{:>8s}{:>8s}{:>7s}{:>10s}{:>11s}").format(
        "Method", "Acc", "MacP", "MacR", "MacF1", "OffP", "OffR", "OffF1",
        "NonP", "NonR", "NonF1", "Calls", "Lat(ms)", "Thr")
    print(header)
    print("-" * len(header))
    # 每个方法一行；Calls 是平均调用分类器数，Lat 是平均延迟，缺失字段用 0 兜底。
    for name, metrics in results.items():
        print(("{:<22s}{:>8.4f}{:>8.4f}{:>8.4f}{:>8.4f}{:>7.4f}{:>7.4f}{:>7.4f}"
               "{:>8.4f}{:>8.4f}{:>8.4f}{:>7.2f}{:>10.2f}{:>11.1f}").format(
            name, metrics.get("accuracy", 0),
            metrics.get("macro_precision", 0), metrics.get("macro_recall", 0),
            metrics.get("macro_f1", 0), metrics.get("precision", 0),
            metrics.get("recall", 0), metrics.get("f1", 0),
            metrics.get("non_precision", 0), metrics.get("non_recall", 0),
            metrics.get("non_f1", 0), metrics.get("avg_classifiers", 0),
            metrics.get("avg_latency_ms", 0), metrics.get("throughput", 0)))


# 生成 Markdown 版结果表：上半部分是 5 个分类器明细，下半部分是测试集方法对比。
def write_markdown(results: Dict[str, Dict[str, float]], classifier_metrics: Dict,
                   specs, path) -> None:
    # name -> stage 的映射，用于分类器明细表里的 Stage 列。
    stage_by_name = {spec.name: spec.stage for spec in specs}
    # 拼出 Stage 1 / Stage 2 的模型名单，写进表头上方的说明行。
    stage1_names = ", ".join(f"`{s.name}`" for s in specs if s.stage == 1)
    stage2_names = ", ".join(f"`{s.name}`" for s in specs if s.stage == 2)
    lines = [
        "# PPO-CIS two-stage cascade — results",
        "",
        f"Stage 1 (throughput): {stage1_names}. "
        f"Stage 2 (accuracy): {stage2_names}.",
        "",
        "## Classifiers",
        "",
        "| Classifier | Stage | Acc | F1 | Latency (ms) | Throughput |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    # metrics.json 里 "_" 开头的是 _meta 等元信息、非模型指标，跳过。
    for name, metrics in classifier_metrics.items():
        if name.startswith("_") or not isinstance(metrics, dict):
            continue
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.2f} | {:.1f} |".format(
            name, stage_by_name.get(name, metrics.get("stage", "")),
            metrics.get("accuracy", 0), metrics.get("f1", 0),
            metrics.get("latency_ms", 0), metrics.get("throughput", 0)))

    lines += [
        "",
        "## Test-set comparison",
        "",
        "| Method | Acc | Macro P | Macro R | Macro F1 | Off P | Off R | Off F1 "
        "| Non P | Non R | Non F1 | Calls | Latency (ms) | Throughput |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    # 每个方法一行，列顺序与上面的表头严格一致。
    for name, metrics in results.items():
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} "
            "| {:.4f} | {:.4f} | {:.4f} | {:.2f} | {:.2f} | {:.1f} |".format(
                name, metrics.get("accuracy", 0),
                metrics.get("macro_precision", 0), metrics.get("macro_recall", 0),
                metrics.get("macro_f1", 0), metrics.get("precision", 0),
                metrics.get("recall", 0), metrics.get("f1", 0),
                metrics.get("non_precision", 0), metrics.get("non_recall", 0),
                metrics.get("non_f1", 0), metrics.get("avg_classifiers", 0),
                metrics.get("avg_latency_ms", 0), metrics.get("throughput", 0)))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ===================== 主流程 =====================
# 数据切分 → 冻结打分 → 训练 PPO → 测试评估 → 静态基线对比 → 落盘 CSV/MD/JSON/PNG
def main():
    parser = argparse.ArgumentParser(
        description="Train PPO-CIS on the two-stage ToxiCN cascade")
    parser.add_argument("--bert_model", default=None)
    parser.add_argument("--electra_model", default=None)
    parser.add_argument("--albert_model", default=None)
    parser.add_argument("--macbert_model", default=None)
    parser.add_argument("--roformer_model", default=None)
    parser.add_argument("--device", default="auto", help="device for classifier inference")
    parser.add_argument("--ppo_device", default="cpu", help="PPO MLP is tiny; cpu is enough")
    parser.add_argument("--max_len", default=96, type=int)
    parser.add_argument("--train_json", default=None,
                        help="训练集 JSON 路径（默认 ToxiCN/data/train.json）")
    parser.add_argument("--test_json", default=None,
                        help="测试集 JSON 路径（默认 ToxiCN/data/test.json）")
    parser.add_argument("--val_metric", default="reward",
                        choices=["reward", "f1", "accuracy"],
                        help="用 ppo_dev 上的哪个指标选择最佳 epoch")
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--update_epochs", default=10, type=int)
    parser.add_argument("--clip", default=0.2, type=float)
    parser.add_argument("--lr", default=1e-3, type=float,
                        help="learning rate of the PPO MLP")
    parser.add_argument("--aux_coef", default=0.10, type=float,
                        help="weight of the auxiliary cross-entropy loss")
    parser.add_argument("--entropy_coef", default=0.05, type=float,
                        help="entropy bonus; raise it if the policy stops exploring early exits")
    parser.add_argument("--explore_decide", default=0.10, type=float,
                        help="fraction of rollouts forced to decide early (anti-collapse)")
    parser.add_argument("--time_budget", default=0.0015, type=float,
                        help="u in the time reward, in seconds (1.5 ms reference budget)")
    parser.add_argument("--time_theta", default=0.5, type=float,
                        help="theta_1: weight of the per-sample latency penalty")
    parser.add_argument("--throughput_scale", default=0.0, type=float,
                        help="weight of the Eq.(6) batch throughput bonus (report-only when 0)")
    parser.add_argument("--confidence_threshold", default=0.70, type=float,
                        help="threshold of the fixed cascade baseline")
    parser.add_argument("--threshold", default=0.70, type=float,
                        help="兼容旧 checkpoint 的阈值字段，已不参与 PPO 决策")
    parser.add_argument("--stage2_priority", default="macbert_base,roformer_small,tke_bert",
                        help="兼容旧 checkpoint 的 Stage 2 优先级字段，已不参与 PPO 决策")
    parser.add_argument("--force_scores", action="store_true")
    parser.add_argument("--no_plot", action="store_true", help="skip PNG generation")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    # 固定随机种子：保证策略网络初始化、动作采样、探索抽样和 batch 打乱都可复现。
    # 数据切分的随机性由 DataConfig(seed=...) 单独控制，两者用同一个 --seed。
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 分类器推理与 PPO 可分别放不同设备：5 个 Transformer 用 GPU，PPO 的 MLP 很小用 CPU 即可。
    device = get_device(args.device)
    ppo_device = get_device(args.ppo_device)
    print(f"Classifier device: {device}; PPO device: {ppo_device}")

    # 1) 清洗并切分数据：clf_train / clf_dev / ppo_train / ppo_dev / test
    # DataConfig 汇总 max_len / seed 和可选的训练、测试 JSON 路径。
    data_cfg = DataConfig(max_len=args.max_len, seed=args.seed,
                          **({"train_json": Path(args.train_json)}
                             if args.train_json else {}),
                          **({"test_json": Path(args.test_json)}
                             if args.test_json else {}))
    # build_splits 负责去重/清洗后切出五个划分，并把统计信息挂到 splits["stats"]。
    splits = build_splits(data_cfg)
    # 打印各划分样本数与正负比例，确认训练/验证/测试比例是否合理。
    print_split_stats(splits)

    # 生成五个分类器的 spec（含骨干模型路径、stage、batch/lr/patience 等训练超参）。
    specs = default_classifier_specs(args.bert_model, args.electra_model,
                                     args.albert_model, args.macbert_model,
                                     args.roformer_model)
    # 确认每个 spec 对应的本地权重已由 train_classifiers 训练好。
    validate_classifier_models(specs)
    # 按 stage 字段把模型分成两组：s1 是吞吐层，s2 是精度层。
    s1, s2 = stage_indices(specs)
    print(f"Stage 1: {[specs[i].name for i in s1]}")
    print(f"Stage 2: {[specs[i].name for i in s2]}")

    # Stage 2 判定优先级：按名字映射成列下标，未列出的 Stage-2 模型排在最后。
    name_to_idx = {spec.name: i for i, spec in enumerate(specs)}
    # 解析逗号分隔的优先级名单，忽略空项和不在 specs 里的名字。
    wanted = [n.strip() for n in args.stage2_priority.split(",") if n.strip()]
    stage2_priority = [name_to_idx[n] for n in wanted if n in name_to_idx]
    # 未显式指定的 Stage-2 模型排在名单末尾，保证所有 s2 模型都有优先级。
    stage2_priority += [i for i in s2 if i not in stage2_priority]
    print(f"Stage 2 priority: {[specs[i].name for i in stage2_priority]}")

    # 2) 用冻结分类器给 ppo_train / ppo_dev / test 打分（有缓存则复用，--force_scores 强制重算）
    # score_split 返回每个样本在 5 个分类器上的 probs（已 softmax）、标签和单模型延迟。
    # ppo_train 用来更新策略，ppo_dev 用来选最佳 epoch，test 只在最后评估。
    ppo_scores = score_split(specs, splits["ppo_train"], "ppo_train", device,
                             args.force_scores)
    ppo_dev_scores = score_split(specs, splits["ppo_dev"], "ppo_dev", device,
                                 args.force_scores)
    test_scores = score_split(specs, splits["test"], "test", device,
                              args.force_scores)

    # 3) 组装配置：PPO 超参、奖励参数、静态基线阈值
    # PPOConfig：epochs/batch_size/update_epochs/clip/lr 控制 PPO-Clip，aux_coef 是辅助分类损失权重，
    # entropy_coef 鼓励探索早退，explore_decide 强制一部分 rollout 提前决策以防止策略塌缩。
    ppo_cfg = PPOConfig(epochs=args.epochs, batch_size=args.batch_size,
                        update_epochs=args.update_epochs, clip=args.clip, lr=args.lr,
                        aux_coef=args.aux_coef, entropy_coef=args.entropy_coef,
                        explore_decide=args.explore_decide, seed=args.seed)
    # RewardConfig：time_budget 是时间奖励里的参考预算 u，time_theta 是延迟惩罚权重，
    # throughput_scale 控制 batch 吞吐奖励（为 0 时只作为报告指标）。
    reward_cfg = RewardConfig(time_budget=args.time_budget,
                              time_theta=args.time_theta,
                              throughput_scale=args.throughput_scale)
    # 固定阈值级联基线用的置信度门槛。
    static_cfg = StaticConfig(confidence_threshold=args.confidence_threshold)

    # 训练环境：只有环境拿到 probs/labels/latencies 才能计算每次动作的奖励与下一状态。
    train_env = PPOEnv(ppo_scores["probs"], ppo_scores["labels"],
                       ppo_scores["latencies"], reward_cfg,
                       stage1_idx=s1, stage2_idx=s2,
                       max_steps=ppo_cfg.max_steps, threshold=args.threshold,
                       stage2_priority=stage2_priority)
    # 策略验证集：不参与梯度更新，只用于按平均奖励选择 epoch。
    val_env = PPOEnv(ppo_dev_scores["probs"], ppo_dev_scores["labels"],
                     ppo_dev_scores["latencies"], reward_cfg,
                     stage1_idx=s1, stage2_idx=s2,
                     max_steps=ppo_cfg.max_steps, threshold=args.threshold,
                     stage2_priority=stage2_priority)
    # 4) 训练 PPO 策略（5 个分类器全程冻结）
    # 训练日志同时输出到控制台和 reports/ppo_training_log.txt，方便回看每轮的学习情况。
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = REPORT_DIR / "ppo_training_log.txt"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_file.write(str(msg) + "\n")
        log_file.flush()

    # 动作下标到名字的映射：前 K 个是分类器，最后两个是判定动作。
    action_labels = [spec.name for spec in specs] + ["decide_toxic", "decide_nontoxic"]
    log("===== PPO-CIS training log =====")
    log("epochs={} batch_size={} update_epochs={} lr={} clip={} "
        "entropy_coef={} explore_decide={} decision=learned val_metric={}".format(
            ppo_cfg.epochs, ppo_cfg.batch_size, ppo_cfg.update_epochs,
            ppo_cfg.lr, ppo_cfg.clip, ppo_cfg.entropy_coef,
            ppo_cfg.explore_decide, args.val_metric))
    log("ppo_train={} ppo_dev={} test={} stage1={} stage2={}".format(
        len(splits["ppo_train"]), len(splits["ppo_dev"]), len(splits["test"]),
        [specs[i].name for i in s1], [specs[i].name for i in s2]))

    # train_ppo 内部按 val_metric 在每个 epoch 后评估并保存最佳权重，history 记录训练曲线。
    try:
        policy, history = train_ppo(train_env, ppo_cfg, ppo_device, reward_cfg,
                                    val_env=val_env, val_metric=args.val_metric,
                                    log=log, action_labels=action_labels)
    finally:
        log_file.close()
    # 用最佳权重在验证集上贪心评估一次，作为报告里的 PPO 验证指标。
    ppo_val_metrics = evaluate_policy(policy, val_env, ppo_device)
    print("PPO validation (best epoch): acc={:.4f} f1={:.4f} calls={:.2f} "
          "lat={:.2f}ms thr={:.1f}".format(
              ppo_val_metrics["accuracy"], ppo_val_metrics["f1"],
              ppo_val_metrics["avg_classifiers"], ppo_val_metrics["avg_latency_ms"],
              ppo_val_metrics["throughput"]))

    # 保存策略时一并存下环境维度、分类器 spec、阶段划分和训练配置，
    # 便于之后单独加载 policy.pt 复现推理，不再依赖本次运行的参数。
    PPO_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": policy.state_dict(),
        "state_dim": train_env.obs_dim,
        "action_dim": train_env.action_dim,
        "hidden_dim": ppo_cfg.hidden_dim,
        "specs": [asdict(spec) for spec in specs],
        "stage1_idx": s1,
        "stage2_idx": s2,
        "ppo_config": asdict(ppo_cfg),
        "reward_config": asdict(reward_cfg),
        "threshold": args.threshold,
        "stage2_priority": stage2_priority,
        "history": history,
    }, PPO_DIR / "policy.pt")

    # 测试环境用 test 的冻结打分构造，只用于最终评估，不再更新参数。
    test_env = PPOEnv(test_scores["probs"], test_scores["labels"],
                      test_scores["latencies"], reward_cfg,
                      stage1_idx=s1, stage2_idx=s2,
                      max_steps=ppo_cfg.max_steps, threshold=args.threshold,
                      stage2_priority=stage2_priority)
    # 5) 在测试集上用贪心策略评估 PPO-CIS
    ppo_metrics = evaluate_policy(policy, test_env, ppo_device)

    # 6) 计算全部静态基线，并把 PPO-CIS 一起放进对比表
    # static_baselines 覆盖单模型、顺序调用、固定阈值级联、多数投票、软投票。
    results = static_baselines(test_scores["probs"], test_scores["labels"],
                               test_scores["latencies"],
                               [spec.name for spec in specs], static_cfg,
                               stage1_idx=s1, stage2_idx=s2)
    # PPO-CIS 作为最后一行加入同一张对比表。
    results["PPO-CIS"] = ppo_metrics

    print("\nTest-set comparison:")
    print_table(results)

    # 读取分类器训练阶段写出的 metrics.json，用于 Markdown 上半部分的分类器明细；
    # 文件不存在时留空，报告里只剩方法对比表。
    classifier_metrics = {}
    metrics_path = CLASSIFIER_DIR / "metrics.json"
    if metrics_path.exists():
        classifier_metrics = load_json(metrics_path)

    # 验证集上表现最好的一轮（train_ppo 返回的就是这一轮权重）。
    # 把 --val_metric 映射成 history 里对应的字段名。
    val_key = {"reward": "val_reward", "f1": "val_f1",
               "accuracy": "val_accuracy"}[args.val_metric]
    # 取该指标最高的一轮作为最佳 epoch；history 缺失字段时用 -inf 兜底。
    best_epoch = max(history, key=lambda h: h.get(val_key, float("-inf")))["epoch"]

    # 7) 汇总数据统计、配置、训练曲线和结果，写出 JSON / CSV / MD / PNG
    # payload 是完整结果包：数据统计、阶段划分、分类器明细、三份配置、PPO 历史与对比表。
    payload = {
        "data": splits["stats"],
        "stage1": [specs[i].name for i in s1],
        "stage2": [specs[i].name for i in s2],
        "classifiers": classifier_metrics,
        "static_config": asdict(static_cfg),
        "ppo_config": asdict(ppo_cfg),
        "reward_config": asdict(reward_cfg),
        "threshold": args.threshold,
        "val_metric": args.val_metric,
        "ppo_history": history,
        "ppo_best_epoch": best_epoch,
        "ppo_val": ppo_val_metrics,
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # 完整 JSON：包含 PPO 每个 epoch 的训练/验证曲线，便于后续分析或重绘。
    save_json(payload, REPORT_DIR / "ppo_cis_diverse_results.json")

    # CSV：第一行是表头（method + 7 个指标），随后每个方法一行，缺失指标留空。
    with open(REPORT_DIR / "ppo_cis_diverse_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method"] + METHOD_COLUMNS)
        for name, metrics in results.items():
            writer.writerow([name] + [metrics.get(col, "") for col in METHOD_COLUMNS])

    # Markdown：上半部分分类器明细，下半部分测试集方法对比，适合直接贴进报告。
    write_markdown(results, classifier_metrics, specs,
                   REPORT_DIR / "ppo_cis_diverse_results.md")

    # 打印所有产物路径，方便查找结果文件。
    print(f"\nSaved: {PPO_DIR / 'policy.pt'}")
    print(f"Saved: {log_path}")
    print(f"Saved: {REPORT_DIR / 'ppo_cis_diverse_results.csv'}")
    print(f"Saved: {REPORT_DIR / 'ppo_cis_diverse_results.md'}")
    print(f"Saved: {REPORT_DIR / 'ppo_cis_diverse_results.json'}")

    # 8) 生成 F1 / 延迟 / 调用数的柱状对比图；--no_plot 可跳过。
    if not args.no_plot:
        try:
            png = make_plots()
            print(f"Saved: {png}")
        except Exception as exc:      # matplotlib 缺失或无头后端等异常：跳过绘图，不影响已保存结果
            print(f"[plot] skipped: {exc}")


if __name__ == "__main__":
    main()
