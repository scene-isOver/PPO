"""近几年的三条级联基线（独立脚本，完全不影响主实验）。

只读 ``artifacts/scores/<split>.npz`` 里的冻结打分，不加载分类器、不重新推理、
不重训；删掉本文件对现有实验没有任何影响。

三条基线都只采用原文的**决策算法**，全部不依赖任何生成式大模型：

1. CADS (arXiv:2605.16401, 2026)
   APS 共形预测集大小作为样本难度信号；Scout / Specialist / Oracle 三层调度；
   用互补性 Comp(A,B) 与效率 eff 选出下一个专家；全局 + 类内混合加权融合；
   退出阈值随“已用专家数”和“共识类历史难度”动态调整。

2. Conformal Cascade (arXiv:2607.25018, 2026)
   逐层独立校准非一致性分数 q̂；预测集坍缩为单标签即接受，否则 defer 到下一层。
   按原文报 1-Kα 的逐层 union bound（K = 级联层数）。

3. Online Cascade Learning (arXiv:2402.04513, ICML 2024)
   级联 MDP：动作 = {0,1} ∪ {defer}，即时成本 = 预测损失 / μ·c_{i+1}；
   每层一个 deferral 函数 f_i，按在线梯度更新（OGD，no-regret 的在线形式）。

设定迁移（论文里必须交代的三处，都不是算法弱化）：
    * 原文的“层”是 LLM 或图像分类器，这里换成 5 个冻结的中文文本分类器，
      级联顺序按实测单次延迟升序（成本递增），与原文按模型规模升序同构；
    * 分类器全部冻结：Online Cascade Learning 只在线上更新 deferral 函数 f_i，
      不更新分类器 m_i（原文会同时更新小模型，这一步与“分类器冻结”的设定冲突，
      故不执行；f_i 的在线更新与 no-regret 性质完整保留）；
    * 二分类下 APS 的累积分位数会顶到 1（真实类排第二时累积必为 1），预测集几乎
      恒为双标签、级联无法早退。因此 CADS 仍按原文用 APS（其退出主要靠置信阈值），
      而 Conformal Cascade 改用 split conformal 的标准 LAC 分数 1-p(真实类)。

超参口径（不额外调参，只搜原文的主控件）：
    CADS: ζ ∈ {0.10,0.20,0.30,0.40} × w ∈ {0.3,0.5,0.7}，其余取中性常数；
    Conformal Cascade: α ∈ {0.01,0.02,0.05,0.10,0.20}；
    Online Cascade Learning: μ ∈ {0.5,1,2,5,10}，lr=0.5，扫描 5 遍校准集。
    全部在校准集（默认 ppo_dev）上选，测试集只评估一次。

用法（仓库根目录，先跑过一次 train_ppo 生成打分缓存）：
    python scripts/baselines_recent.py
    python scripts/baselines_recent.py --calib_split ppo_dev --test_split test
    python scripts/baselines_recent.py --out baselines_cascade.json

输出：
    终端打印对比表；另存 ``artifacts/reports/baselines_cascade.json``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_cis.config import REPORT_DIR, SCORE_DIR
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


def metrics_of(preds: np.ndarray, labels: np.ndarray, latencies: np.ndarray,
               calls: np.ndarray) -> Dict[str, float]:
    """与 pipeline._metrics 同口径：分类指标 + 平均调用 + 平均延迟 + 吞吐。"""
    out = compute_metrics(preds, labels)
    out["avg_classifiers"] = float(np.mean(calls))
    out["avg_latency_ms"] = float(np.mean(latencies) * 1000.0)
    out["throughput"] = float(len(labels) / max(np.sum(latencies), 1e-9))
    return out


def latency_ascending(lat: np.ndarray) -> List[int]:
    """级联顺序：按实测单次延迟升序，成本递增（等价于原文按模型规模升序）。"""
    return [int(j) for j in np.argsort(np.asarray(lat, dtype=np.float64))]


# ------------------------------------------------ 共形工具（两条基线共用） -----

def two_class(q: float) -> np.ndarray:
    """把单列 p(toxic) 还原成二分类概率向量 [p(non-toxic), p(toxic)]。"""
    q = float(q)
    return np.array([1.0 - q, q], dtype=np.float64)


def aps_score(p: np.ndarray, y: int) -> float:
    """APS 非一致性分数：按概率降序累积到真实标签时的累积概率。"""
    cum = 0.0
    for j in np.argsort(-np.asarray(p, dtype=np.float64)):
        cum += float(p[j])
        if int(j) == int(y):
            return cum
    return cum


def aps_set(p: np.ndarray, qhat: float) -> List[int]:
    """APS 预测集：按概率降序累加，累积概率达到 q̂ 时停止。"""
    cum = 0.0
    out: List[int] = []
    for j in np.argsort(-np.asarray(p, dtype=np.float64)):
        cum += float(p[j])
        out.append(int(j))
        if cum >= qhat:
            break
    return out


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """split conformal 的分位数 ⌈(n+1)(1-α)⌉/n，取偏保守的经验上分位。"""
    n = len(scores)
    level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    idx = min(max(int(math.ceil(level * n)) - 1, 0), n - 1)
    return float(np.sort(scores)[idx])


def lac_score(q: float, y: int) -> float:
    """LAC 非一致性分数 1 - p(真实类)。

    二分类下 APS 的累积分位数会顶到 1（真实类排第二时累积必为 1），
    预测集几乎恒为双标签、级联无法早退，因此 Conformal Cascade 这里用
    split conformal 的标准 LAC 分数，这也是二分类上的通行做法。
    """
    p_true = float(q) if int(y) == 1 else 1.0 - float(q)
    return 1.0 - p_true


def lac_set(q: float, qhat: float) -> List[int]:
    """LAC 预测集 {y : p(y) ≥ 1 - q̂}；q̂ ≥ 0.5 时才可能同时含两个标签。"""
    out: List[int] = []
    if (1.0 - float(q)) >= 1.0 - qhat:
        out.append(0)
    if float(q) >= 1.0 - qhat:
        out.append(1)
    return out


# ------------------------------------------------------- 基线 1：CADS -----

# 原文没有给出全部超参默认值，这里一律取中性值（不做额外调参），
# 只在校准集上网格搜索论文的主控件 ζ 与互补性权重 w。
CADS_GAMMA = 1.0        # 全局权重指数（1.0 = 不做放大）
CADS_BETA = 1.0         # 类内权重指数（1.0 = 不做放大）
CADS_EPS = 0.01         # 数值稳定项
CADS_DELTA = 0.05       # 共识提升步长
CADS_DELTA_MAX = 0.15   # 共识提升上限
CADS_MIN_EXPERTS = 2    # 最少咨询专家数
CADS_ALPHA_BASE = {1: 0.90, 2: 0.80}   # 预测集大小 -> 基础退出阈值
CADS_ALPHA_TAIL = 0.70                 # 集大小 >= 3 时的基础阈值


def cads_profile(probs: np.ndarray, labels: np.ndarray, lat: np.ndarray
                 ) -> Dict[str, object]:
    """在校准集上给每个专家建画像：准确率、成本、效率、互补性、类难度。"""
    k = probs.shape[1]
    pred = (probs >= 0.5).astype(int)

    acc = {j: float(np.mean(pred[:, j] == labels)) for j in range(k)}
    cost = {j: float(lat[j]) for j in range(k)}
    # 效率用归一化成本，避免秒级数字把 eff 压到 1e3 量级、压倒互补性项
    max_cost = max(float(np.max(lat)), 1e-9)
    eff = {j: acc[j] / max(cost[j] / max_cost, 1e-9) for j in range(k)}

    acc_cls = {}
    for j in range(k):
        for c in (0, 1):
            m = labels == c
            acc_cls[(j, c)] = float(np.mean(pred[m, j] == labels[m])) if m.any() else 0.5
    # 类难度 d_c：该类上专家平均错误率，供阈值动态调整
    diff_cls = {c: 1.0 - float(np.mean([acc_cls[(j, c)] for j in range(k)]))
                for c in (0, 1)}

    # 全局互补性 Comp(A,B) = P[ŷ_B = y | ŷ_A ≠ y]
    comp = {}
    for a in range(k):
        wrong_a = pred[:, a] != labels
        for b in range(k):
            if a == b or not wrong_a.any():
                comp[(a, b)] = 0.5
            else:
                comp[(a, b)] = float(np.mean(pred[wrong_a, b] == labels[wrong_a]))

    return {"acc": acc, "cost": cost, "eff": eff, "acc_cls": acc_cls,
            "diff": diff_cls, "comp": comp, "pred": pred}


def calibrate_cads(probs: np.ndarray, labels: np.ndarray, zeta: float) -> float:
    """融合预测集用的 q̂：在全体专家的平均概率上按 APS 校准。"""
    fused = probs.mean(axis=1)
    scores = np.array([aps_score(two_class(fused[i]), int(labels[i]))
                       for i in range(len(labels))])
    return conformal_quantile(scores, zeta)


def run_cads(probs: np.ndarray, lat: np.ndarray, prof: Dict[str, object],
             order: Sequence[int], qhat: float, w_comp: float
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CADS 推理：动态选专家 + 混合加权融合 + 动态退出阈值。"""
    n, k = probs.shape
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)
    acc = prof["acc"]
    eff = prof["eff"]
    acc_cls = prof["acc_cls"]
    diff = prof["diff"]
    comp = prof["comp"]

    for i in range(n):
        used: List[int] = []
        prev = -1
        ens = np.full(2, 0.5, dtype=np.float64)

        while True:
            if not used:                       # 第一个专家固定为最便宜的 Scout
                nxt = order[0]
            else:
                cands = [j for j in order if j not in used]
                if not cands:
                    break
                # Score(M1,M2) = w·Comp(M1,M2) + (1-w)·eff(M2)
                nxt = max(cands, key=lambda j: w_comp * comp[(prev, j)]
                          + (1.0 - w_comp) * eff[j])

            used.append(nxt)
            prev = nxt
            calls[i] += 1
            latency[i] += float(lat[nxt])

            # 先用全局权重定共识类，再据此算类内权重
            g = {j: acc[j] ** CADS_GAMMA for j in used}
            g_sum = {c: sum(g[j] * float(probs[i, j]) for j in used) for c in (0, 1)}
            c_star = int(g_sum[1] > g_sum[0])
            lw = {j: (acc_cls[(j, c_star)] + CADS_EPS) ** CADS_BETA for j in used}
            lw_sum = max(sum(lw.values()), 1e-9)

            # 最终权重 = 0.6·全局 + 0.4·类内
            ens = np.zeros(2, dtype=np.float64)
            w_tot = 0.0
            for j in used:
                wj = 0.6 * g[j] + 0.4 * (lw[j] / lw_sum)
                ens += wj * np.array([1.0 - float(probs[i, j]), float(probs[i, j])])
                w_tot += wj
            ens /= max(w_tot, 1e-9)

            c_hat = int(np.argmax(ens))
            size = len(aps_set(ens, qhat))
            a_base = CADS_ALPHA_BASE.get(size, CADS_ALPHA_TAIL)
            # 共识提升：已咨询专家越多，所需置信越低
            a_boost = a_base - min(CADS_DELTA * (len(used) - 1), CADS_DELTA_MAX)
            # 类难度调整：共识类历史上越难，阈值越高
            a_final = min(a_boost + (diff[c_hat] - 0.5) * 0.1, 0.98)

            if len(used) >= k:                 # 所有专家用尽，强制退出
                break
            agree = (len(used) >= 2
                     and (float(probs[i, used[-1]]) >= 0.5)
                     == (float(probs[i, used[-2]]) >= 0.5))
            if (len(used) >= CADS_MIN_EXPERTS
                    and float(ens[c_hat]) >= a_final and agree):
                break

        preds[i] = int(np.argmax(ens))

    return preds, calls, latency


# -------------------------------------- 基线 2：Conformal Cascade（逐层） -----

def calibrate_cc(probs: np.ndarray, labels: np.ndarray, order: Sequence[int],
                 alpha: float) -> Dict[int, float]:
    """每个 tier 用自己模型的 LAC 分数独立校准 q̂（原文 per-tier 校准）。"""
    qhat = {}
    for tier, j in enumerate(order):
        scores = np.array([lac_score(probs[i, j], int(labels[i]))
                           for i in range(len(labels))])
        qhat[tier] = conformal_quantile(scores, alpha)
    return qhat


def run_cc(probs: np.ndarray, lat: np.ndarray, order: Sequence[int],
           qhat: Dict[int, float]
           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """预测集坍缩为单标签即接受，否则 defer 到下一层；最后一层强制接受。"""
    n = probs.shape[0]
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)
    last = len(order) - 1

    for i in range(n):
        decided = False
        for tier, j in enumerate(order):
            calls[i] += 1
            latency[i] += float(lat[j])
            p = probs[i, j]
            cand = lac_set(p, qhat[tier])
            if len(cand) == 1:                 # 坍缩为单标签 -> 接受
                preds[i] = cand[0]
                decided = True
                break
        if not decided:
            # 最后一层仍未坍缩：accepting tier 强制接受概率更大的一侧
            # （原文的接受层总要给出答案；这里不做任何均值兜底）
            preds[i] = int(float(probs[i, order[last]]) >= 0.5)

    return preds, calls, latency


# --------------------------- 基线 3：Online Cascade Learning（在线 deferral） -----

class OnlineGate:
    """每层一个线性 deferral 函数 f_i(q) = σ(w_i·φ(q))，在线梯度更新。

    对应原文 π(s_i, defer) = f_i(m_i(x))：f_i 只看当前层模型的输出，
    φ(q) = [1, q, q(1-q)]，q 为当前层的 p(toxic)。

    决策规则直接来自 MDP 的即时成本：exit 的期望损失是 P(判错)，
    defer 的代价是 μ·c_{i+1}，因此
        defer  ⇔  f_i(q) > μ·c_{i+1}
    而不是常见的 0.5 阈值（0.5 会让错误率低于 50% 的层永不 defer）。
    """

    def __init__(self, n_tiers: int, lr: float, mu: float,
                 norm_cost: np.ndarray, order: Sequence[int]):
        self.w = np.zeros((n_tiers, 3), dtype=np.float64)
        self.lr = float(lr)
        # 每层的 defer 成本阈值；最后一层不允许 defer
        self.thresh = {tier: float(mu) * float(norm_cost[order[tier + 1]])
                       for tier in range(n_tiers - 1)}

    @staticmethod
    def feats(q: float) -> np.ndarray:
        q = float(min(max(q, 1e-6), 1.0 - 1e-6))
        return np.array([1.0, q, q * (1.0 - q)], dtype=np.float64)

    def prob(self, tier: int, q: float) -> float:
        z = float(self.w[tier] @ self.feats(q))
        z = min(max(z, -30.0), 30.0)           # 防溢出
        return 1.0 / (1.0 + math.exp(-z))

    def update(self, tier: int, q: float, target: float) -> None:
        # logistic 损失的在线梯度：(σ(z) - target)·φ(q)
        self.w[tier] -= self.lr * (self.prob(tier, q) - target) * self.feats(q)


def train_online(probs: np.ndarray, labels: np.ndarray, lat: np.ndarray,
                 order: Sequence[int], mu: float, lr: float, epochs: int,
                 seed: int = 0) -> OnlineGate:
    """按数据流在线训练 deferral 函数。

    即时成本与原文 MDP 一致：exit 的损失为 0（判对）/ 1（判错），
    defer 的代价为 μ·c_{i+1}（用归一化延迟表示单位成本）。
    因此单步最优决策为 defer ⇔ P(判错 | q) > μ·c_{i+1}。

    训练时按当前策略**采样** defer/exit（原文的 stochastic policy），
    否则贪心执行会自我强化成“永远在第一层出口”，后面几层永远拿不到梯度。
    """
    n_tiers = len(order)
    norm = np.asarray(lat, dtype=np.float64) / max(float(np.sum(lat)), 1e-9)
    gate = OnlineGate(n_tiers, lr, mu, norm, order)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        for i in range(len(labels)):
            y = int(labels[i])
            for tier, j in enumerate(order):
                if tier == n_tiers - 1:        # 最后一层不允许 defer
                    break
                q = float(probs[i, j])
                correct = (int(q >= 0.5) == y)
                target = 0.0 if correct else 1.0   # 模仿“该不该在此处判错”
                gate.update(tier, q, target)
                # 采样是否 defer：以 f_i(q)/阈值 为概率，保证探索
                p_def = gate.prob(tier, q) / max(gate.thresh[tier], 1e-9)
                if rng.random() >= min(max(p_def, 0.0), 1.0):
                    break
    return gate


def run_online(gate: OnlineGate, probs: np.ndarray, lat: np.ndarray,
               order: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用学到的 deferral 函数贪心执行级联。"""
    n = probs.shape[0]
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    latency = np.zeros(n, dtype=float)
    last = len(order) - 1

    for i in range(n):
        for tier, j in enumerate(order):
            calls[i] += 1
            latency[i] += float(lat[j])
            # defer ⇔ f_i(q) > μ·c_{i+1}；最后一层强制出口
            if tier == last or gate.prob(tier, float(probs[i, j])) <= gate.thresh[tier]:
                preds[i] = int(probs[i, j] >= 0.5)
                break

    return preds, calls, latency


# ------------------------------------------------------------- 主流程 -----

def pick_best(keys: List[Tuple[float, float]]) -> int:
    """按 (macro_f1, -avg_classifiers) 选最优配置，返回下标。"""
    best_i, best_key = 0, None
    for i, key in enumerate(keys):
        if best_key is None or key > best_key:
            best_i, best_key = i, key
    return best_i


def main() -> None:
    parser = argparse.ArgumentParser(description="近几年的三条级联基线（只读打分缓存）")
    parser.add_argument("--calib_split", default="ppo_dev",
                        help="用于校准 / 在线训练的 split（默认 ppo_dev）")
    parser.add_argument("--test_split", default="test", help="评估用 split（默认 test）")
    parser.add_argument("--online_epochs", type=int, default=5,
                        help="在线学习把校准集扫描几遍（模拟数据流长度）")
    parser.add_argument("--online_lr", type=float, default=0.5,
                        help="在线梯度步长")
    parser.add_argument("--seed", type=int, default=0,
                        help="在线学习采样随机种子")
    parser.add_argument("--out", default="baselines_cascade.json")
    args = parser.parse_args()

    calib = load_scores(args.calib_split)
    test = load_scores(args.test_split)
    order = latency_ascending(test["latencies"])
    print(f"级联顺序（按延迟升序）: {order}")
    print(f"校准集 {args.calib_split}: {len(calib['labels'])} 条；"
          f"测试集 {args.test_split}: {len(test['labels'])} 条")

    probs_c, labels_c, lat_c = calib["probs"], calib["labels"], calib["latencies"]
    probs_t, labels_t, lat_t = test["probs"], test["labels"], test["latencies"]

    results: Dict[str, Dict[str, float]] = {}
    chosen: Dict[str, float] = {}

    # ---------------- 基线 1：CADS ----------------
    prof = cads_profile(probs_c, labels_c, lat_c)
    grid, summary = [], []
    for zeta in (0.10, 0.20, 0.30, 0.40):
        qhat_cads = calibrate_cads(probs_c, labels_c, zeta)
        for w_comp in (0.3, 0.5, 0.7):
            p, c, t = run_cads(probs_c, lat_c, prof, order, qhat_cads, w_comp)
            m = metrics_of(p, labels_c, t, c)
            grid.append((zeta, w_comp))
            summary.append(m)
    bi = pick_best([(m["macro_f1"], -m["avg_classifiers"]) for m in summary])
    chosen["cads_zeta"], chosen["cads_w"] = grid[bi]
    print(f"  CADS 校准集最优: zeta={grid[bi][0]}, w={grid[bi][1]}, "
          f"MacF1={summary[bi]['macro_f1']:.4f}")
    # 画像与 q̂ 全部来自校准集，绝不能用测试标签重建（否则是数据泄漏）；
    # latencies 是模型级常数，两个 split 取值相同，成本项无需重算。
    qhat_cads = calibrate_cads(probs_c, labels_c, grid[bi][0])
    p, c, t = run_cads(probs_t, lat_t, prof, order, qhat_cads, grid[bi][1])
    results["cads"] = metrics_of(p, labels_t, t, c)

    # ---------------- 基线 2：Conformal Cascade ----------------
    grid2, summary2 = [], []
    for alpha in (0.01, 0.02, 0.05, 0.10, 0.20):
        qhat_cc = calibrate_cc(probs_c, labels_c, order, alpha)
        p, c, t = run_cc(probs_c, lat_c, order, qhat_cc)
        m = metrics_of(p, labels_c, t, c)
        grid2.append(alpha)
        summary2.append(m)
    bi2 = pick_best([(m["macro_f1"], -m["avg_classifiers"]) for m in summary2])
    chosen["conformal_alpha"] = float(grid2[bi2])
    print(f"  Conformal Cascade 校准集最优: alpha={grid2[bi2]}, "
          f"MacF1={summary2[bi2]['macro_f1']:.4f}（保证 1-Kα={1.0 - 5 * grid2[bi2]:.2f}）")
    qhat_cc = calibrate_cc(probs_c, labels_c, order, grid2[bi2])
    p, c, t = run_cc(probs_t, lat_t, order, qhat_cc)
    results["conformal_cascade"] = metrics_of(p, labels_t, t, c)

    # ---------------- 基线 3：Online Cascade Learning ----------------
    grid3, summary3 = [], []
    for mu in (0.5, 1.0, 2.0, 5.0, 10.0):
        gate = train_online(probs_c, labels_c, lat_c, order, mu,
                            args.online_lr, args.online_epochs, seed=args.seed)
        p, c, t = run_online(gate, probs_c, lat_c, order)
        m = metrics_of(p, labels_c, t, c)
        grid3.append(mu)
        summary3.append(m)
    bi3 = pick_best([(m["macro_f1"], -m["avg_classifiers"]) for m in summary3])
    chosen["online_mu"] = float(grid3[bi3])
    print(f"  Online Cascade Learning 校准集最优: mu={grid3[bi3]}, "
          f"MacF1={summary3[bi3]['macro_f1']:.4f}")
    # 用选定的 μ 在完整校准集上重新跑一遍在线训练，再在测试集评估
    gate = train_online(probs_c, labels_c, lat_c, order, grid3[bi3],
                        args.online_lr, args.online_epochs, seed=args.seed)
    p, c, t = run_online(gate, probs_t, lat_t, order)
    results["online_cascade"] = metrics_of(p, labels_t, t, c)

    # ---------------- 打印 ----------------
    header = (f"{'Method':<24s}{'Acc':>8s}{'MacF1':>8s}{'OffF1':>8s}"
              f"{'NonF1':>8s}{'Calls':>7s}{'Lat(ms)':>10s}{'Thr':>9s}")
    print("\n" + header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<24s}{m.get('accuracy', 0):>8.4f}{m.get('macro_f1', 0):>8.4f}"
              f"{m.get('f1', 0):>8.4f}{m.get('non_f1', 0):>8.4f}"
              f"{m.get('avg_classifiers', 0):>7.2f}{m.get('avg_latency_ms', 0):>10.2f}"
              f"{m.get('throughput', 0):>9.1f}")

    payload = {"config": {"calib_split": args.calib_split, "test_split": args.test_split,
                          "online_epochs": args.online_epochs,
                          "online_lr": args.online_lr,
                          "seed": args.seed,
                          "cascade_order": order},
               "chosen": chosen, "results": results}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / args.out
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
