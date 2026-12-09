"""Frozen-classifier scoring, the two-stage PPO-CIS environment and static baselines.

PPO-CIS works on the outputs of the *frozen* classifiers, so we pre-compute one
toxicity probability per (sample, classifier) and cache it.  The RL part then
simulates the cascade without re-running the heavy transformer encoders.

Environment (two stages, following the paper's MDP):
    state   : beta vector of length K; called classifiers hold p(toxic),
              uncalled classifiers hold -1.  The observation appends a stage
              flag plus seven statistics over the *called* classifiers only
              (mean / max / min / range / entropy / disagreement / used ratio).
    actions : 0..K-1 = call classifier k, K = "toxic", K+1 = "nontoxic".
    stage 1 : 只输出“无毒”；融合概率达阈值即可出口，调用过任意模型后也可随时
              升级到第二阶段（策略自己决定什么时候跳过剩余小模型）。
    stage 2 : 按同一阈值单侧判定：无毒概率达阈值判无毒，否则判有毒。
    reward  : 逐样本时间惩罚（time_reward）+ 分类奖励 r / -iota*r
              + 可选的 Eq.(6) 吞吐奖励（默认权重 0，仅作报告指标）。
"""
from __future__ import annotations

import math

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CLASSIFIER_DIR, ClassifierSpec, RewardConfig, SCORE_DIR, StaticConfig
from .models import build_classifier
from .data import EncodedDataset, encode_split, get_tokenizer
from .utils import compute_metrics, forward_classifier


# ---------------------------------------------------------------- 打分 -----

# ===================== 分类器加载与打分 =====================
# 从 artifacts/classifiers/<name>.pt 还原模型与规格，设为 eval 模式（冻结，不参与训练）
def load_classifier(name: str, device: torch.device):
    path = CLASSIFIER_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {path}. Train the classifiers first with "
            f"`python -m ppo_cis.train_classifiers`."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    spec = ClassifierSpec(**ckpt["spec"])
    model = build_classifier(spec)
    state = ckpt["state_dict"]
    # roberta_baseline.py 保存的是 HF 原始权重（key 不含 encoder. 前缀），
    # 而 build_classifier 返回的是 TransformerClassifier 包装，这里补一次前缀。
    if spec.kind == "bert" and not any(k.startswith("encoder.") for k in state):
        state = {f"encoder.{k}": v for k, v in state.items()}
    model.load_state_dict(state)
    # eval 模式冻结 BN / Dropout，作为只读打分器使用
    return model.to(device).eval(), ckpt


# 用冻结的分类器给整个 split 打分，得到 (N, K) 的毒性概率矩阵；
# 结果缓存到 artifacts/scores/<split>.npz，模型名一致就复用（注意：不校验样本数）。
@torch.no_grad()
def score_split(specs: Sequence[ClassifierSpec], records: List[dict], split_name: str,
                device: torch.device, force: bool = False) -> Dict[str, np.ndarray]:
    """Return probs (N, K), labels (N,), latencies (K,), classifier names."""
    out_path = SCORE_DIR / f"{split_name}.npz"   # 每个 split 一个 npz 缓存
    names = [spec.name for spec in specs]
    cur_labels = np.array([row["label"] for row in records], dtype=np.int64)
    if out_path.exists() and not force:
        data = np.load(out_path, allow_pickle=True)
        # 缓存必须同时匹配模型名和标签序列：换数据集/换切分后标签会变，
        # 只比对模型名会静默复用旧概率，导致评估数据与打印的划分对不上。
        same_names = list(data["names"]) == names
        same_labels = (data["labels"].shape == cur_labels.shape
                       and np.array_equal(data["labels"], cur_labels))
        if same_names and same_labels:
            return {k: data[k] for k in data.files}
        print(f"  [cache] {out_path.name} 与当前数据不一致，重新打分")

    # probs: (N, K) 毒性概率矩阵；latencies: (K,) 每个模型的单次耗时（秒）
    probs = np.zeros((len(records), len(specs)), dtype=np.float32)
    latencies = np.zeros(len(specs), dtype=np.float32)
    labels = cur_labels

    for j, spec in enumerate(specs):
        # 逐个分类器加载并打分，第 j 个模型的结果写入第 j 列
        model, ckpt = load_classifier(spec.name, device)
        tokenizer = get_tokenizer(ckpt["tokenizer_name"])
        tensors = encode_split(records, tokenizer, split_name, ckpt["max_len"],
                               knowledge=ckpt.get("use_knowledge", False))
        loader = DataLoader(EncodedDataset(tensors), batch_size=128,
                            shuffle=False, num_workers=0)
        batch_probs = []
        for batch in loader:
            logits = forward_classifier(model, batch, device)   # (B, num_labels)
            # softmax 后取第 1 类（有毒）概率，拼成 (N,)
            batch_probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        probs[:, j] = np.concatenate(batch_probs)    # (N,)
        # 延迟来自训练时测得的单模型平均耗时，单位：秒
        latencies[j] = float(ckpt["test_metrics"]["latency_sec"])
        print(f"  scored {split_name} with {spec.name}: "
              f"mean_p={probs[:, j].mean():.4f}, latency={latencies[j] * 1000:.2f}ms")

    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, probs=probs, labels=labels, latencies=latencies,
             names=np.array(names, dtype=object))
    return {"probs": probs, "labels": labels, "latencies": latencies,
            "names": np.array(names, dtype=object)}


# --------------------------------------------------------------- 基线 ----

# 统一指标口径：Acc/Prec/Rec/F1 + 平均调用数 + 平均延迟(ms) + 吞吐（样本/秒）
def _metrics(preds: np.ndarray, labels: np.ndarray, latencies: np.ndarray,
             calls: np.ndarray) -> Dict[str, float]:
    metrics = compute_metrics(preds, labels)
    metrics["avg_classifiers"] = float(np.mean(calls))
    metrics["avg_latency_ms"] = float(np.mean(latencies) * 1000)   # 秒 -> 毫秒
    # 吞吐 = 样本数 / 总延迟，单位：样本/秒
    metrics["throughput"] = float(len(labels) / max(np.sum(latencies), 1e-9))
    return metrics


# ===================== 静态基线 =====================
# 依次算：5 个单分类器、顺序调用、固定阈值级联、多数投票、软投票，用于和 PPO-CIS 对比。
def static_baselines(probs: np.ndarray, labels: np.ndarray, latencies: np.ndarray,
                     names: Sequence[str], cfg: StaticConfig,
                     stage1_idx: Sequence[int], stage2_idx: Sequence[int]
                     ) -> Dict[str, Dict[str, float]]:
    n, k = probs.shape
    results: Dict[str, Dict[str, float]] = {}

    # 1) 每个单分类器各自判定：阈值 0.5，调用数恒为 1，延迟即该模型耗时
    for j, name in enumerate(names):
        preds = (probs[:, j] >= 0.5).astype(int)
        results[name] = _metrics(preds, labels, np.full(n, latencies[j]), np.ones(n))

    # 2) 顺序级联：所有模型都调用一遍，用最后一个模型判定，调用数恒为 k
    results["static_sequential"] = _metrics(
        (probs[:, stage2_idx[-1]] >= 0.5).astype(int), labels,
        np.full(n, float(np.sum(latencies))), np.full(n, k))

    # 3) 固定阈值级联（核心基线）：第一阶段高置信无毒直接出口，其余升级；
    #    第二阶段按同一阈值判定，两阶段都没定论时用大模型均值兜底。
    xi = cfg.confidence_threshold          # xi 越大越保守：需要更高置信才出口/判毒
    preds = np.zeros(n, dtype=int)
    calls = np.zeros(n, dtype=int)
    sample_latency = np.zeros(n, dtype=float)   # 单位：秒
    for i in range(n):
        escalated = False
        exited = False
        for j in stage1_idx:
            calls[i] += 1
            sample_latency[i] += latencies[j]
            p = probs[i, j]
            if p <= 1.0 - xi:          # 高置信无毒 -> 直接出口
                preds[i] = 0
                exited = True
                break
            if p >= xi:                # 高置信有毒 -> 升级到第二阶段
                escalated = True
                break
        else:
            escalated = True           # 第一阶段用尽仍未出口，只能升级
        if exited:
            continue

        # 第二阶段：同样用单侧阈值判定，任一模型给出高置信结论即停止
        decided = False
        for j in stage2_idx:
            calls[i] += 1
            sample_latency[i] += latencies[j]
            p = probs[i, j]
            if p >= xi:
                preds[i] = 1
                decided = True
                break
            if p <= 1.0 - xi:
                preds[i] = 0
                decided = True
                break
        # 两阶段都没定论：用全部大模型的平均概率兜底
        if not decided:
            preds[i] = int(probs[i, stage2_idx].mean() >= 0.5)

    results["static_cascade"] = _metrics(preds, labels, sample_latency, calls)

    # 4) 全体模型投票（调用数为 k，延迟为全部模型之和）
    votes = (probs >= 0.5).sum(axis=1)                       # 每个样本判有毒的票数
    majority_preds = (votes >= int(np.ceil(k / 2))).astype(int)   # 过半即判有毒
    results["majority_vote"] = _metrics(
        majority_preds, labels, np.full(n, float(np.sum(latencies))), np.full(n, k))
    soft_preds = (probs.mean(axis=1) >= 0.5).astype(int)      # 概率均值 >= 0.5 判有毒
    results["soft_vote"] = _metrics(
        soft_preds, labels, np.full(n, float(np.sum(latencies))), np.full(n, k))

    return results


# ----------------------------------------------------------------- 奖励 ----

def time_reward(total_latency_sec: float, cfg: RewardConfig) -> float:
    """单条样本的处理时间惩罚（逐样本）。

    论文 Eq. (2) 是 ``phi + theta * log2(u - t)``，但它按秒设计：实际延迟只有
    1 ms 量级，``t << u`` 时整个可行区间只变化 0.05，几乎没有梯度；而且
    ``t -> u`` 处会发散到 -inf，低预算下不可用。这里改成线性、无量纲的惩罚
    ``-theta * t / u``：t 越快惩罚越小，量级与分类奖励可比。
    """
    # 线性惩罚：-theta * t / u；t、u 均为秒，max(..., eps) 避免除零
    return cfg.time_phi - cfg.time_theta * total_latency_sec / max(cfg.time_budget, cfg.eps)


def throughput_bonus(total_latency_sec: float, n_samples: int,
                     cfg: RewardConfig) -> float:
    """Eq. (6): ``psi_M = M / sum(t_i)`` for a rollout batch, scaled by the config."""
    # M 为样本数、sum(t_i) 为总延迟（秒），吞吐单位为样本/秒
    return cfg.throughput_scale * n_samples / max(total_latency_sec, cfg.eps)


# ------------------------------------------------------------ 环境 ----_

class PPOEnv:
    """One episode per sample with a two-stage cascade.

    Actions (K+2): 0..K-1 select classifier k, K = "toxic", K+1 = "nontoxic".
    In stage 1 "toxic" means *escalate to stage 2*; in stage 2 it terminates.
    """

    # obs() 在 β 向量与阶段标志之后追加的统计特征，顺序与 _state_features 一致
    STATE_FEATURES = ("mean", "max", "min", "range", "entropy",
                      "disagreement", "used_ratio")

    def __init__(self, probs: np.ndarray, labels: np.ndarray, latencies: np.ndarray,
                 reward_cfg: RewardConfig, stage1_idx: Sequence[int],
                 stage2_idx: Sequence[int], max_steps: int = 8,
                 threshold: float = 0.7,
                 stage2_priority: Optional[Sequence[int]] = None):
        self.probs = torch.as_tensor(probs, dtype=torch.float32)          # (N_all, K)
        self.labels = torch.as_tensor(labels, dtype=torch.long)           # (N_all,)
        self.latencies = torch.as_tensor(latencies, dtype=torch.float32)  # (K,) 秒
        self.cfg = reward_cfg
        self.K = self.probs.shape[1]          # 分类器数量
        self.action_dim = self.K + 2          # K 个调用动作 + 判毒 + 判无毒
        self.stage1_idx = list(stage1_idx)
        self.stage2_idx = list(stage2_idx)
        self.max_steps = max_steps
        self.threshold = threshold
        # Stage 2 判定优先级：rank 越小越优先，第一个是主判定模型。
        # 默认沿用 stage2_idx 的顺序，train_ppo 会按 --stage2_priority 传入。
        priority = list(stage2_priority) if stage2_priority else self.stage2_idx
        self.stage2_rank = {j: r for r, j in enumerate(priority)}
        # 主判定模型固定为 Stage 2 里优先级最高的那个（默认 bert），不随调用顺序变化。
        self.stage2_primary = (min(self.stage2_idx,
                                   key=lambda j: self.stage2_rank.get(j, len(priority)))
                               if self.stage2_idx else None)
        self.n = 0

    # ---------------------------------------------------------- 生命周期 ----
    def reset(self, indices) -> torch.Tensor:
        # 切到给定样本子集，并清空所有逐样本状态
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.cur_probs = self.probs[self.indices]     # (n, K)
        self.cur_labels = self.labels[self.indices]   # (n,)
        self.n = self.cur_probs.shape[0]
        self.state = torch.full((self.n, self.K), -1.0)         # β 向量，-1 表示未调用
        self.used = torch.zeros((self.n, self.K), dtype=torch.bool)
        self.stage = torch.ones(self.n, dtype=torch.long)       # 1 = 第一阶段，2 = 第二阶段
        self.done = torch.zeros(self.n, dtype=torch.bool)
        self.pred = torch.full((self.n,), -1, dtype=torch.long)  # -1 = 尚未判定
        self.calls = torch.zeros(self.n, dtype=torch.long)      # 已调用模型次数
        self.elapsed = torch.zeros(self.n, dtype=torch.float32)  # 累计延迟（秒）
        # 分阶段调用次数：日志里用来区分 Stage 1 / Stage 2 各调了几次。
        self.stage1_calls = torch.zeros(self.n, dtype=torch.long)
        self.stage2_calls = torch.zeros(self.n, dtype=torch.long)
        # 每条样本的终止奖励，供验证集按“平均奖励”选择 epoch。
        self.ep_reward = torch.zeros(self.n, dtype=torch.float32)
        # 奖励拆成两项：分类奖励（对/错）和时间惩罚，方便训练日志单独打印。
        self.cls_reward = torch.zeros(self.n, dtype=torch.float32)
        self.time_penalty = torch.zeros(self.n, dtype=torch.float32)
        return self.obs()

    def obs(self) -> torch.Tensor:
        """状态：β 向量（K 维）+ 阶段标志 + 7 个不确定性特征。

        β 向量的前两位是小模型的概率、后三位是大模型的概率；当“两个小模型都调过、
        还没升级”和“刚升级、还没调大模型”时 β 完全相同，仅靠 β 无法区分这两
        种处境（前者还能出口判无毒，后者必须先调大模型）。因此额外拼接一维阶段
        标志，让策略和价值函数能判断“现在是不是已经进入第二阶段”。

        阶段标志之后再拼 7 个统计特征（均值 / 最大 / 最小 / 极差 / 熵 / 分歧 /
        已调用比例），让策略不必自己从 K 个孤立概率里推断“模型们是一致还是
        互相打架”，从而更容易识别高不确定性、高分歧的难样本。特征只统计已调用
        的模型，未调用的 -1 不参与计算。
        """
        # 阶段标志拼成 (n, 1)，与 β 向量 (n, K) 拼接
        stage_flag = (self.stage == 2).float().unsqueeze(1)
        return torch.cat([self.state, stage_flag, self._state_features()], dim=1)

    @property
    def obs_dim(self) -> int:
        # β 向量 + 阶段标志 + 不确定性特征
        return self.K + 1 + len(self.STATE_FEATURES)

    # 在“已调用”的模型概率上计算不确定性统计量，返回 (n, 7)。
    # 只用 self.state（β 向量，未调用为 -1），绝不使用 self.cur_probs，
    # 否则会把尚未调用模型的分数泄漏给策略，破坏 MDP 的时序假设。
    def _state_features(self) -> torch.Tensor:
        p = self.state                                    # (n, K)，未调用为 -1
        used = self.used                                  # (n, K) bool
        cnt = used.sum(dim=1).float()                     # (n,) 已调用模型数
        safe = cnt.clamp(min=1.0)                         # 防止除以 0

        # 均值：正好是 Stage 1 的出口门控量（1 - mean >= threshold），直接暴露给策略
        mean = (p.clamp(min=0.0) * used).sum(dim=1) / safe
        # 逐样本的最大 / 最小概率；一个都没调用时统一记 0
        max_p = p.masked_fill(~used, -1.0).max(dim=1).values.clamp(min=0.0)
        min_p = p.masked_fill(~used, 2.0).min(dim=1).values.clamp(max=1.0)
        min_p = min_p.masked_fill(cnt == 0, 0.0)
        # 极差：最大最小概率差，越大说明模型之间的判断越撕裂
        rng = (max_p - min_p).clamp(min=0.0)

        # 二元熵（按 ln2 归一化到 [0, 1]）：单个模型自己有多犹豫
        q = p.clamp(1e-6, 1.0 - 1e-6)
        ent = -(q * q.log() + (1.0 - q) * (1.0 - q).log()) / math.log(2.0)
        entropy = (ent * used).sum(dim=1) / safe

        # 模型间分歧：已调用模型两两概率差的均值；不足两个模型时记 0
        pair = used.unsqueeze(2) & used.unsqueeze(1)      # (n, K, K)
        diff = (p.unsqueeze(2) - p.unsqueeze(1)).abs()
        n_pairs = pair.sum(dim=(1, 2)).float().clamp(min=1.0)
        disagreement = (diff * pair).sum(dim=(1, 2)) / n_pairs

        # 已调用比例：告诉策略当前掌握了多少信息、处在轨迹的什么位置
        used_ratio = cnt / float(self.K)

        return torch.stack([mean, max_p, min_p, rng, entropy,
                            disagreement, used_ratio], dim=1)

    def _stage_columns(self, i: int) -> List[int]:
        # 当前阶段可调用的模型列：第一阶段用小模型，第二阶段用大模型
        return self.stage1_idx if int(self.stage[i]) == 1 else self.stage2_idx

    # ===================== Stage 2 判定（主模型固定优先） =====================
    # 主判定模型固定为 stage2_priority 里排名最高的那个（默认 bert），与调用顺序无关：
    #   0) 主模型还没被调用 -> 不判定，逼策略先把主模型调出来；
    #   1) 主模型 p >= threshold      -> 判有毒；
    #   2) 主模型 p <= 1 - threshold  -> 判无毒；
    #   3) 落在灰区 (1-threshold, threshold) 时，与已调用的参考模型取平均，以 0.5 切开；
    #   4) 灰区且没有参考模型可参照 -> 暂不判定，让策略继续调用。
    # 返回 (pred, decided)；decided=False 表示当前信息不足以做结论。
    def _stage2_decision(self, i: int, used_cols: Sequence[int]) -> Tuple[int, bool]:
        primary = self.stage2_primary
        if primary is None or not bool(self.used[i, primary]):
            return 0, False
        p1 = float(self.state[i, primary])   # 主判定模型的 p(toxic)
        if p1 >= self.threshold:             # 高置信有毒
            return 1, True
        if 1.0 - p1 >= self.threshold:       # 高置信无毒
            return 0, True
        # 灰区：按优先级找已调用的参考模型，与主模型取平均后以 0.5 切开
        refs = sorted([j for j in used_cols
                       if j != primary and j in self.stage2_rank],
                      key=lambda j: self.stage2_rank[j])
        if refs:
            p2 = float(self.state[i, refs[0]])
            return (1 if 0.5 * (p1 + p2) >= 0.5 else 0), True
        if all(bool(self.used[i, j]) for j in self.stage2_idx):
            return (1 if p1 >= 0.5 else 0), True
        return 0, False

    def action_mask(self) -> torch.Tensor:
        """返回每条样本当前的合法动作掩码。

        第一阶段：只输出“无毒”。融合后的无毒概率达到阈值就允许出口；只要已经
        调用过至少一个模型，就允许随时升级到第二阶段（不再要求把第一阶段用满，
        这样策略才能学“什么时候跳过剩下的小模型”）。

        第二阶段：由主判定模型（默认 bert）给出结论；只有当它落在灰区时，才用
        下一优先级的模型做第二意见，避免弱模型参与平均稀释强模型。
        """
        mask = torch.zeros((self.n, self.action_dim), dtype=torch.bool)
        for i in range(self.n):
            if self.done[i]:
                continue                     # 已终止样本没有任何合法动作
            cols = self._stage_columns(i)
            # 当前阶段尚未调用的模型都可以调用
            for k in cols:
                if not self.used[i, k]:
                    mask[i, k] = True

            used_cols = [k for k in cols if bool(self.used[i, k])]
            if not used_cols:
                continue                     # 还没调过模型时只能继续调用，不能判定

            if int(self.stage[i]) == 1:
                # 第一阶段只用已调用小模型的 p(toxic) 均值作为融合概率
                mean_toxic = float(torch.stack(
                    [self.state[i, k] for k in used_cols]).mean())
                mean_nontoxic = 1.0 - mean_toxic
                if mean_nontoxic >= self.threshold:
                    mask[i, self.K + 1] = True      # 融合概率可信 -> 判无毒出口
                mask[i, self.K] = True              # 调用过模型即可升级
            else:
                # 第二阶段：主判定模型说了算，灰区才找第二意见
                pred, decided = self._stage2_decision(i, used_cols)
                if decided:
                    mask[i, self.K if pred == 1 else self.K + 1] = True
        return mask

    # ------------------------------------------------------------- 奖励 ----
    # 终止奖励 = 分类奖励（判对 +r；FN、FP 分别按各自倍率惩罚）+ 本条样本的时间惩罚（-theta*t/u）
    def _terminal_reward(self, i: int, pred: int) -> float:
        label = int(self.cur_labels[i])
        r = self.cfg.correct_reward
        # 分类奖励：判对 +r；FN（漏报）与 FP（误报）使用不同的惩罚倍率。
        if pred == label:
            cls_reward = r
        elif pred == 0 and label == 1:       # FN：真有毒判成无毒
            cls_reward = -self.cfg.fn_penalty_factor * r
        else:                               # FP：真无毒判成有毒
            cls_reward = -self.cfg.penalty_factor * r
        # 时间惩罚：调用越多、延迟越大，这一项越负（秒）
        penalty = time_reward(float(self.elapsed[i]), self.cfg)
        # 拆项存下来，供训练日志区分“判断变准”和“调用变少”带来的奖励变化。
        self.cls_reward[i] = cls_reward
        self.time_penalty[i] = penalty
        return cls_reward + penalty

    # 把某条样本标记为结束：结算奖励、记录预测值（每条只结算一次）
    def _terminate(self, i: int, pred: int, rewards: torch.Tensor) -> None:
        if self.done[i]:
            return
        value = self._terminal_reward(i, pred)
        rewards[i] += value          # 终止奖励计入该样本当前步
        self.ep_reward[i] = value
        self.pred[i] = pred
        self.done[i] = True

    def _force_decision(self, i: int, rewards: torch.Tensor) -> None:
        """步数用尽时的兜底：按与掩码完全相同的单侧阈值规则判定。"""
        cols = [k for k in self._stage_columns(i) if bool(self.used[i, k])]
        if not cols:
            cols = [k for k in range(self.K) if bool(self.used[i, k])]
        if not cols:
            self._terminate(i, 0, rewards)
            return
        if int(self.stage[i]) == 2:
            pred, decided = self._stage2_decision(i, cols)
            if not decided:
                # 灰区且没有第二个模型可参照：优先用主模型自己的 0.5，保证一定有结果
                order = sorted([j for j in cols if j in self.stage2_rank],
                               key=lambda j: (j != self.stage2_primary,
                                              self.stage2_rank[j]))
                pred = 1 if (order and float(self.state[i, order[0]]) >= 0.5) else 0
            self._terminate(i, pred, rewards)
            return
        mean_nontoxic = 1.0 - float(self.cur_probs[i, cols].mean())
        self._terminate(i, 0 if mean_nontoxic >= self.threshold else 1, rewards)

    # ---------------------------------------------------------------- 单步 ----
    # 执行一步：判定/升级类动作结算或切换阶段；模型类动作记录概率、调用数和延迟。
    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rewards = torch.zeros(self.n)          # 本步各样本产生的奖励
        for i in range(self.n):
            if self.done[i]:
                continue
            action = int(actions[i])

            if action >= self.K:
                # 判定 / 升级类动作
                if int(self.stage[i]) == 1:
                    if action == self.K:          # 第一阶段判毒 = 升级到第二阶段
                        self.stage[i] = 2
                    else:                          # 置信无毒 -> 直接出口
                        self._terminate(i, 0, rewards)
                else:
                    # 第二阶段：K 判有毒，K+1 判无毒，直接终止
                    self._terminate(i, 1 if action == self.K else 0, rewards)
                continue

            # 模型类动作：写入 p(toxic)，标记已用，累加调用数与延迟
            k = action
            self.state[i, k] = self.cur_probs[i, k]
            self.used[i, k] = True
            self.calls[i] += 1
            # 按当前阶段分别计数，训练日志据此打印 Stage 1 / Stage 2 的平均调用数。
            if int(self.stage[i]) == 1:
                self.stage1_calls[i] += 1
            else:
                self.stage2_calls[i] += 1
            self.elapsed[i] += float(self.latencies[k])   # 延迟单位：秒
            # 不再在“阶段用尽”时强制切换：升级与判定都交给策略按掩码决定，
            # 否则打完两个小模型就再也没有“出口判无毒”的机会。
        return rewards, self.done.clone()

    # 每条样本当前累计的延迟（秒），评估时用来算平均延迟和吞吐
    def sample_latency(self) -> torch.Tensor:
        return self.elapsed.clone()

    # 收尾：对达到 max_steps 仍没判定的样本强制做出判定
    def finalize(self) -> None:
        """Force a decision for any sample left undecided after ``max_steps``."""
        rewards = torch.zeros(self.n)
        for i in range(self.n):
            if not self.done[i]:          # 超步数仍无结论 -> 强制判定
                self._force_decision(i, rewards)
