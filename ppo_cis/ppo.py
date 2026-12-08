"""PPO-Clip agent, rollout collection, GAE and the clipped update.

The policy is the paper's classifier-selection policy:
    observation = beta vector (one toxicity probability per classifier, -1 if unused)
    action      = call classifier k, or decide toxic / nontoxic
    stage 1     = high-throughput models; "toxic" escalates to stage 2
    stage 2     = high-accuracy models; "toxic" / "nontoxic" terminate

Besides the PPO objective we add an auxiliary cross-entropy head.  It is trained
on the true labels during the update (they are available offline) and never used
at inference time; its only purpose is to shape the shared representation, which
is how the cross-entropy loss requested for this experiment enters the RL loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .config import PPOConfig, RewardConfig
from .pipeline import throughput_bonus
from .utils import compute_metrics


# ===================== 策略网络 =====================
# 输入状态（β 向量 + 阶段位），输出动作 logits（非法动作已屏蔽）、状态价值和辅助分类 logits。
# 主干只服务策略；critic 单独一路网络；辅助头挂在主干预隐藏层上，只在训练时用标签监督。
class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64,
                 num_classes: int = 2):
        super().__init__()
        # 策略主干：两层 MLP（state_dim -> H -> H），让策略能组合多个模型的
        # 概率与阶段信息，而不是只做一层线性变换后直接输出动作。
        self.policy_body = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        # actor 输出每个动作的 logits，形状 (B, action_dim)
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        # critic 独立一路：同样用两层 MLP 拟合状态价值 (B,)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # 辅助分类头：接在策略主干的 hidden 上，只在训练时用真实标签监督
        self.aux_head = nn.Linear(hidden_dim, num_classes)

    def forward(self, state: torch.Tensor, mask: torch.Tensor):
        hidden = self.policy_body(state)                     # (B, H)
        # 非法动作位置填 -1e9，softmax 后概率≈0，保证采样不会选中
        logits = self.policy_head(hidden).masked_fill(~mask, -1e9)
        value = self.critic(state).squeeze(-1)               # (B, 1) -> (B,)
        aux_logits = self.aux_head(hidden)                   # (B, num_classes)
        return logits, value, aux_logits

    # 按当前策略采样一个动作，同时返回 log 概率、状态价值、辅助 logits 和熵
    @torch.no_grad()
    def act(self, state: torch.Tensor, mask: torch.Tensor):
        logits, value, aux_logits = self.forward(state, mask)
        # 在屏蔽后的 logits 上建分类分布，采样一个动作并取对应的 log 概率
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value, aux_logits, dist.entropy()


# 一次 rollout 的容器：按时间步存放观测、掩码、动作、旧 log 概率、价值、奖励、
# 终止标志、有效步标志和样本标签，外加整批统计量。维度约定：(T, N, ...)，
# 其中 S = 观测维（K+1），A = 动作维（K+2）。
@dataclass
class Rollout:
    obs: torch.Tensor          # (T, N, S)
    masks: torch.Tensor        # (T, N, A)
    actions: torch.Tensor      # (T, N)
    log_probs: torch.Tensor    # (T, N)
    values: torch.Tensor       # (T, N)
    rewards: torch.Tensor      # (T, N)
    dones: torch.Tensor        # (T, N)
    valid: torch.Tensor        # (T, N)
    labels: torch.Tensor       # (T, N)
    stats: Dict[str, float]


# ===================== 轨迹采样 =====================
# 用当前策略把一批样本完整跑一遍（直到全部终止或达到最大步数），
# 逐步记录状态、掩码、动作、log 概率和价值，供后续 GAE 与 PPO 更新使用。
@torch.no_grad()
def collect_rollout(env, policy: ActorCritic, device: torch.device,
                    reward_cfg: RewardConfig, explore_decide: float = 0.0) -> Rollout:
    """Run one full episode set (``env`` must already be reset).

    ``explore_decide`` forces an early terminal action on a fraction of the
    samples where a decide/advance action is legal.  Without it the "decide"
    actions are sampled too rarely to ever get a gradient, and the policy
    collapses into calling every classifier.
    """
    n = env.n                                              # 本批样本数
    obs_list, mask_list, action_list, logp_list = [], [], [], []
    value_list, reward_list, done_list, valid_list, label_list = [], [], [], [], []

    for _ in range(env.max_steps):
        # masks: (N, A) 合法动作；valid: (N,) 仍有合法动作、尚未终止的样本
        masks = env.action_mask()
        valid = masks.any(dim=1)
        if not bool(valid.any()):
            break

        state = env.obs()                                  # (N, S)
        actions = torch.zeros(n, dtype=torch.long)
        log_probs = torch.zeros(n)
        values = torch.zeros(n)

        # 只把有效样本送进网络，下面再按 valid 写回长度为 N 的缓冲区
        state_v = state[valid].to(device)                  # (N_valid, S)
        mask_v = masks[valid].to(device)                   # (N_valid, A)
        logits, value, _ = policy(state_v, mask_v)
        dist = Categorical(logits=logits)
        sampled = dist.sample()

        # 强制探索：以 explore_decide 的概率把“本该判定”的样本强制走判定动作，
        # 否则判定动作采样太少、拿不到梯度，策略会退化成“把所有分类器都调一遍”。
        if explore_decide > 0.0:
            decide_ok = mask_v[:, env.K:env.K + 2]
            can_decide = decide_ok.any(dim=1)
            force_mask = (torch.rand(can_decide.shape, device=device) < explore_decide) & can_decide
            if bool(force_mask.any()):
                # -1 哨兵表示未调用，均值只统计已调用过的模型
                used_mask = state_v >= 0
                mean_p = ((state_v * used_mask).sum(dim=1)
                          / used_mask.sum(dim=1).clamp(min=1))
                # 阈值已不参与正常判定，这里用 0.5 作为探索时的倾向：
                # 平均 p(toxic) 过半就倾向判毒/升级，否则倾向判无毒出口。
                prefer = torch.where(
                    mean_p >= 0.5,
                    torch.full_like(sampled, env.K),
                    torch.full_like(sampled, env.K + 1))
                other = torch.where(prefer == env.K, env.K + 1, env.K)
                prefer_ok = decide_ok.gather(
                    1, (prefer - env.K).unsqueeze(1)).squeeze(1)
                chosen = torch.where(prefer_ok, prefer, other)
                sampled = torch.where(force_mask, chosen, sampled)

        # 有效样本的网络输出写回长度 N 的缓冲区，无效位置保持 0
        actions[valid] = sampled.cpu()
        log_probs[valid] = dist.log_prob(sampled).cpu()
        values[valid] = value.cpu()
        rewards, dones = env.step(actions)     # 逐样本奖励与终止标志 (N,)

        obs_list.append(state)
        mask_list.append(masks)
        action_list.append(actions)
        logp_list.append(log_probs)
        value_list.append(values)
        reward_list.append(rewards)
        done_list.append(dones)
        valid_list.append(valid)
        label_list.append(env.cur_labels.clone())

    def stack(seq):
        # 把 T 个 (N, ...) 张量堆叠成 (T, N, ...)
        return torch.stack(seq, dim=0)

    rewards_t = stack(reward_list)
    dones_t = stack(done_list)

    # Eq. (6)：批量吞吐奖励 psi_M = M / sum(t_i)（总延迟单位：秒），
    # 当前 throughput_scale = 0，这一项不参与训练，只作报告指标。
    psi = throughput_bonus(float(env.sample_latency().sum()), n, reward_cfg)
    share = psi / max(n, 1)            # 均摊到每条样本的终止步
    # 定位每条样本第一次 done 的时间步；始终未终止的样本记到最后一个时间步
    has_done = dones_t.any(dim=0)
    first_done = dones_t.float().argmax(dim=0)
    fallback = torch.full_like(first_done, rewards_t.shape[0] - 1)
    target = torch.where(has_done, first_done, fallback)
    rewards_t[target, torch.arange(n)] += share

    # 整批统计：总奖励、平均调用次数、吞吐 psi、从未升级到第二阶段的样本比例
    stats = {
        "episode_reward": float(rewards_t[stack(valid_list)].sum()),
        "avg_calls": float(env.calls.float().mean()),
        "throughput_psi": float(psi),
        # 完全没有升级到第二阶段的样本比例 = Stage 1 提前退出率
        "no_escalate_rate": float((env.stage == 1).float().mean()),
        # 升级到第二阶段的样本比例
        "escalate_rate": float((env.stage == 2).float().mean()),
        # Stage 1 / Stage 2 各自的平均调用次数
        "stage1_calls": float(env.stage1_calls.float().mean()),
        "stage2_calls": float(env.stage2_calls.float().mean()),
        # 奖励拆分：分类奖励（对 +r / 错 -iota*r）与时间惩罚，按样本取均值
        "cls_reward": float(env.cls_reward.mean()),
        "time_penalty": float(env.time_penalty.mean()),
    }

    # 动作分布直方图：只统计真正执行过的动作，换算成占比，便于看出策略偏好。
    actions_t = stack(action_list)                 # (T, N)
    valid_t = stack(valid_list)                    # (T, N)
    action_counts = torch.bincount(actions_t[valid_t].long(),
                                   minlength=env.action_dim).float()
    total_actions = max(float(action_counts.sum()), 1.0)
    for k in range(env.action_dim):
        stats[f"action_{k}"] = float(action_counts[k]) / total_actions
    return Rollout(
        obs=stack(obs_list),
        masks=stack(mask_list),
        actions=stack(action_list),
        log_probs=stack(logp_list),
        values=stack(value_list),
        rewards=rewards_t,
        dones=dones_t,
        valid=stack(valid_list),
        labels=stack(label_list),
        stats=stats,
    )


# ===================== 优势估计（GAE） =====================
# 从后往前累积 TD 误差得到每一步的优势和回报；终止之后和无效步不参与传播。
def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                valid: torch.Tensor, gamma: float, lam: float
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation with per-step validity masks."""
    steps, n = rewards.shape
    advantages = torch.zeros_like(rewards)   # (T, N)
    last_gae = torch.zeros(n)                # 上一步的 GAE，用于反向递推
    for t in reversed(range(steps)):
        if t + 1 < steps:
            next_value = values[t + 1]
            # 终止或下一步无效时置 0，切断跨边界的自举
            next_nonterminal = (~dones[t]).float() * valid[t + 1].float()
        else:
            next_value = torch.zeros(n)
            next_nonterminal = (~dones[t]).float()

        # TD 误差 delta = r_t + gamma * V_{t+1} - V_t
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        # GAE 递推：A_t = delta + gamma * lam * A_{t+1}
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        # 无效步不产生优势
        advantages[t] = last_gae * valid[t].float()

    # λ-return = 优势 + 基线价值，作为 critic 的回归目标
    returns = advantages + values
    return advantages, returns


# ===================== PPO-Clip 更新 =====================
# 对同一批 rollout 反复训练若干轮，目标 = 策略损失 + 价值损失 + 熵奖励 + 辅助交叉熵。
def ppo_update(policy: ActorCritic, optimizer: torch.optim.Optimizer,
               rollout: Rollout, cfg: PPOConfig) -> Dict[str, float]:
    # 只保留有效步，摊平成 (M, ...) 参与更新
    valid = rollout.valid
    obs = rollout.obs[valid]
    masks = rollout.masks[valid]
    actions = rollout.actions[valid]
    old_log_probs = rollout.log_probs[valid]
    labels = rollout.labels[valid]

    # 先在完整 (T, N) 上算 GAE，再取有效步
    advantages, returns = compute_gae(
        rollout.rewards, rollout.values, rollout.dones, valid, cfg.gamma, cfg.lam)
    advantages = advantages[valid]
    returns = returns[valid]
    # 优势标准化：减均值除标准差，加 1e-8 防止除零
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # explained variance：critic 对回报的解释程度，越接近 1 说明价值函数越准；
    # 用更新前的旧价值计算，避免被本次更新“污染”。
    old_values = rollout.values[valid]
    return_var = float(returns.var().item()) if returns.numel() > 1 else 0.0
    explained_var = (1.0 - float((returns - old_values).var().item()) / (return_var + 1e-8)
                     if return_var > 0 else 0.0)

    stats: Dict[str, float] = {}
    # 对同一批数据重复 update_epochs 轮；stats 每轮覆盖，最终返回最后一轮的值
    for _ in range(cfg.update_epochs):
        logits, new_values, aux_logits = policy(obs, masks)
        dist = Categorical(logits=logits)
        new_log_probs = dist.log_prob(actions)

        # PPO-Clip 主目标：ratio = pi_new / pi_old，超出 [1-eps, 1+eps] 的部分被截断
        ratio = torch.exp(new_log_probs - old_log_probs)
        surrogate_1 = ratio * advantages
        surrogate_2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * advantages
        # 取两者较小值再取负：乐观方向不额外奖励，悲观方向保留梯度
        policy_loss = -torch.min(surrogate_1, surrogate_2).mean()

        # 价值回归 / 熵奖励 / 辅助分类交叉熵（辅助头只在更新时用标签监督，推理不参与）
        value_loss = F.mse_loss(new_values, returns)
        entropy = dist.entropy().mean()          # 平均策略熵，鼓励探索
        aux_loss = F.cross_entropy(aux_logits, labels)

        # 总损失：策略 + 价值 - 熵正则（熵越大越好，故取负）+ 辅助交叉熵
        loss = (policy_loss
                + cfg.value_coef * value_loss
                - cfg.entropy_coef * entropy
                + cfg.aux_coef * aux_loss)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # 按全局梯度范数裁剪，防止 PPO 单步更新过大；返回值是裁剪前的梯度范数。
        grad_norm = float(nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm))
        optimizer.step()

        # approx_kl：新旧策略的近似 KL，衡量这次更新把策略推了多远；
        # 用 (ratio - 1) - log(ratio) 这个低方差估计，ratio=1 时为 0。
        approx_kl = float(((ratio - 1.0) - torch.log(ratio.clamp(min=1e-8))).mean().item())

        # clip_fraction：被裁剪（|ratio-1| > eps）的样本占比，用于监控更新幅度
        stats = {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
            "aux_ce": float(aux_loss.item()),
            "clip_fraction": float(
                (torch.abs(ratio - 1.0) > cfg.clip).float().mean().item()),
            "approx_kl": approx_kl,
            "explained_var": explained_var,
            "grad_norm": grad_norm,
        }
    return stats


# ===================== 训练主循环 =====================
# 每个 epoch 打乱样本 → 切 batch → 采样轨迹 → PPO 更新，最后汇总并打印每轮统计。
def train_ppo(env, cfg: PPOConfig, device: torch.device, reward_cfg: RewardConfig,
              log=print, val_env=None, val_metric: str = "reward",
              action_labels: Optional[Sequence[str]] = None,
              ) -> Tuple[ActorCritic, List[Dict[str, float]]]:
    """训练主循环。

    给定 ``val_env`` 时，每轮结束在验证集上做一次贪心评估，按 ``val_metric``
    （reward / f1 / accuracy）保留最好的一轮策略；没有验证集时返回最后一轮。
    """
    # 观测维度 = K+1（β 向量 + 阶段标志），动作维度 = K+2
    policy = ActorCritic(env.obs_dim, env.action_dim, cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    n_samples = env.probs.shape[0]
    n_batches = (n_samples + cfg.batch_size - 1) // cfg.batch_size
    history: List[Dict[str, float]] = []
    best_score, best_state, best_epoch = float("-inf"), None, 0
    for epoch in range(cfg.epochs):
        # 每轮重新打乱样本，再按 batch_size 切块
        perm = torch.randperm(n_samples)
        batch_stats: List[Dict[str, float]] = []
        for batch_idx, start in enumerate(range(0, n_samples, cfg.batch_size), start=1):
            indices = perm[start:start + cfg.batch_size]
            env.reset(indices)               # 把环境限定到当前 batch
            rollout = collect_rollout(env, policy, device, reward_cfg,
                                      explore_decide=cfg.explore_decide)
            stats = ppo_update(policy, optimizer, rollout, cfg)
            # 并入 rollout 的整批统计（动作分布、阶段调用、奖励拆分）和训练准确率
            stats.update(rollout.stats)
            stats["train_accuracy"] = float(
                (env.pred == env.cur_labels).float().mean().item())
            batch_stats.append(stats)

            # 每 10 个 batch 打一行，观察一轮内部是否稳定；最后一个 batch 也打。
            if batch_idx % 10 == 0 or batch_idx == n_batches:
                log("  epoch {}/{} batch {}/{}: reward={:.1f} acc={:.4f} "
                    "calls={:.2f} s1={:.2f} s2={:.2f} exit={:.3f} esc={:.3f} "
                    "clsR={:.3f} timeP={:.3f} H={:.3f} KL={:.5f} EV={:.3f} grad={:.2f}".format(
                        epoch + 1, cfg.epochs, batch_idx, n_batches,
                        stats["episode_reward"], stats["train_accuracy"],
                        stats["avg_calls"], stats["stage1_calls"],
                        stats["stage2_calls"], stats["no_escalate_rate"],
                        stats["escalate_rate"], stats["cls_reward"],
                        stats["time_penalty"], stats["entropy"],
                        stats["approx_kl"], stats["explained_var"],
                        stats["grad_norm"]))

        # 对本轮所有 batch 的指标逐项取均值（键来自 rollout / PPO 更新，动态汇总）
        keys = tuple(batch_stats[0].keys())
        epoch_stats = {
            key: float(sum(s[key] for s in batch_stats) / len(batch_stats))
            for key in keys
        }
        epoch_stats["epoch"] = epoch + 1

        # 验证集评估：按 val_metric 选择 epoch，同时记录 acc / f1 / 混淆矩阵。
        if val_env is not None:
            val_metrics = evaluate_policy(policy, val_env, device)
            epoch_stats["val_reward"] = val_metrics["mean_reward"]
            epoch_stats["val_accuracy"] = val_metrics["accuracy"]
            epoch_stats["val_f1"] = val_metrics["f1"]
            epoch_stats["val_macro_f1"] = val_metrics["macro_f1"]
            epoch_stats["val_throughput"] = val_metrics["throughput"]
            # 验证集混淆矩阵：TP/FP/FN/TN 直接写进每轮记录。
            for name in ("tp", "fp", "fn", "tn"):
                epoch_stats[f"val_{name}"] = float(val_metrics[name])
            if val_metric == "f1":
                score = val_metrics["f1"]
            elif val_metric == "accuracy":
                score = val_metrics["accuracy"]
            else:
                score = val_metrics["mean_reward"]
            # 严格大于才更新，保存当前最优策略的 CPU 副本
            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in policy.state_dict().items()}

        history.append(epoch_stats)
        log("PPO epoch {}/{}: reward={:.2f} acc={:.4f} calls={:.2f} "
            "s1={:.2f} s2={:.2f} exit={:.3f} esc={:.3f} "
            "clsR={:.3f} timeP={:.3f} loss={:.4f} pi={:.4f} v={:.4f} "
            "H={:.3f} auxCE={:.4f} KL={:.5f} EV={:.3f} grad={:.2f}".format(
                epoch + 1, cfg.epochs, epoch_stats["episode_reward"],
                epoch_stats["train_accuracy"], epoch_stats["avg_calls"],
                epoch_stats["stage1_calls"], epoch_stats["stage2_calls"],
                epoch_stats["no_escalate_rate"], epoch_stats["escalate_rate"],
                epoch_stats["cls_reward"], epoch_stats["time_penalty"],
                epoch_stats["loss"], epoch_stats["policy_loss"],
                epoch_stats["value_loss"], epoch_stats["entropy"],
                epoch_stats["aux_ce"], epoch_stats["approx_kl"],
                epoch_stats["explained_var"], epoch_stats["grad_norm"]))
        # 动作分布直方图：百分比形式打印，直接看策略偏好哪个模型/动作。
        names = (list(action_labels) if action_labels is not None
                 else [f"act{k}" for k in range(env.K)]
                 + ["decide_toxic", "decide_nontoxic"])
        names = (names + [f"act{k}" for k in range(len(names), env.action_dim)])
        act_hist = " ".join(
            f"{names[k]}={epoch_stats.get(f'action_{k}', 0.0) * 100:.1f}%"
            for k in range(env.action_dim))
        log(f"  action distribution: {act_hist}")
        if val_env is not None:
            log("  val: acc={:.4f} f1={:.4f} macroF1={:.4f} reward={:.3f} thr={:.0f} "
                "TP={:.0f} FP={:.0f} FN={:.0f} TN={:.0f}".format(
                    epoch_stats["val_accuracy"], epoch_stats["val_f1"],
                    epoch_stats["val_macro_f1"], epoch_stats["val_reward"],
                    epoch_stats["val_throughput"], epoch_stats["val_tp"],
                    epoch_stats["val_fp"], epoch_stats["val_fn"],
                    epoch_stats["val_tn"]))

    if best_state is not None:
        policy.load_state_dict(best_state)
        log(f"PPO best epoch by validation {val_metric}: {best_epoch}/{cfg.epochs}")
    return policy, history


# ===================== 评估 =====================
# 用贪心策略（argmax）跑完整个数据集，输出 Acc/Prec/Rec/F1、平均调用数、延迟和吞吐。
@torch.no_grad()
def evaluate_policy(policy: ActorCritic, env, device: torch.device) -> Dict[str, float]:
    """Greedy evaluation over the whole split."""
    env.reset(torch.arange(env.probs.shape[0]))   # 在整个 split 上开一轮 episode
    for _ in range(env.max_steps):
        masks = env.action_mask()
        if not bool(masks.any()):
            break
        logits, _, _ = policy(env.obs().to(device), masks.to(device))
        # 贪心：直接取 logits 最大的合法动作，不采样
        actions = logits.argmax(dim=1).cpu()
        env.step(actions)

    env.finalize()                                # 给超步数样本兜底判定
    preds = env.pred.numpy()
    labels = env.cur_labels.numpy()
    metrics = compute_metrics(preds, labels)
    metrics["avg_classifiers"] = float(env.calls.float().mean())
    latencies = env.sample_latency().numpy()      # 单位：秒
    metrics["avg_latency_ms"] = float(latencies.mean() * 1000)  # 秒 -> 毫秒
    # 吞吐 = 样本数 / 总延迟，单位：样本/秒
    metrics["throughput"] = float(len(labels) / max(latencies.sum(), 1e-9))
    # 平均终止奖励：与训练目标同口径，用作验证集上的 epoch 选择标准。
    metrics["mean_reward"] = float(env.ep_reward.mean())
    return metrics
