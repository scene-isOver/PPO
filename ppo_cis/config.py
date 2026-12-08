"""PPO-CIS configuration: two-stage cascade over five ToxiCN classifiers.

Reference paper:
    Bodaghi, Fung & Schmitt, "PPO-CIS: A Deep Reinforcement Learning Framework
    for Real-Time Toxicity Detection in Social Media", Knowledge-Based Systems, 2026.

Layout (as requested):
    * Stage 1 (high throughput): two small variants, BERT-Tiny and DistilRoBERTa.
    * Stage 2 (high accuracy): the three base classifiers already in this folder.

Stage 1 only performs the "high-confidence nontoxic -> exit" decision; anything
else escalates to Stage 2, which makes the final toxic / nontoxic decision.
This mirrors the paper's cascade and keeps the maximum number of calls at
``len(stage1) + len(stage2)``.

Classifiers:
    tiny_bert        <- BertForSequenceClassification on ckiplab/bert-tiny-chinese
    distil_roberta   <- AutoModelForSequenceClassification on a distilled Chinese RoBERTa
    bert             <- bert-safe-chat/train.py (BertForSequenceClassification)
    roberta_plain    <- AutoModelForSequenceClassification on chinese-roberta-wwm-ext
                        (纯 12 层 RoBERTa 全量微调，取代 roberta_fusion)
    tke_bert         <- src/BERT.py + src/Models.py (BERT + toxic/stance knowledge
                        embeddings + two-layer FFNN head)

``roberta_fusion``（CHSD/model.py :: RoBertFusion）已从级联池中退役：
它的 0.7404 是被 ``freeze_layers=8`` + ``dropout=0.5`` 压成准 4 层模型的结果，
新池改用 ``roberta_plain``（0.8229）。旧权重与旧指标仍保留在 artifacts 里，
只在对比表中出现，不参与 PPO 决策。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# ===================== 路径常量 =====================
# 所有产物统一落在 ppo_cis/artifacts 下：classifiers（权重）/ scores（打分缓存）
# / ppo（策略）/ cache（分词缓存）/ reports（结果表与图）。
PACKAGE_DIR = Path(__file__).resolve().parent        # ppo_cis/ 包目录（绝对路径）
TOXICN_EX_DIR = PACKAGE_DIR.parent                   # 仓库根目录 ToxiCN_ex/
DATA_DIR = TOXICN_EX_DIR / "data" / "COLD"           # COLD 数据集：train.json / test.json
LEXICON_DIR = TOXICN_EX_DIR / "data" / "lexicon"     # 有害词 / 立场词表，供 TKE-BERT 知识嵌入

ARTIFACT_DIR = PACKAGE_DIR / "artifacts"             # 所有实验产物根目录（不提交到 git）
CLASSIFIER_DIR = ARTIFACT_DIR / "classifiers"        # 五个分类器的 .pt 权重
SCORE_DIR = ARTIFACT_DIR / "scores"                  # 各分类器对样本的打分缓存（避免重复推理）
PPO_DIR = ARTIFACT_DIR / "ppo"                       # PPO 策略网络权重与训练记录
CACHE_DIR = ARTIFACT_DIR / "cache"                   # 分词 / 特征缓存，加速重复训练
REPORT_DIR = ARTIFACT_DIR / "reports"                # 结果表 CSV/MD/JSON 与对比图 PNG

# 本地模型目录说明：把 MODEL_ROOT 指向存放四份下载权重的文件夹。
# 每个模型必须放在以其 HuggingFace id 最后一段命名的子目录里：
#
#   <MODEL_ROOT>/bert-base-chinese/          （bert + tke_bert 共用）
#   <MODEL_ROOT>/chinese-roberta-wwm-ext/    （roberta_plain）
#   <MODEL_ROOT>/bert-tiny-chinese/          （tiny_bert，Stage 1）
#   <MODEL_ROOT>/chinese_roberta_L-4_H-256/  （distil_roberta，Stage 1）
#
# 五个分类器只需四个预训练模型：tke_bert 在 bert-base-chinese 之上
# 额外加了有毒/立场知识 embedding 和 FFNN 头。
#
# 下面的路径只是占位，运行前请设置环境变量 PPO_CIS_MODEL_ROOT（或直接改这一行），
# 也可以通过 --bert_model / --roberta_model / --tiny_bert_model /
# --distil_roberta_model 显式传入路径。
# 四个预训练模型的本地根目录（只读本地，不联网下载）。
# 可用环境变量 PPO_CIS_MODEL_ROOT 或命令行参数覆盖。
MODEL_ROOT = Path(os.environ.get("PPO_CIS_MODEL_ROOT", "D:/models/ppo_cis_models"))

# 每个骨干模型：优先读环境变量，未设置则回落到 MODEL_ROOT 下对应的 HF 目录名。
BERT_MODEL_NAME = os.environ.get(
    "PPO_CIS_BERT_MODEL", str(MODEL_ROOT / "bert-base-chinese"))       # bert / tke_bert 共用
ROBERTA_MODEL_NAME = os.environ.get(
    "PPO_CIS_ROBERTA_MODEL", str(MODEL_ROOT / "chinese-roberta-wwm-ext"))
TINY_BERT_MODEL_NAME = os.environ.get(
    "PPO_CIS_TINY_BERT_MODEL", str(MODEL_ROOT / "bert-tiny-chinese"))  # Stage 1 小模型
DISTIL_ROBERTA_MODEL_NAME = os.environ.get(
    "PPO_CIS_DISTIL_ROBERTA_MODEL", str(MODEL_ROOT / "chinese_roberta_L-4_H-256"))  # Stage 1 小模型

# 判定“目录里确实有权重”时依次尝试的权重文件名。
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "tf_model.h5",
                 "flax_model.msgpack")


# 把 HF 模型名或裸目录名解析成真实本地目录；
# 目录 / config.json / 权重文件任缺一项就报错，避免静默退回联网下载。
def resolve_model_name(name: str) -> str:
    """Map a model name to a local directory, never to the HuggingFace hub.

    ``name`` must be an existing directory or a bare ``hfl/chinese-roberta-wwm-ext``
    (resolved to ``MODEL_ROOT/chinese-roberta-wwm-ext``).  Downloading is
    disabled: a missing or incomplete directory raises ``FileNotFoundError``.
    """
    path = Path(name).expanduser()  # 展开 ~；裸 HF 名（如 hfl/xxx）此时并不是真实目录
    # 是目录就直接用；否则只取最后一段拼到 MODEL_ROOT 下，绝不访问 HF hub。
    candidate = path if path.is_dir() else MODEL_ROOT / path.name
    if not candidate.is_dir():
        # 记录实际尝试过的路径，拼进报错信息方便排查
        tried = [str(path)] if str(path) != str(candidate) else []
        tried.append(str(candidate))
        raise FileNotFoundError(
            f"Local model directory not found for '{name}'.\n"
            + "".join(f"  tried: {p}\n" for p in tried)
            + "  Pass --bert_model / --roberta_model / --tiny_bert_model / "
            "--distil_roberta_model, or set PPO_CIS_MODEL_ROOT.\n"
            "  Downloading models is disabled."
        )
    # 以下两项是“完整 HF 模型目录”的最小校验：配置 + 至少一种权重文件
    if not (candidate / "config.json").is_file():
        raise FileNotFoundError(
            f"{candidate} is not a HuggingFace model directory: config.json missing")
    # 四种框架格式任一存在即可（safetensors / PyTorch / TF / Flax）
    if not any((candidate / f).is_file() for f in _WEIGHT_FILES):
        raise FileNotFoundError(
            f"{candidate} has no model weights "
            f"({' / '.join(_WEIGHT_FILES)}); downloading models is disabled")
    return str(candidate)


# ===================== 数据切分配置 =====================
# clf_train 训练分类器，clf_dev 早停，ppo_train 训练策略，test 只做最终评估。
@dataclass
class DataConfig:
    train_json: Path = DATA_DIR / "train.json"   # 唯一原始训练集，后续所有切分都从这里来
    test_json: Path = DATA_DIR / "test.json"     # 只用于最终评估，不参与训练/调参
    max_len: int = 96                            # 单条文本最大 token 数（含特殊符号）
    val_ratio: float = 0.10        # 从 train.json 划出，用于分类器验证 / 早停
    ppo_ratio: float = 0.10        # 从 train.json 划出，用于 PPO 训练
    ppo_dev_ratio: float = 0.20    # 在 PPO 部分内再划出，用于策略验证
    seed: int = 42                 # 数据切分随机种子，保证可复现
    min_chars: int = 2             # 过滤掉不足 2 字的样本，避免空文本 / 噪声


# ===================== 分类器规格 =====================
# 一个 spec 描述一个分类器：架构、所属阶段、骨干模型、训练超参、是否用知识嵌入。
@dataclass
class ClassifierSpec:
    name: str
    kind: str                      # bert | roberta_fusion | tke_bert
    stage: int = 2                 # 1 = 高吞吐，2 = 高精度；决定 PPO 动作属于哪一步
    model_name: str = ""           # transformer 骨干名或本地路径（由 resolve_model_name 解析）
    epochs: int = 3                # 训练轮数上限
    batch_size: int = 32           # 批大小；Stage 1 用 64 以提高吞吐
    lr: float = 2e-5               # AdamW 学习率
    weight_decay: float = 0.01     # L2 正则系数
    dropout: float = 0.3           # 分类头 / 隐藏层 dropout
    freeze_layers: int = 0         # 冻结骨干前 N 层；0 表示全量微调
    patience: int = 1              # 验证指标连续多少轮不升就早停
    use_knowledge: bool = False    # TKE-BERT：额外输入 toxic_ids / stance_ids


# 五个分类器的完整定义：stage 1 两个小模型负责快速筛掉无毒样本，
# stage 2 三个大模型负责最终判定。顺序即 K 维概率向量的列顺序。
def default_classifier_specs(bert_model: Optional[str] = None,
                             roberta_model: Optional[str] = None,
                             tiny_bert_model: Optional[str] = None,
                             distil_roberta_model: Optional[str] = None
                             ) -> List[ClassifierSpec]:
    """The five classifiers used by the two-stage cascade."""
    # 命令行 / 调用方未显式传路径时，回落到模块顶部的默认值（含环境变量覆盖）
    bert = bert_model or BERT_MODEL_NAME
    roberta = roberta_model or ROBERTA_MODEL_NAME
    tiny = tiny_bert_model or TINY_BERT_MODEL_NAME
    distil = distil_roberta_model or DISTIL_ROBERTA_MODEL_NAME
    return [
        # ---------------------------------------------------------- stage 1（吞吐优先）
        # 小模型 + 大 batch + 较大 lr：只做“高置信无毒 -> 直接退出”的快速筛查。
        ClassifierSpec(
            name="tiny_bert", kind="bert", stage=1, model_name=tiny,
            epochs=4, batch_size=64, lr=3e-5, weight_decay=0.01,
            dropout=0.1, freeze_layers=0, patience=1,
        ),
        # 4 层蒸馏 RoBERTa，同为 Stage 1 快筛模型
        ClassifierSpec(
            name="distil_roberta", kind="bert", stage=1, model_name=distil,
            epochs=4, batch_size=64, lr=3e-5, weight_decay=0.01,
            dropout=0.1, freeze_layers=0, patience=1,
        ),
        # ---------------------------------------------------------- stage 2（精度优先）
        # 三个大模型负责最终“有毒 / 无毒”判定，batch 32、lr 2e-5。
        ClassifierSpec(
            name="bert", kind="bert", stage=2, model_name=bert,
            epochs=3, batch_size=32, lr=2e-5, weight_decay=0.01,
            dropout=0.1, freeze_layers=0, patience=1,
        ),
        # 纯 RoBERTa：12 层全量微调，超参与 roberta_baseline.py 完全一致，
        # 因此已有的 roberta_plain.pt 可以直接被级联复用，无需重训。
        ClassifierSpec(
            name="roberta_plain", kind="bert", stage=2, model_name=roberta,
            epochs=5, batch_size=32, lr=2e-5, weight_decay=0.01,
            dropout=0.1, freeze_layers=0, patience=1,
        ),
        # TKE-BERT：BERT 骨干 + 有毒/立场知识 embedding + 两层 FFNN 头；
        # lr 更低、dropout 0.5，抑制知识特征带来的过拟合。
        ClassifierSpec(
            name="tke_bert", kind="tke_bert", stage=2, model_name=bert,
            epochs=4, batch_size=64, lr=1e-5, weight_decay=0.01,
            dropout=0.5, freeze_layers=0, patience=1, use_knowledge=True,
        ),
    ]


# 按 stage 字段拆出两组下标，PPO 环境据此区分 Stage 1 / Stage 2 的可选动作。
def stage_indices(specs: Sequence[ClassifierSpec]) -> Tuple[List[int], List[int]]:
    """Return (stage-1 indices, stage-2 indices) for the environment."""
    stage1 = [i for i, spec in enumerate(specs) if spec.stage == 1]  # 保持 specs 原顺序
    stage2 = [i for i, spec in enumerate(specs) if spec.stage == 2]
    # 两个阶段都必须至少有一个分类器，否则级联 / PPO 动作空间不成立
    if not stage1 or not stage2:
        raise ValueError("Both stages need at least one classifier")
    return stage1, stage2


# 训练前一次性检查四份预训练权重，缺哪个全部列出来，避免训到一半才失败。
def validate_classifier_models(specs: Sequence[ClassifierSpec]) -> None:
    """Fail before training starts, listing every model that is missing.

    Keeps the pipeline from training the first classifiers and only then
    discovering that a later checkpoint is unavailable.
    """
    problems = []  # 收集所有缺失项，而不是遇到第一个就中断
    for spec in specs:
        try:
            resolve_model_name(spec.model_name)
        except FileNotFoundError as exc:
            problems.append(f"[{spec.name}] {exc}")  # 带上分类器名，便于定位
    # 一次性抛出全部问题，训练前就能发现所有缺权重
    if problems:
        raise FileNotFoundError(
            "Missing pretrained models:\n\n" + "\n\n".join(problems))


# ===================== PPO / 奖励 / 基线配置 =====================
# 超参默认值已按本数据集调过（网格 64、batch 256、lr 1e-3、更新 10 次）。
@dataclass
class PPOConfig:
    """Values follow Table 5 of the PPO-CIS paper where applicable."""
    clip: float = 0.2              # 裁剪目标里的 epsilon，限制新旧策略概率比
    lr: float = 1e-3               # 3e-4 时 ratio 始终落在 [0.8,1.2]，clip 从不触发
    gamma: float = 0.99            # 回报折扣因子
    lam: float = 0.95              # GAE 的 lambda，平衡偏差与方差
    entropy_coef: float = 0.05     # 0.01 时熵只从 0.770 掉到 0.742，策略几乎不动
    value_coef: float = 0.5        # critic 价值损失的权重
    aux_coef: float = 0.10         # 辅助交叉熵头权重（让策略兼学分类）
    explore_decide: float = 0.10   # 训练 rollout 中强制提前判定的比例（防塌缩）
    max_grad_norm: float = 1.0     # 配合 lr=1e-3；0.5 会频繁截断，实际步长上不去
    batch_size: int = 256          # 每个 rollout batch 的样本数
    epochs: int = 10               # 在 ppo_train 上完整遍历的轮数
    update_epochs: int = 10        # 每个 batch 复用次数；4 次时单轮更新量太小
    hidden_dim: int = 64           # actor / critic MLP 的隐藏层宽度
    seed: int = 42                 # PPO 训练随机种子
    max_steps: int = 8             # 单回合最大步数：覆盖 2 次 Stage 1 + 升级 + 3 次 Stage 2 + 决策


# 奖励配置：r / iota 是分类奖励，u / phi / theta 是时间奖励；
# throughput_scale 默认 0，表示 Eq.(6) 只作报告指标、不进入训练信号。
@dataclass
class RewardConfig:
    """奖励项，对应论文 Eq. (1)-(6)，并做了两处必要的尺度修正。

    ``r`` / ``iota``：分类奖励；其中 FP 与 FN 使用不同的惩罚倍率；
    ``u`` / ``phi`` / ``theta``：时间奖励；
    ``throughput_scale``：Eq. (6) 批量吞吐奖励的权重。

    与论文的差异（因为实际延迟在毫秒级）：
    1. ``r`` 从 10 降到 1，让分类奖励与时间奖励处在同一量级；
    2. Eq. (2) 的 ``log2(u - t)`` 在 ``t << u`` 时几乎是常数（整个延迟区间只
       变化 0.05），且在 ``t -> u`` 处发散，因此实现改为线性惩罚
       ``-theta * t / u``，见 ``pipeline.time_reward``；
    3. Eq. (6) 的批量吞吐是 batch 常数，在优势标准化后会被抵消，故默认
       ``throughput_scale=0``，只作为报告指标保留。
    """
    correct_reward: float = 1.0       # r：判定正确的奖励
    penalty_factor: float = 2.0       # FP 惩罚倍率：把无毒误判为有毒（pred=1, label=0）
    fn_penalty_factor: float = 2.5    # FN 惩罚倍率：把有毒漏判为无毒（pred=0, label=1）
    time_budget: float = 0.0015       # u：单样本时间预算（秒），即 1.5 ms，见 time_reward
    time_phi: float = 0.0             # phi：时间奖励系数（默认关闭）
    time_theta: float = 0.5           # theta_1：线性时间惩罚斜率
    throughput_scale: float = 0.0     # Eq.(6) 仅作报告指标，默认不参与训练信号
    eps: float = 1e-6                 # 防止除零 / log 的数值稳定项


# 固定阈值级联（static_cascade 基线）使用的置信度阈值 xi。
@dataclass
class StaticConfig:
    confidence_threshold: float = 0.70   # xi：固定阈值级联基线的置信度门限
