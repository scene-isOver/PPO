"""ToxiCN data loading, cleaning, splitting, knowledge ids and tokenisation cache.

Dataset (already inside the repository):
    ToxiCN_ex/ToxiCN/data/train.json  (32,157 binary-labelled comments)
    ToxiCN_ex/ToxiCN/data/test.json   (5,323 binary-labelled comments)

Cleaning:
    * drop empty / too short comments
    * drop exact duplicates inside each split
    * drop test comments that also occur in train (avoids leakage)
    * keep only the binary ``toxic`` label, which is what PPO-CIS predicts

Knowledge ids for TKE-BERT:
    * ``toxic_ids``  : token positions covered by the five ToxiCN lexicons
                       (general / LGBT / region / sexism / racism), encoded 1..5
    * ``stance_ids`` : token positions of an attack stance.  The repository does
                       not ship ``attack_stance.json``, so this is all zeros
                       (neutral stance) unless the file is added later.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from .config import CACHE_DIR, LEXICON_DIR, DataConfig, resolve_model_name

# ===================== 词典与清洗 =====================
# 五份词典文件对应“通用 / LGBT / 地域 / 性别歧视 / 种族歧视”五个毒性子类，
# 文件里存的是 token id 序列而不是字符串，所以匹配直接对 input_ids 做。
# 元组顺序同时决定 TKE-BERT 的知识等级（level）：1=general, 2=LGBT,
# 3=region, 4=sexism, 5=racism，改顺序会直接改变 toxic_ids 的取值。
LEXICON_FILES = ("general.json", "LGBT.json", "region.json", "sexism.json", "racism.json")


# COLD 的 train.json / test.json 都是 list[dict]，一次整体读入即可（32k 量级）。
def _read_json(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# 单条记录清洗，做四件事：
#   1) 取 content 字段并 strip，空串或短于 min_chars 的丢弃；
#   2) 同一 split 内文本完全相同的只保留第一条（seen 去重）；
#   3) toxic 字段缺失直接跳过，避免无监督信号；
#   4) 能转 int 且取值在 {0,1} 内的才保留，字符串标签/多分类标签一律丢弃。
# 输出统一成 {"text", "label"}，下游不必再关心原始字段名。
def _clean(records: List[dict], min_chars: int) -> List[dict]:
    cleaned: List[dict] = []
    seen = set()                 # 当前 split 已出现过的文本，用于精确去重
    for row in records:
        text = str(row.get("content", "")).strip()
        if len(text) < min_chars or text in seen:   # 太短或重复
            continue
        label = row.get("toxic", None)
        if label is None:        # 无标签样本不能用于训练/评测
            continue
        try:
            label = int(label)
        except (TypeError, ValueError):   # 非数值标签（如字符串类别名）
            continue
        if label not in (0, 1):  # 只保留 toxic / non-toxic 二分类
            continue
        seen.add(text)
        cleaned.append({"text": text, "label": label})
    return cleaned


# ===================== 数据切分 =====================
# 先把 test 里与 train 重复的文本剔除（防泄漏），再从 train 按分层抽样切出
# clf_dev（验证集，用于早停）和 ppo_train（策略训练集），剩下的作为 clf_train。
# 三级切分链路（全部 stratify 保持正负比例，random_state=cfg.seed 保证可复现）：
#   train --(val_ratio+ppo_ratio)--> temp --(val_ratio:ppo_ratio)--> clf_dev / ppo_part
#   ppo_part --(ppo_dev_ratio)--> ppo_train / ppo_dev
def build_splits(cfg: DataConfig) -> Dict[str, list]:
    """Return clf_train / clf_dev / ppo_train / ppo_dev / test (already cleaned)."""
    from sklearn.model_selection import train_test_split

    # 两个原始文件先各自清洗，再做跨集去重。
    train_raw = _read_json(cfg.train_json)
    test_raw = _read_json(cfg.test_json)
    train_rows = _clean(train_raw, cfg.min_chars)
    test_rows = _clean(test_raw, cfg.min_chars)

    # 跨集去重：test 中与 train 完全相同的文本直接丢弃，避免任何形式的泄漏。
    train_texts = {row["text"] for row in train_rows}
    test_before = len(test_rows)
    test_rows = [row for row in test_rows if row["text"] not in train_texts]

    # 第一次切分：从 train 中整体切出 temp_size（默认 20%）作为验证+PPO 池，
    # stratify=labels 让切出的部分正负比例与原训练集一致。
    labels = [row["label"] for row in train_rows]
    temp_size = cfg.val_ratio + cfg.ppo_ratio
    train_part, temp_part = train_test_split(
        train_rows, test_size=temp_size, stratify=labels, random_state=cfg.seed
    )
    # clf_dev 与 ppo 部分按 val_ratio : ppo_ratio 切；ppo 部分再切出策略验证集。
    # 注意 train_test_split 的第一个返回值是 train 侧，所以 test_size 传 ppo 占比。
    dev_share = cfg.val_ratio / temp_size
    temp_labels = [row["label"] for row in temp_part]
    dev_part, ppo_part = train_test_split(
        temp_part, test_size=1.0 - dev_share, stratify=temp_labels,
        random_state=cfg.seed
    )
    # PPO 池内部再按 ppo_dev_ratio 切出 ppo_dev，用于策略早停/选模型。
    ppo_labels = [row["label"] for row in ppo_part]
    ppo_train_part, ppo_dev_part = train_test_split(
        ppo_part, test_size=cfg.ppo_dev_ratio, stratify=ppo_labels,
        random_state=cfg.seed
    )

    # 统计某个划分的样本量与正负分布，结果写进 stats 供 print_split_stats 打印。
    def label_stats(rows):
        pos = sum(row["label"] for row in rows)
        return {"n": len(rows), "toxic": pos, "nontoxic": len(rows) - pos}

    return {
        "clf_train": train_part,
        "clf_dev": dev_part,
        "ppo_train": ppo_train_part,
        "ppo_dev": ppo_dev_part,
        "test": test_rows,
        "stats": {
            "dataset": {
                "train_raw": len(train_raw),
                "train_clean": len(train_rows),
                "test_raw": len(test_raw),
                "test_clean": len(test_rows),
                "test_dropped_overlap": test_before - len(test_rows),
            },
            "clf_train": label_stats(train_part),
            "clf_dev": label_stats(dev_part),
            "ppo_train": label_stats(ppo_train_part),
            "ppo_dev": label_stats(ppo_dev_part),
            "test": label_stats(test_rows),
        },
    }


# 打印原始/清洗后的样本量，以及四个划分的分布；顺便校验数据集是否真的换成了 COLD。
def print_split_stats(splits: Dict[str, list]) -> None:
    info = splits["stats"].get("dataset")
    if info:
        print("Dataset:")
        print("  train raw={train_raw} cleaned={train_clean} | "
              "test raw={test_raw} cleaned={test_clean} "
              "(dropped overlap={test_dropped_overlap})".format(**info))
        # COLD 训练集清洗后应在 2 万条以上；明显偏小说明数据文件并未真正换成 COLD。
        if info["train_clean"] < 20000:
            print("  [warn] 训练集清洗后不足 20k，可能不是 COLD 32k 数据集；"
                  "请确认 ToxiCN/data/train.json 已替换为 COLD 版本。")
    print("Dataset split (cleaned):")
    # 逐划分打印 n / toxic / nontoxic 三列，便于确认分层切分后的比例是否均衡。
    for name in ("clf_train", "clf_dev", "ppo_train", "ppo_dev", "test"):
        s = splits["stats"][name]
        print("  {:<10s} n={:<6d} toxic={:<6d} nontoxic={:<6d}".format(
            name, s["n"], s["toxic"], s["nontoxic"]))


# ------------------------------------------------------------ 知识 id ----

# ===================== TKE-BERT 的知识 id =====================
# ToxicLexicon 把五份词典加载成“首 token -> 候选词”的索引，
# 再对一句话扫描出每个 token 命中哪个毒性子类（0 表示未命中）。
class ToxicLexicon:
    """Fast matcher from BERT token ids to the five ToxiCN lexicon categories.

    The lexicon JSON files store *token ids* (not characters), e.g.
    ``{"傻逼": [1004, 6873]}``, so matching is done directly on ``input_ids``.
    """

    def __init__(self, lexicon_dir: Path = LEXICON_DIR):
        # 倒排索引：首 token id -> [(完整 token id 序列, 词典 level), ...]。
        # 同一首 token 可能对应多个词，所以值用 list 累积。
        self.by_first: Dict[int, List[tuple]] = {}
        # enumerate 从 1 开始，使 level 与 LEXICON_FILES 顺序严格对应：
        # 1=general, 2=LGBT, 3=region, 4=sexism, 5=racism。
        for level, filename in enumerate(LEXICON_FILES, start=1):
            path = Path(lexicon_dir) / filename
            if not path.exists():   # 缺哪份词典就跳过，不中断整体构建
                continue
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 词典值是 token id 列表，统一转成 int 元组并过滤空列表。
            for token_ids in data.values():
                ids = tuple(int(t) for t in token_ids)
                if not ids:
                    continue
                self.by_first.setdefault(ids[0], []).append((ids, level))

    def ids_for(self, input_ids: List[int]) -> List[int]:
        # 返回与 input_ids 等长的 level 序列，0 表示该位置未命中任何词典。
        n = len(input_ids)
        out = [0] * n
        for start, token in enumerate(input_ids):
            if token == 0:                      # padding：pad_id=0 且位于尾部，可直接结束
                break
            # 只检查以当前 token 为首 token 的词典项，避免遍历全部词典。
            for word, level in self.by_first.get(token, ()):
                end = start + len(word)
                if end <= n and tuple(input_ids[start:end]) == word:
                    # 命中后把覆盖的整段位置都写成该 level；
                    # 多个词典重叠时按 LEXICON_FILES 顺序后者覆盖前者。
                    for pos in range(start, end):
                        out[pos] = level
        return out


# toxic_ids：直接把 ToxicLexicon 的滑动匹配结果作为 TKE-BERT 的毒性知识 id。
def build_toxic_ids(input_ids: List[int], lexicon: ToxicLexicon) -> List[int]:
    return lexicon.ids_for(input_ids)


# stance_ids：仓库未提供 attack_stance.json，这里固定全 0（中立立场），
# TKE-BERT 会把这些 0 映射到 stance_embeddings 的第 0 行。
def build_stance_ids(input_ids: List[int]) -> List[int]:
    """Stance ids are all 0 (neutral): attack_stance.json is not in the repo."""
    return [0] * len(input_ids)


# --------------------------------------------------------------- 分词 ---

# ===================== 分词与缓存 =====================
def get_tokenizer(model_name: str):
    # use_fast=True：中文 BERT/RoBERTa 的快速分词器，批量编码明显更快。
    # resolve_model_name：把 HF id / checkpoint 名映射到 MODEL_ROOT 下的本地目录，
    # 目录缺失时直接抛错，不会退回联网下载。
    # local_files_only=True：只读本地文件，保证离线可复现。
    return AutoTokenizer.from_pretrained(
        resolve_model_name(model_name), use_fast=True, local_files_only=True)


# 数据指纹：样本数 + 首尾各两条的标签与文本。
# 换数据集或换切分种子后指纹会变，旧分词缓存自动失效，避免静默复用。
def _records_fingerprint(records: List[dict]) -> str:
    digest = hashlib.md5()
    digest.update(str(len(records)).encode("utf-8"))
    # 只取首尾各两条做代表：成本低，又足以感知数据集内容或顺序的变化。
    for row in records[:2] + records[-2:]:
        digest.update(str(row["label"]).encode("utf-8"))
        digest.update(str(row["text"]).encode("utf-8"))
    return digest.hexdigest()[:8]     # 截 8 位，够区分且文件名更短


# 分词结果缓存键：tokenizer 名 + max_len + 是否要知识 id + 数据指纹，全部相同才复用。
def _cache_path(split_name: str, tokenizer_name: str, max_len: int,
                knowledge: bool, fingerprint: str) -> Path:
    # 四要素拼成字符串再取 md5 前 10 位，避免文件名过长或含非法字符。
    key = hashlib.md5(
        f"{tokenizer_name}|{max_len}|{int(knowledge)}|{fingerprint}".encode("utf-8")
    ).hexdigest()[:10]
    return CACHE_DIR / f"{split_name}_{key}.pt"


# 把一个 split 整体分词成张量并缓存到 artifacts/cache；
# knowledge=True 时额外生成 toxic_ids / stance_ids 两路知识 id。
def encode_split(records: List[dict], tokenizer, split_name: str,
                 max_len: int, use_cache: bool = True,
                 knowledge: bool = False) -> Dict[str, torch.Tensor]:
    """Tokenise a split once and cache the tensors on disk.

    ``knowledge=True`` additionally produces ``toxic_ids`` / ``stance_ids`` for
    TKE-BERT.
    """
    tokenizer_name = getattr(tokenizer, "name_or_path", "unknown")
    # 缓存文件名由 split 名 + 缓存键决定；tokenizer_name 是本地目录路径，
    # 换模型目录即等于换缓存，不会误用旧分词结果。
    path = _cache_path(split_name, tokenizer_name, max_len, knowledge,
                       _records_fingerprint(records))
    if use_cache and path.exists():
        return torch.load(path)      # 命中缓存直接返回，跳过整轮分词

    # 一次性编码整个 split：统一 padding 到 max_len、超长截断、直接返回 torch 张量。
    encoded = tokenizer(
        [row["text"] for row in records],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    tensors = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        # labels 用 long，供 CrossEntropyLoss 直接使用。
        "labels": torch.tensor([row["label"] for row in records], dtype=torch.long),
        # 真实 token 数（扣掉 padding），供 BiGRU / 统计使用。
        "lengths": encoded["attention_mask"].sum(dim=1),
    }
    if knowledge:
        # TKE-BERT 专用：词典只构建一次，再逐句生成两路知识 id。
        lexicon = ToxicLexicon()
        toxic_ids, stance_ids = [], []
        for ids in encoded["input_ids"].tolist():   # 转回 Python list 方便滑窗匹配
            toxic_ids.append(build_toxic_ids(ids, lexicon))
            stance_ids.append(build_stance_ids(ids))
        # 两路知识 id 与 input_ids 同形状 (N, max_len)，取值 0..5 / 0..1。
        tensors["toxic_ids"] = torch.tensor(toxic_ids, dtype=torch.long)
        tensors["stance_ids"] = torch.tensor(stance_ids, dtype=torch.long)

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)   # 首次运行时缓存目录可能不存在
        torch.save(tensors, path)
    return tensors


# 训练用的 Dataset 包装：按索引返回 input_ids / attention_mask / labels，
# 有知识 id 时一并带上（DataLoader 负责组 batch）。
class EncodedDataset(Dataset):
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        # 直接持有 encode_split 产出的整块张量，不再逐样本复制一份。
        self.tensors = tensors

    def __len__(self) -> int:
        return self.tensors["labels"].size(0)   # 样本数取第 0 维

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 只返回单条样本的切片，默认 collate 会把这些键堆成 batch 张量。
        item = {
            "input_ids": self.tensors["input_ids"][idx],
            "attention_mask": self.tensors["attention_mask"][idx],
            "labels": self.tensors["labels"][idx],
        }
        # 知识 id 存在才返回，保证普通分类器拿到的 batch 结构与原来一致。
        if "toxic_ids" in self.tensors:
            item["toxic_ids"] = self.tensors["toxic_ids"][idx]
        if "stance_ids" in self.tensors:
            item["stance_ids"] = self.tensors["stance_ids"][idx]
        return item
