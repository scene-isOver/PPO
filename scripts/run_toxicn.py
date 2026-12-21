"""用 ToxiCN 的 CSV 数据跑一遍完整流程，且完全不改动原有代码。

为什么需要这个脚本
------------------
``ppo_cis`` 的数据加载只认 JSON（``data.py::_read_json`` 直接 ``json.load``），
而 ToxiCN 官方给的是 CSV。这里只做一件事：把 CSV 转成与 COLD 完全相同的
记录结构 ``{"content": 文本, "toxic": 0/1}``，写到 ``data/ToxiCN_converted/``。
转换之后 ``train_classifiers`` / ``train_ppo`` 都能直接用 ``--train_json``
``--test_json`` 接收，业务流程一行不用动。

注意：ToxiCN_1.0.csv 没有 train/test 列，官方也没有给固定划分，所以这里
要么用 ``--test_csv`` 指定测试集，要么按 ``--test_ratio`` 做分层切分。

数据隔离
--------
原代码把分类器权重、打分缓存、PPO 策略、报告统一写在
``ppo_cis/artifacts/`` 下。直接换数据集重训会覆盖 COLD 的一整套产物，
所以本脚本在训练前把 ``ARTIFACT_DIR`` 及其派生路径整体重定向到
``ppo_cis/artifacts_toxicn/seed{seed}/``。COLD 的实验结果原封不动，
不同随机种子的结果也各自独立、互不覆盖。

用法
----
ToxiCN 已经有官方 train/test 划分（两个 COLD 同构的 JSON）时，直接传 JSON：
    python scripts/run_toxicn.py --train_json data/ToxiCN/train.json --test_json data/ToxiCN/test.json --preview
    python scripts/run_toxicn.py --train_json data/ToxiCN/train.json --test_json data/ToxiCN/test.json --stage all

只有未划分的 CSV 时，传 CSV，由脚本按 --test_ratio 分层切分：
    python scripts/run_toxicn.py --train_csv data/ToxiCN/ToxiCN_1.0.csv --preview
    python scripts/run_toxicn.py --train_csv data/ToxiCN/ToxiCN_1.0.csv --stage all

换随机种子重复一次（结果写到 artifacts_toxicn/seed0，不覆盖 seed42）：
    python scripts/run_toxicn.py --train_json ... --test_json ... --stage all --seed 0
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 转换后的数据放在这里，与 data/COLD 平行，互不影响。
# 刻意不写进 data/ToxiCN/：该目录下已存在与 COLD 逐字节相同的 train.json/test.json
# （历史遗留副本），覆盖它们会造成数据来源混淆。
DATA_OUT = ROOT / "data" / "ToxiCN_converted"
# 所有训练产物落在这里，与原 artifacts 目录隔离。
# 目录结构：artifacts_toxicn/cache（各 seed 共享分词缓存）
#           artifacts_toxicn/seed42/、artifacts_toxicn/seed0/（各自独立的训练产物）
ARTIFACT_BASE = ROOT / "ppo_cis" / "artifacts_toxicn"
ARTIFACT_CACHE = ARTIFACT_BASE / "cache"


def artifact_root(seed: int, tag: Optional[str] = None) -> Path:
    """每个随机种子一个独立产物目录，多次运行互不覆盖。

    给了 ``tag`` 时直接用该名字作为目录名，便于在不动 seed（即不动数据切分、
    不重训分类器）的前提下对比 PPO 超参：先把已有目录复制成新名字再跑。
    """
    return ARTIFACT_BASE / (tag if tag else f"seed{seed}")

# 自动识别列名时的候选，全部按小写比较，顺序即优先级
TEXT_CANDIDATES = ("content", "text", "comment", "sentence", "文本", "内容", "评论", "句子")
LABEL_CANDIDATES = ("toxic", "label", "hate", "offensive", "标签", "是否毒性", "毒性", "仇恨言论")
SPLIT_CANDIDATES = ("split", "set", "subset", "划分", "数据集")

# 标签值的归一化映射：ToxiCN 的 task1（有毒/无毒）与常见中英文写法
POSITIVE_VALUES = {
    "1", "1.0", "true", "yes", "y", "toxic", "hate", "hateful", "offensive",
    "是", "有毒", "仇恨", "仇恨言论", "攻击性", "冒犯",
}
NEGATIVE_VALUES = {
    "0", "0.0", "false", "no", "n", "non-toxic", "nontoxic", "non toxic",
    "not toxic", "neither", "normal", "否", "无毒", "非有毒", "非仇恨", "非仇恨言论", "正常",
}


def _pick_column(header: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    """在表头里按候选顺序找一个存在的列，找不到返回 None。"""
    lowered = {h.strip().lower(): h for h in header}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def _normalise_label(raw: str) -> Optional[int]:
    """把各种写法的标签统一成 0 / 1；无法识别返回 None。"""
    value = str(raw).strip().lower()
    if value in POSITIVE_VALUES:
        return 1
    if value in NEGATIVE_VALUES:
        return 0
    # 三分类（0=non-toxic, 1=offensive, 2=hate）时把类别 2 归到「有毒」
    if value.isdigit():
        number = int(value)
        if number == 1:
            return 1
        if number == 2:
            return 1
    return None


def read_csv(path: Path, text_col: Optional[str], label_col: Optional[str]
             ) -> Tuple[List[Dict[str, object]], Counter]:
    """读 CSV，返回统一记录与原始标签取值统计（供 --preview 展示）。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 CSV：{path}")
    # utf-8-sig 兼容 Excel 导出的 BOM 头
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        rows = list(reader)

    text_key = text_col or _pick_column(header, TEXT_CANDIDATES)
    label_key = label_col or _pick_column(header, LABEL_CANDIDATES)
    if text_key is None or label_key is None:
        raise ValueError(
            f"{path.name} 里没自动识别出文本列/标签列。\n"
            f"  表头：{header}\n"
            f"  请用 --text_col / --label_col 手动指定。"
        )
    if text_key not in header or label_key not in header:
        raise ValueError(f"指定的列不在表头中：text={text_key}, label={label_key}")

    raw_counter: Counter = Counter()
    records: List[Dict[str, object]] = []
    for row in rows:
        text = str(row.get(text_key, "")).strip()
        raw_label = str(row.get(label_key, "")).strip()
        raw_counter[raw_label] += 1
        label = _normalise_label(raw_label)
        if not text or label is None:
            continue
        records.append({"content": text, "toxic": label})
    return records, raw_counter


def stratified_split(records: List[Dict[str, object]], test_ratio: float,
                     seed: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """单文件没有 split 列时，按标签分层切出测试集（不依赖 sklearn）。"""
    rng = random.Random(seed)
    buckets: Dict[int, List[Dict[str, object]]] = {0: [], 1: []}
    for row in records:
        buckets[int(row["toxic"])].append(row)
    train_part: List[Dict[str, object]] = []
    test_part: List[Dict[str, object]] = []
    for label in (0, 1):
        items = buckets[label][:]
        rng.shuffle(items)
        cut = max(1, int(round(len(items) * test_ratio))) if items else 0
        test_part.extend(items[:cut])
        train_part.extend(items[cut:])
    rng.shuffle(train_part)
    rng.shuffle(test_part)
    return train_part, test_part


def write_json(records: List[Dict[str, object]], path: Path) -> None:
    """写成 COLD 的同构 JSON：list[{"content", "toxic"}]。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=1)


def describe(name: str, records: List[Dict[str, object]], raw: Counter) -> None:
    """打印一个 split 的规模与标签分布。"""
    total = len(records)
    pos = sum(int(r["toxic"]) for r in records)
    print(f"  {name:6s} 可用 {total:6d} 条 | 有毒 {pos:6d} "
          f"({pos / max(total, 1) * 100:5.2f}%) | 无毒 {total - pos:6d} "
          f"({(total - pos) / max(total, 1) * 100:5.2f}%)")
    unknown = {k: v for k, v in raw.items() if _normalise_label(k) is None}
    if unknown:
        print(f"    未识别的标签取值（已丢弃）：{dict(unknown)}")


def describe_json(path: Path, tag: str) -> None:
    """统计已是 COLD 同构格式的 JSON（用于 ToxiCN 现成的 train/test 划分）。"""
    rows = json.loads(path.read_text(encoding="utf-8"))
    records = [{"toxic": int(row["toxic"])} for row in rows]
    describe(tag, records, Counter())


def prepare(args) -> Tuple[Path, Path]:
    """执行 CSV -> JSON 转换，返回 (train_json, test_json)。"""
    train_records, train_raw = read_csv(Path(args.train_csv), args.text_col, args.label_col)
    if not train_records:
        raise ValueError("训练集转换后为空，检查文本列与标签列是否选对。")

    if args.test_csv:
        test_records, test_raw = read_csv(Path(args.test_csv), args.text_col, args.label_col)
    else:
        # 单文件模式：优先用 split 列，否则按比例分层切分
        with open(args.train_csv, "r", encoding="utf-8-sig", newline="") as handle:
            header = csv.DictReader(handle).fieldnames or []
        split_key = args.split_col or _pick_column(header, SPLIT_CANDIDATES)
        if split_key:
            test_records, test_raw = [], Counter()
            with open(args.train_csv, "r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    tag = str(row.get(split_key, "")).strip().lower()
                    if tag not in ("test", "dev", "val", "validation"):
                        continue
                    text = str(row.get(args.text_col or _pick_column(header, TEXT_CANDIDATES), "")).strip()
                    raw = str(row.get(args.label_col or _pick_column(header, LABEL_CANDIDATES), "")).strip()
                    test_raw[raw] += 1
                    label = _normalise_label(raw)
                    if text and label is not None:
                        test_records.append({"content": text, "toxic": label})
            keep = {(r["content"], r["toxic"]) for r in test_records}
            train_records = [r for r in train_records if (r["content"], r["toxic"]) not in keep]
            print(f"  用 split 列「{split_key}」切分")
        else:
            train_records, test_records = stratified_split(train_records, args.test_ratio, args.seed)
            test_raw = Counter({str(r["toxic"]): 1 for r in test_records}) if test_records else Counter()
            print(f"  未找到 split 列，按 {1 - args.test_ratio:.0%}:{args.test_ratio:.0%} 分层切分")

    print("\n转换结果：")
    describe("train", train_records, train_raw)
    describe("test", test_records, test_raw)

    train_json = DATA_OUT / "train.json"
    test_json = DATA_OUT / "test.json"
    write_json(train_records, train_json)
    write_json(test_records, test_json)
    print(f"\n已写出：{train_json}")
    print(f"已写出：{test_json}")

    # ToxiCN 比 COLD 小很多，提示一下切分后的 PPO 样本量，避免训练时意外
    n_train = len(train_records)
    ppo_pool = int(n_train * 0.10)
    print(f"\n切分预估：clf_train≈{int(n_train * 0.80)}  clf_dev≈{int(n_train * 0.10)}  "
          f"ppo_train≈{int(ppo_pool * 0.80)}  ppo_dev≈{int(ppo_pool * 0.20)}  test={len(test_records)}")
    return train_json, test_json


def isolate_artifacts(seed: int, tag: Optional[str] = None) -> None:
    """把产物目录整体重定向到 artifacts_toxicn/<tag 或 seed{N}>，保护原有产物。"""
    import ppo_cis.config as config
    import ppo_cis.data as data_mod
    import ppo_cis.pipeline as pipeline
    import ppo_cis.train_classifiers as train_cls
    import ppo_cis.train_ppo as train_ppo

    root = artifact_root(seed, tag)

    def target(name: str) -> Path:
        # 分词缓存与随机种子无关（文件名含数据指纹），各 seed 共用一份，避免重复分词
        if name == "ARTIFACT_DIR":
            return root
        if name == "CACHE_DIR":
            return ARTIFACT_CACHE
        return root / name.replace("_DIR", "").lower()

    # 这些常量在各模块里是「导入时绑定」的，必须逐模块覆盖才生效
    plans = {
        config: ("ARTIFACT_DIR", "CLASSIFIER_DIR", "SCORE_DIR", "PPO_DIR",
                 "CACHE_DIR", "REPORT_DIR"),
        data_mod: ("CACHE_DIR",),
        pipeline: ("CLASSIFIER_DIR", "SCORE_DIR"),
        train_cls: ("CLASSIFIER_DIR",),
        train_ppo: ("CLASSIFIER_DIR", "PPO_DIR", "REPORT_DIR"),
    }
    for module, names in plans.items():
        for name in names:
            if hasattr(module, name):
                setattr(module, name, target(name))
    print(f"\n产物目录已隔离到：{root}")


def patch_data_ratio(ppo_ratio: Optional[float],
                     val_ratio: Optional[float]) -> None:
    """覆盖 DataConfig 的切分比例。

    DataConfig 是 dataclass，``__init__`` 的默认值在类定义时就已固化，
    直接改类属性不会生效，所以这里包装 ``__init__`` 注入默认值。
    调大 ``ppo_ratio`` 会让 clf_train 变小，必须重训分类器，否则有数据泄漏。
    """
    if ppo_ratio is None and val_ratio is None:
        return
    import functools
    import ppo_cis.config as config

    original = config.DataConfig.__init__

    @functools.wraps(original)
    def patched(self, *args, **kwargs):
        if ppo_ratio is not None:
            kwargs.setdefault("ppo_ratio", ppo_ratio)
        if val_ratio is not None:
            kwargs.setdefault("val_ratio", val_ratio)
        original(self, *args, **kwargs)

    config.DataConfig.__init__ = patched
    print("  [patch] 数据切分比例: ppo_ratio={} val_ratio={}".format(
        ppo_ratio, val_ratio))


def run_trainers(stage: str, train_json: Path, test_json: Path, device: str,
                 seed: int, tag: Optional[str] = None,
                 ppo_extra: Optional[List[str]] = None,
                 ppo_ratio: Optional[float] = None,
                 val_ratio: Optional[float] = None) -> None:
    """按 stage 调用原有训练入口，只通过 sys.argv 传参，不修改任何函数。"""
    isolate_artifacts(seed, tag)
    patch_data_ratio(ppo_ratio, val_ratio)

    if stage in ("classifiers", "all"):
        import ppo_cis.train_classifiers as train_cls
        print("\n===== 训练五个分类器 =====")
        sys.argv = ["train_classifiers",
                    "--train_json", str(train_json),
                    "--test_json", str(test_json),
                    "--device", device,
                    "--seed", str(seed)]
        train_cls.main()

    if stage in ("ppo", "all"):
        import ppo_cis.train_ppo as train_ppo
        print("\n===== 训练 PPO-CIS =====")
        argv = ["train_ppo",
                "--train_json", str(train_json),
                "--test_json", str(test_json),
                "--device", device,
                "--ppo_device", "cpu",
                "--seed", str(seed)]
        if ppo_extra:
            argv += ppo_extra
        sys.argv = argv
        train_ppo.main()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用 ToxiCN 数据跑 PPO-CIS，产物与 COLD 实验完全隔离")
    parser.add_argument("--train_json", default=None,
                        help="已划分好的 ToxiCN train.json（COLD 同构格式）")
    parser.add_argument("--test_json", default=None,
                        help="已划分好的 ToxiCN test.json")
    parser.add_argument("--train_csv", default=None,
                        help="ToxiCN 未划分的 CSV；与 --train_json 二选一")
    parser.add_argument("--test_csv", default=None,
                        help="ToxiCN 测试集 CSV；不给则从训练 CSV 内部切分")
    parser.add_argument("--split_col", default=None,
                        help="单文件模式下表示 train/test 的列名")
    parser.add_argument("--test_ratio", default=0.2, type=float,
                        help="单文件且无 split 列时切出的测试集比例")
    parser.add_argument("--text_col", default=None, help="文本列名（默认自动识别）")
    parser.add_argument("--label_col", default=None, help="标签列名（默认自动识别）")
    parser.add_argument("--preview", action="store_true", help="只看数据结构，不写文件")
    parser.add_argument("--stage", default="prepare",
                        choices=("prepare", "classifiers", "ppo", "all"),
                        help="prepare=只准备数据；classifiers=训分类器；"
                             "ppo=训PPO（需已有分类器）；all=全流程")
    parser.add_argument("--device", default="auto", help="分类器推理/训练设备")
    parser.add_argument("--seed", default=42, type=int,
                        help="同时控制数据切分、分类器训练与 PPO；"
                             "产物写入 artifacts_toxicn/seed{seed}/，不同种子互不覆盖")
    parser.add_argument("--tag", default=None,
                        help="自定义产物子目录名。配合先复制已有目录，可在不动切分与"
                             "分类器的前提下单独调 PPO 超参")
    parser.add_argument("--ppo_epochs", default=None, type=int,
                        help="透传给 train_ppo 的 --epochs（默认沿用其 10）")
    parser.add_argument("--ppo_batch_size", default=None, type=int,
                        help="透传给 train_ppo 的 --batch_size（默认 256）")
    parser.add_argument("--time_theta", default=None, type=float,
                        help="透传给 train_ppo 的 --time_theta（默认 0.5）")
    parser.add_argument("--val_metric", default=None,
                        help="透传给 train_ppo 的 --val_metric（默认 reward）")
    parser.add_argument("--ppo_ratio", default=None, type=float,
                        help="从 train.json 划给 PPO 的比例（原代码默认 0.10）；"
                             "调大后 clf_train 变小，必须重训分类器")
    parser.add_argument("--val_ratio", default=None, type=float,
                        help="从 train.json 划给分类器验证集的比例（默认 0.10）")
    args = parser.parse_args()

    # 需要透传给 PPO 的超参，拼成命令行片段
    ppo_extra: List[str] = []
    if args.ppo_epochs is not None:
        ppo_extra += ["--epochs", str(args.ppo_epochs)]
    if args.ppo_batch_size is not None:
        ppo_extra += ["--batch_size", str(args.ppo_batch_size)]
    if args.time_theta is not None:
        ppo_extra += ["--time_theta", str(args.time_theta)]
    if args.val_metric:
        ppo_extra += ["--val_metric", args.val_metric]

    # 输入必须二选一：现成划分的 JSON，或需要自行切分的 CSV
    if not args.train_csv and not args.train_json:
        parser.error("必须提供 --train_json 或 --train_csv 之一")
    if args.train_json and not args.test_json:
        parser.error("--train_json 需要同时提供 --test_json")
    if args.train_csv and args.train_json:
        parser.error("--train_json 与 --train_csv 只能二选一")

    if args.preview:
        if args.train_json:
            for tag, path in (("train", args.train_json), ("test", args.test_json)):
                print(f"\n{tag}: {path}")
                describe_json(Path(path), tag)
            print("\n（数据已显性划分，不做任何切分）")
        else:
            for tag, path in (("train", args.train_csv), ("test", args.test_csv)):
                if not path:
                    continue
                records, raw = read_csv(Path(path), args.text_col, args.label_col)
                print(f"\n{tag}: {path}")
                describe(tag, records, raw)
        print("\n（--preview 只做诊断，没有写出任何文件）")
        return

    if args.train_json:
        # 直接使用现成划分，不做任何转换或切分
        train_json, test_json = Path(args.train_json), Path(args.test_json)
        for path in (train_json, test_json):
            if not path.exists():
                raise FileNotFoundError(f"找不到 {path}")
        print("\n使用现成划分（不再转换、不再切分）：")
        describe_json(train_json, "train")
        describe_json(test_json, "test")
        if args.stage == "prepare":
            print("\n下一步：把 --stage 改成 classifiers 或 all 开始训练。")
            return
    else:
        train_json, test_json = prepare(args)
        if args.stage == "prepare":
            print("\n下一步：加 --stage classifiers 训练分类器，或 --stage all 跑全流程。")
            return

    run_trainers(args.stage, train_json, test_json, args.device, args.seed,
                 tag=args.tag, ppo_extra=ppo_extra,
                 ppo_ratio=args.ppo_ratio, val_ratio=args.val_ratio)


if __name__ == "__main__":
    main()
