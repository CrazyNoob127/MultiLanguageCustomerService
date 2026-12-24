# -*- coding: utf-8 -*-
"""按「节目源（podcast）不相交」重建 LID 划分。

原划分是 stratified 随机切的，同一档节目的片段同时出现在 train/test 里，等于让模型在测试时
见到同主播、同录音环境、同话题的音频，指标偏乐观。这里改成：

  每个语种：
    - 片段最多的 podcast            -> train（全部）
    - 次多的 podcast 里取 2 条 utt   -> valid
    - 其余所有 podcast 的 utt        -> test

于是 train 与 valid/test 的 podcast 完全不重叠（test 是模型没见过的节目、主播、录音条件），
valid/test 之间共享同一档节目但 utt 不同。5s 片段按 utt 归属继承同样的划分。

产出（默认 offical_code/fairseq_lid/data_lid_podcast）：
  train.tsv/.lid  valid.tsv/.lid  test.tsv/.lid   （音频根目录仍指向 data/lid/seg5s/audio，不复制文件）
  utt_test.tsv/.lid                                （25s 整段，同一套 podcast 不相交规则）
  dict.lid.txt
  dataset_summary.json                             （含各 split 的 podcast 清单，可直接核对不相交）
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, OrderedDict, defaultdict

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_CODE = os.path.dirname(HERE)
DEFAULT_LID_DIR = os.path.join(OFFICIAL_CODE, "data", "lid")
DEFAULT_OUT_DIR = os.path.join(HERE, "data_lid_podcast")
VALID_PER_LANG = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--valid-per-lang", type=int, default=VALID_PER_LANG)
    args = ap.parse_args()

    lid_dir = os.path.abspath(args.lid_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    labels = json.load(open(os.path.join(lid_dir, "labels.json"), encoding="utf-8"))
    label2id = labels["label2id"]

    # ---------- 1) utt 级按 podcast 分组划分 ----------
    utts = list(csv.DictReader(open(os.path.join(lid_dir, "manifest.csv"), encoding="utf-8-sig")))
    by_lang = defaultdict(list)
    for r in utts:
        by_lang[r["language"]].append(r)

    utt_split = {}          # utt_id -> split
    pod_split = defaultdict(set)  # lang -> {split: set(podcasts)}
    for lang in sorted(by_lang, key=lambda x: label2id[x]):
        rs = by_lang[lang]
        pod_cnt = Counter(r["podcast"] for r in rs)
        # 片段最多的节目做主训练源；同数时用名字排序保证可复现
        pods = sorted(pod_cnt, key=lambda p: (-pod_cnt[p], p))
        main_pod = pods[0]
        for r in rs:
            if r["podcast"] == main_pod:
                utt_split[r["utt_id"]] = "train"
                pod_split[lang].add(("train", main_pod))
        rest = [r for r in rs if r["podcast"] != main_pod]
        # 次多节目的 utt 优先做 valid，剩下全做 test
        rest.sort(key=lambda r: (-pod_cnt[r["podcast"]], r["podcast"], r["utt_id"]))
        n_valid = 0
        for r in rest:
            if n_valid < args.valid_per_lang:
                utt_split[r["utt_id"]] = "valid"
                pod_split[lang].add(("valid", r["podcast"]))
                n_valid += 1
            else:
                utt_split[r["utt_id"]] = "test"
                pod_split[lang].add(("test", r["podcast"]))

    train_pods = {l: {p for s, p in v if s == "train"} for l, v in pod_split.items()}
    evald_pods = {l: {p for s, p in v if s in ("valid", "test")} for l, v in pod_split.items()}
    leak = {l: (train_pods[l] & evald_pods[l]) for l in train_pods if train_pods[l] & evald_pods[l]}
    if leak:
        raise RuntimeError(f"podcast 仍有重叠: {leak}")
    print(f"[check] {len(train_pods)} 个语种：train 与 valid/test 的 podcast 无交集 ✓")

    # ---------- 2) 5s 片段按 utt 继承划分 ----------
    segs = list(
        csv.DictReader(open(os.path.join(lid_dir, "seg5s", "manifest.csv"), encoding="utf-8-sig"))
    )
    seg_root = os.path.join(lid_dir, "seg5s", "audio")
    buckets = {"train": [], "valid": [], "test": []}
    for r in segs:
        base = r["utt_id"].rsplit("_s", 1)[0]
        sp = utt_split.get(base)
        if sp is None:
            raise KeyError(f"{r['utt_id']} 找不到对应 utt")
        buckets[sp].append((r["wav"], r["language"]))

    summary = OrderedDict()
    for sp, rows in buckets.items():
        tsv = os.path.join(out_dir, f"{sp}.tsv")
        langf = os.path.join(out_dir, f"{sp}.lid")
        total_n, total_sec = 0, 0.0
        with open(tsv, "w", encoding="utf-8", newline="\n") as ft, open(
            langf, "w", encoding="utf-8", newline="\n"
        ) as fl:
            ft.write(seg_root.replace("\\", "/") + "\n")
            for wav, lab in rows:
                info = sf.info(wav)
                total_sec += info.frames / info.samplerate
                ft.write(f"{os.path.relpath(wav, seg_root).replace(chr(92), '/')}\t{info.frames}\n")
                fl.write(f"{lab}\n")
                total_n += 1
        cnt = Counter(l for _, l in rows)
        summary[f"seg5s_{sp}"] = {
            "num_utts": total_n,
            "minutes": round(total_sec / 60, 1),
            "per_language": dict(sorted(cnt.items(), key=lambda x: label2id[x[0]])),
        }
        print(f"[ok] seg5s {sp}: {total_n} 条 / {total_sec/60:.1f} min")

    # ---------- 3) 25s 整段 test ----------
    utt_root = os.path.join(OFFICIAL_CODE, "data")
    test_utts = [r for r in utts if utt_split[r["utt_id"]] == "test"]
    with open(os.path.join(out_dir, "utt_test.tsv"), "w", encoding="utf-8", newline="\n") as ft, open(
        os.path.join(out_dir, "utt_test.lid"), "w", encoding="utf-8", newline="\n"
    ) as fl:
        ft.write(utt_root.replace("\\", "/") + "\n")
        for r in test_utts:
            info = sf.info(r["wav"])
            ft.write(f"{os.path.relpath(r['wav'], utt_root).replace(chr(92), '/')}\t{info.frames}\n")
            fl.write(f"{r['language']}\n")
    summary["utt_test"] = {
        "num_utts": len(test_utts),
        "per_language": dict(
            sorted(Counter(r["language"] for r in test_utts).items(), key=lambda x: label2id[x[0]])
        ),
    }
    print(f"[ok] utt_test: {len(test_utts)} 条")

    # ---------- 4) 词典 ----------
    train_cnt = Counter(l for _, l in buckets["train"])
    with open(os.path.join(out_dir, "dict.lid.txt"), "w", encoding="utf-8", newline="\n") as f:
        for code, _id in sorted(label2id.items(), key=lambda kv: kv[1]):
            f.write(f"{code} {train_cnt.get(code, 1)}\n")

    summary["podcasts"] = {
        lang: {
            sp: sorted({p for s, p in v if s == sp}) for sp in ("train", "valid", "test")
        }
        for lang, v in pod_split.items()
    }
    summary["rule"] = (
        "每语种片段最多的 podcast -> train；次多 podcast 取 2 条 utt -> valid；其余 -> test"
    )
    with open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
