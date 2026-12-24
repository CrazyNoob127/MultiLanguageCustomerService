# -*- coding: utf-8 -*-
"""按「多档节目进 train、未见节目做 test」重建 LID 划分（podcast 不相交）。

`make_grouped_split.py` 每个语种只把最大的 1 档节目放进 train，结果 train 只有单一主播，
模型直接学成「识别这档节目」，跨节目全崩（test 0.11~0.16）。增量采集后每语种有 4~11 档节目，
可以改成更贴近上线的划分：

  每个语种（按片段数降序排列 podcast）：
    - 前 ceil(ratio * N) 档节目        -> train（全部片段）
    - 接下来 1 档节目取 valid_per_lang 条 utt -> valid
    - 其余所有节目                      -> test

train 与 valid/test 的 podcast 严格不重叠，test 是模型没见过的主播与录音条件。

用法：
  python make_grouped_split_multi.py --lid-dir ../data/lid_v2 --out-dir data_lid_v2_multipod --ratio 0.6
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, OrderedDict, defaultdict

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_CODE = os.path.dirname(HERE)
DEFAULT_LID_DIR = os.path.join(OFFICIAL_CODE, "data", "lid_v2")
DEFAULT_OUT_DIR = os.path.join(HERE, "data_lid_v2_multipod")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--ratio", type=float, default=0.6, help="每语种进 train 的节目比例")
    ap.add_argument("--valid-per-lang", type=int, default=3)
    args = ap.parse_args()

    lid_dir = os.path.abspath(args.lid_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    labels = json.load(open(os.path.join(lid_dir, "labels.json"), encoding="utf-8"))
    label2id = labels["label2id"]

    utts = list(csv.DictReader(open(os.path.join(lid_dir, "manifest.csv"), encoding="utf-8-sig")))
    by_lang = defaultdict(list)
    for r in utts:
        by_lang[r["language"]].append(r)

    utt_split = {}
    pod_split = defaultdict(set)
    for lang in sorted(by_lang, key=lambda x: label2id[x]):
        rs = by_lang[lang]
        pod_cnt = Counter(r["podcast"] for r in rs)
        pods = sorted(pod_cnt, key=lambda p: (-pod_cnt[p], p))
        n_train = max(1, math.ceil(args.ratio * len(pods)))
        # 至少留 1 档给 valid、1 档给 test
        n_train = min(n_train, max(1, len(pods) - 2))
        train_pods = set(pods[:n_train])
        valid_pod = pods[n_train] if len(pods) > n_train else None
        for r in rs:
            if r["podcast"] in train_pods:
                sp = "train"
            elif r["podcast"] == valid_pod:
                sp = "valid"
            else:
                sp = "test"
            utt_split[r["utt_id"]] = sp
            pod_split[lang].add((sp, r["podcast"]))

    # valid 每语种控制条数：超出的 valid utt 挪回 test
    valid_kept = Counter()
    for uid, sp in list(utt_split.items()):
        if sp != "valid":
            continue
        lang = next(r["language"] for r in utts if r["utt_id"] == uid)
        if valid_kept[lang] < args.valid_per_lang:
            valid_kept[lang] += 1
        else:
            utt_split[uid] = "test"

    # 重新汇总 podcast 归属（挪动后 valid/test 节目仍不相交于 train）
    pod_split = defaultdict(set)
    for r in utts:
        pod_split[r["language"]].add((utt_split[r["utt_id"]], r["podcast"]))
    train_pods = {l: {p for s, p in v if s == "train"} for l, v in pod_split.items()}
    evald_pods = {l: {p for s, p in v if s in ("valid", "test")} for l, v in pod_split.items()}
    leak = {l: (train_pods[l] & evald_pods[l]) for l in train_pods if train_pods[l] & evald_pods[l]}
    if leak:
        raise RuntimeError(f"podcast 仍有重叠: {leak}")
    print(f"[check] {len(train_pods)} 个语种：train 与 valid/test 的 podcast 无交集 ✓")

    segs = list(
        csv.DictReader(open(os.path.join(lid_dir, "seg5s", "manifest.csv"), encoding="utf-8-sig"))
    )
    seg_root = os.path.join(lid_dir, "seg5s", "audio")
    buckets = {"train": [], "valid": [], "test": []}
    for r in segs:
        base = r["utt_id"].rsplit("_s", 1)[0]
        buckets[utt_split[base]].append((r["wav"], r["language"]))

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

    train_cnt = Counter(l for _, l in buckets["train"])
    with open(os.path.join(out_dir, "dict.lid.txt"), "w", encoding="utf-8", newline="\n") as f:
        for code, _id in sorted(label2id.items(), key=lambda kv: kv[1]):
            f.write(f"{code} {train_cnt.get(code, 1)}\n")

    summary["podcasts"] = {
        lang: {sp: sorted({p for s, p in v if s == sp}) for sp in ("train", "valid", "test")}
        for lang, v in pod_split.items()
    }
    summary["rule"] = (
        f"每语种前 ceil({args.ratio}*N) 档节目 -> train；再 1 档取 {args.valid_per_lang} 条 utt -> valid；其余 -> test"
    )
    with open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
