# -*- coding: utf-8 -*-
"""把 offical_code/data/lid 的 LID 数据集转换成 fairseq 训练所需格式。

产出（默认写到 offical_code/fairseq_lid/data_lid）：
  train.tsv / train.lid     5s 片段训练集（fairseq 的 tsv = 首行 base dir + "相对路径<TAB>采样点数"）
  valid.tsv / valid.lid     5s 片段验证集
  test.tsv  / test.lid      5s 片段测试集
  utt_test.tsv / utt_test.lid   25s 整段测试集（交叉校验用）
  dict.lid.txt              标签词典（每行 "label 频次"，行序即 label id）
  dataset_summary.json      各 split 条数/时长/语种分布

用法：
  python prepare_lid_data.py                 # 用默认路径
  python prepare_lid_data.py --lid-dir ... --out-dir ...
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, OrderedDict

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_CODE = os.path.dirname(HERE)
DEFAULT_LID_DIR = os.path.join(OFFICIAL_CODE, "data", "lid")
DEFAULT_OUT_DIR = os.path.join(HERE, "data_lid")


def read_manifest_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_tsv(rows, root_dir, tsv_path, lang_path):
    """rows: [(abs_wav_path, label)]"""
    n = 0
    total_sec = 0.0
    with open(tsv_path, "w", encoding="utf-8", newline="\n") as ft, open(
        lang_path, "w", encoding="utf-8", newline="\n"
    ) as fl:
        ft.write(root_dir.replace("\\", "/") + "\n")
        for wav, label in rows:
            info = sf.info(wav)
            frames = int(info.frames)
            total_sec += frames / float(info.samplerate)
            rel = os.path.relpath(wav, root_dir).replace("\\", "/")
            ft.write(f"{rel}\t{frames}\n")
            fl.write(f"{label}\n")
            n += 1
    return n, total_sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    lid_dir = os.path.abspath(args.lid_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    labels = json.load(open(os.path.join(lid_dir, "labels.json"), encoding="utf-8"))
    label2id = labels["label2id"]

    # 5s 片段清单在 seg5s/manifest.csv；顶层 manifest.csv 是 25s 整段（186 行）
    seg_manifest = os.path.join(lid_dir, "seg5s", "manifest.csv")
    if not os.path.exists(seg_manifest):
        seg_manifest = os.path.join(lid_dir, "manifest.csv")
    seg_rows = read_manifest_csv(seg_manifest)
    print(f"[info] {seg_manifest} 共 {len(seg_rows)} 行")

    seg_root = os.path.join(lid_dir, "seg5s", "audio")
    summary = OrderedDict()

    # ---- 5s 片段：train / valid / test ----
    split_alias = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
    buckets = {"train": [], "valid": [], "test": []}
    for r in seg_rows:
        sp = split_alias.get(r["split"].strip().lower())
        if sp is None:
            print(f"[warn] 未知 split={r['split']}，跳过 {r['utt_id']}")
            continue
        wav = r["wav"]
        if not os.path.exists(wav):
            raise FileNotFoundError(wav)
        label = r["language"].strip()
        if label not in label2id:
            raise KeyError(f"标签 {label} 不在 labels.json 中")
        buckets[sp].append((wav, label))

    for sp, rows in buckets.items():
        n, sec = write_tsv(
            rows,
            seg_root,
            os.path.join(out_dir, f"{sp}.tsv"),
            os.path.join(out_dir, f"{sp}.lid"),
        )
        cnt = Counter(l for _, l in rows)
        summary[f"seg5s_{sp}"] = {
            "num_utts": n,
            "hours": round(sec / 3600.0, 4),
            "per_language": dict(sorted(cnt.items(), key=lambda x: label2id[x[0]])),
        }
        print(f"[ok] seg5s {sp}: {n} 条 / {sec/60:.1f} 分钟")

    # ---- 25s 整段：只做测试集（交叉校验）----
    utt_root = os.path.join(OFFICIAL_CODE, "data")
    utt_rows = []
    kaldi_test = os.path.join(lid_dir, "utt", "kaldi", "test")
    wav_scp = os.path.join(kaldi_test, "wav.scp")
    utt2lang = os.path.join(kaldi_test, "utt2lang")
    lang_map = {}
    with open(utt2lang, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                lang_map[parts[0]] = parts[-1]
    with open(wav_scp, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            uid, wav = parts[0], parts[1].strip()
            label = lang_map.get(uid)
            if label is None:
                raise KeyError(f"{uid} 在 utt2lang 中缺失")
            utt_rows.append((wav, label))
    n, sec = write_tsv(
        utt_rows,
        utt_root,
        os.path.join(out_dir, "utt_test.tsv"),
        os.path.join(out_dir, "utt_test.lid"),
    )
    summary["utt_test"] = {
        "num_utts": n,
        "hours": round(sec / 3600.0, 4),
        "per_language": dict(
            sorted(Counter(l for _, l in utt_rows).items(), key=lambda x: label2id[x[0]])
        ),
    }
    print(f"[ok] utt test: {n} 条 / {sec/60:.1f} 分钟")

    # ---- 标签词典：顺序与 labels.json 的 label2id 一致 ----
    train_cnt = Counter(l for _, l in buckets["train"])
    dict_path = os.path.join(out_dir, "dict.lid.txt")
    with open(dict_path, "w", encoding="utf-8", newline="\n") as f:
        for code, _id in sorted(label2id.items(), key=lambda kv: kv[1]):
            f.write(f"{code} {train_cnt.get(code, 1)}\n")
    print(f"[ok] dict.lid.txt: {len(label2id)} 类，顺序 = labels.json label2id")

    summary["dataset"] = {
        "labels": [c for c, _ in sorted(label2id.items(), key=lambda kv: kv[1])],
        "num_labels": len(label2id),
        "data_dir": out_dir,
    }
    with open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] 输出目录: {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
