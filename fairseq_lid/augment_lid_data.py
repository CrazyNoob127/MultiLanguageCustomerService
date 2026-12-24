# -*- coding: utf-8 -*-
"""训练集扩增：把 25s 整段按 5s 窗/2s 跳滑窗切片，扩充 LID 训练集。

只用 utt 的 **train** 部分做扩增（按 utt 划分，不会泄漏到 valid/test）；
valid / test / utt_test 三个清单直接复用 data_lid 里的（各自 tsv 有自己的根目录）。

产出（默认 offical_code/fairseq_lid/data_lid_aug）：
  audio/train/{lang}/*.wav      原始 619 条 5s 片段（复制）+ 新增滑窗片段
  train.tsv / train.lid         扩充后的训练清单
  valid.tsv valid.lid  test.tsv test.lid  utt_test.tsv utt_test.lid   复用原清单
  dict.lid.txt                  与 data_lid 完全一致
  dataset_summary.json          扩增前后的条数/时长统计
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, OrderedDict

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL_CODE = os.path.dirname(HERE)
DEFAULT_LID_DIR = os.path.join(OFFICIAL_CODE, "data", "lid")
DEFAULT_SRC_DATA = os.path.join(HERE, "data_lid")
DEFAULT_OUT_DIR = os.path.join(HERE, "data_lid_aug")


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        root = f.readline().strip()
        rows = []
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, n = line.split("\t")
            rows.append((rel, int(n)))
    return root, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lid-dir", default=DEFAULT_LID_DIR)
    ap.add_argument("--src-data", default=DEFAULT_SRC_DATA, help="已有的 data_lid")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--win-sec", type=float, default=5.0)
    ap.add_argument("--hop-sec", type=float, default=2.0)
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args()

    lid_dir, src, out = map(os.path.abspath, (args.lid_dir, args.src_data, args.out_dir))
    train_audio = os.path.join(out, "audio", "train")
    os.makedirs(train_audio, exist_ok=True)

    win = int(args.win_sec * args.sr)
    hop = int(args.hop_sec * args.sr)

    # ---------- 1) 原始训练片段：复制进新的根目录 ----------
    src_root, src_rows = read_tsv(os.path.join(src, "train.tsv"))
    src_labels = [l.strip() for l in open(os.path.join(src, "train.lid"), encoding="utf-8")]
    assert len(src_labels) == len(src_rows)

    train_entries = []  # (rel_path_from_out_root, label, frames)
    for (rel, n), lab in zip(src_rows, src_labels):
        abs_src = os.path.join(src_root, rel)
        dst_rel = f"{lab}/orig_{os.path.basename(abs_src)}"
        dst_abs = os.path.join(train_audio, dst_rel)
        os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
        if not os.path.exists(dst_abs):
            shutil.copyfile(abs_src, dst_abs)
        train_entries.append((dst_rel.replace("\\", "/"), lab, n))
    print(f"[ok] 复制原始训练片段 {len(train_entries)} 条")

    # ---------- 2) 25s 整段滑窗扩增（仅 utt/train） ----------
    kaldi_train = os.path.join(lid_dir, "utt", "kaldi", "train")
    lang_map = {}
    for line in open(os.path.join(kaldi_train, "utt2lang"), encoding="utf-8"):
        p = line.strip().split()
        if len(p) >= 2:
            lang_map[p[0]] = p[-1]
    utts = []
    for line in open(os.path.join(kaldi_train, "wav.scp"), encoding="utf-8"):
        p = line.strip().split(maxsplit=1)
        if len(p) == 2:
            utts.append((p[0], p[1].strip()))

    n_new, total_new_sec = 0, 0.0
    for uid, path in utts:
        lab = lang_map[uid]
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if sr != args.sr:
            raise ValueError(f"{path} 采样率 {sr} != {args.sr}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        k = 0
        for start in range(0, max(0, len(wav) - win) + 1, hop):
            seg = wav[start : start + win]
            if len(seg) < win:
                break
            dst_rel = f"{lab}/aug_{uid}_w{k:02d}.wav"
            dst_abs = os.path.join(train_audio, dst_rel)
            os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
            sf.write(dst_abs, seg, args.sr, subtype="PCM_16")
            train_entries.append((dst_rel, lab, win))
            n_new += 1
            total_new_sec += args.win_sec
            k += 1
    print(f"[ok] 滑窗新增 {n_new} 条 / {total_new_sec/60:.1f} 分钟（win={args.win_sec}s hop={args.hop_sec}s）")

    # ---------- 3) 写 train.tsv / train.lid ----------
    out_root = os.path.join(out, "audio", "train")
    with open(os.path.join(out, "train.tsv"), "w", encoding="utf-8", newline="\n") as ft, open(
        os.path.join(out, "train.lid"), "w", encoding="utf-8", newline="\n"
    ) as fl:
        ft.write(out_root.replace("\\", "/") + "\n")
        for rel, lab, n in train_entries:
            ft.write(f"{rel}\t{n}\n")
            fl.write(f"{lab}\n")

    # ---------- 4) 其余清单与词典直接复用 ----------
    for name in ("valid.tsv", "valid.lid", "test.tsv", "test.lid", "utt_test.tsv",
                 "utt_test.lid", "dict.lid.txt"):
        shutil.copyfile(os.path.join(src, name), os.path.join(out, name))

    labels = json.load(open(os.path.join(lid_dir, "labels.json"), encoding="utf-8"))
    label2id = labels["label2id"]
    cnt = Counter(l for _, l, _ in train_entries)
    summary = OrderedDict()
    summary["train"] = {
        "num_utts": len(train_entries),
        "hours": round(len(train_entries) * args.win_sec / 3600.0, 3),
        "added_by_sliding_window": n_new,
        "per_language": dict(sorted(cnt.items(), key=lambda x: label2id[x[0]])),
    }
    summary["split_source"] = {
        "valid": os.path.join(src, "valid.tsv"),
        "test": os.path.join(src, "test.tsv"),
        "utt_test": os.path.join(src, "utt_test.tsv"),
        "note": "valid/test 保持原样，扩增只用 utt/train 的 25s 整段",
    }
    with open(os.path.join(out, "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] {out}  训练集共 {len(train_entries)} 条")


if __name__ == "__main__":
    sys.exit(main())
