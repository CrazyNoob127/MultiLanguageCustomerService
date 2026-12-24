# -*- coding: utf-8 -*-
"""用已训练的 checkpoint 在任意数据目录/任意 split 上做评估。

用法：
  python eval_ckpt.py --run runs/w2v_base_lid15 --data data_lid_podcast --splits test,utt_test
  python eval_ckpt.py --run runs/w2v_base_lid15 --data data_lid --splits test --tag crosscheck

输出：控制台 acc/macro-F1/每类指标 + 在 run 目录下写 eval_<data>_<split>.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lid_common as L
import torch


def load_model(run_dir, data_dir, device):
    ck = torch.load(os.path.join(run_dir, "ckpt_best.pt"), map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = L.build_model_cfg(
        data_dir=data_dir,
        ckpt=a["ckpt"],
        latent_embed_dim=a["latent_dim"],
        pooling=a["pooling"],
        freeze_feature_extractor=bool(a["freeze_feature_extractor"]),
    )
    L._set_if_exists(cfg, dropout=a["dropout"], attention_dropout=a["dropout"])
    task = L.build_task(L.build_task_cfg(data_dir=data_dir, seed=a["seed"]))
    model = L.build_model(task, cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, task, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", default="test,utt_test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ckpt", default="ckpt_best.pt")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run)
    data_dir = os.path.abspath(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 用指定 ckpt 重建模型
    ckpt_path = os.path.join(run_dir, args.ckpt)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = L.build_model_cfg(
        data_dir=data_dir,
        ckpt=a["ckpt"],
        latent_embed_dim=a["latent_dim"],
        pooling=a["pooling"],
        freeze_feature_extractor=bool(a["freeze_feature_extractor"]),
    )
    L._set_if_exists(cfg, dropout=a["dropout"], attention_dropout=a["dropout"])
    task = L.build_task(L.build_task_cfg(data_dir=data_dir, seed=a["seed"]))
    model = L.build_model(task, cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    pairs = L.label_names_of(task)
    class_indices = [i for i, _ in pairs]
    class_labels = [n for _, n in pairs]

    tag = os.path.basename(data_dir)
    print(f"run={os.path.basename(run_dir)} ckpt={args.ckpt} (epoch {ck.get('epoch')}) data={tag}")
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        task.load_dataset(split)
        r = L.evaluate(
            model, task, split, device, batch_size=args.batch_size, class_indices=class_indices
        )
        m = L.compute_metrics(r["y_true"], r["y_pred"], class_labels)
        m["loss"] = round(r["loss"], 4)
        m["num_utts"] = r["num"]
        print(
            f"[{tag}/{split}] n={r['num']} loss={m['loss']:.4f} "
            f"acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} wF1={m['weighted_f1']:.4f}"
        )
        worst = sorted(m["per_class"].items(), key=lambda kv: kv[1]["f1"])[:4]
        print("   最差四类: " + ", ".join(f"{k}(F1={v['f1']:.3f},n={v['support']})" for k, v in worst))
        out = os.path.join(run_dir, f"eval_{tag}_{split}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
        print(f"   -> {out}")


if __name__ == "__main__":
    main()
