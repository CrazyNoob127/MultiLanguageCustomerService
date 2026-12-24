# -*- coding: utf-8 -*-
"""用 fairseq 的 audio_classification 任务 + wav2vec_classification 模型做 15 语种 LID 微调。

设计说明（为什么不用 fairseq-hydra-train）：
本机只能用 conda 环境 D:\\Anaconda\\envs\\SDXX（Python 3.14 / torch 2.15），fairseq 0.12 官方
train.py 依赖的 criterion 组合（model / cross_entropy）与 audio_classification 的
「单标签 target + 池化分类头」不匹配（该组合是 MMS 内部 fork 才有的）。因此这里用自写 driver，
但**数据管线（FileAudioDataset/AddTargetDataset/batch iterator）、任务、模型、权重加载
全部来自 fairseq 本体**，等价于官方训练流程，且日志/指标更完整。

产出（默认写到 fairseq_lid/runs/<run_name>/）：
  train.log              人类可读训练日志（含每个 epoch 的 lr/loss/acc）
  metrics.jsonl          每个 epoch 一行 JSON（train/valid loss/acc、耗时、lr）
  eval_test.json         test 集完整指标（acc / macro-F1 / 每类 P-R-F1 / 混淆矩阵）
  eval_utt_test.json     25s 整段测试集指标
  train_curve.png        训练曲线（如装了 matplotlib）
  ckpt_best.pt / ckpt_last.pt
  run_config.json        本次训练的超参与环境信息
"""
import argparse
import json
import logging
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lid_common as L  # 内部已 import fairseq_bootstrap
import torch

torch.set_float32_matmul_precision("high")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=L.DEFAULT_DATA)
    p.add_argument("--ckpt", default=L.DEFAULT_CKPT, help="wav2vec2 预训练权重（fairseq 格式）")
    p.add_argument("--run-name", default="w2v_base_lid15")
    p.add_argument("--out-root", default=os.path.join(HERE, "runs"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=0, help="0 表示用 batch-size*80000")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-encoder", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--pooling", default="mean")
    p.add_argument("--freeze-feature-extractor", type=int, default=1)
    p.add_argument(
        "--freeze-encoder",
        type=int,
        default=0,
        help="1 = 只训池化+分类头，encoder 全部冻结（小数据/跨说话人场景更稳）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def setup_logger(log_path):
    logger = logging.getLogger("lid_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.propagate = False
    return logger


def cosine_with_warmup(step, total_steps, warmup_steps, base_ratio):
    if step < warmup_steps:
        return base_ratio * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_ratio * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    import numpy as np

    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    )

    run_dir = os.path.join(args.out_root, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")
    logger = setup_logger(log_path)

    logger.info("=" * 78)
    logger.info("fairseq 15 语种 LID 微调")
    logger.info(f"python={sys.version.split()[0]}  torch={torch.__version__}  device={device}")
    if device.type == "cuda":
        logger.info(
            f"gpu={torch.cuda.get_device_name(0)}  cuda={torch.version.cuda}  "
            f"mem={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB"
        )
    logger.info(f"data_dir={args.data}")
    logger.info(f"pretrained={args.ckpt}")
    logger.info(f"run_dir={run_dir}")

    # ---------- 任务与数据 ----------
    t0 = time.time()
    task = L.build_task(L.build_task_cfg(data_dir=args.data, seed=args.seed))
    for split in ("train", "valid", "test"):
        task.load_dataset(split)
    task.load_dataset("utt_test")
    class_names = task.target_dictionary
    pairs = L.label_names_of(task)
    class_indices = [i for i, _ in pairs]
    class_labels = [n for _, n in pairs]
    logger.info(
        "labels(%d): %s" % (len(class_labels), ", ".join(class_labels))
    )
    logger.info(
        "dict_size=%d (含 <s>/<pad>/</s>/<unk>)  "
        "train=%d valid=%d test=%d utt_test=%d"
        % (
            len(class_names),
            len(task.dataset("train")),
            len(task.dataset("valid")),
            len(task.dataset("test")),
            len(task.dataset("utt_test")),
        )
    )

    # ---------- 模型 ----------
    model_cfg = L.build_model_cfg(
        data_dir=args.data,
        ckpt=args.ckpt,
        latent_embed_dim=args.latent_dim,
        pooling=args.pooling,
        freeze_feature_extractor=bool(args.freeze_feature_extractor),
    )
    L._set_if_exists(model_cfg, dropout=args.dropout, attention_dropout=args.dropout)
    model = L.build_model(task, model_cfg).to(device)
    if args.freeze_encoder:
        for name, p in model.named_parameters():
            if name.startswith("w2v_encoder"):
                p.requires_grad = False
        logger.info("[freeze] encoder 参数已冻结，仅训练池化层 + 分类头")
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"model=wav2vec_classification(pooling={args.pooling}, latent={args.latent_dim})  "
        f"params={n_all/1e6:.1f}M  trainable={n_train/1e6:.1f}M  "
        f"build={time.time()-t0:.1f}s"
    )

    # ---------- 优化器 ----------
    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("w2v_encoder"):
            enc_params.append(p)
        else:
            head_params.append(p)
    groups = [
        {"params": head_params, "lr": args.lr_head},
        {"params": enc_params, "lr": args.lr_encoder},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    base_lrs = [args.lr_head, args.lr_encoder]
    max_tokens = args.max_tokens or args.batch_size * 80000
    steps_per_epoch = math.ceil(len(task.dataset("train")) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    logger.info(
        f"optim=AdamW  lr_head={args.lr_head} lr_encoder={args.lr_encoder}  "
        f"wd={args.weight_decay}  batch={args.batch_size}  "
        f"steps/epoch≈{steps_per_epoch}  total_steps≈{total_steps}  warmup={warmup_steps}"
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    mf = open(metrics_path, "w", encoding="utf-8")

    best_acc, best_epoch, global_step = -1.0, -1, 0
    t_start = time.time()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        ds, itr = L.build_loader(
            task,
            "train",
            batch_size=args.batch_size,
            max_tokens=max_tokens,
            shuffle=True,
            epoch=epoch,
            num_workers=0,
            seed=args.seed,
        )
        e_loss, e_n, e_correct = 0.0, 0, 0
        ep_t0 = time.time()
        for step, sample in enumerate(itr, 1):
            lr_scale = cosine_with_warmup(global_step, total_steps, warmup_steps, 1.0)
            for gi, g in enumerate(optimizer.param_groups):
                g["lr"] = base_lrs[gi] * lr_scale
            sample = L.move_to_device(sample, device)
            logits = L.label_logits(model(**sample["net_input"]), class_indices)
            target = L.label_targets(L.targets_of(sample), class_indices)
            loss = loss_fn(logits.float(), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()

            bs = target.numel()
            e_loss += float(loss.item()) * bs
            e_n += bs
            e_correct += int((logits.argmax(-1) == target).sum().item())
            global_step += 1
            if step % args.log_every == 0 or step == steps_per_epoch:
                logger.info(
                    f"epoch {epoch:02d} | step {step:03d}/{steps_per_epoch:03d} | "
                    f"loss {e_loss/e_n:.4f} | acc {e_correct/e_n:.4f} | "
                    f"lr {optimizer.param_groups[0]['lr']:.2e}/"
                    f"{optimizer.param_groups[1]['lr']:.2e} | "
                    f"{bs/max(1e-9, time.time()-ep_t0)*step:.1f} samples/s"
                )

        train_loss, train_acc = e_loss / max(1, e_n), e_correct / max(1, e_n)
        v = L.evaluate(
            model, task, "valid", device, batch_size=args.batch_size, class_indices=class_indices
        )
        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "lr_head": optimizer.param_groups[0]["lr"],
            "lr_encoder": optimizer.param_groups[1]["lr"],
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "valid_loss": round(v["loss"], 4),
            "valid_acc": round(v["accuracy"], 4),
            "epoch_sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mf.flush()
        logger.info(
            f"== epoch {epoch:02d} done | train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"valid loss {v['loss']:.4f} acc {v['accuracy']:.4f} | "
            f"{rec['epoch_sec']}s"
        )

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "valid_acc": v["accuracy"],
                "args": vars(args),
                "labels": class_labels,
                "dict_size": len(class_names),
            },
            os.path.join(run_dir, "ckpt_last.pt"),
        )
        if v["accuracy"] > best_acc:
            best_acc, best_epoch = v["accuracy"], epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "valid_acc": v["accuracy"],
                    "args": vars(args),
                    "labels": class_labels,
                    "dict_size": len(class_names),
                },
                os.path.join(run_dir, "ckpt_best.pt"),
            )
            logger.info(f"   ↳ 新最优 valid acc={best_acc:.4f}，已保存 ckpt_best.pt")

    mf.close()
    train_sec = time.time() - t_start
    logger.info(f"训练结束：{args.epochs} epochs，用时 {train_sec/60:.1f} 分钟，最优 valid acc={best_acc:.4f} (epoch {best_epoch})")

    # ---------- 用最优权重做最终评估 ----------
    best_path = os.path.join(run_dir, "ckpt_best.pt")
    state = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    logger.info(f"加载 {best_path} (epoch {state['epoch']}, valid acc={state['valid_acc']:.4f}) 做最终评估")

    results = {}
    for split in ("test", "utt_test"):
        r = L.evaluate(
            model, task, split, device, batch_size=args.batch_size, class_indices=class_indices
        )
        m = L.compute_metrics(r["y_true"], r["y_pred"], class_labels)
        m["loss"] = round(r["loss"], 4)
        m["num_utts"] = r["num"]
        results[split] = m
        logger.info(
            f"[eval] {split}: n={r['num']} loss={r['loss']:.4f} "
            f"acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
            f"weighted-F1={m['weighted_f1']:.4f}"
        )
        for lang in class_labels:
            pc = m["per_class"][lang]
            logger.info(
                f"    {lang}: P={pc['precision']:.3f} R={pc['recall']:.3f} "
                f"F1={pc['f1']:.3f} n={pc['support']}"
            )
        with open(os.path.join(run_dir, f"eval_{split}.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)

    # 混淆矩阵（文本形式落到日志，方便直接看）
    for split in ("test", "utt_test"):
        m = results[split]
        logger.info(f"[confusion] {split} 行=真实 列=预测")
        header = "        " + " ".join(f"{l:>4}" for l in m["confusion_labels"])
        logger.info(header)
        for i, l in enumerate(m["confusion_labels"]):
            row = " ".join(f"{v:>4d}" for v in m["confusion_matrix"][i])
            logger.info(f"{l:>7} {row}")

    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "device": str(device),
                "torch": torch.__version__,
                "python": sys.version.split()[0],
                "num_labels": len(class_labels),
                "labels": class_labels,
                "best_epoch": best_epoch,
                "best_valid_acc": best_acc,
                "train_minutes": round(train_sec / 60, 2),
                "history": history,
                "final_metrics": {k: {kk: vv for kk, vv in v.items() if kk in ("accuracy", "macro_f1", "weighted_f1", "num_utts", "loss")} for k, v in results.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # ---------- 训练曲线 ----------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
        axes[0].plot(ep, [h["valid_loss"] for h in history], label="valid")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("loss")
        axes[0].set_title("CE loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
        axes[1].plot(ep, [h["valid_acc"] for h in history], label="valid")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("accuracy")
        axes[1].set_title("LID accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        fig.suptitle(f"fairseq wav2vec2 LID-15 fine-tune ({args.run_name})")
        fig.tight_layout()
        fig.savefig(os.path.join(run_dir, "train_curve.png"), dpi=150)
        logger.info("训练曲线已保存 train_curve.png")
    except Exception as e:  # pragma: no cover
        logger.warning(f"画图失败（跳过）：{e}")

    logger.info(f"全部产出位于: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
