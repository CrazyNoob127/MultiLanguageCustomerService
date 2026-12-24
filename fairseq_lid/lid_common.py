# -*- coding: utf-8 -*-
"""fairseq 0.12 在 Python 3.14 上跑 LID 微调的公共构件。

- 先导入 fairseq_bootstrap（sys.path 注入 + dataclass/argparse 兼容补丁）
- 负责构造 audio_classification 任务、wav2vec_classification 模型、batch iterator
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import fairseq_bootstrap  # noqa: F401  （必须最先导入）

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from fairseq.tasks.audio_classification import AudioClassificationConfig, AudioClassificationTask
from fairseq.data import Dictionary
from fairseq.models.wav2vec.wav2vec2_classification import (
    Wav2Vec2ClassificationConfig,
    Wav2VecClassification,
)
from fairseq import checkpoint_utils, tasks

DEFAULT_DATA = os.path.join(HERE, "data_lid")
DEFAULT_CKPT = os.path.join(HERE, "checkpoints", "wav2vec_small.pt")
LABELS = "lid"


def _set_if_exists(cfg, **kv):
    for k, v in kv.items():
        try:
            setattr(cfg, k, v)
        except Exception as e:  # pragma: no cover
            print(f"[warn] 无法设置 cfg.{k}={v}: {e}")


def build_task_cfg(
    data_dir=DEFAULT_DATA,
    sample_rate=16000,
    max_sample_size=80000,
    normalize=False,
    seed=42,
):
    cfg = AudioClassificationConfig(
        data=data_dir,
        labels=LABELS,
        sample_rate=sample_rate,
        normalize=normalize,
        max_sample_size=max_sample_size,
        min_sample_size=None,
        enable_padding=True,
        num_batch_buckets=0,
        text_compression_level="none",
        seed=seed,
        tpu=False,
    )
    _set_if_exists(cfg, seed=seed, tpu=False, rebuild_batches=True)
    # fairseq 的 load_dataset 里用 task_cfg.get(...)，要求是 omegaconf.DictConfig
    return OmegaConf.structured(cfg)


class LidClassificationTask(AudioClassificationTask):
    """原生实现用 Dictionary.load(add_special_symbols=False) 会缺 pad/eos，
    这里改为默认加载（自动加 <s>/<pad>/</s>/<unk> 四个特殊符号），
    于是标签 id = 4 + label2id，len(dict) = 19。"""

    def load_target_dictionary(self):
        dict_path = os.path.join(self.cfg.data, f"dict.{self.cfg.labels}.txt")
        print(f"[info] load dict (with specials): {dict_path}")
        return Dictionary.load(dict_path)


def build_task(task_cfg=None):
    task_cfg = task_cfg if task_cfg is not None else build_task_cfg()
    task = LidClassificationTask(task_cfg)
    return task


def build_model_cfg(
    data_dir=DEFAULT_DATA,
    ckpt=DEFAULT_CKPT,
    latent_embed_dim=256,
    pooling="mean",
    normalize=False,
    max_sample_size=80000,
    freeze_feature_extractor=True,
):
    cfg = Wav2Vec2ClassificationConfig()
    _set_if_exists(
        cfg,
        w2v_path=ckpt,
        data=data_dir,
        labels=LABELS,
        normalize=normalize,
        max_sample_size=max_sample_size,
        min_sample_size=None,
        sample_rate=16000,
        latent_embed_dim=latent_embed_dim,
        pooling=pooling,
        activation_fn="gelu",
        apply_mask=False,
        dropout=0.1,
        attention_dropout=0.1,
        activation_dropout=0.0,
        dropout_input=0.0,
        final_dropout=0.0,
        feature_grad_mult=0.0 if freeze_feature_extractor else 1.0,
        no_pretrained_weights=False,
        load_ema=False,
        tpu=False,
        seed=42,
        mask_prob=0.0,
    )
    return cfg


def build_model(task, model_cfg=None):
    model_cfg = model_cfg or build_model_cfg(data_dir=task.cfg.data)
    model = Wav2VecClassification.build_model(model_cfg, task)
    return model


def build_loader(
    task,
    split,
    batch_size=8,
    max_tokens=None,
    shuffle=True,
    epoch=1,
    num_workers=0,
    seed=42,
    sample_rate=16000,
):
    ds = task.dataset(split)
    if max_tokens is None:
        max_tokens = 80000 * batch_size
    itr = task.get_batch_iterator(
        dataset=ds,
        max_tokens=max_tokens,
        max_sentences=batch_size,
        max_positions=task.max_positions(),
        ignore_invalid_inputs=False,
        required_batch_size_multiple=1,
        seed=seed,
        num_workers=num_workers,
        epoch=epoch,
    )
    return ds, itr.next_epoch_itr(shuffle=shuffle, fix_batches_to_gpus=False)


def labels_of(task):
    return [name for _, name in label_names_of(task)]


def move_to_device(sample, device):
    out = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def targets_of(sample):
    t = sample["target"]
    if t.dim() > 1:
        t = t[:, 0]
    return t.long()


def label_logits(logits, class_indices):
    """词典里有 <s>/<pad>/</s>/<unk> 四个特殊符号，分类时只取语种那 15 个维度，
    这样 softmax 不会把概率浪费在特殊符号上（等价 15 分类头）。"""
    idx = torch.tensor(class_indices, dtype=torch.long, device=logits.device)
    return logits.index_select(1, idx)


def label_targets(target, class_indices):
    """把词典 id（4..18）映射到 0..14。要求 class_indices 连续递增。"""
    off = class_indices[0]
    assert class_indices == list(range(off, off + len(class_indices))), class_indices
    return target - off


@torch.no_grad()
def evaluate(model, task, split, device, batch_size=8, class_indices=None, max_batches=None,
             progress=None):
    """在某个 split 上推理，返回 loss / acc / y_true / y_pred（y 为 0..14 的语种序号）。"""
    model.eval()
    if class_indices is None:
        class_indices = [i for i, _ in label_names_of(task)]
    ds, itr = build_loader(
        task, split, batch_size=batch_size, shuffle=False, epoch=1, num_workers=0
    )
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_n = 0.0, 0
    y_true, y_pred = [], []
    for step, sample in enumerate(itr):
        if max_batches is not None and step >= max_batches:
            break
        sample = move_to_device(sample, device)
        logits = label_logits(model(**sample["net_input"]), class_indices)
        target = label_targets(targets_of(sample), class_indices)
        total_loss += float(loss_fn(logits.float(), target).item())
        total_n += target.numel()
        y_true.extend(target.cpu().tolist())
        y_pred.extend(logits.argmax(-1).cpu().tolist())
        if progress is not None:
            progress(step, len(y_true))
    model.train()
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    return {
        "split": split,
        "num": len(y_true),
        "loss": total_loss / max(1, total_n),
        "accuracy": acc,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def label_names_of(task):
    """返回 [(dict_index, code)]，跳过 fairseq 的 4 个特殊符号。"""
    d = task.target_dictionary
    out = []
    for i, sym in enumerate(d.symbols):
        if sym in ("<s>", "<pad>", "</s>", "<unk>") or sym.startswith("madeupword"):
            continue
        out.append((i, sym))
    return out


def compute_metrics(y_true, y_pred, class_names):
    """y_true / y_pred 都是 0..14 的语种序号；class_names[序号] 给语种码。"""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    class_indices = list(range(len(class_names)))
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=class_indices, zero_division=0
    )
    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=class_indices)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=class_indices, average="macro", zero_division=0)),
            4,
        ),
        "weighted_f1": round(
            float(
                f1_score(y_true, y_pred, labels=class_indices, average="weighted", zero_division=0)
            ),
            4,
        ),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_labels": list(class_names),
    }
