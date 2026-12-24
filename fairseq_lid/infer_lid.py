# -*- coding: utf-8 -*-
"""LID 推理：给定任意音频，输出语种识别结果（15 类闭集）。

模型：`wav2vec_classification`（wav2vec2 特征 + mean pooling + 线性头），
直接加载 `train_lid.py` 保存的 `ckpt_best.pt / ckpt_last.pt`。

推理策略：把音频按 5 秒窗（1 秒跳）切分，逐窗算 softmax 后按窗平均，
既避免长音频超出 80000 帧（5s@16k）的输入上限，也比单窗更稳。

用法：
  # 单文件
  python infer_lid.py --wav ..\\data\\lid_v2\\utt\\audio\\cmn\\cmn_0003.wav ^
      --run runs/w2v_base_lid15_v2 --ckpt ckpt_last.pt

  # 整个目录（递归）
  python infer_lid.py --wav <目录> --run runs/w2v_base_lid15_v2 --topk 3

  # 批量清单（每行一个音频路径），输出 csv
  python infer_lid.py --list wavs.txt --run runs/w2v_lid15_v2_multipod --ckpt ckpt_last.pt --out pred.csv
"""
import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import soundfile as sf
import torch

import lid_common as L

logging.getLogger("fairseq").setLevel(logging.ERROR)
logging.getLogger("fairseq.models.wav2vec.wav2vec2_asr").setLevel(logging.ERROR)

WIN = 5.0          # 窗口长度（秒），与训练片段一致
HOP = 1.0          # 窗口跳距（秒）
SR = 16000
MAX_FRAMES = int(WIN * SR)
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".mp4", ".webm"}


def load_audio(path: str) -> np.ndarray:
    """统一成 16k 单声道 float32；非 wav / 非 16k 时用 ffmpeg 转一遍。"""
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr == SR:
            return audio
    except Exception:
        pass
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
             "-ac", "1", "-ar", str(SR), tmp_path],
            check=True, capture_output=True,
        )
        audio, sr = sf.read(tmp_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def make_windows(audio: np.ndarray) -> list[np.ndarray]:
    if audio.size < int(0.5 * SR):
        raise ValueError("音频太短（<0.5s），无法判断语种")
    if audio.size <= MAX_FRAMES:
        return [audio]
    step = int(HOP * SR)
    wins = []
    for start in range(0, audio.size - MAX_FRAMES + 1, step):
        wins.append(audio[start:start + MAX_FRAMES])
    if (audio.size - MAX_FRAMES) % step:
        wins.append(audio[-MAX_FRAMES:])
    return wins


def load_lid_model(run_dir: str, ckpt_name: str, device):
    ckpt_path = os.path.join(os.path.abspath(run_dir), ckpt_name)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = L.build_model_cfg(
        data_dir=a["data"],
        ckpt=a["ckpt"],
        latent_embed_dim=a["latent_dim"],
        pooling=a["pooling"],
        freeze_feature_extractor=bool(a["freeze_feature_extractor"]),
    )
    L._set_if_exists(cfg, dropout=a["dropout"], attention_dropout=a["dropout"])
    task = L.build_task(L.build_task_cfg(data_dir=a["data"], seed=a["seed"]))
    model = L.build_model(task, cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    pairs = L.label_names_of(task)
    class_indices = [i for i, _ in pairs]
    class_names = [n for _, n in pairs]
    return model, class_indices, class_names, task, ck, ckpt_path


@torch.no_grad()
def predict(model, class_indices, class_names, audio: np.ndarray, device) -> dict:
    wins = make_windows(audio)
    batch = np.zeros((len(wins), MAX_FRAMES), dtype="float32")
    mask = np.ones((len(wins), MAX_FRAMES), dtype=bool)   # True = padding
    for i, w in enumerate(wins):
        batch[i, :w.size] = w
        mask[i, :w.size] = False
    source = torch.from_numpy(batch).to(device)
    padding_mask = torch.from_numpy(mask).to(device)
    logits = L.label_logits(model(source=source, padding_mask=padding_mask), class_indices)
    probs = torch.softmax(logits.float(), dim=-1).mean(dim=0).cpu().numpy()
    order = np.argsort(-probs)
    top = [(class_names[i], float(probs[i])) for i in order[:5]]
    per_win = torch.softmax(logits.float(), dim=-1).argmax(dim=-1).cpu().numpy()
    agree = float((per_win == order[0]).mean())
    return {
        "language": top[0][0],
        "confidence": round(top[0][1], 4),
        "top5": [(n, round(p, 4)) for n, p in top],
        "num_windows": len(wins),
        "window_agreement": round(agree, 3),
        "duration_sec": round(audio.size / SR, 2),
    }


def collect_inputs(args) -> list[str]:
    if args.list:
        with open(args.list, encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    if os.path.isdir(args.wav):
        out = []
        for root, _dirs, files in os.walk(args.wav):
            for name in sorted(files):
                if os.path.splitext(name)[1].lower() in AUDIO_EXT:
                    out.append(os.path.join(root, name))
        return out
    return [args.wav]


def main():
    ap = argparse.ArgumentParser(description="15 语种 LID 推理")
    ap.add_argument("--wav", help="音频文件或目录")
    ap.add_argument("--list", help="音频路径清单（每行一个）")
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "w2v_base_lid15_v2"))
    ap.add_argument("--ckpt", default="ckpt_last.pt")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--out", help="结果 csv 路径（不给则只打印）")
    args = ap.parse_args()
    if not args.wav and not args.list:
        raise SystemExit("需要 --wav 或 --list")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_indices, class_names, _task, ck, ckpt_path = load_lid_model(
        args.run, args.ckpt, device
    )
    print(f"模型: {ckpt_path} (epoch {ck.get('epoch')})  device={device}  语种 {len(class_names)} 类")

    files = collect_inputs(args)
    rows = []
    for path in files:
        try:
            audio = load_audio(path)
            r = predict(model, class_indices, class_names, audio, device)
        except Exception as exc:
            print(f"[skip] {path}: {exc}")
            continue
        rows.append({"path": path, **r})
        top = "  ".join(f"{n}={p:.3f}" for n, p in r["top5"][: args.topk])
        print(
            f"{os.path.basename(path):38s} -> {r['language']:4s} "
            f"({r['confidence']:.3f}, {r['duration_sec']:5.1f}s, "
            f"{r['num_windows']} 窗/一致率 {r['window_agreement']:.2f}) | {top}"
        )

    if args.out and rows:
        with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "language", "confidence", "top5", "num_windows",
                        "window_agreement", "duration_sec"])
            for r in rows:
                w.writerow([r["path"], r["language"], r["confidence"],
                            json.dumps(r["top5"], ensure_ascii=False), r["num_windows"],
                            r["window_agreement"], r["duration_sec"]])
        print(f"结果写入 {args.out}")


if __name__ == "__main__":
    main()
