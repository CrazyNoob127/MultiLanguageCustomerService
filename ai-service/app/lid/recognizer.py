"""LID（语种识别）推理封装。

模型是 ``fairseq_lid`` 里训出来的 ``wav2vec_classification``（wav2vec2 特征 + mean pooling +
线性 15 分类头），不是导出好的静态图，所以要**复用** ``fairseq_lid`` 的构件：
- ``lid_common``：构造 audio_classification 任务 / 模型、取标签、裁掉词典里的 4 个特殊符号；
- ``infer_lid.load_audio``：任意格式音频 -> 16k 单声道 float32（非 wav 时走 ffmpeg）。

窗口策略与 ``infer_lid.py`` 一致：5 秒窗、1 秒跳，逐窗 softmax 后对窗平均，
既躲开 80000 帧的输入上限，也比单窗稳。窗口参数改成从配置读，便于调。

两个从 checkpoint 里读不出来、必须外部指定的东西（踩过坑）：
1. 预训练权重 ``wav2vec_small.pt``：ckpt 里存的 ``args.ckpt`` 指向一台机器上的绝对路径，
   当前机器上没有，必须用 ``lid.wav2vec_checkpoint`` 覆盖。
2. 标签词典目录：ckpt 里 ``args.data`` 是训练时的相对路径 ``../data_lid_v2``，
   依赖 cwd，必须用 ``lid.data_dir`` 覆盖成绝对路径（里面有 ``dict.lid.txt``）。
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import audio_utils
from ..config import LidConfig

logger = logging.getLogger(__name__)


class LidError(RuntimeError):
    """音频不适合做语种判断，或模型无法加载。"""


@dataclass(frozen=True)
class LidResult:
    """LID 阶段的结构化输出。"""

    language: str            # 内部语种代码（ISO-639-3，如 cmn/eng）
    confidence: float        # 整段音频的平均后验概率
    topk: tuple[tuple[str, float], ...]
    num_windows: int
    window_agreement: float  # 各窗口独立 argmax 与整段结论的一致率
    duration_sec: float


class LidRecognizer:
    """fairseq LID 模型的推理封装，进程内单例复用（懒加载 + 双锁）。"""

    _instances: dict[str, "LidRecognizer"] = {}
    _instances_lock = threading.Lock()

    def __init__(self, cfg: LidConfig) -> None:
        self.cfg = cfg
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._model: Any = None
        self._class_indices: list[int] = []
        self._class_names: list[str] = []
        self._device: Any = None

    # ---------- 单例 ----------
    @classmethod
    def get(cls, cfg: LidConfig) -> "LidRecognizer":
        key = str(cfg.checkpoint)
        with cls._instances_lock:
            inst = cls._instances.get(key)
            if inst is None:
                inst = cls(cfg)
                cls._instances[key] = inst
            return inst

    @property
    def device(self) -> str:
        return str(self._device) if self._device is not None else "unloaded"

    @property
    def languages(self) -> tuple[str, ...]:
        self._load()
        return tuple(self._class_names)

    # ---------- 加载 ----------
    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return

            cfg = self.cfg
            for path in (cfg.checkpoint, cfg.wav2vec_checkpoint, cfg.data_dir / "dict.lid.txt"):
                if not Path(path).exists():
                    raise LidError(f"缺少 LID 模型文件：{path}")
            if not (cfg.code_dir / "lid_common.py").is_file():
                raise LidError(f"找不到 fairseq_lid 代码目录：{cfg.code_dir}")

            if str(cfg.code_dir) not in sys.path:
                sys.path.insert(0, str(cfg.code_dir))

            import torch
            import lid_common  # noqa: PLC0415  fairseq 引导较重，放函数内按需导入

            device = cfg.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise LidError("LID 指定了 cuda，但当前环境不可用")

            try:
                ckpt = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
                args = dict(ckpt["args"])
                # 用配置覆盖 ckpt 里不可移植的两项（见模块 docstring）
                args["data"] = str(cfg.data_dir)
                args["ckpt"] = str(cfg.wav2vec_checkpoint)

                model_cfg = lid_common.build_model_cfg(
                    data_dir=args["data"],
                    ckpt=args["ckpt"],
                    latent_embed_dim=args["latent_dim"],
                    pooling=args["pooling"],
                    freeze_feature_extractor=bool(args["freeze_feature_extractor"]),
                )
                lid_common._set_if_exists(
                    model_cfg, dropout=args["dropout"], attention_dropout=args["dropout"]
                )
                task = lid_common.build_task(
                    lid_common.build_task_cfg(data_dir=args["data"], seed=args["seed"])
                )
                model = lid_common.build_model(task, model_cfg)
                model.load_state_dict(ckpt["model"])
                model.to(device).eval()

                pairs = lid_common.label_names_of(task)
                self._class_indices = [i for i, _ in pairs]
                self._class_names = [name for _, name in pairs]
                self._model = model
                self._device = torch.device(device)
                self._torch = torch
                self._lid_common = lid_common
                logger.info(
                    "LID 模型已加载：%s（epoch %s，%d 类，device=%s）",
                    cfg.checkpoint.name, ckpt.get("epoch"),
                    len(self._class_names), device,
                )
            except LidError:
                raise
            except Exception as exc:  # 权重损坏、fairseq 引导失败等
                raise LidError(f"LID 模型加载失败：{exc}") from exc

    # ---------- 音频 ----------
    def _to_mono_16k(self, samples: np.ndarray, rate: int) -> np.ndarray:
        """统一成 16k 单声道 float32（与 ASR 后端共用同一套预处理）。"""
        try:
            audio, _ = audio_utils.prepare(
                samples, rate, self.cfg.sample_rate, require_signal=False
            )
        except audio_utils.AudioDecodeError as exc:
            raise LidError(str(exc)) from exc
        return audio

    def _make_windows(self, audio: np.ndarray) -> list[np.ndarray]:
        """按配置切窗；短音频补到一窗，长音频按 hop 滑窗并补尾窗。"""
        frame = int(self.cfg.window_seconds * self.cfg.sample_rate)
        hop = max(1, int(self.cfg.hop_seconds * self.cfg.sample_rate))
        if audio.size <= frame:
            return [audio]
        windows = [audio[i:i + frame] for i in range(0, audio.size - frame + 1, hop)]
        covered = (len(windows) - 1) * hop + frame
        if covered < audio.size:      # 末尾不足一格，补一个贴尾窗
            windows.append(audio[-frame:])
        return windows

    def recognize_file(self, path: str | Path) -> LidResult:
        """读文件（wav/mp3/m4a…）后识别。"""
        cfg = self.cfg
        if not Path(path).is_file():
            raise LidError(f"音频文件不存在：{path}")
        if str(cfg.code_dir) not in sys.path:
            sys.path.insert(0, str(cfg.code_dir))
        try:
            import infer_lid  # noqa: PLC0415  复用其 ffmpeg 兜底的解码逻辑
            audio = infer_lid.load_audio(str(path))
        except LidError:
            raise
        except Exception as exc:
            raise LidError(f"音频读取失败：{exc}") from exc
        return self.recognize_samples(audio, cfg.sample_rate)

    def recognize_samples(self, samples: np.ndarray, rate: int) -> LidResult:
        """对内存里的采样点做识别，返回 (语种, 置信度) 及诊断信息。"""
        self._load()
        audio = self._to_mono_16k(samples, rate)
        duration = audio.size / self.cfg.sample_rate
        if duration < self.cfg.min_seconds:
            raise LidError(f"音频太短（{duration:.2f}s < {self.cfg.min_seconds}s），无法判断语种")

        torch = self._torch
        L = self._lid_common
        frame = int(self.cfg.window_seconds * self.cfg.sample_rate)
        windows = self._make_windows(audio)

        batch = np.zeros((len(windows), frame), dtype="float32")
        mask = np.ones((len(windows), frame), dtype=bool)   # True = padding
        for i, window in enumerate(windows):
            batch[i, :window.size] = window
            mask[i, :window.size] = False

        # 同一把锁里串行推理，避免多线程同时吃显存
        with self._infer_lock, torch.inference_mode():
            logits = L.label_logits(
                self._model(
                    source=torch.from_numpy(batch).to(self._device),
                    padding_mask=torch.from_numpy(mask).to(self._device),
                ),
                self._class_indices,
            )
            probs = torch.softmax(logits.float(), dim=-1)
            mean_probs = probs.mean(dim=0).cpu().numpy()
            per_window = probs.argmax(dim=-1).cpu().numpy()

        order = np.argsort(-mean_probs)
        top1 = int(order[0])
        language = self._class_names[top1]
        topk = tuple(
            (self._class_names[int(i)], round(float(mean_probs[int(i)]), 4))
            for i in order[:5]
        )
        agreement = float((per_window == top1).mean())
        return LidResult(
            language=language,
            confidence=round(float(mean_probs[top1]), 4),
            topk=topk,
            num_windows=len(windows),
            window_agreement=round(agreement, 3),
            duration_sec=round(duration, 3),
        )
