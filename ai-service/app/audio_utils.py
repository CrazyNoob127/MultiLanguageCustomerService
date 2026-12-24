"""音频预处理：统一成 16 kHz 单声道 float32。

所有后端（LID / FunASR / Whisper）共用这一份实现，避免各写一遍导致口径不一致。
重采样优先用 torchaudio 的多相滤波（抗混叠），装不上时退回 numpy 线性插值。
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class AudioDecodeError(ValueError):
    """音频为空、含无效值或时长不合理。"""


def to_mono(samples: np.ndarray) -> np.ndarray:
    """多声道取平均成单声道 float32。"""
    audio = np.asarray(samples, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not audio.size:
        raise AudioDecodeError("音频为空")
    if not np.isfinite(audio).all():
        raise AudioDecodeError("音频包含无效采样值")
    return audio


def resample(samples: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """重采样到目标采样率。"""
    if rate == target_rate or not samples.size:
        return samples
    if rate <= 0:
        raise AudioDecodeError(f"采样率非法：{rate}")
    try:
        import torch
        from torchaudio.functional import resample as ta_resample  # noqa: PLC0415

        return ta_resample(
            torch.from_numpy(samples), int(rate), int(target_rate)
        ).numpy().astype("float32")
    except Exception as exc:  # torchaudio 缺失时兜底
        logger.debug("torchaudio 重采样不可用（%s），退回线性插值", exc)
        target = max(1, int(round(samples.size * target_rate / rate)))
        return np.interp(
            np.linspace(0, samples.size - 1, target), np.arange(samples.size), samples
        ).astype("float32")


def prepare(
    samples: np.ndarray,
    rate: int,
    target_rate: int = 16000,
    max_seconds: float | None = None,
    *,
    require_signal: bool = True,
) -> tuple[np.ndarray, float]:
    """单声道 + 重采样 + 限长，返回 (音频, 时长秒)。"""
    audio = to_mono(samples)
    audio = resample(audio, rate, target_rate)
    if require_signal and not np.any(audio):
        raise AudioDecodeError("音频为静音")
    if max_seconds:
        limit = int(max_seconds * target_rate)
        if audio.size > limit:
            logger.warning("音频超过 %ss，已截断", max_seconds)
            audio = audio[:limit]
    return audio, round(audio.size / target_rate, 3)
