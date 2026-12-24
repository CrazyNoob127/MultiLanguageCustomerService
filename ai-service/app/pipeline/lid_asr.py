"""音频 -> 预处理 -> LID 语种识别 -> 语种映射 -> FunASR 模型路由 -> 识别文本。

这条流水线是「一键转写」的唯一实现，对外有两个入口：
- 函数接口：``LidAsrPipeline(config).transcribe(audio)`` / ``get_pipeline().transcribe(...)``
- 命令行：``python -m app.pipeline <音频> [--verbose]``

低置信度兜底策略（可配置）：
    confidence < lid.confidence_threshold      -> 回退到 lid.fallback_language 并打 WARNING
    window_agreement < lid.min_window_agreement -> 同上（多个窗口结论打架，说明音频里语种混杂）
FunASR 模型不可用时，若 ``asr.fallback_backend`` 配了 whisper，则降级到 Whisper 并记录原因，
不静默失败。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .. import audio_utils
from ..asr_pool import FunASRModelPool, FunASRError
from ..config import PipelineConfig, get_config
from ..lid import LidError, LidRecognizer

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """流水线无法完成（模型缺失、音频损坏等）。"""


class UnsupportedLanguageError(PipelineError):
    """调用方指定的语种不在配置的语种表里。"""


@dataclass(frozen=True)
class PipelineResult:
    """一次转写的完整结构化结果。"""

    language: str                 # 内部语种代码（ISO-639-3）
    language_code: str            # 对外语种代码（ISO-639-1 风格，映射表集中配置）
    language_name: str            # 中文名，便于日志与前端展示
    confidence: float | None      # LID 置信度；人工指定语种时为 None
    text: str                     # 识别文本
    asr_model: str                # 实际使用的 ASR 模型名
    asr_backend: str              # funasr / whisper
    fallback_applied: bool
    fallback_reason: str | None
    audio_seconds: float
    lid_ms: float
    asr_ms: float
    total_ms: float
    load_ms: float
    device: str
    lid_topk: tuple[tuple[str, float], ...] = ()
    lid_windows: int = 0
    lid_window_agreement: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """转成可直接 json 序列化的字典。"""
        return {
            "language": self.language,
            "language_code": self.language_code,
            "language_name": self.language_name,
            "confidence": self.confidence,
            "text": self.text,
            "asr_model": self.asr_model,
            "asr_backend": self.asr_backend,
            "fallback_applied": self.fallback_applied,
            "fallback_reason": self.fallback_reason,
            "audio_seconds": self.audio_seconds,
            "lid_ms": self.lid_ms,
            "asr_ms": self.asr_ms,
            "total_ms": self.total_ms,
            "load_ms": self.load_ms,
            "device": self.device,
            "lid_topk": [{"language": code, "probability": prob} for code, prob in self.lid_topk],
            "lid_windows": self.lid_windows,
            "lid_window_agreement": self.lid_window_agreement,
        }

    def to_api_dict(self, language_hint: str) -> dict[str, Any]:
        """转成 ``/ai/asr/transcribe`` 的响应字段（兼容字段 + LID 追加字段）。"""
        return {
            "text": self.text,
            "language_hint": language_hint,
            "audio_seconds": self.audio_seconds,
            "transcribe_ms": round(self.lid_ms + self.asr_ms, 1),
            "load_ms": self.load_ms,
            "model": self.asr_model,
            "device": self.device,
            "lid_language": self.language,
            "lid_language_code": self.language_code,
            "lid_language_name": self.language_name,
            "lid_confidence": self.confidence,
            "lid_topk": [
                {"language": code, "probability": prob} for code, prob in self.lid_topk
            ],
            "lid_windows": self.lid_windows,
            "lid_window_agreement": self.lid_window_agreement,
            "asr_backend": self.asr_backend,
            "fallback_applied": self.fallback_applied,
            "fallback_reason": self.fallback_reason,
            "total_ms": self.total_ms,
        }


class LidAsrPipeline:
    """流水线实例。模型全部懒加载并缓存，重复调用不会重复加载。"""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.cfg = config or get_config()
        self.pool = FunASRModelPool(self.cfg.asr)
        self._lid: LidRecognizer | None = None
        self._whisper: Any = None
        self._whisper_load_ms = 0.0
        self._lock = threading.Lock()

    # ---------- 惰性资源 ----------
    @property
    def lid(self) -> LidRecognizer:
        if self._lid is None:
            self._lid = LidRecognizer.get(self.cfg.lid)
        return self._lid

    def _whisper_recognizer(self) -> Any:
        """Whisper 兜底识别器（复用 ``app.asr.WhisperRecognizer``，不重复实现）。"""
        if self._whisper is None:
            with self._lock:
                if self._whisper is None:
                    # 让 asr.py 读同一份配置里的权重路径
                    os.environ.setdefault(
                        "WHISPER_MODEL_PATH", str(self.cfg.asr.whisper_model_path)
                    )
                    from ..asr import WhisperRecognizer  # 延迟导入，避免与 asr.py 循环引用

                    start = time.perf_counter()
                    self._whisper = WhisperRecognizer(self.cfg.asr.device)
                    self._whisper_load_ms = round((time.perf_counter() - start) * 1000, 1)
        return self._whisper

    @property
    def device(self) -> str:
        """当前实际使用的推理设备（未加载模型时按配置推断）。"""
        if self._lid is not None and self._lid.device != "unloaded":
            return self.lid.device
        if self.cfg.asr.device != "auto":
            return self.cfg.asr.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # ---------- 预处理 ----------
    def _decode_file(self, path: Path) -> tuple[np.ndarray, int]:
        """读文件：先 soundfile，失败再交给 infer_lid 走 ffmpeg（支持 m4a 等）。"""
        import soundfile as sf

        try:
            audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
            return audio, int(rate)
        except Exception:
            try:
                import sys

                code_dir = str(self.cfg.lid.code_dir)
                if code_dir not in sys.path:
                    sys.path.insert(0, code_dir)
                import infer_lid  # noqa: PLC0415

                return infer_lid.load_audio(str(path)), self.cfg.audio.sample_rate
            except Exception as exc:
                raise PipelineError(f"音频读取失败（{path.name}）：{exc}") from exc

    def _preprocess(self, samples: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
        """统一采样率/单声道，限制时长，并做基本有效性检查。"""
        try:
            return audio_utils.prepare(
                samples,
                rate,
                self.cfg.audio.sample_rate,
                self.cfg.audio.max_seconds,
            )
        except audio_utils.AudioDecodeError as exc:
            raise PipelineError(str(exc)) from exc

    # ---------- LID + 兜底 ----------
    def _resolve_language(
        self, audio: np.ndarray, language: str | None
    ) -> tuple[str, float | None, Any, bool, str | None, float]:
        """决定用哪个语种，返回 (code3, 置信度, LidResult|None, 是否兜底, 原因, lid_ms)。"""
        cfg = self.cfg
        hint = (language or "auto").strip().lower()

        if hint and hint != "auto":
            code3 = cfg.to_code3(hint)
            if code3 is None:
                raise UnsupportedLanguageError(
                    f"不支持的语种 {language!r}，可用：{', '.join(cfg.supported_languages)}"
                )
            return code3, None, None, False, None, 0.0

        if not cfg.lid.enabled:
            logger.warning("LID 已禁用（lid.enabled=false），按兜底语种 %s 处理", cfg.lid.fallback_language)
            return cfg.lid.fallback_language, None, None, True, "lid_disabled", 0.0

        start = time.perf_counter()
        try:
            lid = self.lid.recognize_samples(audio, cfg.audio.sample_rate)
        except LidError as exc:
            raise PipelineError(f"语种识别失败：{exc}") from exc
        lid_ms = round((time.perf_counter() - start) * 1000, 1)

        reason: str | None = None
        runner_up = lid.topk[1][1] if len(lid.topk) > 1 else 0.0
        margin = lid.confidence - runner_up
        if lid.confidence < cfg.lid.confidence_threshold:
            reason = (
                f"置信度 {lid.confidence:.3f} < 阈值 {cfg.lid.confidence_threshold:.3f}"
            )
        elif margin < cfg.lid.min_margin:
            reason = f"第一名领先第二名仅 {margin:.3f} < {cfg.lid.min_margin:.3f}"
        elif lid.window_agreement < cfg.lid.min_window_agreement:
            reason = (
                f"窗间一致率 {lid.window_agreement:.2f} < {cfg.lid.min_window_agreement:.2f}"
            )

        if reason is None:
            return lid.language, lid.confidence, lid, False, None, lid_ms

        fallback = cfg.lid.fallback_language
        logger.warning(
            "LID 结果不可信（%s，识别为 %s），已回退到兜底语种 %s",
            reason, lid.language, fallback,
        )
        return fallback, lid.confidence, lid, True, reason, lid_ms

    # ---------- ASR ----------
    def _run_asr(self, audio: np.ndarray, code3: str) -> tuple[str, str, str, float, float, str | None]:
        """按语种路由到 ASR 后端，返回 (文本, 模型名, 后端, asr_ms, load_ms, 附注)。"""
        cfg = self.cfg
        asr_cfg = cfg.asr
        spec_lang = cfg.language(code3)
        note: str | None = None

        backend = asr_cfg.backend
        if backend == "funasr":
            model_spec = asr_cfg.route_of(code3)
            if model_spec is None:
                raise PipelineError(f"语种 {code3} 没有配置任何 FunASR 路由")
            ok, why = self.pool.availability(model_spec)
            if not ok:
                if asr_cfg.fallback_backend == "whisper":
                    logger.warning("FunASR 不可用（%s），本次降级到 Whisper", why)
                    note = f"funasr_unavailable: {why}"
                    backend = "whisper"
                else:
                    raise PipelineError(why)
            else:
                prompt = None
                if spec_lang is not None:
                    # 该路由模型是否声明支持这个语种；不支持就不给提示，交给模型自行判断
                    if code3 in model_spec.languages:
                        prompt = spec_lang.funasr_prompt
                    else:
                        logger.warning(
                            "%s 未声明支持语种 %s，本次不传语种提示（自动判别）",
                            model_spec.display_name, code3,
                        )
                        note = f"language_not_declared: {code3}"
                start = time.perf_counter()
                try:
                    result = self.pool.transcribe(
                        model_spec, audio, cfg.audio.sample_rate, prompt=prompt
                    )
                except FunASRError as exc:
                    if asr_cfg.fallback_backend == "whisper":
                        logger.warning("FunASR 推理失败（%s），本次降级到 Whisper", exc)
                        note = f"funasr_error: {exc}"
                        backend = "whisper"
                    else:
                        raise PipelineError(f"语音识别失败：{exc}") from exc
                else:
                    asr_ms = round((time.perf_counter() - start) * 1000, 1)
                    return (
                        result.text, result.model_name, "funasr", asr_ms,
                        result.load_ms, note,
                    )

        if backend == "whisper":
            if spec_lang is None:
                raise PipelineError(f"语种 {code3} 没有 Whisper 名称映射")
            start = time.perf_counter()
            whisper = self._whisper_recognizer()
            try:
                result = whisper.transcribe_samples(
                    audio, cfg.audio.sample_rate, language=spec_lang.code1
                )
            except Exception as exc:
                raise PipelineError(f"Whisper 识别失败：{exc}") from exc
            asr_ms = round((time.perf_counter() - start) * 1000, 1)
            return (
                result["text"], asr_cfg.whisper_display_name, "whisper",
                asr_ms, self._whisper_load_ms, note,
            )

        raise PipelineError(f"不支持的 ASR 后端：{backend}（可选 funasr / whisper）")

    # ---------- 对外入口 ----------
    def transcribe(self, audio: str | Path, language: str = "auto") -> PipelineResult:
        """转写一个音频文件。language="auto" 时先做 LID 再路由。"""
        path = Path(audio)
        if not path.is_file():
            raise PipelineError(f"音频文件不存在：{path}")
        samples, rate = self._decode_file(path)
        return self.transcribe_samples(samples, rate, language=language)

    def transcribe_samples(
        self, samples: np.ndarray, rate: int, language: str = "auto"
    ) -> PipelineResult:
        """转写内存中的采样点（接口层上传走这里）。"""
        total_start = time.perf_counter()
        audio, duration = self._preprocess(samples, rate)
        code3, confidence, lid_result, fallback, reason, lid_ms = self._resolve_language(
            audio, language
        )
        text, model_name, backend, asr_ms, load_ms, note = self._run_asr(audio, code3)

        spec = self.cfg.language(code3)
        if note:
            # 附注只用于日志，不污染语言结论
            logger.info("本次转写附注：%s", note)

        result = PipelineResult(
            language=code3,
            language_code=self.cfg.to_code1(code3),
            language_name=spec.name if spec else code3,
            confidence=confidence,
            text=text,
            asr_model=model_name,
            asr_backend=backend,
            fallback_applied=fallback,
            fallback_reason=reason,
            audio_seconds=duration,
            lid_ms=lid_ms,
            asr_ms=asr_ms,
            total_ms=round((time.perf_counter() - total_start) * 1000, 1),
            load_ms=load_ms,
            device=self.device,
            lid_topk=lid_result.topk if lid_result else (),
            lid_windows=lid_result.num_windows if lid_result else 0,
            lid_window_agreement=lid_result.window_agreement if lid_result else 0.0,
        )
        logger.info(
            "转写完成：%s(%s) conf=%s model=%s LID %.0fms ASR %.0fms 总计 %.0fms",
            result.language, result.language_code, result.confidence, result.asr_model,
            result.lid_ms, result.asr_ms, result.total_ms,
        )
        return result


_pipeline: LidAsrPipeline | None = None
_pipeline_lock = threading.Lock()


def get_pipeline(config: PipelineConfig | None = None) -> LidAsrPipeline:
    """进程级单例，保证模型只加载一次。"""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = LidAsrPipeline(config)
    return _pipeline
