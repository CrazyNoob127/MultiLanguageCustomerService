"""FunASR 模型池：按语种路由到对应模型，并把模型实例缓存复用。

为什么单独一个模块：``app/asr.py`` 已经是文件名，Python 里不能同时存在 ``asr.py`` 和
``asr/`` 包，所以 FunASR 的「路由 + 实例缓存」放在这里，由 ``pipeline`` 调用。

用法（官方 AutoModel 接口，不臆造参数）：
    model = AutoModel(model=<本地模型目录>, device=..., disable_update=True, ...)
    result = model.generate(input=[tensor], batch_size=1, cache={}, language="中文", itn=True)
    text = result[0]["text"]

``language`` 是官方支持的**语种提示**（Fun-ASR-Nano 的 prompt 模板是
``语音转写成{language}``，见 ``funasr/models/fun_asr_nano/model.py:get_prompt``），
传中文语种名即可；不传则模型自己判断。
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import audio_utils
from .config import AsrConfig, FunASRModelSpec

logger = logging.getLogger(__name__)


class FunASRError(RuntimeError):
    """模型不可用、加载失败或没有识别出文字。"""


@dataclass(frozen=True)
class FunASRResult:
    text: str
    model_name: str
    load_ms: float
    infer_ms: float
    device: str


class FunASRModelPool:
    """全局模型池：同一个模型目录在一次进程里只加载一次。"""

    _pool: dict[tuple[str, str], Any] = {}
    _pool_lock = threading.Lock()

    def __init__(self, cfg: AsrConfig) -> None:
        self.cfg = cfg
        self._infer_lock = threading.Lock()   # 单进程内串行推理，避免显存打架
        self._source_path_injected = False

    # ---------- 可用性 ----------
    def is_ready(self, spec: FunASRModelSpec) -> bool:
        """模型目录是否齐全（不加载权重，只查文件）。"""
        return not spec.missing_files()

    def availability(self, spec: FunASRModelSpec) -> tuple[bool, str]:
        missing = spec.missing_files()
        if missing:
            return False, f"{spec.display_name} 缺少文件：{', '.join(missing)}（目录 {spec.path}）"
        return True, ""

    # ---------- 加载 ----------
    def _ensure_funasr(self) -> None:
        """把本地 FunASR 源码加入 sys.path 并导入 AutoModel。"""
        source = self.cfg.funasr_source_dir
        if not (source / "funasr" / "__init__.py").is_file():
            raise FunASRError(f"找不到 FunASR 源码目录：{source}")
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
            self._source_path_injected = True
        # 只用本地权重，禁止联网重下
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("FUNASR_MODELSCOPE_LOCAL_ONLY", "1")

    def _resolve_device(self) -> str:
        device = self.cfg.device
        if device != "auto":
            if device == "cuda":
                import torch

                if not torch.cuda.is_available():
                    raise FunASRError("FunASR 指定了 cuda，但当前环境不可用")
            return device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def get(self, spec: FunASRModelSpec) -> tuple[Any, str, float]:
        """取模型实例（首次加载，之后命中缓存）。返回 (model, device, load_ms)。"""
        device = self._resolve_device()
        key = (str(spec.path), device)
        cached = self._pool.get(key)
        if cached is not None:
            return cached, device, 0.0

        with self._pool_lock:
            cached = self._pool.get(key)
            if cached is not None:
                return cached, device, 0.0

            ok, reason = self.availability(spec)
            if not ok:
                raise FunASRError(reason)

            start = time.perf_counter()
            self._ensure_funasr()
            try:
                import torch
                from funasr import AutoModel  # noqa: PLC0415  体积大，按需导入

                kwargs: dict[str, Any] = {
                    "model": str(spec.path),
                    "device": device,
                    "disable_update": True,
                    "disable_pbar": True,
                    "trust_remote_code": False,
                }
                if device == "cuda" and torch.cuda.is_bf16_supported():
                    kwargs["llm_dtype"] = "bf16"
                model = AutoModel(**kwargs)
            except FunASRError:
                raise
            except Exception as exc:
                raise FunASRError(f"{spec.display_name} 加载失败：{exc}") from exc

            load_ms = round((time.perf_counter() - start) * 1000, 1)
            self._pool[key] = model
            logger.info("FunASR 模型已加载：%s（device=%s，%.0f ms）", spec.display_name, device, load_ms)
            return model, device, load_ms

    # ---------- 推理 ----------
    def transcribe(
        self,
        spec: FunASRModelSpec,
        samples: np.ndarray,
        rate: int,
        prompt: str | None = None,
    ) -> FunASRResult:
        """对 16k 单声道采样点做识别；prompt 是语种提示（如「中文」）。"""
        try:
            audio, _ = audio_utils.prepare(samples, rate, 16000)
        except audio_utils.AudioDecodeError as exc:
            raise FunASRError(str(exc)) from exc

        model, device, load_ms = self.get(spec)
        import torch

        start = time.perf_counter()
        with self._infer_lock, torch.inference_mode():
            try:
                result = model.generate(
                    input=[torch.from_numpy(audio)],
                    batch_size=1,
                    cache={},
                    language=prompt,
                    itn=True,
                )
            except Exception as exc:
                raise FunASRError(f"{spec.display_name} 推理失败：{exc}") from exc
        infer_ms = round((time.perf_counter() - start) * 1000, 1)

        text = result[0].get("text") if result else None
        if not isinstance(text, str) or not text.strip():
            raise FunASRError("未识别出有效文字")
        return FunASRResult(
            text=text.strip(),
            model_name=spec.display_name,
            load_ms=load_ms,
            infer_ms=infer_ms,
            device=device,
        )
