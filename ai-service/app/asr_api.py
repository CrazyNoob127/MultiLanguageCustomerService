"""短语音上传接口，单进程内串行使用同一份模型权重。

``language=auto`` 时先做 LID 语种识别，再路由到该语种的识别模型；
显式指定语种时跳过 LID（``lid_*`` 字段为空）。
原有响应字段保持不变，新增的 ``lid_*`` / ``fallback_*`` / ``total_ms`` 均为可选。
"""

import logging
from threading import Lock

from fastapi import APIRouter, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .asr import (
    AudioError,
    LocalASR,
    ModelUnavailableError,
    SpeechLanguage,
    read_audio,
)
from .pipeline import PipelineError, UnsupportedLanguageError

router = APIRouter(prefix="/ai/asr", tags=["语音识别"])
logger = logging.getLogger(__name__)
MAX_BYTES = 10 * 1024 * 1024
_lock = Lock()
_recognizer: LocalASR | None = None


class LidCandidate(BaseModel):
    """LID 的 top-k 候选。"""

    language: str
    probability: float


class Transcription(BaseModel):
    # —— 原有字段：前端、Java、旧脚本都依赖，语义不变 ——
    text: str
    language_hint: str
    audio_seconds: float
    transcribe_ms: float
    load_ms: float
    model: str
    device: str
    # —— 新增：LID 与路由诊断（全部可选，向后兼容）——
    lid_language: str | None = None
    lid_language_code: str | None = None
    lid_language_name: str | None = None
    lid_confidence: float | None = None
    lid_topk: list[LidCandidate] | None = None
    lid_windows: int | None = None
    lid_window_agreement: float | None = None
    asr_backend: str | None = None
    fallback_applied: bool = False
    fallback_reason: str | None = None
    total_ms: float | None = None


@router.post("/transcribe", response_model=Transcription)
def transcribe(
    file: UploadFile,
    language: SpeechLanguage = Form("auto"),
):
    """上传不超过 10 MiB、30 秒的 WAV 或 MP3。language=auto 走 LID 自动识别语种。"""
    global _recognizer
    if file.size == 0:
        raise HTTPException(400, "上传的音频为空")
    if file.size is None or file.size > MAX_BYTES:
        raise HTTPException(413, "音频文件不能超过 10 MiB")

    try:
        samples, rate = read_audio(file.file, upload=True)
        # 所有后端在同一把锁内复用权重，避免显存重复占用
        with _lock:
            if _recognizer is None:
                _recognizer = LocalASR()
            result = dict(_recognizer.transcribe_samples(samples, rate, language))
            load_ms = float(result.pop("load_ms", 0.0) or 0.0)
            # 协议要求字符串，这里做一次强转，避免后端返回非字符串导致 500
            model = str(result.pop("model", _recognizer.model_name))
            device = str(result.pop("device", _recognizer.device))
            return Transcription(
                **result, load_ms=load_ms, model=model, device=device
            )
    except (UnsupportedLanguageError, AudioError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except (PipelineError, ModelUnavailableError) as exc:
        logger.exception("语音识别流水线失败")
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("本地语音识别失败")
        raise HTTPException(503, "语音识别服务暂时不可用，请稍后重试") from exc
