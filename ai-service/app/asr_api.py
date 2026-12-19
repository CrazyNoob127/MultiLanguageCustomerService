"""短语音上传接口，单进程内串行使用同一个识别模型。"""

import logging
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import APIRouter, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .asr import AudioError, LocalASR, MODEL, read_audio


router = APIRouter(prefix="/ai/asr", tags=["语音识别"])
logger = logging.getLogger(__name__)
MAX_BYTES = 10 * 1024 * 1024
_lock = Lock()
_recognizer: LocalASR | None = None


class Transcription(BaseModel):
    text: str
    language_hint: str
    audio_seconds: float
    transcribe_ms: float
    load_ms: float
    model: str
    device: str


@router.post("/transcribe", response_model=Transcription)
def transcribe(
    file: UploadFile,
    language: Literal["auto", "zh", "en", "ja"] = Form("auto"),
):
    """上传不超过 10 MiB、30 秒的 WAV 或 MP3。language 是提示语种。"""
    global _recognizer
    if file.size == 0:
        raise HTTPException(400, "上传的音频为空")
    if file.size is None or file.size > MAX_BYTES:
        raise HTTPException(413, "音频文件不能超过 10 MiB")

    try:
        samples, rate = read_audio(file.file, upload=True)
        # FunASR 会更新推理参数，初始化和转写均在同一把锁内执行。
        with _lock:
            load_ms = 0.0
            if _recognizer is None:
                start = perf_counter()
                _recognizer = LocalASR()
                load_ms = round((perf_counter() - start) * 1000, 1)
            result = _recognizer.transcribe_samples(samples, rate, language)
            return Transcription(
                **result, load_ms=load_ms, model=MODEL.name, device=_recognizer.device,
            )
    except AudioError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("本地语音识别失败")
        raise HTTPException(503, "语音识别服务暂时不可用，请稍后重试") from exc
