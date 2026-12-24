"""本地短语音转写。可在 ai-service 下通过 ``python -m app.asr`` 运行。

分工（改造后）：
- ``app/lid/``          语种识别（fairseq wav2vec 分类器）
- ``app/asr_pool.py``   FunASR 模型池 + 按语种路由 + 实例缓存
- ``app/pipeline/``     音频 -> 预处理 -> LID -> 语种映射 -> 路由 -> 识别文本
- ``app/asr.py``（本文件） 上传校验 + Whisper 识别器 + 兼容旧调用的 ``LocalASR`` 门面

``LocalASR`` 仍然只暴露 ``transcribe`` / ``transcribe_samples``，返回字段沿用
``text / language_hint / audio_seconds / transcribe_ms / model / device``（外加 LID 诊断字段），
所以 ``asr_api.py``、Java 的 AiService 和前端都不用改协议。

``language="auto"`` 现在会真正先跑 LID 再按语种路由；指定语种时跳过 LID。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, BinaryIO, Literal, get_args

from . import audio_utils
from .config import AsrConfig, FunASRModelSpec, PipelineConfig, get_config

RESOURCES = Path(__file__).resolve().parents[4] / "offical_code"
SAMPLE_RATE = 16000
MAX_SECONDS = 30

# 对外接口允许的「识别语种」取值（保持不变，前端与 Java 校验依赖它）
SpeechLanguage = Literal["auto", "zh", "en", "ja", "ko", "es", "fr", "de", "ru"]
SPEECH_LANGUAGES: tuple[str, ...] = get_args(SpeechLanguage)

# Whisper 自己的语种名（只有 Whisper 后端用；LID 的 15 语种由配置补齐）
_BASE_WHISPER_NAMES = {
    "zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean",
    "es": "spanish", "fr": "french", "de": "german", "ru": "russian",
}


class AudioError(ValueError):
    """音频无法解码、超出范围或没有可转写的内容。"""


class ModelUnavailableError(RuntimeError):
    """主后端模型缺失，且没有配置可用的兜底后端。"""


def whisper_language_names() -> dict[str, str]:
    """639-1 -> Whisper 语种名。基础 8 个 + 配置里的 15 个（映射集中在配置文件）。"""
    names = dict(_BASE_WHISPER_NAMES)
    try:
        for spec in get_config().languages.values():
            names.setdefault(spec.code1, spec.whisper_name)
    except Exception:  # 配置缺失时仍允许仅用基础 8 语种
        pass
    return names


def read_audio(source: Path | BinaryIO, *, upload: bool = False):
    """先按实际音频格式检查上传内容，再将声道合并成单声道。"""
    import numpy as np
    import soundfile as sf

    try:
        cfg = get_config()
        allowed_formats = set(cfg.audio.allowed_upload_formats)
        allowed_channels = set(cfg.audio.allowed_upload_channels)
        allowed_rates = set(cfg.audio.allowed_upload_rates)
        max_seconds = cfg.audio.max_seconds
    except Exception:  # 配置异常时退回内置默认值，保证服务可用
        allowed_formats = {"WAV", "WAVEX", "MP3", "MPEG"}
        allowed_channels = {1, 2}
        allowed_rates = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}
        max_seconds = MAX_SECONDS

    try:
        with sf.SoundFile(source) as audio:
            rate = audio.samplerate
            if upload:
                if audio.format not in allowed_formats:
                    raise AudioError("请上传 WAV 或 MP3 音频")
                if audio.channels not in allowed_channels or rate not in allowed_rates:
                    raise AudioError("请使用常见采样率的单声道或双声道音频，推荐 16 kHz")
                if audio.frames > rate * max_seconds:
                    raise AudioError(f"录音不能超过 {max_seconds} 秒")
            samples = audio.read(
                frames=rate * max_seconds + 1 if upload else -1,
                dtype="float32", always_2d=True,
            )
    except sf.LibsndfileError as exc:
        raise AudioError("音频损坏或格式无法识别") from exc
    if upload and len(samples) > rate * max_seconds:
        raise AudioError(f"录音不能超过 {max_seconds} 秒")
    if not len(samples):
        raise AudioError("音频为空")
    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all() or not np.any(mono):
        raise AudioError("音频为静音或包含无效采样值")
    return mono, rate


def _resolve_whisper_model(path: Path) -> Path:
    """兼容 Hugging Face cache 根目录和实际 snapshot 目录。"""
    if (path / "config.json").is_file():
        return path
    ref = path / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        candidate = path / "snapshots" / revision
        if (candidate / "config.json").is_file():
            return candidate
    snapshots = sorted(
        (item for item in (path / "snapshots").iterdir() if item.is_dir()),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ) if (path / "snapshots").is_dir() else []
    for candidate in snapshots:
        if (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(
        f"找不到 Whisper 模型快照，请检查 WHISPER_MODEL_PATH：{path}"
    )


class WhisperRecognizer:
    """本地 Hugging Face Whisper 识别器，用作兜底后端。"""

    def __init__(self, device: str = "auto"):
        default_model = Path(
            r"C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo"
        )
        model_root = Path(os.getenv("WHISPER_MODEL_PATH", str(default_model))).expanduser()
        model_path = _resolve_whisper_model(model_root)
        required = (
            "config.json", "generation_config.json", "preprocessor_config.json",
            "tokenizer.json", "model.safetensors",
        )
        missing = [name for name in required if not (model_path / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Whisper 模型文件不完整，缺少：{', '.join(missing)}"
            )

        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请选择 cpu 或 auto")
        self.device = device
        self.model_name = os.getenv("WHISPER_MODEL_NAME", "whisper-large-v3-turbo")
        self.processor = WhisperProcessor.from_pretrained(
            str(model_path), local_files_only=True,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=dtype,
        ).to(device)
        self.model.eval()

    def _check_language(self, language: str) -> None:
        if language == "auto":
            return
        if language not in whisper_language_names():
            raise ValueError(f"未支持的语种选项 {language}")

    def transcribe(self, audio: Path, language: str = "auto") -> dict:
        if not audio.is_file():
            raise FileNotFoundError(audio)
        return self.transcribe_samples(*read_audio(audio), language=language)

    def transcribe_samples(self, samples, rate: int, language: str = "auto") -> dict:
        import torch

        self._check_language(language)
        start = perf_counter()
        try:
            samples, _ = audio_utils.prepare(samples, rate, SAMPLE_RATE, require_signal=False)
        except audio_utils.AudioDecodeError as exc:
            raise AudioError(str(exc)) from exc
        inputs = self.processor(
            samples, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=self.model.dtype)
        generation_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language != "auto":
            generation_kwargs["language"] = whisper_language_names()[language]
        with torch.inference_mode():
            predicted_ids = self.model.generate(input_features, **generation_kwargs)
        text = self.processor.batch_decode(
            predicted_ids, skip_special_tokens=True,
        )[0].strip()
        if not text:
            raise AudioError("未识别出有效文字")
        return {
            "text": text,
            "language_hint": language,
            "audio_seconds": round(len(samples) / SAMPLE_RATE, 3),
            "transcribe_ms": round((perf_counter() - start) * 1000, 1),
        }


def _config_for_device(device: str) -> PipelineConfig:
    """把命令行/构造参数里的 device 落到配置上（auto 表示沿用配置）。"""
    if device and device != "auto":
        os.environ["ASR_DEVICE"] = device
        os.environ["LID_DEVICE"] = device
        get_config.cache_clear()
    return get_config()


def _default_model_name(cfg: PipelineConfig) -> str:
    """还没有真正识别过时，先报配置里的主后端模型名。"""
    if cfg.asr.backend == "funasr":
        spec: FunASRModelSpec | None = cfg.asr.models.get(cfg.asr.default_route)
        if spec is not None:
            return spec.display_name
    return cfg.asr.whisper_display_name


class LocalASR:
    """统一门面：``auto`` 走 LID + 路由，指定语种只走识别。"""

    def __init__(self, device: str = "auto"):
        # 延迟导入：pipeline 会反向使用本模块的 WhisperRecognizer
        from .pipeline.lid_asr import LidAsrPipeline

        self.cfg = _config_for_device(device)
        self._pipeline = LidAsrPipeline(self.cfg)
        self.backend = self.cfg.asr.backend
        self._model_name = _default_model_name(self.cfg)
        self.device = self._pipeline.device

    @property
    def model_name(self) -> str:
        """最近一次实际使用的模型名（首次调用前为配置里的主模型）。"""
        return self._model_name

    def transcribe(self, audio: Path, language: str = "auto") -> dict:
        result = self._pipeline.transcribe(audio, language=language)
        return self._remember(result, language)

    def transcribe_samples(self, samples, rate: int, language: str = "auto") -> dict:
        result = self._pipeline.transcribe_samples(samples, rate, language=language)
        return self._remember(result, language)

    def _remember(self, result, language_hint: str) -> dict:
        self._model_name = result.asr_model
        self.device = result.device
        # language_hint 回传调用方选的值；LID 的结论在 lid_language / lid_language_code 里
        return result.to_api_dict(language_hint=language_hint)


def main() -> None:
    parser = argparse.ArgumentParser(description="离线转写本地音频（LID + 语种路由）")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument(
        "--language", default="auto",
        help="auto（走 LID）或指定语种，支持 zh/cmn、en/eng 等写法",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--config", default=None, help="配置文件路径")
    args = parser.parse_args()

    if args.config:
        os.environ["LID_ASR_CONFIG"] = args.config

    codes = ("zh", "en", "ja")
    files = args.files or [RESOURCES / "example" / f"{code}.mp3" for code in codes]
    for audio in files:
        if not audio.is_file():
            parser.error(f"找不到音频文件 {audio}")

    start = perf_counter()
    recognizer = LocalASR(args.device)
    report = {
        "model": recognizer.model_name,
        "device": recognizer.device,
        "load_ms": round((perf_counter() - start) * 1000, 1),
        "results": [],
    }
    for audio in files:
        result = recognizer.transcribe(audio, args.language)
        report["results"].append({"file": audio.name, **result})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
