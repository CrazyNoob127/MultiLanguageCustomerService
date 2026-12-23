"""本地短语音转写。可在 ai-service 下通过 python -m app.asr 运行。"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import BinaryIO, Literal, get_args


RESOURCES = Path(__file__).resolve().parents[4] / "offical_code"
_FUNASR_CANDIDATES = (
    RESOURCES / "FunASR-main",
    RESOURCES / "FunASR-main" / "FunASR-main",
    RESOURCES / "Fun-ASR-main",
    RESOURCES / "Fun-ASR-main" / "FunASR-main",
)
FUNASR = next(
    (
        path for path in _FUNASR_CANDIDATES
        if (path / "funasr" / "__init__.py").is_file()
    ),
    _FUNASR_CANDIDATES[0],
)
FUNASR_MODEL = RESOURCES / "FunAudioLLM" / "Fun-ASR-MLT-Nano-2512"
# 保留 MODEL 名称，兼容旧代码和外部脚本。
MODEL = FUNASR_MODEL
DEFAULT_WHISPER_MODEL = Path(
    r"C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo"
)
WHISPER_MODEL_ROOT = Path(
    os.getenv("WHISPER_MODEL_PATH", str(DEFAULT_WHISPER_MODEL))
).expanduser()
ASR_BACKEND = os.getenv("ASR_BACKEND", "whisper").strip().lower()
# FunASR 只对中、英、日提供显式语种提示，其余语种按自动识别处理。
FUNASR_LANGUAGE_HINTS = {"zh": "中文", "en": "英文", "ja": "日文"}
WHISPER_LANGUAGE_NAMES = {
    "zh": "chinese", "en": "english", "ja": "japanese", "ko": "korean",
    "es": "spanish", "fr": "french", "de": "german", "ru": "russian",
}
SpeechLanguage = Literal["auto", "zh", "en", "ja", "ko", "es", "fr", "de", "ru"]
SPEECH_LANGUAGES: tuple[str, ...] = get_args(SpeechLanguage)
SAMPLE_RATE = 16000
MAX_SECONDS = 30


class AudioError(ValueError):
    """音频无法解码、超出范围或没有可转写的内容。"""


def read_audio(source: Path | BinaryIO, *, upload=False):
    """先按实际音频格式检查上传内容，再将声道合并。"""
    import numpy as np
    import soundfile as sf

    try:
        with sf.SoundFile(source) as audio:
            rate = audio.samplerate
            if upload:
                if audio.format not in {"WAV", "WAVEX", "MP3", "MPEG"}:
                    raise AudioError("请上传 WAV 或 MP3 音频")
                if audio.channels not in (1, 2) or rate not in {
                    8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000
                }:
                    raise AudioError("请使用常见采样率的单声道或双声道音频，推荐 16 kHz")
                if audio.frames > rate * MAX_SECONDS:
                    raise AudioError(f"录音不能超过 {MAX_SECONDS} 秒")
            samples = audio.read(
                frames=rate * MAX_SECONDS + 1 if upload else -1,
                dtype="float32", always_2d=True,
            )
    except sf.LibsndfileError as exc:
        raise AudioError("音频损坏或格式无法识别") from exc
    if upload and len(samples) > rate * MAX_SECONDS:
        raise AudioError(f"录音不能超过 {MAX_SECONDS} 秒")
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


class FunASRRecognizer:
    """原 FunASR 识别逻辑，保留以便后续切换。"""

    def __init__(self, device="auto"):
        for path in (
            FUNASR / "funasr" / "__init__.py",
            FUNASR_MODEL / "configuration.json",
            FUNASR_MODEL / "config.yaml",
            FUNASR_MODEL / "model.pt",
            FUNASR_MODEL / "multilingual.tiktoken",
            FUNASR_MODEL / "Qwen3-0.6B" / "config.json",
            FUNASR_MODEL / "Qwen3-0.6B" / "tokenizer.json",
        ):
            if not path.is_file():
                raise FileNotFoundError(f"缺少本地语音识别文件 {path}")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["FUNASR_MODELSCOPE_LOCAL_ONLY"] = "1"
        if str(FUNASR) not in sys.path:
            sys.path.insert(0, str(FUNASR))

        import torch
        from funasr import AutoModel

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请选择 cpu 或 auto")
        self.device = device
        self.model_name = FUNASR_MODEL.name
        self.model = AutoModel(
            model=str(FUNASR_MODEL),
            device=device,
            disable_update=True,
            disable_pbar=True,
            trust_remote_code=False,
            llm_dtype="bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
        )

    def transcribe(self, audio: Path, language: str = "auto") -> dict:
        if not audio.is_file():
            raise FileNotFoundError(audio)
        return self.transcribe_samples(*read_audio(audio), language=language)

    def transcribe_samples(self, samples, rate: int, language: str = "auto") -> dict:
        import torch
        from torchaudio.functional import resample

        if language not in SPEECH_LANGUAGES:
            raise ValueError(f"未支持的语种选项 {language}")

        start = perf_counter()
        signal = torch.from_numpy(samples)
        if rate != SAMPLE_RATE:
            signal = resample(signal, rate, SAMPLE_RATE)

        with torch.inference_mode():
            result = self.model.generate(
                input=[signal], batch_size=1, cache={},
                language=FUNASR_LANGUAGE_HINTS.get(language), itn=True,
            )
        text = result[0].get("text") if result else None
        if not isinstance(text, str) or not text.strip():
            raise AudioError("未识别出有效文字")
        return {
            "text": text.strip(),
            "language_hint": language,
            "audio_seconds": round(len(samples) / rate, 3),
            "transcribe_ms": round((perf_counter() - start) * 1000, 1),
        }


class WhisperRecognizer:
    """本地 Hugging Face Whisper 识别器，默认使用 large-v3-turbo。"""

    def __init__(self, device="auto"):
        model_path = _resolve_whisper_model(WHISPER_MODEL_ROOT)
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
        self.model_name = "whisper-large-v3-turbo"
        self.processor = WhisperProcessor.from_pretrained(
            str(model_path), local_files_only=True,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=dtype,
        ).to(device)
        self.model.eval()

    def transcribe(self, audio: Path, language: str = "auto") -> dict:
        if not audio.is_file():
            raise FileNotFoundError(audio)
        return self.transcribe_samples(*read_audio(audio), language=language)

    def transcribe_samples(self, samples, rate: int, language: str = "auto") -> dict:
        import numpy as np
        import torch

        if language not in SPEECH_LANGUAGES:
            raise ValueError(f"未支持的语种选项 {language}")
        start = perf_counter()
        if rate != SAMPLE_RATE:
            target_length = round(len(samples) * SAMPLE_RATE / rate)
            samples = np.interp(
                np.linspace(0, len(samples) - 1, target_length),
                np.arange(len(samples)), samples,
            ).astype("float32")
        inputs = self.processor(
            samples, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=self.model.dtype)
        generation_kwargs = {"task": "transcribe"}
        if language != "auto":
            generation_kwargs["language"] = WHISPER_LANGUAGE_NAMES[language]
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


class LocalASR:
    """统一入口。通过 ASR_BACKEND 在 whisper 和 funasr 之间切换。"""

    def __init__(self, device="auto"):
        if ASR_BACKEND == "whisper":
            self._recognizer = WhisperRecognizer(device)
        elif ASR_BACKEND == "funasr":
            self._recognizer = FunASRRecognizer(device)
        else:
            raise ValueError(
                f"不支持的 ASR_BACKEND={ASR_BACKEND}，可选 whisper 或 funasr"
            )
        self.backend = ASR_BACKEND
        self.device = self._recognizer.device
        self.model_name = self._recognizer.model_name

    def transcribe(self, audio: Path, language: str = "auto") -> dict:
        return self._recognizer.transcribe(audio, language)

    def transcribe_samples(self, samples, rate: int, language: str = "auto") -> dict:
        return self._recognizer.transcribe_samples(samples, rate, language)


def main():
    parser = argparse.ArgumentParser(description="离线转写本地音频")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--language", choices=SPEECH_LANGUAGES, default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    codes = ("zh", "en", "ja") if args.language == "auto" else (args.language,)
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
