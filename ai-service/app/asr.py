"""本地短语音转写。可在 ai-service 下通过 python -m app.asr 运行。"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import BinaryIO


RESOURCES = Path(__file__).resolve().parents[4] / "offical_code"
FUNASR = RESOURCES / "FunASR-main"
MODEL = RESOURCES / "FunAudioLLM" / "Fun-ASR-MLT-Nano-2512"
LANGUAGES = {"auto": None, "zh": "中文", "en": "英文", "ja": "日文"}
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


class LocalASR:
    """一个实例复用一份权重。只在创建实例时导入语音依赖。"""

    def __init__(self, device="auto"):
        for path in (
            FUNASR / "funasr" / "__init__.py",
            MODEL / "configuration.json",
            MODEL / "config.yaml",
            MODEL / "model.pt",
            MODEL / "multilingual.tiktoken",
            MODEL / "Qwen3-0.6B" / "config.json",
            MODEL / "Qwen3-0.6B" / "tokenizer.json",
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
        self.model = AutoModel(
            model=str(MODEL),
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

        if language not in LANGUAGES:
            raise ValueError(f"未支持的语种选项 {language}")

        start = perf_counter()
        signal = torch.from_numpy(samples)
        if rate != SAMPLE_RATE:
            signal = resample(signal, rate, SAMPLE_RATE)

        with torch.inference_mode():
            result = self.model.generate(
                input=[signal], batch_size=1, cache={},
                language=LANGUAGES[language], itn=True,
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


def main():
    parser = argparse.ArgumentParser(description="离线转写本地音频，默认使用中、英、日示例")
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--language", choices=LANGUAGES, default="auto")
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
        "model": MODEL.name,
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
