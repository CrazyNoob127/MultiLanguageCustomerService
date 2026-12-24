"""流水线集中配置：JSON 文件 + 环境变量覆盖。

设计要点：
- 所有路径、语种映射、置信度阈值、兜底语种都来自 ``ai-service/configs/lid_asr.json``，
  代码里不出现魔法值，新增语种只改这个 JSON。
- 配置文件里的相对路径一律以**项目根目录**（``ai-service`` 的上一级）为基准，
  这样换机器、换盘符都不用改代码。
- 每个配置项都能用环境变量覆盖（见 ``_ENV_OVERRIDES``），便于启动脚本临时切换。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "ai-service" / "configs" / "lid_asr.json"
CONFIG_ENV_VAR = "LID_ASR_CONFIG"

# 配置文件键路径 -> 环境变量名
_ENV_OVERRIDES: dict[str, str] = {
    "lid.checkpoint": "LID_CHECKPOINT",
    "lid.wav2vec_checkpoint": "LID_WAV2VEC_CHECKPOINT",
    "lid.data_dir": "LID_DATA_DIR",
    "lid.code_dir": "LID_CODE_DIR",
    "lid.device": "LID_DEVICE",
    "lid.enabled": "LID_ENABLED",
    "lid.confidence_threshold": "LID_CONFIDENCE_THRESHOLD",
    "lid.min_margin": "LID_MIN_MARGIN",
    "lid.min_window_agreement": "LID_MIN_WINDOW_AGREEMENT",
    "lid.fallback_language": "LID_FALLBACK_LANGUAGE",
    "asr.backend": "ASR_BACKEND",
    "asr.fallback_backend": "ASR_FALLBACK_BACKEND",
    "asr.device": "ASR_DEVICE",
    "asr.funasr.default_route": "FUNASR_DEFAULT_ROUTE",
    "asr.funasr.models.mlt-nano.path": "FUNASR_MODEL_PATH",
    "asr.whisper.model_path": "WHISPER_MODEL_PATH",
    "asr.whisper.display_name": "WHISPER_MODEL_NAME",
}

_TRUE = {"1", "true", "yes", "on"}


class ConfigError(RuntimeError):
    """配置文件缺失、字段缺失或取值非法。"""


@dataclass(frozen=True)
class AudioConfig:
    """音频预处理约束（与 asr_api 的上传校验共用一套数值）。"""

    sample_rate: int
    max_seconds: int
    allowed_upload_formats: frozenset[str]
    allowed_upload_channels: frozenset[int]
    allowed_upload_rates: frozenset[int]
    enable_ffmpeg_fallback: bool


@dataclass(frozen=True)
class LanguageSpec:
    """一个语种的对外视图：内部 639-3 + 对外 639-1 + 各后端的提示名。"""

    code3: str
    code1: str
    name: str
    funasr_prompt: str
    whisper_name: str


@dataclass(frozen=True)
class LidConfig:
    checkpoint: Path
    wav2vec_checkpoint: Path
    data_dir: Path
    code_dir: Path
    device: str
    sample_rate: int
    window_seconds: float
    hop_seconds: float
    min_seconds: float
    confidence_threshold: float
    min_margin: float
    min_window_agreement: float
    fallback_language: str
    enabled: bool


@dataclass(frozen=True)
class FunASRModelSpec:
    """一个 FunASR 模型实例的加载参数。"""

    key: str
    display_name: str
    path: Path
    required_files: tuple[str, ...]
    languages: tuple[str, ...]

    def missing_files(self) -> list[str]:
        """返回缺失的必需文件（相对 path），用于加载前快速失败。"""
        return [name for name in self.required_files if not (self.path / name).is_file()]


@dataclass(frozen=True)
class AsrConfig:
    backend: str
    fallback_backend: str
    device: str
    funasr_source_dir: Path
    default_route: str
    models: dict[str, FunASRModelSpec]
    routes: dict[str, str]
    whisper_model_path: Path
    whisper_display_name: str

    def route_of(self, code3: str) -> FunASRModelSpec | None:
        """按语种找 FunASR 模型；没配路由则返回默认路由对应的模型。"""
        key = self.routes.get(code3) or self.default_route
        return self.models.get(key)


@dataclass(frozen=True)
class PipelineConfig:
    source: Path
    audio: AudioConfig
    lid: LidConfig
    asr: AsrConfig
    languages: dict[str, LanguageSpec] = field(default_factory=dict)

    # ---- 语言代码映射（集中在这里，避免散落各处） ----
    def language(self, code3: str) -> LanguageSpec | None:
        return self.languages.get(code3)

    def to_code1(self, code3: str) -> str:
        """内部 639-3 -> 对外 639-1 风格代码；未知语种原样返回。"""
        spec = self.languages.get(code3)
        return spec.code1 if spec else code3

    def to_code3(self, value: str) -> str | None:
        """把用户传入的 639-1 / 639-3 统一成 639-3；不认识返回 None。"""
        key = (value or "").strip().lower()
        if key in self.languages:
            return key
        for code3, spec in self.languages.items():
            if spec.code1.lower() == key:
                return code3
        return None

    @property
    def supported_languages(self) -> tuple[str, ...]:
        return tuple(self.languages)


def _set_dotted(data: dict[str, Any], dotted: str, value: str) -> None:
    """按 "a.b.c" 写值，并沿用原值类型做转换。"""
    keys = dotted.split(".")
    node: Any = data
    for key in keys[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            return
        node = child
    leaf = keys[-1]
    if leaf not in node:
        return
    current = node[leaf]
    try:
        if isinstance(current, bool):
            node[leaf] = value.strip().lower() in _TRUE
        elif isinstance(current, int):
            node[leaf] = int(float(value))
        elif isinstance(current, float):
            node[leaf] = float(value)
        else:
            node[leaf] = value
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"环境变量值非法：{dotted}={value!r}") from exc


def _resolve(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _require(data: dict[str, Any], dotted: str) -> Any:
    node: Any = data
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            raise ConfigError(f"配置缺少字段：{dotted}")
        node = node[key]
    return node


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """读取并校验配置。path 为空时取 ``LID_ASR_CONFIG`` 或默认路径。"""
    source = Path(path or os.getenv(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH).expanduser()
    if not source.is_file():
        raise ConfigError(f"找不到配置文件：{source}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件不是合法 JSON：{source}（{exc}）") from exc

    for dotted, env_name in _ENV_OVERRIDES.items():
        value = os.getenv(env_name)
        if value is not None and value.strip():
            _set_dotted(raw, dotted, value)

    languages = {
        code3: LanguageSpec(
            code3=code3,
            code1=str(item["code1"]),
            name=str(item["name"]),
            funasr_prompt=str(item.get("funasr_prompt") or item["name"]),
            whisper_name=str(item["whisper_name"]),
        )
        for code3, item in _require(raw, "languages").items()
    }

    lid_raw = _require(raw, "lid")
    fallback = str(lid_raw["fallback_language"])
    if fallback not in languages:
        raise ConfigError(f"兜底语种 {fallback!r} 不在 languages 表里")

    models = {
        key: FunASRModelSpec(
            key=key,
            display_name=str(item["display_name"]),
            path=_resolve(str(item["path"])),
            required_files=tuple(item.get("required_files", ())),
            languages=tuple(item.get("languages", ())),
        )
        for key, item in _require(raw, "asr.funasr.models").items()
    }
    routes = {str(k): str(v) for k, v in _require(raw, "asr.funasr.routes").items()}
    default_route = str(_require(raw, "asr.funasr.default_route"))
    for code3, key in routes.items():
        if code3 not in languages:
            raise ConfigError(f"routes 里的语种 {code3!r} 不在 languages 表里")
        if key not in models:
            raise ConfigError(f"routes.{code3} 指向不存在的模型 {key!r}")
    if default_route not in models:
        raise ConfigError(f"default_route {default_route!r} 不在 models 里")

    audio_raw = _require(raw, "audio")
    asr_raw = _require(raw, "asr")

    return PipelineConfig(
        source=source,
        audio=AudioConfig(
            sample_rate=int(audio_raw["sample_rate"]),
            max_seconds=int(audio_raw["max_seconds"]),
            allowed_upload_formats=frozenset(audio_raw["allowed_upload_formats"]),
            allowed_upload_channels=frozenset(int(v) for v in audio_raw["allowed_upload_channels"]),
            allowed_upload_rates=frozenset(int(v) for v in audio_raw["allowed_upload_rates"]),
            enable_ffmpeg_fallback=bool(audio_raw["enable_ffmpeg_fallback"]),
        ),
        lid=LidConfig(
            checkpoint=_resolve(str(lid_raw["checkpoint"])),
            wav2vec_checkpoint=_resolve(str(lid_raw["wav2vec_checkpoint"])),
            data_dir=_resolve(str(lid_raw["data_dir"])),
            code_dir=_resolve(str(lid_raw["code_dir"])),
            device=str(lid_raw["device"]),
            sample_rate=int(audio_raw["sample_rate"]),
            window_seconds=float(lid_raw["window_seconds"]),
            hop_seconds=float(lid_raw["hop_seconds"]),
            min_seconds=float(lid_raw["min_seconds"]),
            confidence_threshold=float(lid_raw["confidence_threshold"]),
            min_margin=float(lid_raw.get("min_margin", 0.15)),
            min_window_agreement=float(lid_raw["min_window_agreement"]),
            fallback_language=fallback,
            enabled=bool(lid_raw["enabled"]),
        ),
        asr=AsrConfig(
            backend=str(asr_raw["backend"]).strip().lower(),
            fallback_backend=str(asr_raw["fallback_backend"] or "").strip().lower(),
            device=str(asr_raw["device"]),
            funasr_source_dir=_resolve(str(_require(raw, "asr.funasr.source_dir"))),
            default_route=default_route,
            models=models,
            routes=routes,
            whisper_model_path=_resolve(str(_require(raw, "asr.whisper.model_path"))),
            whisper_display_name=str(_require(raw, "asr.whisper.display_name")),
        ),
        languages=languages,
    )


@lru_cache(maxsize=4)
def get_config(path: str | None = None) -> PipelineConfig:
    """进程内复用同一份配置（lru_cache 保证不重复读盘）。"""
    return load_config(path)
