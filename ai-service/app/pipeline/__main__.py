"""命令行入口：``python -m app.pipeline <音频> [选项]``。

示例（在 ai-service 目录下）：
    python -m app.pipeline ..\\docs\\demo-audio\\zh-tracking.wav
    python -m app.pipeline ..\\docs\\demo-audio\\en-damage.wav --verbose
    python -m app.pipeline a.wav b.mp3 --language en --json-only
    python -m app.pipeline --config ..\\ai-service\\configs\\lid_asr.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ..config import PROJECT_ROOT, ConfigError, load_config
from .lid_asr import LidAsrPipeline, PipelineError, UnsupportedLanguageError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.pipeline",
        description="音频 -> LID 语种识别 -> FunASR 模型路由 -> 识别文本",
    )
    parser.add_argument("files", nargs="*", type=Path, help="音频文件（wav/mp3/m4a/flac…）")
    parser.add_argument(
        "--language", default="auto",
        help="auto（先做 LID）或指定语种，支持 zh/cmn、en/eng 等 639-1 与 639-3 写法",
    )
    parser.add_argument("--config", default=None, help="配置文件路径，默认 ai-service/configs/lid_asr.json")
    parser.add_argument("--json-only", action="store_true", help="只输出 JSON，不带人类可读摘要")
    parser.add_argument("--verbose", action="store_true", help="打开 DEBUG 日志（含 fairseq 提示）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        # fairseq 的 INFO 噪音很大，非 verbose 时压掉
        logging.getLogger("root").setLevel(logging.WARNING)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    files = args.files or [
        PROJECT_ROOT / "docs" / "demo-audio" / "zh-tracking.wav",
        PROJECT_ROOT / "docs" / "demo-audio" / "en-damage.wav",
    ]
    missing = [str(path) for path in files if not Path(path).is_file()]
    if missing:
        print(f"找不到音频文件：{', '.join(missing)}", file=sys.stderr)
        return 2

    pipeline = LidAsrPipeline(config)
    report: dict[str, object] = {
        "config": str(config.source),
        "asr_backend": config.asr.backend,
        "fallback_language": config.lid.fallback_language,
        "confidence_threshold": config.lid.confidence_threshold,
        "results": [],
        "errors": [],
    }

    failed = 0
    for path in files:
        try:
            result = pipeline.transcribe(Path(path), language=args.language)
        except (PipelineError, UnsupportedLanguageError) as exc:
            failed += 1
            report["errors"].append({"file": Path(path).name, "error": str(exc)})
            print(f"[失败] {Path(path).name}: {exc}", file=sys.stderr)
            continue

        row = {"file": Path(path).name, **result.as_dict()}
        report["results"].append(row)
        if not args.json_only:
            print(
                f"{row['file']:24s} -> {row['language']}({row['language_code']}) "
                f"conf={row['confidence']} model={row['asr_model']} "
                f"LID={row['lid_ms']}ms ASR={row['asr_ms']}ms 总计={row['total_ms']}ms"
            )
            if row["fallback_applied"]:
                print(f"  [兜底] {row['fallback_reason']}")
            print(f"  文本：{row['text']}")

    if args.json_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif report["errors"]:
        print(json.dumps(report["errors"], ensure_ascii=False, indent=2), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
