"""检查本地采集清单。输出汇总和行号，不打印用户文本、路径或授权内容。"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .asr import AudioError, read_audio
from .intent import Intent


FIELDS = (
    "conversation_id", "turn", "language", "intent", "origin", "source_ref",
    "permission_ref", "redacted", "audio_path", "question", "reference_answer",
)
LANGUAGES = ("zh", "en", "ja")
ORIGINS = ("recorded", "authored", "public", "augmented")
INTENTS = {intent.value for intent in Intent}


def audio_digest(root: Path, relative: str) -> bytes:
    """只读取登记表下 audio 目录内的文件，复用上传接口的解码规则。"""
    base = root / "audio"
    path = (root / relative).resolve()
    if Path(relative).anchor or not path.is_relative_to(base):
        raise ValueError("音频必须位于登记表旁的 audio 目录内")
    if not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("音频不存在或超过 10 MiB")
    with path.open("rb") as handle:
        samples, rate = read_audio(handle, upload=True)
    digest = hashlib.sha256(rate.to_bytes(4, "big"))
    digest.update(samples.tobytes())
    return digest.digest()


def inspect_manifest(manifest: Path) -> dict:
    manifest = manifest.resolve()
    errors = []
    turns = Counter()
    languages = Counter()
    origins = Counter()
    intents = Counter()
    recorded = Counter()
    seen_audio = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("表头与登记表模板不一致")
        for raw in reader:
            row = {k: (raw.get(k) or "").strip() for k in FIELDS}
            cid, lang, origin = row["conversation_id"], row["language"], row["origin"]
            problems = []
            if None in raw or any(raw.get(k) is None for k in FIELDS):
                problems.append("列数不符")
            if any(not row[k] for k in FIELDS if k != "audio_path"):
                problems.append("必填字段为空")
            if row["turn"] != str(turns[cid] + 1):
                problems.append("会话轮次应从 1 开始连续递增")
            if lang not in LANGUAGES or origin not in ORIGINS or row["intent"] not in INTENTS:
                problems.append("语种、来源或意图代码无效")
            if row["redacted"].lower() != "yes":
                problems.append("尚未确认脱敏")
            if origin == "recorded" and not row["audio_path"]:
                problems.append("原始录音缺少音频路径")
            digest = None
            if not problems and row["audio_path"]:
                try:
                    digest = audio_digest(manifest.parent, row["audio_path"])
                    if digest in seen_audio:
                        problems.append("音频内容重复")
                except (OSError, AudioError, ValueError, RuntimeError):
                    problems.append("音频路径或文件无效，检查目录、格式、大小和时长")
            if problems:
                errors.append({"line": reader.line_num, "problems": problems})
                continue
            if digest is not None:
                seen_audio.add(digest)
            turns[cid] += 1
            languages[lang] += 1
            origins[origin] += 1
            intents[row["intent"]] += 1
            if origin == "recorded":
                recorded[lang] += 1

    missing = [lang for lang in LANGUAGES if not recorded[lang]]
    return {
        "valid_turns": sum(turns.values()), "conversations": len(turns),
        "languages": dict(languages), "origins": dict(origins), "intents": dict(intents),
        "recorded_audio": dict(recorded), "missing_recorded_languages": missing,
        "errors": errors, "checks_passed": not errors and not missing,
    }


def main():
    parser = argparse.ArgumentParser(description="本地采集清单检查")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_manifest(args.manifest)
    except (OSError, ValueError, csv.Error):
        parser.error("无法读取登记表，请检查路径、UTF-8 编码、列名和 CSV 格式")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
