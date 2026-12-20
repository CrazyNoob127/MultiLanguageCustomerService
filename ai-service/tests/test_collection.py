"""临时生成的合成声音只用于格式检查，不写入采集目录。"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.collection import FIELDS, inspect_manifest


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "audio").mkdir()

    def row(self, language, origin="recorded", frequency=220):
        path = ""
        if origin == "recorded":
            path = f"audio/{language}.wav"
            signal = np.sin(np.arange(16000) * (2 * np.pi * frequency / 16000))
            sf.write(self.root / path, signal, 16000)
        return [language, "1", language, "tracking", origin, "fixture", "test-only", "yes",
                path, "private-question", "private-answer"]

    def inspect(self, *rows):
        manifest = self.root / "test.csv"
        with manifest.open("w", newline="", encoding="utf-8-sig") as handle:
            csv.writer(handle).writerows([FIELDS, *rows])
        return inspect_manifest(manifest)

    def test_template_and_empty_manifest(self):
        template = Path(__file__).resolve().parents[2] / "collection" / "manifest.template.csv"
        result = inspect_manifest(template)
        self.assertFalse(result["checks_passed"])
        self.assertEqual(result["valid_turns"], 0)

    def test_recordings_and_follow_up(self):
        rows = [self.row(lang, frequency=f) for lang, f in zip(("zh", "en", "ja"), (220, 330, 440))]
        follow = self.row("zh", "authored")
        follow[1] = "2"
        result = self.inspect(*rows, follow)
        self.assertTrue(result["checks_passed"])
        self.assertEqual((result["valid_turns"], result["conversations"]), (4, 3))
        self.assertEqual(result["recorded_audio"], {"zh": 1, "en": 1, "ja": 1})

    def test_duplicates_and_other_sources(self):
        result = self.inspect(self.row("zh"), self.row("en"), self.row("ja", "augmented"))
        self.assertFalse(result["checks_passed"])
        self.assertEqual(result["missing_recorded_languages"], ["en", "ja"])
        self.assertEqual(result["origins"], {"recorded": 1, "augmented": 1})
        self.assertEqual(result["errors"][0]["line"], 3)

    def test_reject_invalid_rows_without_echoing_content(self):
        for index, value in [(1, "2"), (2, "xx"), (3, "wrong"), (6, ""), (7, "no"),
                             (8, "../private.wav"), (8, ""), (8, "audio/missing.wav")]:
            with self.subTest(index=index):
                row = self.row("zh")
                row[index] = value
                result = self.inspect(row)
                self.assertEqual(result["valid_turns"], 0)
                self.assertTrue(result["errors"])
                self.assertNotIn("private", json.dumps(result))
