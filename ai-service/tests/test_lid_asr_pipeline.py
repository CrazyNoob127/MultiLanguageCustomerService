"""LID + 路由流水线的单元测试（不加载真实权重，跑得快）。

覆盖：
- 639-3 <-> 639-1 双码映射；
- 15 个语种都有路由；
- 低置信度 / 领先不足 / 窗间不一致 三种兜底；
- 人工指定语种时跳过 LID；
- FunASR 模型池的缓存命中与缺失文件报告。
"""

import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from app.asr_pool import FunASRModelPool
from app.config import get_config
from app.lid import LidResult
from app.pipeline import LidAsrPipeline, UnsupportedLanguageError


def speech(seconds=1.0, rate=16000):
    """合成一段非静音音频（白噪声），避免触发静音校验。"""
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(rate * seconds)) * 0.05).astype("float32")


def lid_result(language, confidence, runner_up=0.0, agreement=1.0):
    return LidResult(
        language=language,
        confidence=confidence,
        topk=((language, confidence), ("eng", runner_up)),
        num_windows=1,
        window_agreement=agreement,
        duration_sec=1.0,
    )


class LanguageMappingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = get_config()

    def test_dual_code_mapping(self):
        self.assertEqual(self.cfg.to_code1("cmn"), "zh")
        self.assertEqual(self.cfg.to_code1("jpn"), "ja")
        self.assertEqual(self.cfg.to_code1("yue"), "yue")     # 粤语没有 639-1
        self.assertEqual(self.cfg.to_code3("zh"), "cmn")
        self.assertEqual(self.cfg.to_code3("cmn"), "cmn")
        self.assertEqual(self.cfg.to_code3("JA"), "jpn")
        self.assertIsNone(self.cfg.to_code3("xx"))

    def test_routes_cover_every_language(self):
        for code3 in self.cfg.supported_languages:
            with self.subTest(code3=code3):
                spec = self.cfg.asr.route_of(code3)
                self.assertIsNotNone(spec)
                self.assertIn(code3, spec.languages)

    def test_unknown_language_has_default_route(self):
        self.assertIsNotNone(self.cfg.asr.route_of("xyz"))


class PipelineFallbackTests(unittest.TestCase):
    def setUp(self):
        self.pipe = LidAsrPipeline(get_config())
        self.cfg = self.pipe.cfg

    def _patch_asr(self, text="识别文本"):
        return mock.patch.object(
            self.pipe, "_run_asr",
            return_value=(text, "fake-model", "funasr", 1.0, 0.0, None),
        )

    def _patch_lid(self, result):
        stub = mock.Mock()
        stub.recognize_samples.return_value = result
        self.pipe._lid = stub
        return stub

    def test_confident_result_keeps_language(self):
        self._patch_lid(lid_result("eng", 0.99, runner_up=0.005))
        with self._patch_asr():
            result = self.pipe.transcribe_samples(speech(), 16000)
        self.assertEqual(result.language, "eng")
        self.assertEqual(result.language_code, "en")
        self.assertEqual(result.confidence, 0.99)
        self.assertFalse(result.fallback_applied)
        self.assertEqual(result.lid_topk[0][0], "eng")

    def test_low_confidence_falls_back_with_warning(self):
        self._patch_lid(lid_result("jpn", 0.40, runner_up=0.30))
        with self._patch_asr(), self.assertLogs("app.pipeline.lid_asr", "WARNING") as logs:
            result = self.pipe.transcribe_samples(speech(), 16000)
        self.assertTrue(result.fallback_applied)
        self.assertEqual(result.language, self.cfg.lid.fallback_language)
        self.assertEqual(result.language_code, "zh")
        self.assertIn("置信度", result.fallback_reason or "")
        self.assertIn("回退到兜底语种", "\n".join(logs.output))

    def test_small_margin_falls_back(self):
        self._patch_lid(lid_result("kor", 0.70, runner_up=0.65))
        with self._patch_asr(), self.assertLogs("app.pipeline.lid_asr", "WARNING"):
            result = self.pipe.transcribe_samples(speech(), 16000)
        self.assertTrue(result.fallback_applied)
        self.assertIn("领先", result.fallback_reason or "")

    def test_window_disagreement_falls_back(self):
        self._patch_lid(lid_result("tha", 0.85, runner_up=0.01, agreement=0.2))
        with self._patch_asr(), self.assertLogs("app.pipeline.lid_asr", "WARNING"):
            result = self.pipe.transcribe_samples(speech(), 16000)
        self.assertTrue(result.fallback_applied)
        self.assertIn("一致率", result.fallback_reason or "")

    def test_manual_language_skips_lid(self):
        stub = self._patch_lid(lid_result("eng", 0.99))
        with self._patch_asr():
            result = self.pipe.transcribe_samples(speech(), 16000, language="ja")
        stub.recognize_samples.assert_not_called()
        self.assertEqual(result.language, "jpn")
        self.assertIsNone(result.confidence)
        self.assertFalse(result.fallback_applied)

    def test_unknown_manual_language_raises(self):
        with self.assertRaises(UnsupportedLanguageError):
            self.pipe.transcribe_samples(speech(), 16000, language="xx")

    def test_silent_audio_rejected_before_lid(self):
        with self.assertRaises(Exception):
            self.pipe.transcribe_samples(np.zeros(16000, dtype="float32"), 16000)


class FunASRPoolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = get_config()

    def test_missing_files_reported_not_raised(self):
        spec = self.cfg.asr.models[self.cfg.asr.default_route]
        broken = replace(spec, path=spec.path / "__not_exists__")
        pool = FunASRModelPool(self.cfg.asr)
        ok, reason = pool.availability(broken)
        self.assertFalse(ok)
        self.assertIn("缺少文件", reason)

    def test_model_instance_is_reused(self):
        spec = self.cfg.asr.models[self.cfg.asr.default_route]
        pool = FunASRModelPool(self.cfg.asr)
        fake = object()
        key = (str(spec.path), pool._resolve_device())
        FunASRModelPool._pool[key] = fake
        try:
            model, _device, load_ms = pool.get(spec)
        finally:
            FunASRModelPool._pool.pop(key, None)
        self.assertIs(model, fake)
        self.assertEqual(load_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
