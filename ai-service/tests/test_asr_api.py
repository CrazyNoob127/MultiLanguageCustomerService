import io
import unittest
import wave
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import asr_api
from app.main import app


def wav(seconds=1, silent=False):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        sample = 0 if silent else 1024
        audio.writeframes(sample.to_bytes(2, "little") * 2 * 16000 * seconds)
    return buffer.getvalue()


class AsrApiTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(app))
        self.enterContext(patch.object(asr_api, "_recognizer", None))
        self.factory = self.enterContext(patch.object(asr_api, "LocalASR"))
        recognizer = self.factory.return_value
        recognizer.device = "cpu"
        recognizer.transcribe_samples.side_effect = lambda samples, rate, language: {
            "text": "测试", "language_hint": language,
            "audio_seconds": len(samples) / rate, "transcribe_ms": 1.2,
        }

    def upload(self, data, **fields):
        return self.client.post(
            "/ai/asr/transcribe",
            files={"file": ("voice.wav", data, "audio/wav")}, data=fields,
        )

    def test_reuses_model_and_resets_language_hint(self):
        first = self.upload(wav(), language="ja")
        second = self.upload(wav())
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["language_hint"], "ja")
        self.assertEqual(second.json()["language_hint"], "auto")
        self.assertEqual(second.json()["load_ms"], 0)
        self.assertEqual(second.json()["audio_seconds"], 1)
        self.factory.assert_called_once_with()

    def test_rejects_bad_input_before_loading(self):
        for data, status in [
            (b"", 400), (b"not wav", 422), (wav(silent=True), 422),
            (wav(seconds=31), 422), (bytes(asr_api.MAX_BYTES + 1), 413),
        ]:
            with self.subTest(size=len(data)):
                self.assertEqual(self.upload(data).status_code, status)
        self.assertEqual(self.upload(wav(), language="xx").status_code, 422)
        self.factory.assert_not_called()

    def test_retries_after_load_failure(self):
        self.factory.side_effect = [RuntimeError("private data"), self.factory.return_value]
        with self.assertLogs(asr_api.logger, level="ERROR"):
            response = self.upload(wav())
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private data", response.text)
        self.assertEqual(self.upload(wav()).status_code, 200)
