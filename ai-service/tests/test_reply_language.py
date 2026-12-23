import unittest

from pydantic import ValidationError

from app.knowledge import LANGUAGES
from app.main import ChatRequest, JAPANESE_GUIDANCE, REPLY_GUIDANCE, chat_payload


class ReplyLanguageTests(unittest.TestCase):
    def test_language_does_not_rewrite_question_or_history(self):
        history = [
            {"role": "user", "content": "我买的是耳机。"},
            {"role": "assistant", "content": "What happened to the headphones?"},
        ]
        for language in LANGUAGES:
            for stream in (False, True):
                with self.subTest(language=language, stream=stream):
                    question = "Where is my order?" if language == "ja" else "配送状況を確認できますか？"
                    request = ChatRequest(message=question, history=history, reply_language=language)
                    payload = chat_payload(request, stream=stream)
                    prompt = payload["messages"][0]["content"]
                    self.assertIn(REPLY_GUIDANCE[language], prompt)
                    self.assertEqual(language == "ja", JAPANESE_GUIDANCE in prompt)
                    self.assertEqual(payload["messages"][1:-2], history)
                    self.assertEqual(payload["messages"][-2], {"role": "user", "content": question})
                    self.assertEqual(payload["messages"][-1],
                                     {"role": "user", "content": REPLY_GUIDANCE[language]})
                    self.assertEqual(request.message, question)
                    self.assertEqual([m.model_dump() for m in request.history], history)
                    self.assertEqual(payload["stream"], stream)

    def test_legacy_keeps_original_last_message(self):
        for question in ("我该怎样申请退款？", "How do I return an item?", "返品できますか？"):
            payload = chat_payload(ChatRequest(message=question), stream=False)
            self.assertEqual(payload["messages"][1:], [{"role": "user", "content": question}])

    def test_legacy_and_invalid_language(self):
        request = ChatRequest(message="返品できますか？")
        prompt = chat_payload(request, stream=True)["messages"][0]["content"]
        self.assertIn(JAPANESE_GUIDANCE, prompt)
        with self.assertRaises(ValidationError):
            ChatRequest(message="Hello", reply_language="xx")
