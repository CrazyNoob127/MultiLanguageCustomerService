import unittest
from typing import get_args

from pydantic import ValidationError

from app.knowledge import Language
from app.main import (
    ChatRequest,
    ENGLISH_GUIDANCE,
    JAPANESE_GUIDANCE,
    chat_payload,
    reply_guidance,
)

# 界面可选的 15 个语种，与 LID 的语种类别一一对应。
LID_LANGUAGES = get_args(Language)


class ReplyLanguageTests(unittest.TestCase):
    def test_language_does_not_rewrite_question_or_history(self):
        history = [
            {"role": "user", "content": "我买的是耳机。"},
            {"role": "assistant", "content": "What happened to the headphones?"},
        ]
        for language in LID_LANGUAGES:
            for stream in (False, True):
                with self.subTest(language=language, stream=stream):
                    question = "Where is my order?" if language == "ja" else "配送状況を確認できますか？"
                    request = ChatRequest(message=question, history=history, reply_language=language)
                    payload = chat_payload(request, stream=stream)
                    prompt = payload["messages"][0]["content"]
                    instruction = reply_guidance(language)
                    self.assertIn(instruction, prompt)
                    self.assertEqual(language == "ja", JAPANESE_GUIDANCE in prompt)
                    self.assertEqual(payload["messages"][1:-2], history)
                    self.assertEqual(payload["messages"][-2], {"role": "user", "content": question})
                    self.assertEqual(payload["messages"][-1], {"role": "user", "content": instruction})
                    self.assertEqual(request.message, question)
                    self.assertEqual([m.model_dump() for m in request.history], history)
                    self.assertEqual(payload["stream"], stream)

    def test_legacy_keeps_original_last_message(self):
        for question in ("我该怎样申请退款？", "How do I return an item?", "返品できますか？"):
            payload = chat_payload(ChatRequest(message=question), stream=False)
            self.assertEqual(payload["messages"][1:], [{"role": "user", "content": question}])

    def test_new_lid_language_falls_back_to_english_guidance(self):
        """界面清单已覆盖 LID 的 15 个语种，未翻译模板的语种回退英文，且不抛 KeyError。"""
        for language in ("yue", "vi", "id", "th", "ms", "tl", "ar", "hi", "pt", "nl", "pl"):
            with self.subTest(language=language):
                request = ChatRequest(message="How do I track my order?", reply_language=language)
                payload = chat_payload(request, stream=False)
                prompt = payload["messages"][0]["content"]
                self.assertIn(ENGLISH_GUIDANCE, prompt)
                self.assertEqual(payload["messages"][-1],
                                 {"role": "user", "content": reply_guidance("en")})

    def test_legacy_and_invalid_language(self):
        request = ChatRequest(message="返品できますか？")
        prompt = chat_payload(request, stream=True)["messages"][0]["content"]
        self.assertIn(JAPANESE_GUIDANCE, prompt)
        # 已移出 LID 清单的语种不再作为回复语言接受。
        for retired in ("es", "fr", "de", "ru"):
            with self.subTest(retired=retired), self.assertRaises(ValidationError):
                ChatRequest(message="Hello", reply_language=retired)
        with self.assertRaises(ValidationError):
            ChatRequest(message="Hello", reply_language="xx")
