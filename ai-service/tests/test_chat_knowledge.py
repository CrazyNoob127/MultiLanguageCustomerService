"""检查聊天请求是否仅向模型提供本轮匹配的业务指引。"""

import unittest
from typing import get_args

from app.intent import Intent
from app.knowledge import ARTICLES, LANGUAGES, Language
from app.main import ChatRequest, chat_payload

# 界面可选的 15 个语种；没有词条字段的语种，指引正文回退英文字段。
LID_LANGUAGES = get_args(Language)


class ChatKnowledgeTests(unittest.TestCase):
    def assert_guidance(self, request, intent, language):
        expected = getattr(ARTICLES[intent], language) if intent else None
        for stream in (False, True):
            with self.subTest(stream=stream, question=request.message, language=language):
                payload = chat_payload(request, stream=stream)
                messages = payload["messages"]
                self.assertEqual(payload["stream"], stream)
                self.assertEqual(messages[0]["role"], "system")
                prompt = messages[0]["content"]
                matches = [
                    text
                    for article in ARTICLES.values()
                    for code in LANGUAGES
                    for text in (getattr(article, code),)
                    for _ in range(prompt.count(text))
                ]
                self.assertEqual(matches, [expected] if expected else [])
                self.assertNotIn(request.message, prompt)
                if expected:
                    self.assertTrue(all(expected not in m["content"] for m in messages[1:]))

    def test_selected_language_and_topic(self):
        cases = [
            ("荷物の配送状況を確認したいです。", Intent.TRACKING),
            ("My headphones arrived damaged.", Intent.DAMAGE),
            ("我该如何申请退款？", Intent.REFUND_REQUEST),
            ("When will I get my refund?", Intent.REFUND_STATUS),
            ("返品する前に何を確認すればいいですか？", Intent.RETURN),
        ]
        for question, intent in cases:
            for language in ("zh", "en", "ja"):
                self.assert_guidance(ChatRequest(message=question, reply_language=language), intent, language)

    def test_every_language_uses_its_own_guidance(self):
        question = "배송 현황은 어디에서 확인할 수 있나요?"
        for language in LID_LANGUAGES:
            field = language if language in LANGUAGES else "en"
            self.assert_guidance(ChatRequest(message=question, reply_language=language),
                                 Intent.TRACKING, field)

    def test_follow_up_and_new_topic(self):
        history = [
            {"role": "user", "content": "我已申请退款。"},
            {"role": "assistant", "content": "Please review your application."},
        ]
        for question, intent in [
            ("How long will it take?", Intent.REFUND_STATUS),
            ("现在我想查物流。", Intent.TRACKING),
            ("我刚才说了什么？", None),
            ("可以更改地址吗？", None),
        ]:
            request = ChatRequest(message=question, history=history, reply_language="ja")
            self.assert_guidance(request, intent, "ja")
            self.assertEqual(chat_payload(request, stream=True)["messages"][1:-2], history)

    def test_legacy_guidance_language(self):
        for question, language in [
            ("我想查订单物流。", "zh"),
            ("Where is my order?", "en"),
            ("荷物はいつ届きますか？", "ja"),
        ]:
            self.assert_guidance(ChatRequest(message=question), Intent.TRACKING, language)

    def test_no_inheritance_from_discarded_history(self):
        request = ChatRequest(
            message="那要多久？", reply_language="zh",
            history=[{"role": "user", "content": "我申请了退款。"},
                     {"role": "assistant", "content": "长" * 4000}],
        )
        self.assert_guidance(request, None, "zh")
