"""人工编写的多语检索回归用例，不作为自采语料。"""

import unittest

from fastapi import HTTPException

from app.main import ChatRequest, search_knowledge


class KnowledgeTests(unittest.TestCase):
    def test_language_changes_text_not_article(self):
        cases = [
            ("Where is my order?", "shipping.tracking", ("物流", "tracking", "配送状況")),
            ("届いた商品が破損しました。", "service.damage", ("照片", "photos", "写真")),
            ("我想申请退款", "refund.request", ("原因", "reason", "理由")),
            ("退款多久到账？", "refund.status", ("到账", "payment", "入金")),
            ("Do I need to return it?", "service.return", ("退货地址", "address", "返送先")),
        ]
        for message, article_id, terms in cases:
            for code, term in zip(("zh", "en", "ja"), terms):
                with self.subTest(message=message, code=code):
                    result = search_knowledge(ChatRequest(message=message, reply_language=code))
                    self.assertEqual(result.classification.source, "current")
                    self.assertIsNotNone(result.article)
                    self.assertEqual(result.article.id, article_id)
                    self.assertEqual(result.article.source, "project_demo")
                    self.assertEqual(result.article.language, code)
                    self.assertIn(term, result.article.text)

    def test_added_languages_return_their_own_article(self):
        cases = [
            ("배송 현황은 어디에서 확인할 수 있나요?", "ko", "배송 현황"),
            ("¿Dónde puedo ver el estado del envío?", "es", "seguimiento"),
            ("Où puis-je suivre ma commande ?", "fr", "suivi"),
            ("Wo kann ich den Lieferstatus sehen?", "de", "Sendungsverfolgung"),
            ("Где посмотреть статус доставки?", "ru", "статус доставки"),
        ]
        for message, code, term in cases:
            with self.subTest(code=code):
                result = search_knowledge(ChatRequest(message=message, reply_language=code))
                self.assertEqual(result.article.id, "shipping.tracking")
                self.assertEqual(result.article.language, code)
                self.assertIn(term, result.article.text)

    def test_history_follow_up_then_topic_change(self):
        history = [
            {"role": "user", "content": "我想申请退款"},
            {"role": "assistant", "content": "请在订单详情提交申请。"},
        ]
        follow = search_knowledge(ChatRequest(
            message="How long will it take?", history=history, reply_language="ja",
        ))
        self.assertEqual(follow.classification.source, "history")
        self.assertEqual(follow.article.id, "refund.status")
        self.assertIn("入金", follow.article.text)
        new = search_knowledge(ChatRequest(message="配送状況は？", history=history))
        self.assertEqual(new.article.id, "shipping.tracking")
        self.assertEqual(new.article.language, "zh")
        self.assertNotIn("退款", new.article.text)

    def test_recall_and_unknown_have_no_business_article(self):
        for message, intent in (("我刚才买了什么？", "history_recall"), ("有优惠券吗？", "unknown")):
            result = search_knowledge(ChatRequest(message=message))
            self.assertEqual(result.classification.intent, intent)
            self.assertIsNone(result.article)

    def test_blank_message(self):
        with self.assertRaises(HTTPException) as error:
            search_knowledge(ChatRequest(message="  "))
        self.assertEqual(error.exception.status_code, 400)
