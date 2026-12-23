"""人工编写的规则测试样例，不计入自采数据或微调评测集。"""

import unittest

from fastapi import HTTPException

from app.intent import Intent, classify_intent
from app.main import ChatRequest, detect_intent


class IntentTests(unittest.TestCase):
    def test_three_languages(self):
        examples = {
            Intent.TRACKING: ("在哪里查看物流进度？", "Where can I track my order?", "配送状況はどこで確認できますか？"),
            Intent.DAMAGE: (
                "收到损坏的商品怎么申请退款？",
                "How do I request a refund for a damaged item?",
                "届いた商品が破損しています。返金を申請するにはどうすればいいですか？",
            ),
            Intent.REFUND_REQUEST: ("如何申请退款？", "I want my money back.", "返金を申請したいです。"),
            Intent.REFUND_STATUS: ("退款什么时候到账？", "Where is my refund?", "返金はいつ反映されますか？"),
            Intent.RETURN: (
                "退货前需要确认什么？",
                "What should I check before returning an item?",
                "返品する前に何を確認すればいいですか？",
            ),
            Intent.RECALL: (
                "我刚才说我买了什么？",
                "What product did I just say was damaged? What evidence should I keep?",
                "先ほど何を買ったと言いましたか？",
            ),
            Intent.UNKNOWN: ("你们有优惠券吗？", "Is this available in blue?", "営業時間を教えてください。"),
        }
        for expected, questions in examples.items():
            for message in questions:
                with self.subTest(message=message):
                    result = classify_intent(message)
                    self.assertEqual(result.intent, expected)
                    self.assertEqual(result.source, "fallback" if expected == Intent.UNKNOWN else "current")

    def test_normalization_and_priority(self):
        self.assertEqual(classify_intent("  ＲＥＦＵＮＤ   STATUS？ ").intent, Intent.REFUND_STATUS)
        self.assertEqual(classify_intent("商品損壞了").intent, Intent.DAMAGE)
        self.assertEqual(classify_intent("坏了的商品要寄回吗？").intent, Intent.RETURN)
        self.assertEqual(classify_intent("耳机坏了，退款多久能到账？").intent, Intent.REFUND_STATUS)
        self.assertEqual(classify_intent("I need a soundtrack").intent, Intent.UNKNOWN)

    def test_added_languages(self):
        examples = {
            Intent.TRACKING: (
                "배송 현황은 어디에서 확인할 수 있나요?",
                "¿Dónde puedo ver el estado del envío?",
                "Où puis-je suivre ma commande ?",
                "Wo kann ich den Lieferstatus sehen?",
                "Где посмотреть статус доставки?",
            ),
            Intent.DAMAGE: (
                "상품이 파손되어 도착했어요. 환불하고 싶어요.",
                "El artículo llegó dañado. Quiero un reembolso.",
                "Mon article est arrivé endommagé.",
                "Der Artikel ist beschädigt angekommen.",
                "Товар пришёл повреждённым.",
            ),
            Intent.REFUND_REQUEST: (
                "환불은 어떻게 신청하나요?",
                "¿Cómo puedo solicitar un reembolso?",
                "Comment demander un remboursement ?",
                "Wie beantrage ich eine Erstattung?",
                "Как оформить возврат средств?",
            ),
            Intent.REFUND_STATUS: (
                "환불은 아직 안 들어왔어요.",
                "Aún no he recibido mi reembolso.",
                "Je n'ai toujours pas reçu mon remboursement.",
                "Ich habe meine Erstattung noch nicht erhalten.",
                "Я ещё не получил возврат средств.",
            ),
            Intent.RETURN: (
                "반품 전에 무엇을 확인해야 하나요?",
                "¿Qué debo comprobar antes de devolver un artículo?",
                "Que vérifier avant de renvoyer un article ?",
                "Was muss ich vor der Rücksendung prüfen?",
                "Что проверить перед возвратом товара?",
            ),
            Intent.RECALL: (
                "제가 아까 뭐라고 말했나요?",
                "¿Qué compré antes?",
                "Qu'est-ce que j'ai acheté tout à l'heure ?",
                "Was habe ich vorhin gesagt?",
                "Что я говорил раньше?",
            ),
            Intent.UNKNOWN: (
                "영업시간을 알려주세요.",
                "¿Tienen cupones de descuento?",
                "Avez-vous des bons de réduction ?",
                "Gibt es einen Rabattcode?",
                "Есть ли у вас промокод?",
            ),
        }
        for expected, questions in examples.items():
            for message in questions:
                with self.subTest(message=message):
                    result = classify_intent(message)
                    self.assertEqual(result.intent, expected)
                    self.assertEqual(result.source, "fallback" if expected == Intent.UNKNOWN else "current")

    def test_japanese_before_action_is_not_recall(self):
        for question in ("返品の前に何が必要ですか？", "不良品を返送する前に何を確認しますか？"):
            self.assertEqual(classify_intent(question).intent, Intent.RETURN)
        self.assertEqual(classify_intent("購入する前に何を確認すべきですか？").intent, Intent.UNKNOWN)
        for question in ("前に何を注文しましたか？", "さっき言った商品はどれですか？"):
            self.assertEqual(classify_intent(question).intent, Intent.RECALL)

    def test_refund_application_vs_progress(self):
        for question in (
            "快递没到怎么申请退款", "快递没到，怎么申请退款？", "When can I request a refund?",
            "I want a refund because I haven't received the package.",
            "荷物がまだ届きません。返金申請できますか？",
        ):
            with self.subTest(question=question):
                self.assertEqual(classify_intent(question).intent, Intent.REFUND_REQUEST)
        for question in (
            "退款還沒到帳。", "退款还没有收到", "我申请退款了，什么时候能到账？",
            "Where's my refund?", "I haven't received my refund yet.", "How do I track my refund?",
            "まだ返金されていません。",
        ):
            with self.subTest(question=question):
                self.assertEqual(classify_intent(question).intent, Intent.REFUND_STATUS)

    def test_only_short_follow_ups_inherit_context(self):
        previous = "I applied for a refund."
        for question in ("那要多久？", "How long will it take?", "どのくらいかかりますか？"):
            result = classify_intent(question, previous)
            self.assertEqual((result.intent, result.source), (Intent.REFUND_STATUS, "history"))
        self.assertEqual(classify_intent("那要多久？").intent, Intent.UNKNOWN)
        self.assertEqual(classify_intent("那要多久？", "你好").intent, Intent.UNKNOWN)
        self.assertEqual(classify_intent("营业时间？", previous).intent, Intent.UNKNOWN)
        self.assertEqual(classify_intent("配送状況は？", previous).intent, Intent.TRACKING)

    def test_endpoint_uses_only_latest_complete_user_turn(self):
        history = [
            {"role": "user", "content": "我想退款"},
            {"role": "assistant", "content": "请查看订单详情"},
            {"role": "user", "content": "如何查看物流？"},
            {"role": "assistant", "content": "Do you want a refund?"},
        ]
        for language in ("zh", "en", "ja"):
            request = ChatRequest(message="What next?", history=history, reply_language=language)
            result = detect_intent(request)
            self.assertEqual((result.intent, result.source), (Intent.TRACKING, "history"))
        for invalid in (history[:-1], [history[0], {"role": "assistant", "content": "长" * 4000}]):
            result = detect_intent(ChatRequest(message="What next?", history=invalid))
            self.assertEqual(result.intent, Intent.UNKNOWN)

    def test_blank_message(self):
        with self.assertRaises(HTTPException) as error:
            detect_intent(ChatRequest(message=" \t "))
        self.assertEqual(error.exception.status_code, 400)
