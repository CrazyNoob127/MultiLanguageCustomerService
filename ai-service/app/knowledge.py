"""电商客服演示指引，按意图精确检索。语种口径与 LID 的 15 个语种类别一致。"""

from typing import Literal

from pydantic import BaseModel

from .intent import Intent, IntentResult


# 界面可选与可回复的语种：LID 的 15 类，按 ISO 639-3 → 常用两位代码登记。
Language = Literal[
    "zh", "en", "yue", "ja", "ko", "vi", "id", "th", "ms", "tl",
    "ar", "hi", "pt", "nl", "pl",
]

# 词条字段仍按 8 个语种维护（zh/en/ja/ko/es/fr/de/ru），其余语种检索时回退英文字段。
LANGUAGES: tuple[str, ...] = ("zh", "en", "ja", "ko", "es", "fr", "de", "ru")
ARTICLE_FALLBACK = "en"


class Article(BaseModel, frozen=True):
    id: str
    zh: str
    en: str
    ja: str
    ko: str
    es: str
    fr: str
    de: str
    ru: str


class KnowledgeMatch(BaseModel):
    id: str
    language: Language
    text: str
    source: Literal["project_demo"] = "project_demo"


class RetrievalResult(BaseModel):
    classification: IntentResult
    article: KnowledgeMatch | None


ARTICLES = {
    Intent.TRACKING: Article(
        id="shipping.tracking",
        zh="在订单列表中选择对应订单，打开订单详情，查看物流进度。若页面没有物流信息，可联系平台客服核实。",
        en="Open your order list, select the order and check tracking in the order details. If tracking is missing, contact platform support.",
        ja="注文履歴から該当する注文を選び、注文詳細で配送状況をご確認ください。配送情報が表示されない場合は、サポートにお問い合わせください。",
        ko="주문 목록에서 해당 주문을 선택하고 주문 상세에서 배송 현황을 확인하세요. 배송 정보가 표시되지 않으면 플랫폼 고객센터에 문의하세요.",
        es="Abre tu lista de pedidos, selecciona el pedido y consulta el seguimiento en los detalles. Si no aparece, contacta con el soporte de la plataforma.",
        fr="Ouvrez la liste de vos commandes, sélectionnez la commande et consultez le suivi dans les détails. Si le suivi manque, contactez le support de la plateforme.",
        de="Öffnen Sie Ihre Bestellliste, wählen Sie die Bestellung und prüfen Sie die Sendungsverfolgung in den Details. Fehlt sie, kontaktieren Sie den Plattform-Support.",
        ru="Откройте список заказов, выберите нужный заказ и посмотрите статус доставки в деталях заказа. Если данных нет, обратитесь в поддержку платформы.",
    ),
    Intent.DAMAGE: Article(
        id="service.damage",
        zh="保留商品损坏部位的照片，在订单详情中申请售后或退款。若找不到申请入口，可联系平台客服。",
        en="Keep photos of the damaged parts. Request after-sales support or a refund from the order details. If the option is missing, contact platform support.",
        ja="商品の破損箇所の写真を残し、注文詳細からアフターサービスまたは返金を申請してください。申請項目がない場合は、サポートにお問い合わせください。",
        ko="파손된 부분의 사진을 남기고 주문 상세에서 A/S 또는 환불을 신청하세요. 신청 항목이 없으면 플랫폼 고객센터에 문의하세요.",
        es="Conserva fotos de las partes dañadas y solicita posventa o reembolso desde los detalles del pedido. Si la opción no aparece, contacta con el soporte.",
        fr="Conservez des photos des parties endommagées et demandez un service après-vente ou un remboursement depuis les détails de la commande. Si l'option manque, contactez le support.",
        de="Bewahren Sie Fotos der beschädigten Stellen auf und beantragen Sie im Bestelldetail Service oder Erstattung. Fehlt die Option, kontaktieren Sie den Support.",
        ru="Сохраните фотографии повреждённых частей и запросите обслуживание или возврат средств в деталях заказа. Если опции нет, обратитесь в поддержку платформы.",
    ),
    Intent.REFUND_REQUEST: Article(
        id="refund.request",
        zh="打开对应订单详情，选择退款申请，按页面提示说明原因并提交。若找不到申请入口，可联系平台客服。",
        en="Open the order details, select the refund option, enter the reason and submit the request. If the option is missing, contact platform support.",
        ja="注文詳細で返金申請を選び、画面の案内に従って理由を記入し、申請を送信してください。申請項目がない場合は、サポートにお問い合わせください。",
        ko="해당 주문 상세를 열고 환불 신청을 선택한 뒤 안내에 따라 사유를 입력하고 제출하세요. 신청 항목이 없으면 플랫폼 고객센터에 문의하세요.",
        es="Abre los detalles del pedido, elige la opción de reembolso, indica el motivo y envía la solicitud. Si la opción no aparece, contacta con el soporte.",
        fr="Ouvrez les détails de la commande, choisissez le remboursement, indiquez le motif et envoyez la demande. Si l'option manque, contactez le support.",
        de="Öffnen Sie die Bestelldetails, wählen Sie die Erstattung, geben Sie den Grund an und senden Sie den Antrag. Fehlt die Option, kontaktieren Sie den Support.",
        ru="Откройте детали заказа, выберите возврат средств, укажите причину и отправьте заявку. Если опции нет, обратитесь в поддержку платформы.",
    ),
    Intent.REFUND_STATUS: Article(
        id="refund.status",
        zh="在订单详情中查看退款进度，并留意支付渠道的到账通知。实际到账时间取决于平台审核和支付渠道的处理进度，无法保证具体日期。",
        en="Check the refund status in your order details and look for a notification from your payment provider. Timing depends on the review and payment processing. No specific date is guaranteed.",
        ja="注文詳細の返金状況と決済サービスからの入金通知をご確認ください。返金時期は審査や決済処理の進み具合によるため、具体的な日付は確約できません。",
        ko="주문 상세에서 환불 진행 상황을 확인하고 결제 수단의 입금 알림을 확인하세요. 실제 입금 시점은 심사와 결제 처리 진행에 따라 달라 정확한 날짜를 보장할 수 없습니다.",
        es="Consulta el estado del reembolso en los detalles del pedido y la notificación de tu proveedor de pago. El plazo depende de la revisión y del procesamiento; no se garantiza una fecha exacta.",
        fr="Consultez l'état du remboursement dans les détails de la commande et la notification de votre moyen de paiement. Le délai dépend de la vérification et du traitement du paiement ; aucune date précise n'est garantie.",
        de="Prüfen Sie den Erstattungsstatus in den Bestelldetails und die Mitteilung Ihres Zahlungsanbieters. Der Zeitpunkt hängt von Prüfung und Zahlungsabwicklung ab; ein genaues Datum ist nicht garantiert.",
        ru="Проверьте статус возврата в деталях заказа и уведомление от платёжного сервиса. Срок зависит от проверки и обработки платежа, точная дата не гарантируется.",
    ),
    Intent.RETURN: Article(
        id="service.return",
        zh="是否需要寄回商品取决于售后审核结果。寄出前请先核对订单中的退货指引、退货地址和寄送要求。",
        en="Whether you need to send the item back depends on the review outcome. Check the return instructions, address and shipping requirements in the order before sending it.",
        ja="商品の返送が必要かどうかは審査結果によります。発送前に注文詳細の返品手順、返送先、発送条件をご確認ください。",
        ko="상품 반송 여부는 심사 결과에 따라 달라집니다. 발송 전에 주문의 반품 안내, 반송 주소, 발송 조건을 확인하세요.",
        es="Devolver el artículo depende del resultado de la revisión. Antes de enviarlo, comprueba las instrucciones de devolución, la dirección y las condiciones del pedido.",
        fr="Le renvoi de l'article dépend du résultat de la vérification. Avant l'envoi, vérifiez les instructions de retour, l'adresse et les conditions dans la commande.",
        de="Ob Sie den Artikel zurücksenden müssen, hängt vom Ergebnis der Prüfung ab. Prüfen Sie vor dem Versand die Rückgabehinweise, die Adresse und die Versandbedingungen in der Bestellung.",
        ru="Необходимость отправки товара обратно зависит от результата проверки. Перед отправкой проверьте инструкцию по возврату, адрес и условия в деталях заказа.",
    ),
}


def retrieve(classification: IntentResult, language: Language) -> RetrievalResult:
    """历史回忆由会话记录处理，未知问题不附加无关业务指引。

    15 个可选语种中有 11 个（yue、vi、id、th、ms、tl、ar、hi、pt、nl、pl）没有词条字段，
    其指引正文统一回退英文字段，并在结果中如实返回实际使用的字段语种。
    """
    article = ARTICLES.get(classification.intent)
    match = None
    if article is not None:
        text_language = language if language in LANGUAGES else ARTICLE_FALLBACK
        match = KnowledgeMatch(
            id=article.id,
            language=text_language,
            text=getattr(article, text_language),
        )
    return RetrievalResult(classification=classification, article=match)
