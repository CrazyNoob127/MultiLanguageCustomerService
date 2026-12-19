"""三语电商客服演示指引，按意图精确检索。内容由项目原有客服提示整理。"""

from typing import Literal

from pydantic import BaseModel

from .intent import Intent, IntentResult


Language = Literal["zh", "en", "ja"]


class Article(BaseModel, frozen=True):
    id: str
    zh: str
    en: str
    ja: str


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
    ),
    Intent.DAMAGE: Article(
        id="service.damage",
        zh="保留商品损坏部位的照片，在订单详情中申请售后或退款。若找不到申请入口，可联系平台客服。",
        en="Keep photos of the damaged parts. Request after-sales support or a refund from the order details. If the option is missing, contact platform support.",
        ja="商品の破損箇所の写真を残し、注文詳細からアフターサービスまたは返金を申請してください。申請項目がない場合は、サポートにお問い合わせください。",
    ),
    Intent.REFUND_REQUEST: Article(
        id="refund.request",
        zh="打开对应订单详情，选择退款申请，按页面提示说明原因并提交。若找不到申请入口，可联系平台客服。",
        en="Open the order details, select the refund option, enter the reason and submit the request. If the option is missing, contact platform support.",
        ja="注文詳細で返金申請を選び、画面の案内に従って理由を記入し、申請を送信してください。申請項目がない場合は、サポートにお問い合わせください。",
    ),
    Intent.REFUND_STATUS: Article(
        id="refund.status",
        zh="在订单详情中查看退款进度，并留意支付渠道的到账通知。实际到账时间取决于平台审核和支付渠道的处理进度，无法保证具体日期。",
        en="Check the refund status in your order details and look for a notification from your payment provider. Timing depends on the review and payment processing. No specific date is guaranteed.",
        ja="注文詳細の返金状況と決済サービスからの入金通知をご確認ください。返金時期は審査や決済処理の進み具合によるため、具体的な日付は確約できません。",
    ),
    Intent.RETURN: Article(
        id="service.return",
        zh="是否需要寄回商品取决于售后审核结果。寄出前请先核对订单中的退货指引、退货地址和寄送要求。",
        en="Whether you need to send the item back depends on the review outcome. Check the return instructions, address and shipping requirements in the order before sending it.",
        ja="商品の返送が必要かどうかは審査結果によります。発送前に注文詳細の返品手順、返送先、発送条件をご確認ください。",
    ),
}


def retrieve(classification: IntentResult, language: Language) -> RetrievalResult:
    """历史回忆由会话记录处理，未知问题不附加无关业务指引。"""
    article = ARTICLES.get(classification.intent)
    match = None
    if article is not None:
        match = KnowledgeMatch(
            id=article.id,
            language=language,
            text=article.model_dump()[language],
        )
    return RetrievalResult(classification=classification, article=match)
