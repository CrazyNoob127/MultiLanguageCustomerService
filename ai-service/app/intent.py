"""电商客服的单标签规则基线。只读取用户发言，不将客服建议当作用户需求。"""

import re
import unicodedata
from enum import Enum
from typing import Literal

from pydantic import BaseModel


class Intent(str, Enum):
    TRACKING = "tracking"
    DAMAGE = "damaged_item"
    REFUND_REQUEST = "refund_request"
    REFUND_STATUS = "refund_status"
    RETURN = "return_item"
    RECALL = "history_recall"
    UNKNOWN = "unknown"


class IntentResult(BaseModel):
    intent: Intent
    source: Literal["current", "history", "fallback"]
    method: Literal["rules_v1"] = "rules_v1"


def _normalize(message: str) -> str:
    text = unicodedata.normalize("NFKC", message).casefold()
    return " ".join(text.split())


# 每行覆盖同一意图的中、英、日、韩、西、法、德、俄表达。按具体问题优先，避免“退款”覆盖“退款何时到账”。
_RECALL = re.compile(
    r"(?:刚才|剛才|之前|上次|前面).{0,16}(?:说|說|提|买|買|订|訂).{0,6}(?:什么|什麼|哪[个件种款])|还记得我"
    r"|\b(?:what|which)\b.{0,40}\bdid i\b.{0,20}\b(?:say|mention|buy|order|tell)\b"
    r"|\bdo you remember (?:what|which|my)\b"
    # 「返品する前に何を確認」是流程问题，日语回忆问题还应有先前发言或购买的线索。
    r"|(?:さっき|先ほど|前に|先程|以前).{0,16}(?:何|どれ|どの).{0,12}(?:言|話|伝え|買|注文|購入|頼|質問)"
    r"|(?:さっき|先ほど|前に|先程|以前).{0,16}(?:言った|話した|伝えた|買った|注文した|購入した).{0,16}(?:何|どれ|どの)"
    r"|覚えていますか"
    # 新语种先说时间词再说“说了什么”，或直接问“记得吗”。
    r"|(?:아까|방금|전에|앞서|이전에).{0,16}(?:뭐|무엇|어떤).{0,12}(?:말|샀|주문|얘기)|기억(?:하|나)세요"
    r"|\b(?:antes|hace un momento|anteriormente)\b.{0,16}\b(?:qué|que)\b.{0,16}(?:dije|dijo|compré|compre|pedí|pedi|mencioné)"
    r"|\bqué\b.{0,16}\b(?:dije|dijo|he dicho|compré|compre|pedí|pedi|mencioné)\b|\brecuerdas\b"
    r"|\b(?:tout à l'heure|précédemment|precedemment|avant)\b.{0,16}(?:qu'ai-je|qu'est-ce que|quoi)\b"
    r"|\bqu'ai-je\b.{0,16}\b(?:dit|acheté|achete|commandé|commande|mentionné)\b|\bvous souvenez\b"
    r"|\bqu'est-ce que j'ai\b.{0,20}\b(?:dit|acheté|achete|commandé|commande|mentionné)\b"
    r"|\b(?:vorhin|zuvor|eben|früher)\b.{0,16}\bwas\b.{0,12}\b(?:gesagt|gekauft|bestellt|erwähnt)\b"
    r"|\bwas habe ich\b.{0,20}\b(?:gesagt|gekauft|bestellt|erwähnt)\b|\berinnern sie sich\b"
    r"|(?:раньше|только что|до этого).{0,16}что.{0,12}(?:сказал|купил|заказал|упомянул)"
    r"|что я.{0,20}(?:сказал|говорил|купил|заказал|упомянул)|помните"
)
_REFUND = re.compile(
    r"退款|退钱|退錢|返金|払い戻し|\brefunds?\b|\bmoney back\b"
    r"|환불"
    r"|\breembols\w*\b|\bdevolución del dinero\b|\bdevolucion del dinero\b"
    r"|\bremboursement\b|\brembourser\b|\bremboursé\w*\b"
    r"|\berstattung\b|\brückerstattung\b|\brueckerstattung\b|\bgeld zurück\b|\bgeld zurueck\b"
    r"|возврат (?:средств|денег|оплаты)|возмещ\w*|верн(?:ите|уть) деньги"
)
_REFUND_PROGRESS = re.compile(
    r"到[账賬帳帐]|退款.{0,6}(?:[没沒]有?(?:收到|到)|[哪怎].{0,3}查)|[没沒]有?收到.{0,4}退款"
    r"|\brefund (?:has |was )?not (?:been )?received\b"
    r"|\b(?:where(?: is|['’]s)|track|still waiting for|not received|(?:haven|hasn|didn)['’]t (?:yet )?(?:received?|got|get))"
    r" (?:my |the |a )?(?:refund|money back)\b"
    r"|まだ(?:返金|払い戻し)|(?:返金|払い戻し).{0,6}まだ|反映|入金"
    r"|환불.{0,10}(?:아직|못 받|안 왔|미도착|입금|들어오)|아직.{0,10}환불"
    r"|reembolso.{0,20}(?:aún no|aun no|todavía no|todavia no|no (?:he )?recibido|no recibí)"
    r"|(?:aún no|aun no|todavía no|todavia no).{0,20}reembolso"
    r"|remboursement.{0,20}(?:pas encore|pas reçu|pas recu|toujours pas)"
    r"|toujours pas.{0,20}remboursement"
    r"|erstattung.{0,20}(?:noch nicht|nicht erhalten|nicht bekommen)"
    r"|noch nicht.{0,20}erstattung"
    r"|возврат.{0,20}(?:не приш|ещё не|еще не)|не пришл\w*.{0,20}возврат"
    r"|(?:ещё не|еще не|до сих пор не).{0,20}возврат"
)
_STATUS = re.compile(
    r"進度|进度|状态|狀態|多久|何时|何時|什么时候|什麼時候"
    r"|\b(?:when|how long|status|pending|delayed)\b"
    r"|いつ|何日|状況|時間がかか"
    r"|언제|얼마나|상태|진행|지연|며칠"
    r"|\b(?:cuándo|cuando|estado|plazo|demora|retraso|tarda|tardará)\b"
    r"|\b(?:quand|statut|état|etat|délai|delai|retard|prend)\b"
    r"|\b(?:wann|wie lange|bearbeitungsstand|verzögert|verzoegert|dauert)\b"
    r"|когда|сколько|статус|задержк\w*|срок"
)
_APPLICATION_TIME = re.compile(
    r"(?:什么时候|多久|何时).{0,6}申请退款|\bwhen can i (?:request|apply for) (?:a )?refund\b"
    r"|いつ.{0,4}返金.{0,3}申請"
    r"|환불.{0,10}(?:언제|어떻게).{0,6}신청|언제.{0,10}환불.{0,6}신청"
    r"|\bcuándo\b.{0,20}(?:solicitar|pedir).{0,10}reembolso"
    r"|\bquand\b.{0,20}(?:demander|solliciter).{0,10}remboursement"
    r"|\bwann\b.{0,20}(?:beantragen|erstatten|erstattung.{0,20}beantragen)"
    r"|когда.{0,20}(?:запросить|оформить).{0,20}возврат"
)
_CLAUSE_BREAK = re.compile(r"[,，。.!?;；]")
_RETURN = re.compile(
    r"退货|退貨|寄回|退回商品|退回去|返品|返送|送り返"
    r"|\b(?:returns?|returning|send (?:it |them |the item )?back|ship (?:it |them )?back)\b"
    r"|반품|반송|돌려보내"
    r"|\b(?:devolv\w*|devolución|devolucion|reenviar)\b"
    r"|\b(?:retour|renvoyer|renvoi|retourner)\b"
    r"|\b(?:rücksendung|ruecksendung|rückgabe|rueckgabe|zurückschick\w*|zurueckschick\w*|zurücksend\w*)\b"
    r"|возврат\w*\s+товар\w*|вернуть товар|отправ\w* обратно"
)
_DAMAGE = re.compile(
    r"损坏|損壞|破损|破損|坏了|壞了|碎了|不能用|瑕疵|故障|壊れ|不良品|傷が|割れ"
    r"|\b(?:damaged?|broken|defective|cracked|faulty|doesn['’]t work|stopped working)\b"
    r"|파손|손상|깨졌|고장|불량|망가"
    r"|\b(?:dañad\w*|danad\w*|roto|rota|rotos|rotas|defectuos\w*|averiad\w*|quebrad\w*|no funciona)\b"
    r"|\b(?:endommag\w*|abîm\w*|abim\w*|cassé\w*|casse\w*|défectueu\w*|defectueu\w*|brisé\w*|ne fonctionne pas)\b"
    r"|\b(?:beschädigt\w*|beschaedigt\w*|defekt|kaputt|gebrochen|funktioniert nicht)\b"
    r"|поврежд\w*|сломан\w*|брак|не работает|разбит\w*"
)
_TRACKING = re.compile(
    r"物流|快递|快遞|发货|發貨|配送|运单|運單|包裹|订单到哪|訂單到哪|送达|送達"
    r"|\btrack(?:ing)?\b|\b(?:shipment|shipping|delivery|parcel|package)\b"
    r"|\b(?:where(?: is|['’]s)|when will) (?:my|the) order\b"
    r"|発送|配達|追跡|荷物|いつ届|いつ着"
    r"|배송|택배|운송|추적|도착"
    r"|\b(?:seguimiento|envío|envio|entrega|paquete|rastrear)\b"
    r"|\b(?:suivi|livraison|colis|expédition|expedition|suivre)\b"
    r"|\b(?:sendungsverfolgung|sendungsstatus|lieferstatus|lieferung|versand|paket|verfolgen)\b"
    r"|доставк\w*|отслеж\w*|посылк\w*|трек\w*"
)
_FOLLOW_UP = re.compile(
    r"那(?:怎么办|然后呢|接下来呢|需要多久|要多久)|然后呢|接下来怎么办|還要多久|还要多久"
    r"|what (?:now|next|should i do next)|how (?:about that|long(?: will (?:it|that) take)?)"
    r"|それから|次はどうすればいいですか|どのくらいかかりますか"
    r"|(?:그럼|그러면|그다음|다음은|이제).{0,8}(?:어떻게|뭐|뭘|얼마나)|얼마나 걸"
    r"|\b(?:y ahora|qué hago|que hago|entonces|cuánto tarda|cuanto tarda)\b"
    r"|\b(?:et maintenant|que faire|combien de temps|ensuite)\b"
    r"|\b(?:und jetzt|was nun|wie lange|was soll ich)\b"
    r"|и что теперь|что делать|сколько (?:ждать|времени|дней)"
)
_DURATION = re.compile(
    r"多久|how long|どのくらい"
    r"|얼마나|며칠"
    r"|\b(?:cuánto tiempo|cuanto tiempo|cuánto tarda|cuanto tarda|cuántos días)\b"
    r"|\b(?:combien de temps|combien de jours)\b"
    r"|\bwie lange\b"
    r"|сколько (?:ждать|времени|дней)"
)

# 追问可能带全角或西语问号，匹配前统一去掉标点。
_PUNCTUATION = " ?!。！？.,，¿¡«»\"'"


def _explicit_intent(text: str) -> Intent:
    if _RECALL.search(text):
        return Intent.RECALL
    refund = _REFUND.search(text)
    # 时间词可能描述包裹未到，而非退款未到。退款之前只看同一分句。
    if refund:
        before = _CLAUSE_BREAK.split(text[:refund.start()])[-1]
        if _REFUND_PROGRESS.search(text) or (
            not _APPLICATION_TIME.search(text) and (_STATUS.search(before) or _STATUS.search(text, refund.end()))
        ):
            return Intent.REFUND_STATUS
    if _RETURN.search(text):
        return Intent.RETURN
    if _DAMAGE.search(text):
        return Intent.DAMAGE
    if refund:
        return Intent.REFUND_REQUEST
    if _TRACKING.search(text):
        return Intent.TRACKING
    return Intent.UNKNOWN


def classify_intent(message: str, previous_question: str | None = None) -> IntentResult:
    """明确的新话题优先。只有简短的指代式追问才使用上一轮用户问题。"""
    text = _normalize(message)
    intent = _explicit_intent(text)
    if intent != Intent.UNKNOWN:
        return IntentResult(intent=intent, source="current")

    if previous_question and _FOLLOW_UP.fullmatch(text.strip(_PUNCTUATION)):
        previous = _normalize(previous_question)
        topic = _explicit_intent(previous)
        if topic not in (Intent.UNKNOWN, Intent.RECALL):
            if _DURATION.search(text) and _REFUND.search(previous):
                topic = Intent.REFUND_STATUS
            return IntentResult(intent=topic, source="history")
    return IntentResult(intent=Intent.UNKNOWN, source="fallback")
