"""Chinese fact extraction for separate chat domains and private legacy imports."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterator

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[，,。！!？?；;\n])|(?:而且|并且|但是|可是|所以|因此|同时)|(?=另外|顺便)"
    r"|(?<=[\w])(?=我(?:对|不再对)|(?:我|室友|舍友)(?:也|还|不再)?(?:喜欢|讨厌))"
)
_CLAUSE_TRIM_RE = re.compile(r"^[，,。！!；;\s]+|[，,。！!；;\s]+$")
_QUESTION_END_RE = re.compile(r"[?？]\s*$")
_QUESTION_WORD_RE = re.compile(
    r"多少|什么|哪[个里种些儿]|(?<![不没])怎么|为何|为什么|几[个元块点次天]|是不是|有没有|能否|能不能|记得.*吗|吗[。！？!?]?$"
)
_SHORT_NE_QUESTION_RE = re.compile(r"(?:那|你|她|他|它|这个|那个|预算|礼物|室友).{0,4}呢[。！？!?]?")
BUDGET_OWNER_NAME_SLOTS = (
    "pref:identity:name", "pref:identity:nickname", "pref:identity:roommate:name", "pref:identity:roommate:nickname",
)
_KNOWN_TOPICS = r"生日礼物|生日礼品|生日|礼物|礼品|租房子?|租屋|房租|租金"
# An unquoted topic is the noun phrase immediately qualifying a field. A preceding
# assertion ("我喜欢红茶预算150元") and a time/adverb ("之前定过预算") stay separate.
_NON_TOPIC = (
    r"我|你|用户|室友|舍友|本人|自己|她|他|喜欢|不再|讨厌|偏好|喜好|过敏|忌口|预算|价位|记住|记得|忘|"
    r"之前|以前|曾经|目前|最近|现在|刚才|原来|定过|改成|改为|还有|另外|顺便|请问|多少|什么|哪|"
    r"表示|说过|已确认|进行中|是|不|没|无|太|挺|很|非常|比较|最|更|蛮|有点|有些|，|。"
)
_TOPIC_START = r"(?:(?<![\w])|(?<=我的)|(?<=关于)|(?<=请问)|(?<=记住)|(?<=我对)|(?<=我在))"
_FREE_TOPIC = rf"{_TOPIC_START}(?![\d零一二两三四五六七八九十百千万]+(?:块钱|元|块)?(?:以内|左右|上下)?(?:的)?(?:预算|价位))(?:(?!{_NON_TOPIC})[\w·-]){{1,32}}?"
_TOPIC = rf"(?:{_KNOWN_TOPICS}|[「“《][\w ·-]{{1,64}}[」”》]|{_FREE_TOPIC})"
_TOPIC_LINK = r"\s*(?:的时候|方面|这方面|这边|这块|的话|时|上)?(?:每个?月)?(?:的)?\s*"
_AMOUNT_UNIT = r"(?:\d+(?:\.\d+)?(?:\s*[万千百wWkK])?|[零一二两三四五六七八九十百千万]+)"
_AMOUNT = rf"{_AMOUNT_UNIT}(?:(?:到|至|~|-){_AMOUNT_UNIT})?"
_BUDGET = r"(?:预算|价位)"
_BUDGET_PREFIX = rf"(?:(?P<topic>{_TOPIC}){_TOPIC_LINK})?(?:我的|目前|现在)?{_BUDGET}"
_BUDGET_SPAN_RE = re.compile(
    rf"{_BUDGET_PREFIX}(?:(?!预算|价位)[^，,。！!？?；;\n]){{0,12}}?(?P<amount>{_AMOUNT})"
    r"\s*(?:块钱|元|块)?(?P<limit>以内|左右|上下)?"
    rf"|(?P<before>{_AMOUNT})\s*(?:块钱|元|块)\s*(?P<before_limit>以内|左右|上下)?的?{_BUDGET}"
)
_OWNER = r"室友|舍友|用户|本人|自己|我"
_LIKE = r"偏好|偏爱|喜欢|喜好|爱喝|爱吃"
_ASSIGN = r"(?:现在|目前)?(?:更新为|改[成到为]|换[成到为]|定为|变成|倾向于|是|为)?"
_VALUE = r"[\w·、-]+"
_TOPIC_PREF_HEAD = (
    rf"(?:(?P<owner>{_OWNER})(?:对|在|买|选)?的?)?(?P<topic>{_TOPIC}){_TOPIC_LINK}"
    rf"(?:(?P<after>{_OWNER})的?)?(?:更|比较|最)?(?:{_LIKE})"
)
_TOPIC_PREF_RE = re.compile(rf"{_TOPIC_PREF_HEAD}{_ASSIGN}\s*[：:]?\s*(?P<value>{_VALUE})")
_TOPIC_HEADING_RE = re.compile(rf"(?:关于|说到|至于|在|买|选)?({_TOPIC}){_TOPIC_LINK}")
_TOPIC_QUERY_RE = re.compile(
    rf"(?P<topic>{_TOPIC}){_TOPIC_LINK}(?:(?:{_OWNER})的?)?(?:更)?(?P<kind>{_BUDGET}|{_LIKE})"
)
_IDENTITY_FIELD = (
    rf"(?:的)?(?P<field>(?:名字|姓名)(?:是|叫做?|为)|名叫|叫做?|"
    rf"(?:昵称|网名|小名)(?:是|叫做?|为)|住在|学号(?:是|为))\s*[：:]?\s*(?P<value>{_VALUE})"
)
_IMPLICIT_SELF = r"(?<![\w])(?=名字|姓名|昵称|网名|小名|住在|学号)"
_IDENTITY_RE = re.compile(rf"(?:(?P<owner>{_OWNER})|{_IMPLICIT_SELF}){_IDENTITY_FIELD}")
_RECALL_IDENTITY_RE = re.compile(rf"(?:(?P<owner>{_OWNER}|你|您)|{_IMPLICIT_SELF}){_IDENTITY_FIELD}")
_NAME_FIELD = r"名字|姓名|叫什么|叫什么名字"
_IDENTITY_TARGET_RE = re.compile(
    rf"(?:(?P<owner>{_OWNER})的?)?(?P<field>{_NAME_FIELD}|昵称|网名|小名|住址|地址|学号)"
)
_FORGET_VERB = r"忘掉|忘记|忘了|删除|删掉|清除|抹掉|忘|(?:不要|别)(?:再)?(?:记住|记得|记着|记下|记录|保存|记)"
_FORGET_REQUEST_RE = re.compile(
    rf"^(?:请(?:你|帮我)?|麻烦(?:你)?|帮我|你(?:可以|能不能)?|能不能|可以)?\s*"
    rf"(?:(?:把|将)(?P<object>.+?)(?:给)?(?:{_FORGET_VERB})(?:了|掉|吧|好吗|可以吗)?"
    rf"|(?:{_FORGET_VERB})(?P<target>.+))$"
)
_PUNCT = " \t\r\n，,。！!？?；;：:「」『』“”\"'《》"
_FORGET_TAIL_RE = re.compile(r"(?:这(?:件事(?:情)?|条(?:记忆|信息|记录)?)|的(?:记忆|事(?:情)?|信息|记录)|好吗|可以吗|了吧|吧)+$")


def _topic_key(label: str) -> str:
    label = label.strip("「」“”《》 ")
    if label in ("租房子", "租屋", "房租", "租金"):
        return "租房"
    if label in ("生日", "礼物", "生日礼品", "礼品"):
        return "生日礼物"
    return label


_KNOWN_BUDGET_SUFFIX = re.compile(rf"(?:{_KNOWN_TOPICS})$")


def _budget_slot(topic: str | None, owner_names: tuple[str, ...] = ()) -> str:
    if topic and topic[0] not in "「“《":
        # Summaries often concatenate the speaker's name and a budget without a space.
        for name in owner_names:
            if topic.startswith(name):
                topic = topic[len(name):].removeprefix("的")
                break
        suffix = _KNOWN_BUDGET_SUFFIX.search(topic)
        if suffix:
            address = topic[:suffix.start()].removesuffix("的")
            # A familiar address can use just a surname. Do not classify
            # ordinary compounds such as 小型礼物 as people merely by length.
            if len(address) == 2 and address[0] in "小老阿" and any(n.startswith(address[1]) for n in owner_names):
                topic = suffix[0]
    return f"pref:budget:{_topic_key(topic)}" if topic else "pref:budget"


def _topic_pref_slot(topic: str, owner: str | None) -> str:
    suffix = ":roommate" if owner in ("室友", "舍友") else ""
    return f"pref:preference:{_topic_key(topic)}{suffix}"


def _identity_slot(owner: str | None, field: str) -> str:
    if field.startswith(("昵称", "小名", "网名")):
        key = "nickname"
    elif field.startswith(("住", "地址")):
        key = "address"
    elif field.startswith("学号"):
        key = "student_id"
    else:
        key = "name"
    return f"pref:identity:{'roommate:' if owner in ('室友', '舍友') else ''}{key}"


def topic_query_slots(text: str, owner_names: tuple[str, ...] = ()) -> set[str]:
    """A directly qualified query can select more than one topic in the same question."""
    slots = set()
    for m in _TOPIC_QUERY_RE.finditer(text):
        if m["kind"] in ("预算", "价位"):
            slots.add(_budget_slot(m["topic"], owner_names))
        else:
            slot = _topic_pref_slot(m["topic"], "室友" if re.search(r"室友|舍友", m[0]) else None)
            slots.add(slot)
    return slots


def needs_topic_upgrade(slot: str, content: str, *, from_version: int = 2) -> bool:
    """Revisit a certified broad projection only if its text identifies a newly supported field."""
    if slot not in ("", "pref:budget", "pref:gift", "pref:user_like", "pref:roommate_like"):
        return False
    if any(m["verb"] == "讨厌" or slot == f"pref:{_item_family(m)}" for m in _ITEM_PREF_RE.finditer(content)):
        return True
    return from_version < 3 and bool(_IDENTITY_RE.search(content) or _TOPIC_PREF_RE.search(content)
                                    or any(m["topic"] for m in _BUDGET_SPAN_RE.finditer(content)))
_ALLERGY_NEGATE_BEFORE_RE = re.compile(
    r"(?:已经不再|不再|已经不|其实不|并不|现在不|早就?不|没有|不)(?:对|吃|喝)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,20}?)(?:严重|轻微|有点)?(?:过敏|忌口)"
)
_ALLERGY_NEGATE_AFTER_RE = re.compile(
    r"(?:对|吃|喝)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,20}?)(?:已经不再|不再|已经不|其实不|并不|现在不|并无|没[有]?|不)(?:严重|轻微|有点)?(?:过敏|忌口)"
)
_ALLERGY_ITEM_RE = re.compile(
    r"(?:对|吃|喝)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,20}?)(?:严重|轻微|有点|非常|特别|也|还|都)?(?:过敏|忌口)"
    r"|(?:不能吃|不吃|忌吃)([\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_ALLERGY_STOP_PREFIX = re.compile(
    r"^(?:更正一下|纠正一下|改一下|其实|另外|顺便|还有|而且|对了|现在|已经|目前|用户|我|自己|本人|也|还|都|对|吃|喝|关于)+"
)
_ALLERGY_BAD_CHARS = re.compile(r"[吗呢？?]|了$|^(?:不|没|别)|(?:不能|不会|不是|没有|不要|不再)")
_ADDITIVE_RE = re.compile(r"(也喜欢|还喜欢|另外|顺便|除此之外|加上|补充)")
_CORRECTION_RE = re.compile(r"(改[成到为]|换[成到为]|不再|其实不|不是.+而是|降到|涨到|取消|更正|纠正)")
_ROOMMATE_PREF_RE = re.compile(r"(室友|舍友).{0,12}(喜欢|讨厌|爱吃|爱喝|爱|不喜欢|不再喜欢|偏爱|想要)")
_PRONOUN_PREF_RE = re.compile(r"^(她|他|对方).{0,8}(喜欢|讨厌|爱吃|爱喝|爱|不喜欢|不再喜欢|偏爱|想要)")
_USER_PREF_RE = re.compile(r"(我|自己).{0,8}(喜欢|爱喝|爱吃|讨厌|不喜欢|不再喜欢|偏爱)")
_PREF_MOD = (r"(?:也|还|都|特别|非常|挺|蛮|比较|最|更|很|平时|最近|一直|现在|目前|其实|已经|以前|"
             r"突然|忽然|有点|有些|开始|变得|真的?|实在|太|超级|超|好像|反而|确实)*")
_PREF_NEG = r"(?:不再|早就?不|不)(?:怎么|太|再)?"
_ITEM_PREF_RE = re.compile(
    rf"(?:(?P<owner>{_OWNER}|她|他|对方)\s*{_PREF_MOD}|^(?:已经|其实|也|还)?(?={_PREF_NEG}))"
    rf"\s*(?P<neg>{_PREF_NEG})?(?P<verb>喜欢|爱喝|爱吃|偏爱|讨厌)(?:喝|吃|看|玩)?\s*"
    r"(?P<items>[\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_OPPOSITE_FAMILY = {"user_like": "user_dislike", "user_dislike": "user_like",
                    "roommate_like": "roommate_dislike", "roommate_dislike": "roommate_like"}


def opposite_preference_slot(slot: str) -> str:
    parts = slot.split(":", 2)
    if len(parts) == 3 and parts[0] == "pref" and parts[1] in _OPPOSITE_FAMILY:
        return f"pref:{_OPPOSITE_FAMILY[parts[1]]}:{parts[2]}"
    return ""


def _item_family(match: re.Match) -> str:
    owner = "roommate" if match["owner"] in ("室友", "舍友", "她", "他", "对方") else "user"
    return owner + ("_dislike" if match["verb"] == "讨厌" else "_like")


_PREF_ITEM_TRIM_RE = re.compile(r"(?:了|啦|呀|啊|吧|呢|的)+$")
_GIFT_RE = re.compile(r"(生日|礼物|惊喜|送给|送她|送他|猫猫杯|挑个|挑生日)")
_SCHEDULE_RE = re.compile(r"(明天|后天|下周|周末|月底|面试|考试|答辩|出差)")
_GENERAL_FACT_RE = re.compile(r"(记住|别忘了|我叫|名字是|住在|习惯)")


def is_question_text(text: str) -> bool:
    clean = text.strip()
    return bool(_QUESTION_END_RE.search(clean) or _QUESTION_WORD_RE.search(clean) or _SHORT_NE_QUESTION_RE.fullmatch(clean))


def extract_public_fact_ops(text: str, event_id: str) -> list[tuple]:
    clean = text.strip()
    if not clean or is_question_text(clean):
        return []
    if any(marker in clean for marker in ("天气", "午餐", "晚饭", "课表", "作业", "公开")):
        return [("add", f"pub:{event_id}", clean, "", ())]
    return []


def _clean_pref_items(raw_segment: str) -> list[str]:
    items: list[str] = []
    for part in re.split(r"[、和与及]+", raw_segment.strip()):
        item = _PREF_ITEM_TRIM_RE.sub("", part.strip()).strip()
        if not item or _ALLERGY_BAD_CHARS.search(item):
            continue
        if item not in items:
            items.append(item)
    return items


def _clean_allergen_items(raw_segment: str) -> list[str]:
    cleaned = _ALLERGY_STOP_PREFIX.sub("", raw_segment.strip()).strip()
    items: list[str] = []
    for part in re.split(r"[、和与及]+", cleaned):
        item = _ALLERGY_STOP_PREFIX.sub("", part.strip()).strip()
        if not item or _ALLERGY_BAD_CHARS.search(item):
            continue
        if item not in items:
            items.append(item)
    return items


_FORGET_CONTEXT_RE = re.compile(r"记忆|记录|信息|(?:刚才|之前)说的|(?:别|不要)(?:再)?(?:记|保存)")


def split_private_forget_ops(
    text: str, owner_names: tuple[str, ...] = (), *, known_entity: Callable[[str], bool] | None = None,
) -> tuple[list[tuple] | None, str]:
    """Split explicit forget clauses from ordinary follow-up clauses. Returns (None, text) for normal chat."""
    clean = text.strip(_PUNCT)
    # A command may follow a greeting or occupy one clause of a longer utterance.
    # Do this before the ordinary clause splitter can split "忘掉我喜欢…" at "我".
    if not re.search(r"忘|删|清除|抹掉|(?:别|不要)(?:再)?(?:记|保存)", clean):
        return None, text
    if re.match(r"^(?:假如|如果|假设|举例|比如|例如|假使|假装|要是)", clean):
        return None, text
    ops: list[tuple] = []
    other_clauses: list[str] = []
    requested = False
    for clause in re.split(r"[，,。；;！!\n]+|(?:并且|而且)", clean):
        clause = clause.strip()
        if not clause:
            continue
        if re.match(r"你(?:是不是|已经)?忘", clause) and re.search(r"吗|没|[?？]", text):
            other_clauses.append(clause)
            continue
        match = _FORGET_REQUEST_RE.fullmatch(clause)
        if match:
            clause_ops = _forget_target_ops(match, owner_names)
            if not (_FORGET_CONTEXT_RE.search(clause) or any(
                op[0] != "forget_entity" or (known_entity is not None and known_entity(op[1]))
                for op in clause_ops
            )):
                other_clauses.append(clause)
                continue
            requested = True
            ops.extend(clause_ops)
        else:
            other_clauses.append(clause)
    if not requested:
        return None, text
    return ops, "，".join(other_clauses)


def extract_private_forget_ops(text: str, owner_names: tuple[str, ...] = ()) -> list[tuple] | None:
    """None means ordinary input. Even an unresolved explicit request must not be learned."""
    ops, _ = split_private_forget_ops(text, owner_names)
    return ops


def _forget_target_ops(match: re.Match, owner_names: tuple[str, ...]) -> list[tuple]:
    target = (match["object"] or match["target"]).strip(_PUNCT)
    target = re.sub(r"^(?:(?:我)?(?:刚才|之前)说的|关于|有关|那条关于)+", "", target)
    target = _FORGET_TAIL_RE.sub("", target).strip(_PUNCT)
    if not target or _CLAUSE_TRIM_RE.sub("", target) in ("所有", "全部", "一切"):
        return []

    # A quoted value is a condition. An outdated name or amount cannot erase its replacement.
    identity = _IDENTITY_RE.fullmatch(target)
    if identity:
        return [("forget_value", _identity_slot(identity["owner"], identity["field"]), identity["value"])]
    field = _IDENTITY_TARGET_RE.fullmatch(target.removesuffix("了"))
    if field:
        return [("supersede", _identity_slot(field["owner"], field["field"]), ())]
    budget = _BUDGET_SPAN_RE.fullmatch(target.removeprefix("我的"))
    if budget:
        return [("forget_value", _budget_slot(budget["topic"], owner_names), budget[0])]
    budget_field = re.fullmatch(rf"(?:我的?)?(?:(?P<topic>{_TOPIC}){_TOPIC_LINK})?{_BUDGET}", target)
    if budget_field:
        return [("supersede", _budget_slot(budget_field["topic"], owner_names), ())]
    pref = _TOPIC_PREF_RE.fullmatch(target) or re.fullmatch(_TOPIC_PREF_HEAD, target)
    if pref:
        slot = _topic_pref_slot(pref["topic"], pref["after"] or pref["owner"])
        value = pref.groupdict().get("value")
        return [("forget_value", slot, value)] if value else [("supersede", slot, ())]
    if re.fullmatch(r"(?:我的?)?(?:生日)?礼[物品](?:计划)?", target):
        return [("supersede", "pref:gift", ())]
    preference = _ITEM_PREF_RE.fullmatch(target)
    if preference and not preference["neg"]:
        return [("supersede", f"pref:{_item_family(preference)}:{item}", ())
                for item in _clean_pref_items(preference["items"])]
    allergy = re.fullmatch(r"(?:我|用户|本人)?(?:对)?(.+?)(?:过敏|忌口)", target)
    if allergy:
        return [("supersede", f"pref:allergy:{item}", ()) for item in _clean_allergen_items(allergy[1])]
    # Bare entities need the database to distinguish two owners, relations or topics.
    if re.fullmatch(_VALUE, target):
        return [("forget_entity", target, ())]
    return []


def _qualifies_next_field(left: str, right: str) -> bool:
    if not re.match(rf"(?:我(?:的)?|室友|舍友)?(?:更)?(?:{_BUDGET}|{_LIKE})", right):
        return False
    heading = _TOPIC_HEADING_RE.fullmatch(left)
    return bool(heading and (re.fullmatch(_KNOWN_TOPICS, heading[1]) or left != heading[1]))


_PROHIBITION_CLAUSE_RE = re.compile(r"^(?:以后|今后|之后|以后请|请)?(?:不要|别)(?:再)?(?:提|说|讲|聊)")


def _private_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for segment in re.split(r"(?<=[？?])|[，,。！!；;\n]+", text):
        cleaned_seg = _CLAUSE_TRIM_RE.sub("", segment)
        # Keep a question together before splitting at embedded assertions ("能不能记住我喜欢猫").
        if not cleaned_seg or is_question_text(cleaned_seg) or _PROHIBITION_CLAUSE_RE.search(cleaned_seg):
            continue
        for piece in _CLAUSE_SPLIT_RE.split(cleaned_seg):
            clause = _CLAUSE_TRIM_RE.sub("", piece)
            if clause:
                if clauses and _qualifies_next_field(clauses[-1], clause):
                    clause = clauses.pop() + clause
                clauses.append(clause)
    return clauses


def extract_private_fact_ops(
    text: str, event_id: str, *, preserve_unmatched: bool = False, owner_names: tuple[str, ...] = ()
) -> tuple[list[tuple], bool]:
    """Pure clause-level extractor shared by live private turns and transactional legacy DB migration."""
    clean = text.strip()
    if not clean:
        return [], False

    forget = extract_private_forget_ops(clean, owner_names)
    if forget is not None:
        return forget, True
    clauses = _private_clauses(clean)
    if not clauses:
        return [], False

    mentions_roommate = bool(re.search(r"(室友|舍友)", clean))
    ops: list[tuple] = []
    has_structured = False

    for idx, clause in enumerate(clauses):
        if is_question_text(clause) or _PROHIBITION_CLAUSE_RE.search(clause):
            continue

        # Separate an explicit budget span before extracting names or gift text.
        budget_matches = list(_BUDGET_SPAN_RE.finditer(clause))
        if budget_matches:
            for n, match in enumerate(budget_matches):
                ops.append(
                    (
                        "add",
                        f"pref:budget:{event_id}:{idx}:{n}",
                        match.group().strip(),
                        _budget_slot(match["topic"], owner_names),
                        ("预算", "价位"),
                    )
                )
            clause = _BUDGET_SPAN_RE.sub(" ", clause).strip(" 的")
            has_structured = True

        for match in _TOPIC_PREF_RE.finditer(clause):
            slot = _topic_pref_slot(match["topic"], match["after"] or match["owner"])
            ops.append(("add", f"{slot}:{event_id}:{idx}", match[0], slot, ()))
            has_structured = True
        clause = _TOPIC_PREF_RE.sub(" ", clause)
        for match in _IDENTITY_RE.finditer(clause):
            slot = _identity_slot(match["owner"], match["field"])
            ops.append(("add", f"{slot}:{event_id}:{idx}", match[0], slot, ()))
            has_structured = True
        clause = _IDENTITY_RE.sub(" ", clause)

        # 1. Explicit allergy revocation ("我对花生不过敏了" / "不再对花生过敏")
        working_allergy = clause
        for neg_re in (_ALLERGY_NEGATE_AFTER_RE, _ALLERGY_NEGATE_BEFORE_RE):
            for m in list(neg_re.finditer(working_allergy)):
                for item in _clean_allergen_items(m.group(1)):
                    ops.append(("supersede", f"pref:allergy:{item}", (item,)))
                    has_structured = True
            working_allergy = neg_re.sub(" ", working_allergy)

        # 2. Multi-valued positive allergies (each allergen gets an independent atomic slot)
        for m in _ALLERGY_ITEM_RE.finditer(working_allergy):
            raw_item = (m.group(1) or m.group(2) or "").strip()
            for item in _clean_allergen_items(raw_item):
                ops.append(
                    (
                        "add",
                        f"pref:allergy:{item}:{event_id}:{idx}",
                        f"用户对{item}过敏",
                        f"pref:allergy:{item}",
                        (),
                    )
                )
                has_structured = True

        # Do not feed an allergy statement back into another slot (or into its FTS content).
        non_budget_clause = _ALLERGY_ITEM_RE.sub(" ", working_allergy).strip(" ，,。！!；;的")
        non_budget_clause = re.sub(r"^(?:了|所以|因此)", "", non_budget_clause).strip()
        if not non_budget_clause:
            continue

        is_additive = bool(_ADDITIVE_RE.search(non_budget_clause)) and not bool(
            _CORRECTION_RE.search(non_budget_clause)
        )
        matched_detail = False

        # A negation withdraws only the named attitude. An affirmative statement
        # replaces its opposite for this person and item in the same transaction.
        for pref in _ITEM_PREF_RE.finditer(non_budget_clause):
            if pref["owner"] in ("她", "他", "对方") and not mentions_roommate:
                continue
            family = _item_family(pref)
            actor = "室友" if family.startswith("roommate_") else "我"
            verb = "讨厌" if pref["verb"] == "讨厌" else "喜欢"
            for item in _clean_pref_items(pref["items"]):
                slot = f"pref:{family}:{item}"
                if pref["neg"]:
                    ops.append(("supersede", slot, (item,)))
                else:
                    ops.append(("supersede", opposite_preference_slot(slot), (item,)))
                    ops.append(("add", f"{slot}:{event_id}:{idx}", f"{actor}{verb}{item}", slot, ()))
                matched_detail = has_structured = True

        if not matched_detail:
            roommate = _ROOMMATE_PREF_RE.search(non_budget_clause) or (
                mentions_roommate and _PRONOUN_PREF_RE.search(non_budget_clause))
            if roommate or _USER_PREF_RE.search(non_budget_clause):
                family = "roommate_like" if roommate else "user_like"
                content = re.sub(r"^(?:她|他|对方)", "室友", non_budget_clause) if roommate else non_budget_clause
                slot = "" if is_additive else f"pref:{family}"
                ops.append(("add", f"pref:{family}:{event_id}:{idx}", content, slot, ()))
                matched_detail = has_structured = True

        # A preference for a gift item is not itself a gift plan.
        if _GIFT_RE.search(non_budget_clause) and not _ITEM_PREF_RE.fullmatch(non_budget_clause):
            slot = "" if is_additive else "pref:gift"
            ops.append(("add", f"pref:gift:{event_id}:{idx}", non_budget_clause, slot,
                        ("生日", "礼物", "猫猫杯") if slot else ()))
            matched_detail = has_structured = True

        # 7. Schedule / general facts (or preserved unrelated clauses during legacy compound-row migration)
        if not matched_detail:
            if _SCHEDULE_RE.search(non_budget_clause):
                ops.append(("add", f"pref:schedule:{event_id}:{idx}", non_budget_clause, "", ()))
            elif _GENERAL_FACT_RE.search(non_budget_clause):
                ops.append(("add", f"pref:general:{event_id}:{idx}", non_budget_clause, "", ()))
            elif preserve_unmatched:
                ops.append(
                    (
                        "add",
                        f"pref:legacy_preserved:{event_id}:{idx}",
                        non_budget_clause,
                        f"pref:legacy_preserved:{event_id}:{idx}",
                        (),
                    )
                )

    return ops, has_structured


def budget_values(text: str) -> set[tuple[str, str]]:
    return {(m["amount"] or m["before"], m["limit"] or m["before_limit"] or "")
            for m in _BUDGET_SPAN_RE.finditer(text)}


def fact_value(slot: str, content: str) -> str:
    """The value of a qualified assertion, for conditional withdrawals and exact entity matching."""
    if slot.startswith("pref:budget"):
        return content
    if slot.startswith("pref:identity:"):
        m = _IDENTITY_RE.search(content)
    elif slot.startswith("pref:preference:"):
        m = _TOPIC_PREF_RE.search(content)
    elif slot.startswith("pref:allergy:") or opposite_preference_slot(slot):
        return slot.split(":", 2)[2]
    else:
        return content.strip()
    return m["value"] if m else content.strip()


def same_value(slot: str, claim: str, current: str) -> bool:
    if slot == "pref:budget" or slot.startswith("pref:budget:"):
        allowed = budget_values(current)
        return any(a == b and (not limit or limit == other)
                   for a, limit in budget_values(claim) for b, other in allowed)
    return claim == fact_value(slot, current)


def historical_fact_claims(text: str, owner_names: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    ops, _ = extract_private_fact_ops(text, "historical", owner_names=owner_names)
    for op in ops:
        if op[0] == "add":
            yield op[3], op[2]
    # Assistant turns and old summaries sometimes describe the user's identity in second person.
    for clause in _private_clauses(text):
        for identity in _RECALL_IDENTITY_RE.finditer(clause):
            if identity["owner"] in ("你", "您"):
                yield _identity_slot(None, identity["field"]), identity["value"]


@dataclass
class RecallRules:
    active: dict[str, str]
    inactive: set[str]
    withdrawn_text: set[str]
    unsupported_amounts: set[str]
    owner_names: tuple[str, ...] = ()

    def obsolete(self, slot: str, value: str) -> bool:
        if slot == "pref:budget" and any(a in self.unsupported_amounts for a, _ in budget_values(value)):
            return True
        if slot in self.inactive:
            return True
        current = self.active.get(slot)
        return current is not None and not same_value(slot, value, current)


_RECALL_PREF = re.compile(
    rf"(?:(?P<owner>{_OWNER}|您|你|她|他|对方)\s*{_PREF_MOD}\s*)?(?P<neg>{_PREF_NEG})?"
    rf"(?P<verb>{_LIKE}|讨厌)(?:喝|吃|看|玩)?\s*(?P<items>(?:(?!(?:{_OWNER}){_PREF_MOD}(?:{_LIKE}|讨厌))[\w·、-])+)"
)
_RECALL_CLAUSES = re.compile(r"([^，,。；;！？!?\n]+)([，,。；;！？!?\n]*)")
_RECALL_JOIN = re.compile(r"(而且|并且|但是|可是|所以|因此|同时)")


def recall_fragments(content: str) -> set[str]:
    """Exact clauses may be quoted separately by a summarizer."""
    fragments = {content.strip(_PUNCT)}
    fragments.update(m[1].strip(_PUNCT) for m in _RECALL_CLAUSES.finditer(content))
    fragments.discard("")
    return fragments


def _recall_units(text: str):
    clauses = _RECALL_CLAUSES.finditer(text)
    clause = next(clauses, None)
    while clause is not None:
        following = next(clauses, None)
        if following is not None and _qualifies_next_field(clause[1], following[1]):
            yield clause[1] + following[1], clause[0] + following[1], following[2]
            clause = next(clauses, None)
        else:
            yield clause[1], clause[1], clause[2]
            clause = following


def _recall_clause(clause: str, rules: RecallRules) -> str:
    bare = clause.strip(_PUNCT)
    if bare in rules.withdrawn_text or extract_private_forget_ops(bare) is not None:
        return ""
    # Quoted observations/resume notes and summary headings wrap the stored assertion.
    wrappers = [p.strip(_PUNCT) for p in re.split(r"[：:「」“”【】]", bare) if p != bare]
    if any(part in rules.withdrawn_text or extract_private_forget_ops(part) is not None for part in wrappers):
        return ""

    def filter_items(m: re.Match, group: str | int, family: str, items: list[str], negated=False) -> str:
        kept = [item for item in items if (slot := f"pref:{family}:{item}") not in rules.inactive
                and not (negated and slot in rules.active)]
        if len(kept) == len(items):
            return m[0]
        if not kept:
            return ""
        start, end = m.span(group)
        return m[0][:start - m.start()] + "和".join(kept) + m[0][end - m.start():]

    def preference(m: re.Match) -> str:
        return filter_items(m, "items", _item_family(m), _clean_pref_items(m["items"]), bool(m["neg"]))

    def allergies(m: re.Match) -> str:
        group = 1 if m[1] else 2
        raw = m[group]
        items = _clean_allergen_items(raw)
        result = filter_items(m, group, "allergy", items)
        if result and result != m[0]:
            prefix = _ALLERGY_STOP_PREFIX.match(raw)
            if prefix:
                result = m[0][:m.start(group) - m.start()] + prefix[0] + result[m.start(group) - m.start():]
        return result

    # Each scalar span has its own topic. Its words cannot also describe a generic preference.
    out = []
    pos = 0
    spans = []
    for m in _BUDGET_SPAN_RE.finditer(clause):
        topic = m["topic"]
        slot = _budget_slot(topic, rules.owner_names)
        if topic and topic[0] not in "「“《" and slot not in rules.active and slot not in rules.inactive:
            # A summarizer can also use an unfamiliar name. Prefer an explicitly
            # recorded compound topic; otherwise check the known trailing topic.
            suffix = _KNOWN_BUDGET_SUFFIX.search(topic)
            if suffix:
                slot = _budget_slot(suffix[0])
        spans.append((m, slot, m[0]))
    for m in _TOPIC_PREF_RE.finditer(clause):
        spans.append((m, _topic_pref_slot(m["topic"], m["after"] or m["owner"]), m["value"]))
    for m in _RECALL_IDENTITY_RE.finditer(clause):
        spans.append((m, _identity_slot(m["owner"], m["field"]), m["value"]))
    for m, slot, value in sorted(spans, key=lambda entry: entry[0].start()):
        if m.start() < pos:
            continue
        out.append(_RECALL_PREF.sub(preference, _ALLERGY_ITEM_RE.sub(allergies, clause[pos:m.start()])))
        if not rules.obsolete(slot, value):
            out.append(m[0])
        pos = m.end()
    out.append(_RECALL_PREF.sub(preference, _ALLERGY_ITEM_RE.sub(allergies, clause[pos:])))
    result = "".join(out)
    if result != clause and not re.sub(r"【[^】]*】|用户|我的|[\W_]+", "", result):
        return ""
    return result


def filter_recalled_claims(text: str, rules: RecallRules) -> str:
    """Filter model-bound prose without changing persisted history, or matching item substrings."""
    if not text:
        return text
    if text.strip(_PUNCT) in rules.withdrawn_text:
        return ""
    if not (rules.inactive or rules.active or rules.withdrawn_text) and extract_private_forget_ops(text) is None:
        return text
    kept = []
    changed = False
    for claim, original, punctuation in _recall_units(text):
        parts = _RECALL_JOIN.split(claim)
        survivors = []
        for idx in range(0, len(parts), 2):
            part = _recall_clause(parts[idx], rules)
            if part:
                if survivors:
                    survivors.append(parts[idx - 1])
                survivors.append(part)
        body = "".join(survivors)
        if body == claim:
            body = original
        else:
            changed = True
        if body:
            kept.append(body + punctuation)
    return "".join(kept).strip() if changed else text
