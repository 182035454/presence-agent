"""Chinese fact extraction for separate chat domains and private legacy imports."""
from __future__ import annotations

import re

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[，,。！!？?；;\n])|(?:而且|并且|但是|可是|所以|因此|同时)|(?=另外|顺便)"
    r"|(?<=[\w])(?=我(?:对|不再对|(?:也|还)?喜欢)|(?:室友|舍友)(?:喜欢|不再喜欢))"
)
_CLAUSE_TRIM_RE = re.compile(r"^[，,。！!；;\s]+|[，,。！!；;\s]+$")
_QUESTION_END_RE = re.compile(r"[?？]\s*$")
_QUESTION_WORD_RE = re.compile(
    r"(多少|什么|哪[个里种些儿]|怎么|为何|为什么|几[个元块点次天]|是不是|有没有|能否|能不能|记得.*吗|吗[。！？!?]?$|呢[。！？!?]?$)"
)
_BUDGET_SPAN_RE = re.compile(
    r"(?:(?:我的|目前|现在|礼物|挑礼物|猫猫杯)?(?:预算|价位)[^，,。！!？?；;\n]{0,12}?(?:\d+|[一二两三四五六七八九十百千万]+)\s*(?:元|块|块钱)?(?:以内|左右|上下|吧)?)"
    r"|(?:(?:预算|价位)\s*(?:降到|涨到|改[成到为]?|控制在|定在)\s*(?:\d+|[一二两三四五六七八九十百千万]+)\s*(?:元|块|块钱)?(?:以内|左右|上下|吧)?)"
    r"|(?:\d+\s*(?:元|块|块钱)\s*(?:以内|左右|上下)(?:的)?(?:预算|价位))"
)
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
_ALLERGY_BAD_CHARS = re.compile(r"[不没无非别吗呢？?]|了$")
_ADDITIVE_RE = re.compile(r"(也喜欢|还喜欢|另外|顺便|除此之外|加上|补充)")
_CORRECTION_RE = re.compile(r"(改[成到为]|换[成到为]|不再|其实不|不是.+而是|降到|涨到|取消|更正|纠正)")
_ROOMMATE_PREF_RE = re.compile(r"(室友|舍友).{0,12}(喜欢|讨厌|爱吃|爱喝|爱|不喜欢|不再喜欢|偏爱|想要)")
_PRONOUN_PREF_RE = re.compile(r"^(她|他|对方).{0,8}(喜欢|讨厌|爱吃|爱喝|爱|不喜欢|不再喜欢|偏爱|想要)")
_USER_PREF_RE = re.compile(r"(我|自己).{0,8}(喜欢|爱喝|爱吃|讨厌|不喜欢|不再喜欢|偏爱)")
_USER_UNLIKE_ITEM_RE = re.compile(
    r"(?:我|自己|本人)?(?:已经不再|不再|已经不|其实不|现在不|早就?不|不)(?:怎么|太|再)?(?:喜欢|爱喝|爱吃|偏爱)(?:喝|吃|看|玩)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_USER_LIKE_ITEM_RE = re.compile(
    r"(?:我|自己|本人)(?:也|还|都|特别|非常|挺|蛮|比较|最)?(?:喜欢|爱喝|爱吃|偏爱)(?:喝|吃|看|玩)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_ROOMMATE_UNLIKE_ITEM_RE = re.compile(
    r"(?:室友|舍友|她|他|对方)[^，,。！!？?；;\n]{0,6}?(?:已经不再|不再|已经不|其实不|现在不|早就?不|不)(?:怎么|太|再)?(?:喜欢|爱喝|爱吃|偏爱)(?:喝|吃|看|玩)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_ROOMMATE_LIKE_ITEM_RE = re.compile(
    r"(?:室友|舍友|她|他|对方)[^，,。！!？?；;\n]{0,6}?(?:也|还|都|特别|非常|挺|蛮|比较|最)?(?:喜欢|爱喝|爱吃|偏爱)(?:喝|吃|看|玩)?([\u4e00-\u9fffA-Za-z0-9、和与及]{1,16})"
)
_PREF_ITEM_TRIM_RE = re.compile(r"(?:了|啦|呀|啊|吧|呢|的)+$")
_GIFT_RE = re.compile(r"(生日|礼物|惊喜|送给|送她|送他|猫猫杯|挑个|挑生日)")
_SCHEDULE_RE = re.compile(r"(明天|后天|下周|周末|月底|面试|考试|答辩|出差)")
_GENERAL_FACT_RE = re.compile(r"(记住|别忘了|我叫|名字是|住在|习惯)")


def is_question_text(text: str) -> bool:
    clean = text.strip()
    if not clean:
        return False
    if _QUESTION_END_RE.search(clean):
        return True
    if _QUESTION_WORD_RE.search(clean):
        # Allow declarative statements containing digits + explicit assignment unless clearly interrogative
        if re.search(r"(多少|什么|哪个|哪里|哪种|吗|呢|是不是|有没有|记得.*吗)", clean):
            return True
    return False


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


def extract_private_fact_ops(
    text: str, event_id: str, *, preserve_unmatched: bool = False
) -> tuple[list[tuple], bool]:
    """Pure clause-level extractor shared by live private turns and transactional legacy DB migration."""
    clean = text.strip()
    if not clean:
        return [], False

    clauses = [_CLAUSE_TRIM_RE.sub("", c) for c in _CLAUSE_SPLIT_RE.split(clean)]
    clauses = [c for c in clauses if c]
    if not clauses:
        return [], False

    mentions_roommate = bool(re.search(r"(室友|舍友)", clean))
    ops: list[tuple] = []
    has_structured = False

    for idx, clause in enumerate(clauses):
        if is_question_text(clause):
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
                        "pref:budget",
                        ("预算", "价位"),
                    )
                )
            clause = _BUDGET_SPAN_RE.sub(" ", clause).strip(" 的")
            has_structured = True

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

        # 4. Roommate preference (target-specific slots)
        if _ROOMMATE_PREF_RE.search(non_budget_clause) or (
            mentions_roommate and _PRONOUN_PREF_RE.search(non_budget_clause)
        ):
            rm_working = non_budget_clause
            rm_revoked = False
            for m in list(_ROOMMATE_UNLIKE_ITEM_RE.finditer(rm_working)):
                for item in _clean_pref_items(m.group(1)):
                    ops.append(("supersede", f"pref:roommate_like:{item}", (item,)))
                    rm_revoked = True
            rm_working = _ROOMMATE_UNLIKE_ITEM_RE.sub(" ", rm_working).strip()

            rm_added = False
            for m in _ROOMMATE_LIKE_ITEM_RE.finditer(rm_working):
                for item in _clean_pref_items(m.group(1)):
                    ops.append(
                        (
                            "add",
                            f"pref:roommate_like:{item}:{event_id}:{idx}",
                            f"室友喜欢{item}",
                            f"pref:roommate_like:{item}",
                            (),
                        )
                    )
                    rm_added = True

            if not rm_revoked and not rm_added:
                rm_content = non_budget_clause
                if not re.search(r"(室友|舍友)", rm_content):
                    rm_content = re.sub(r"^(?:她|他|对方)", "室友", rm_content)
                slot = "" if is_additive else "pref:roommate_like"
                ops.append(
                    (
                        "add",
                        f"pref:roommate:{event_id}:{idx}",
                        rm_content,
                        slot,
                        ("室友喜欢", "舍友喜欢", "室友讨厌") if slot else (),
                    )
                )
            matched_detail = True
            has_structured = True

        # 5. Gift plan (independent of budget)
        if _GIFT_RE.search(non_budget_clause):
            slot = "" if is_additive else "pref:gift"
            ops.append(
                (
                    "add",
                    f"pref:gift:{event_id}:{idx}",
                    non_budget_clause,
                    slot,
                    ("生日", "礼物", "猫猫杯") if slot else (),
                )
            )
            matched_detail = True
            has_structured = True

        # 6. User preference (target-specific slots)
        if not _ROOMMATE_PREF_RE.search(non_budget_clause) and _USER_PREF_RE.search(non_budget_clause):
            pref_working = non_budget_clause
            revoked_any = False
            for m in list(_USER_UNLIKE_ITEM_RE.finditer(pref_working)):
                for item in _clean_pref_items(m.group(1)):
                    ops.append(("supersede", f"pref:user_like:{item}", (item,)))
                    revoked_any = True
            pref_working = _USER_UNLIKE_ITEM_RE.sub(" ", pref_working).strip()

            added_any = False
            for m in _USER_LIKE_ITEM_RE.finditer(pref_working):
                for item in _clean_pref_items(m.group(1)):
                    ops.append(
                        (
                            "add",
                            f"pref:user_like:{item}:{event_id}:{idx}",
                            f"我喜欢{item}",
                            f"pref:user_like:{item}",
                            (),
                        )
                    )
                    added_any = True

            if not revoked_any and not added_any:
                slot = "" if is_additive else "pref:user_like"
                ops.append(
                    (
                        "add",
                        f"pref:user_like:{event_id}:{idx}",
                        non_budget_clause,
                        slot,
                        ("我喜欢", "我爱喝", "我爱吃") if slot else (),
                    )
                )
            has_structured = True
            matched_detail = True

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


_AMOUNT_RE = re.compile(r"\d+(?:\.\d+)?|[一二两三四五六七八九十百千万]+")
_LIMIT_RE = re.compile(r"以内|左右|上下")


def budget_values(text: str) -> set[tuple[str, str]]:
    values = set()
    for match in _BUDGET_SPAN_RE.finditer(text):
        span = match.group()
        amount, limit = _AMOUNT_RE.search(span), _LIMIT_RE.search(span)
        if amount:
            values.add((amount.group(), limit.group() if limit else ""))
    return values


def filter_recalled_claims(text: str, inactive_slots: set[str], current_budget: str | None) -> str:
    """Archived prose may predate a withdrawal. Omit conflicting clauses only from model input."""
    if not text or not (inactive_slots or current_budget is not None):
        return text
    allowed = budget_values(current_budget or "")

    def obsolete(clause: str) -> bool:
        if current_budget is not None and budget_values(clause) - allowed:
            return True
        roommate = bool(re.search(r"室友|舍友", clause))
        personal = bool(re.search(r"用户|本人|我", clause))
        for slot in inactive_slots:
            parts = slot.split(":", 2)
            if len(parts) != 3 or parts[2] not in clause:
                continue
            if parts[1] == "allergy" and re.search(r"过敏|忌口|不能吃|不吃", clause):
                return True
            if re.search(r"喜欢|偏爱|爱喝|爱吃", clause):
                if parts[1] == "user_like" and (personal or not roommate):
                    return True
                if parts[1] == "roommate_like" and (roommate or not personal):
                    return True
        return False

    clauses = re.findall(r"[^，,。；;！？!?\n]+[，,。；;！？!?\n]*|[\n]+", text)
    return "".join(clause for clause in clauses if not obsolete(clause)).strip()
