"""Deterministic per-phrase expression hints for subtitles and playback."""

from enum import Enum
import re


class Emotion(str, Enum):
    NEUTRAL = "neutral"
    GENTLE = "gentle"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISED = "surprised"
    SHY = "shy"
    THINKING = "thinking"
    ANGRY = "angry"


_CUES = (
    (Emotion.SHY, re.compile(r"害羞|脸红|羞涩|难为情|不好意思啦|别夸|过奖")),
    (Emotion.GENTLE, re.compile(r"安慰|别(?:着急|急|怕|担心|难过|生气)|不用(?:担心|怕)|放心|没关系|辛苦了|抱抱|陪着?你|我在呢|晚安|慢慢来|谢谢")),
    (Emotion.SAD, re.compile(r"裁员|失业|不(?:太)?(?:开心|高兴)|(?<!不)(?:难过|伤心|失落|遗憾|心疼)|可惜|好难受")),
    (Emotion.ANGRY, re.compile(r"(?<!不)(?:生气|气愤|恼火|愤怒)|太过分|气死|可恶")),
    (Emotion.SURPRISED, re.compile(r"竟然|居然|没想到|天哪|天啊|吓一跳|不会吧|出乎意料|^哇(?:[，。！？,.!?…\s]|$)|真的吗")),
    (Emotion.HAPPY, re.compile(r"太好了|太棒|好耶|真棒|恭喜|哈哈|嘿嘿|(?<!不)(?:开心|高兴|喜欢)")),
    (Emotion.THINKING, re.compile(r"想想|想一想|思考|琢磨|考虑|让我看看|我猜|也许|不确定|好奇|怎么|为什么|[？?]")),
)


def infer_emotion(text: str) -> Emotion:
    sentence = text.strip()
    if any(char.isalnum() for char in sentence):
        for emotion, pattern in _CUES:
            if pattern.search(sentence):
                return emotion
    return Emotion.NEUTRAL
