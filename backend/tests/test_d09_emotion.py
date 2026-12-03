"""Sentence emotion at the same WebSocket entry point used by the UI."""

from contextlib import closing

import pytest
from fastapi.testclient import TestClient


SENTENCES = (
    ("这本书在桌上。", "neutral"),
    ("太好了，真为你高兴！", "happy"),
    ("别着急，我陪着你。", "gentle"),
    ("听到这个消息，我也很难过。", "sad"),
    ("竟然是你！", "surprised"),
    ("让我想想，这一步该怎么走？", "thinking"),
    ("被你这么夸，我都有点害羞了。", "shy"),
    ("我真的很生气。", "angry"),
    ("我想安慰你。", "gentle"),
    ("今天被裁员了。", "sad"),
    ("哇。", "surprised"),
)


def test_text_and_audio_begins_carry_the_same_emotion_for_each_sentence(tmp_path, monkeypatch):
    from app import main
    from app.config import Settings
    from app.memory import DomainMemoryStore
    from app.providers import ModelAdapters
    from app.state import PresenceSession

    async def reply(*args, **kwargs):
        for sentence, _ in SENTENCES:
            yield sentence

    adapters = ModelAdapters(Settings(provider_mode="replay", tts_provider="synthetic", data_dir=tmp_path))
    monkeypatch.setattr(adapters, "generate_reply", reply)
    monkeypatch.setattr(main, "adapters", adapters)
    with closing(DomainMemoryStore(tmp_path / "private.db")) as private, \
            closing(DomainMemoryStore(tmp_path / "public.db")) as public:
        monkeypatch.setattr(main, "session", PresenceSession(private, public))
        with TestClient(main.app).websocket_connect("/ws") as ws:
            initial = ws.receive_json()
            assert initial["is_controller"]
            ws.send_json({"type": "user.message", "mode_epoch": initial["mode_epoch"], "text": "继续"})
            observed = {"segment.text": [], "segment.begin": []}
            while True:
                message = ws.receive_json()
                kind = message["type"]
                assert kind != "turn.error", message
                if kind == "turn.done":
                    break
                if kind in observed:
                    observed[kind].append((message["segment_id"], message["text"], message.get("emotion")))
            expected = [(i, sentence, emotion) for i, (sentence, emotion) in enumerate(SENTENCES, start=1)]
            assert observed == {kind: expected for kind in observed}


@pytest.mark.parametrize(("sentence", "expected"), [*SENTENCES, ("", "neutral"), ("！！！", "neutral")])
def test_infer_emotion_wire_value(sentence, expected):
    from app.emotion import infer_emotion

    assert infer_emotion(sentence) == expected


def test_wire_vocabulary_contains_exactly_the_eight_sentence_emotions():
    from app.emotion import Emotion

    assert {e.value for e in Emotion} == {expected for _, expected in SENTENCES}
