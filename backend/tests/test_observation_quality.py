"""Visual abstention at both the provider and the private fact boundary."""
import asyncio
import base64
from contextlib import closing
from io import BytesIO
import json

import httpx
import pytest
from PIL import Image, ImageDraw

from app.config import Settings
from app.memory import DomainMemoryStore
from app.providers import ModelAdapters
from app.state import PresenceSession


def crop(kind, fmt):
    with Image.new("RGB", (384, 384), (0, 0, 0)) as image, BytesIO() as out:
        pen = ImageDraw.Draw(image)
        if kind == "blank":
            pen.rectangle((0, 0, 383, 383), fill="white")
        elif kind == "wash":
            for x in range(384):
                gray = 20 + x // 2
                pen.line((x, 0, x, 383), fill=(gray, gray, gray))
        elif kind == "object":
            pen.rectangle((84, 42, 302, 312), fill=(45, 145, 220))
        image.save(out, format=fmt)
        return base64.b64encode(out.getvalue()).decode("ascii")


def adapter(tmp_path, monkeypatch, answer, requests):
    def exchange(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(exchange), **kwargs))
    return ModelAdapters(Settings(data_dir=tmp_path, provider_mode="local", vision_base_url="http://127.0.0.1:1/v1"))


def persist(tmp_path, summary):
    with closing(DomainMemoryStore(tmp_path / "private.db")) as private, closing(DomainMemoryStore(tmp_path / "public.db")) as public:
        s = PresenceSession(private, public)
        assert s.begin_observation("picture", "物品", epoch=1)
        assert s.store_observation_candidate("picture", 1, summary, "仅供当轮播放")
        assert s.commit_observation("picture", epoch=1, require_server_candidate=True)
    with closing(DomainMemoryStore(tmp_path / "private.db")) as reopened:
        return reopened.count()


@pytest.mark.parametrize(("kind", "fmt"), [("black", "JPEG"), ("blank", "PNG"), ("wash", "JPEG")])
def test_uninformative_frame_is_not_sent_even_with_a_category_hint(tmp_path, monkeypatch, kind, fmt):
    requests = []
    a = adapter(tmp_path, monkeypatch, "一只蓝色杯子。", requests)
    result = asyncio.run(a.inspect_object("杯子", crop(kind, fmt)))
    assert not requests
    assert "不确定" in result.summary
    assert persist(tmp_path, result.summary) == 0


@pytest.mark.parametrize("summary", [
    "这张照片旋转了90度，由于清晰度不足，无法准确判断其品牌。", "无法判断", "无法准确判断",
    "难以辨认", "难以判断", "难以识别", "画面过暗", "画面太暗", "画面全黑", "画面纯黑", "画面空白",
])
def test_uncertain_server_candidate_stays_out_of_reopened_private_store(tmp_path, summary):
    assert persist(tmp_path, summary) == 0
    with closing(DomainMemoryStore(tmp_path / "private.db")) as reopened:
        assert summary not in "\n".join(reopened._conn.iterdump())


@pytest.mark.parametrize(("answer", "fact_count"), [("一只蓝色的杯子。", 1), ("照片里可能有杯子，但难以辨认。", 0)])
def test_visible_frame_uses_abstention_prompt_and_preserves_confident_observations(tmp_path, monkeypatch, answer, fact_count):
    calls = []
    a = adapter(tmp_path, monkeypatch, answer, calls)
    result = asyncio.run(a.inspect_object("物品", crop("object", "PNG")))
    assert len(calls) == 1
    text, image = calls[0]["messages"][0]["content"]
    assert all(word in text["text"] for word in ("全黑", "过暗", "空白", "模糊", "不确定", "猜测"))
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert result.summary == (answer if fact_count else "不确定")
    assert persist(tmp_path, result.summary) == fact_count
