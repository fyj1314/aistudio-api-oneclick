"""Regression tests for trailing model-turn retry fix and SSE timeout notification."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from fastapi.responses import StreamingResponse

from aistudio_api.api import routes_openai
from aistudio_api.api.schemas import (
    GeminiContent,
    GeminiGenerateContentRequest,
    GeminiPart,
)
from aistudio_api.application.chat_service import normalize_gemini_request
from aistudio_api.application.enhancements import EnhancementFlags
from aistudio_api.application.openai_compat import (
    openai_error_payload,
    openai_request_to_gemini,
)
from aistudio_api.infrastructure.gateway.client import AIStudioClient


def test_openai_request_ending_with_assistant_appends_user_turn() -> None:
    payload = {
        "model": "gemini-3.8-flash",
        "messages": [
            {"role": "system", "content": "You are a storyteller."},
            {"role": "user", "content": "开始故事"},
            {"role": "assistant", "content": "从前有座山"},
        ],
    }
    req = openai_request_to_gemini(payload, "gemini-3.8-flash")
    assert len(req.contents) == 3
    assert req.contents[0].role == "user"
    assert req.contents[1].role == "model"
    assert req.contents[2].role == "user"
    assert req.contents[2].parts[0].text == "请继续。"


def test_normalize_gemini_request_ending_with_model_appends_user_turn() -> None:
    req = GeminiGenerateContentRequest(
        contents=[
            GeminiContent(role="user", parts=[GeminiPart(text="hi")]),
            GeminiContent(role="model", parts=[GeminiPart(text="hello")]),
        ]
    )
    normalized = normalize_gemini_request(req, "gemini-3.8-flash")
    assert len(normalized.contents) == 3
    assert normalized.contents[-1].role == "user"
    assert normalized.contents[-1].parts[0].text == "请继续。"


def test_openai_error_payload_maps_timeout_error_to_504() -> None:
    status, body = openai_error_payload(TimeoutError("upstream timed out"))
    assert status == 504
    assert body["error"]["type"] == "timeout_error"
    assert "timed out" in body["error"]["message"]


@pytest.mark.asyncio
async def test_stream_response_emits_visible_timeout_notice_and_terminates(
    monkeypatch,
) -> None:
    monkeypatch.setattr(routes_openai, "_SSE_KEEPALIVE_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(routes_openai, "_STREAM_IDLE_TIMEOUT_SECONDS", 0.05)

    async def stalled_upstream():
        await asyncio.sleep(10)
        yield "data: {}\n\n"

    resp = routes_openai._build_stream_response(
        gemini_response=StreamingResponse(
            stalled_upstream(), media_type="text/event-stream"
        ),
        requested_model="gemini-3.8-flash",
        include_usage=False,
    )

    frames = []
    async for raw in resp.body_iterator:
        text = raw if isinstance(raw, str) else bytes(raw).decode("utf-8")
        frames.append(text)

    joined = "".join(frames)
    assert "[超时中断提醒]" in joined
    assert '"finish_reason": "stop"' in joined
    assert '"type": "timeout_error"' in joined
    assert "data: [DONE]" in joined


@pytest.mark.asyncio
async def test_fake_stream_response_emits_visible_timeout_notice_and_terminates(
    monkeypatch,
) -> None:
    monkeypatch.setattr(routes_openai, "_SSE_KEEPALIVE_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(routes_openai, "_STREAM_IDLE_TIMEOUT_SECONDS", 0.05)

    async def slow_generate(*_args, **_kwargs):
        await asyncio.sleep(10)

    monkeypatch.setattr(
        "aistudio_api.application.api_service_gemini.generate_complete",
        slow_generate,
    )

    req = GeminiGenerateContentRequest(
        contents=[GeminiContent(role="user", parts=[GeminiPart(text="hi")])]
    )
    resp = await routes_openai._fake_stream_response(
        client=MagicMock(spec=AIStudioClient),
        gemini_req=req,
        model_id="gemini-3.8-flash",
        requested_model="gemini-3.8-flash-假流式",
        flags=EnhancementFlags(fake_stream=True),
        include_usage=False,
    )

    payloads = []
    saw_done = False
    async for raw in resp.body_iterator:
        text = raw if isinstance(raw, str) else bytes(raw).decode("utf-8")
        for line in text.splitlines():
            if line.startswith("data: "):
                data = line[6:].strip()
                if data == "[DONE]":
                    saw_done = True
                else:
                    payloads.append(json.loads(data))

    assert saw_done is True
    contents = [
        p["choices"][0]["delta"].get("content", "")
        for p in payloads
        if p.get("choices")
    ]
    assert any("[超时中断提醒]" in c for c in contents)
    assert any(
        p["choices"][0].get("finish_reason") == "stop"
        for p in payloads
        if p.get("choices")
    )
    assert any(
        isinstance(p.get("error"), dict)
        and p["error"].get("type") == "timeout_error"
        for p in payloads
    )
