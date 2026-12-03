"""抗截断 / 假流式 / 模型名解析的单元测试。"""

from __future__ import annotations

import pytest

from aistudio_api.api.response_models import (
    GeminiCandidateResponse,
    GeminiContentResponse,
    GeminiGenerateContentResponse,
    GeminiPartResponse,
    GeminiUsageMetadata,
)
from aistudio_api.api.schemas import (
    GeminiGenerateContentRequest,
)
from aistudio_api.application.enhancements import (
    apply_flags_to_request,
    resolve_flags,
    split_model_flags,
    split_text_for_stream,
)
from aistudio_api.infrastructure.gateway.model_discovery import ModelDiscoveryService


def _resp(
    text: str, finish: str, *, prompt: int = 10, completion: int = 20
) -> GeminiGenerateContentResponse:
    return GeminiGenerateContentResponse(
        candidates=[
            GeminiCandidateResponse(
                content=GeminiContentResponse(parts=[GeminiPartResponse(text=text)]),
                finishReason=finish,
            )
        ],
        usageMetadata=GeminiUsageMetadata(
            promptTokenCount=prompt,
            candidatesTokenCount=completion,
            thoughtsTokenCount=0,
            totalTokenCount=prompt + completion,
        ),
        modelVersion="models/synthetic",
        responseId="rid",
    )






def test_split_model_flags_strips_suffixes():
    base, flags, hits = split_model_flags("gemini-3.8-flash-nt-fake")
    assert base == "gemini-3.8-flash"
    assert flags == {"anti_truncation": True, "fake_stream": True}
    assert hits == ["-fake", "-nt"]

    base, flags, _ = split_model_flags("gemini-3.8-flash-no-nt")
    assert base == "gemini-3.8-flash"
    assert flags == {"anti_truncation": False}


def test_resolve_flags_precedence(monkeypatch):
    monkeypatch.setattr(
        "aistudio_api.application.enhancements._config_section",
        lambda: (
            {
                "enabled": True,
                "ignore_client_max_tokens": True,
            },
            {"enabled": False, "chunk_chars": 8, "chunk_delay_ms": 0},
        ),
    )
    flags = resolve_flags(model_id="gemini-3.8-flash")
    assert flags.anti_truncation is True
    assert flags.fake_stream is False

    # 模型名后缀覆盖
    flags = resolve_flags(model_id="gemini-3.8-flash-fake-no-nt")
    assert flags.fake_stream is True
    assert flags.anti_truncation is False
    assert flags.model_hint == "gemini-3.8-flash"

    # 请求体字段优先级最高
    flags = resolve_flags(
        model_id="gemini-3.8-flash",
        payload={
            "fake_stream": True,
            "anti_truncation": False,
            "fake_stream_chunk_chars": 4,
        },
    )
    assert flags.fake_stream is True
    assert flags.anti_truncation is False
    assert flags.chunk_chars == 4


def test_apply_flags_drops_max_tokens():
    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"maxOutputTokens": 64},
        }
    )
    # 只有显式点名 -抗截断 才清掉客户端上限
    flags = resolve_flags(model_id="gemini-3.8-flash-抗截断")
    stripped = apply_flags_to_request(req, flags)
    assert stripped.generationConfig.maxOutputTokens is None  # type: ignore[union-attr]

    # 真流式 / 假流式 / 基础名一律原样透传，不动客户的 max_tokens
    for model_id in (
        "gemini-3.8-flash",
        "gemini-3.8-flash-流式",
        "gemini-3.8-flash-假流式",
    ):
        untouched = apply_flags_to_request(req, resolve_flags(model_id=model_id))
        assert untouched.generationConfig.maxOutputTokens == 64  # type: ignore[union-attr]

    kept = resolve_flags(
        model_id="gemini-3.8-flash-抗截断", payload={"anti_truncation": False}
    )
    unchanged = apply_flags_to_request(req, kept)
    assert unchanged.generationConfig.maxOutputTokens == 64  # type: ignore[union-attr]




def test_split_text_for_stream_is_lossless_and_chunked():
    text = "杭州是一座历史悠久的城市🌉，西湖闻名天下。"
    chunks = split_text_for_stream(text, 6)
    assert "".join(chunks) == text
    assert all(len(chunk) <= 6 for chunk in chunks)


@pytest.mark.asyncio
async def test_resolve_available_model_maps_legacy_and_openai_names(monkeypatch):
    service = ModelDiscoveryService()

    async def fake_models(*_args, **_kwargs):
        return [
            {"id": "models/gemini-3.8-flash"},
            {"id": "models/gemini-flash-latest"},
            {"id": "models/gemini-4-argon"},
        ]

    monkeypatch.setattr(service, "get_models", fake_models)

    resolved, note = await service.resolve_available_model("gemini-3.8-flash")
    assert resolved == "gemini-3.8-flash"
    assert note is None

    resolved, note = await service.resolve_available_model("gemini-3.7-flash")
    assert resolved == "gemini-3.8-flash"
    assert note and note.startswith("alias:")

    resolved, note = await service.resolve_available_model("gpt-4o")
    assert resolved == "gemini-3.8-flash"

    resolved, note = await service.resolve_available_model("who-knows-what")
    assert resolved == "gemini-flash-latest"
    assert note and note.startswith("fallback:")


def test_model_variants_expose_three_flavors():
    from aistudio_api.application.enhancements import build_model_variants

    base = [{"id": "models/gemini-3.8-flash", "displayName": "Gemini 3.8 Flash"}]
    gemini_variants = build_model_variants(base, prefix_models=True)
    ids = [str(item["id"]) for item in gemini_variants]
    # 每个基础模型恰好三个变体，不额外列基础名
    assert ids == [
        "models/gemini-3.8-flash-流式",
        "models/gemini-3.8-flash-假流式",
        "models/gemini-3.8-flash-抗截断",
    ]
    assert len(gemini_variants) == 3
    labels = [str(item["displayName"]) for item in gemini_variants]
    assert any("流式" in label for label in labels)
    assert any("假流式" in label for label in labels)
    assert any("抗截断" in label for label in labels)

    openai_variants = build_model_variants(base, prefix_models=False)
    assert [str(item["id"]) for item in openai_variants] == [
        "gemini-3.8-flash-流式",
        "gemini-3.8-flash-假流式",
        "gemini-3.8-flash-抗截断",
    ]


def test_stream_suffix_forces_real_stream():
    # 中文后缀（对外）与英文后缀（兼容）都要能识别
    base_zh, flags_zh, _ = split_model_flags("gemini-3.8-flash-流式")
    assert base_zh == "gemini-3.8-flash"
    assert flags_zh == {"fake_stream": False, "force_stream": True}

    base, flags, hits = split_model_flags("gemini-3.8-flash-stream")
    assert base == "gemini-3.8-flash"
    assert flags == {"fake_stream": False, "force_stream": True}
    assert hits == ["-stream"]

    resolved = resolve_flags(model_id="gemini-3.8-flash-stream")
    assert resolved.force_stream is True
    assert resolved.fake_stream is False

    resolved_nt = resolve_flags(model_id="gemini-4-neon-抗截断")
    assert resolved_nt.anti_truncation is True
    assert resolved_nt.fake_stream is False

    resolved_fake = resolve_flags(model_id="gemini-4-neon-假流式")
    assert resolved_fake.fake_stream is True
    assert resolved_fake.force_stream is False




@pytest.mark.asyncio
async def test_duplicate_slash_path_is_normalized():
    import httpx

    from aistudio_api.api.app import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/v1//models")
    assert response.status_code == 200
    assert response.json()["object"] == "list"


@pytest.mark.asyncio
async def test_openai_stream_keepalive_and_disconnect_marks_activity_aborted(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.api import routes_openai
    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(routes_openai, "_SSE_KEEPALIVE_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    client.prepare_request = AsyncMock(
        return_value=PreparedRequest(
            url="https://example.test/rpc", headers={}, body="[]", ctx=context
        )
    )

    closed = asyncio.Event()
    stay_pending = asyncio.Event()

    async def slow_stream(**_kwargs):
        try:
            await stay_pending.wait()
            yield "body", "never"
        finally:
            closed.set()

    client.stream_generate_content = MagicMock(side_effect=slow_stream)

    disconnected = False

    class FakeRequest:
        class url:
            path = "/v1/chat/completions"

        method = "POST"

        async def is_disconnected(self) -> bool:
            return disconnected

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    )
    gemini_resp = await gemini.handle_gemini_generate_content(
        "gemini-4-neon-流式",
        req,
        client,
        stream=True,
        flags=resolve_flags(model_id="gemini-4-neon-流式"),
    )
    fake_req = FakeRequest()
    openai_resp = routes_openai._build_stream_response(
        gemini_response=gemini_resp,
        requested_model="gemini-4-neon-流式",
        include_usage=False,
        request=fake_req,  # type: ignore[arg-type]
    )
    iterator = openai_resp.body_iterator
    try:
        first_chunk = await asyncio.wait_for(iterator.__anext__(), timeout=0.5)
        assert first_chunk.startswith("data: ")
        assert '"content": ""' in first_chunk
        assert activity_log.active_count() == 1

        disconnected = True
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(iterator.__anext__(), timeout=0.5)

        assert closed.is_set()
        assert activity_log.active_count() == 0
        assert activity_log.snapshot()["items"][0]["status"] == "aborted"
    finally:
        await iterator.aclose()
        activity_log.clear()


@pytest.mark.asyncio
async def test_fake_stream_keepalive_and_disconnect_cancels_generation(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.api import routes_openai
    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(routes_openai, "_SSE_KEEPALIVE_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    client.prepare_request = AsyncMock(
        return_value=PreparedRequest(
            url="https://example.test/rpc", headers={}, body="[]", ctx=context
        )
    )

    cancelled = asyncio.Event()
    stay_pending = asyncio.Event()

    async def slow_generate(**_kwargs):
        try:
            await stay_pending.wait()
        finally:
            cancelled.set()

    client.generate_content = AsyncMock(side_effect=slow_generate)

    disconnected = False

    class FakeRequest:
        class url:
            path = "/v1/chat/completions"

        method = "POST"

        async def is_disconnected(self) -> bool:
            return disconnected

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    )
    resp = await routes_openai._fake_stream_response(
        client=client,
        gemini_req=req,
        model_id="gemini-4-neon",
        requested_model="gemini-4-neon-抗截断",
        flags=resolve_flags(model_id="gemini-4-neon-抗截断"),
        include_usage=False,
        request=FakeRequest(),  # type: ignore[arg-type]
    )
    iterator = resp.body_iterator
    try:
        first_chunk = await asyncio.wait_for(iterator.__anext__(), timeout=0.5)
        assert first_chunk.startswith("data: ")
        assert '"content": ""' in first_chunk
        assert activity_log.active_count() == 1

        disconnected = True
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(iterator.__anext__(), timeout=0.5)

        assert cancelled.is_set()
        assert activity_log.active_count() == 0
        assert activity_log.snapshot()["items"][0]["status"] == "aborted"
    finally:
        await iterator.aclose()
        activity_log.clear()


@pytest.mark.asyncio
async def test_fake_stream_emits_full_text_in_single_chunk_without_tool(monkeypatch):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.api import routes_openai
    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.domain.models import Candidate, ModelOutput
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    captured_models = []

    async def fake_prepare(**kwargs):
        captured_models.append(kwargs.get("model"))
        return PreparedRequest(
            url="https://example.test/rpc", headers={}, body="[]", ctx=context
        )

    client.prepare_request = AsyncMock(side_effect=fake_prepare)
    client.generate_content = AsyncMock(
        return_value=ModelOutput(
            candidates=[
                Candidate(
                    text="这是一次性返回的完整假流式正文，不应被切成很多小块。",
                    finish_reason=1,
                )
            ],
            usage={"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17},
        )
    )

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    )
    flags = resolve_flags(model_id="gemini-4-neon-假流式-不抗截断")
    assert flags.fake_stream is True
    assert flags.anti_truncation is False

    resp = await routes_openai._fake_stream_response(
        client=client,
        gemini_req=req,
        model_id="gemini-4-neon",
        requested_model="gemini-4-neon-假流式",
        flags=flags,
        include_usage=False,
    )
    events: list[str] = []
    async for raw in resp.body_iterator:
        events.append(raw if isinstance(raw, str) else raw.decode("utf-8"))

    content_chunks = []
    for item in events:
        if item.startswith("data: ") and not item.startswith("data: [DONE]"):
            payload = json.loads(item[6:])
            delta = (payload.get("choices") or [{}])[0].get("delta") or {}
            if "content" in delta:
                content_chunks.append(delta["content"])
    assert content_chunks == ["这是一次性返回的完整假流式正文，不应被切成很多小块。"]
    assert captured_models
    activity_log.clear()


def test_sum_usage_accumulates():
    from aistudio_api.application.enhancements import sum_usage

    total = sum_usage(
        [
            GeminiUsageMetadata(
                promptTokenCount=10,
                candidatesTokenCount=20,
                thoughtsTokenCount=0,
                totalTokenCount=30,
            ),
            GeminiUsageMetadata(
                promptTokenCount=5,
                candidatesTokenCount=7,
                thoughtsTokenCount=0,
                totalTokenCount=12,
            ),
        ]
    )
    assert total.promptTokenCount == 15
    assert total.candidatesTokenCount == 27
    assert total.totalTokenCount == 42

def test_anti_truncation_injects_output_tool():
    """抗截断＝正文塞进 output_text 的 content 参数，并补一条输出通道要求。"""

    from aistudio_api.application.enhancements import (
        inject_output_instruction,
        inject_output_tool,
    )

    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "写长文"}]}],
            "generationConfig": {"maxOutputTokens": 128},
        }
    )
    flags = resolve_flags(model_id="gemini-3.8-flash-抗截断")
    after_flags = apply_flags_to_request(req, flags)
    assert after_flags.generationConfig.maxOutputTokens is None  # type: ignore[union-attr]

    injected, tool = inject_output_tool(after_flags, flags)
    assert tool == "output_text"
    assert injected.tools is not None
    declaration = injected.tools[0].functionDeclarations[0]
    assert declaration["name"] == "output_text"
    properties = (declaration.get("parameters") or {})["properties"]
    assert "content" in properties
    assert injected.toolConfig is not None
    calling = injected.toolConfig["functionCallingConfig"]
    assert calling["allowedFunctionNames"] == ["output_text"]

    with_instruction = inject_output_instruction(injected, flags)
    assert with_instruction.systemInstruction is not None
    assert "output_text" in (with_instruction.systemInstruction.parts[-1].text or "")

    # 原本的对话内容一字不动（只多出工具与一条系统规则）
    assert len(with_instruction.contents) == 1
    assert with_instruction.contents[0].parts[0].text == "写长文"  # type: ignore[index]


def test_stream_and_fake_stream_requests_untouched():
    """真流式 / 假流式 / 基础名：不注入工具、不改 max_tokens、不动 systemInstruction。"""

    from aistudio_api.application.enhancements import (
        inject_output_instruction,
        inject_output_tool,
    )

    base = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "systemInstruction": {"role": "system", "parts": [{"text": "你是助手"}]},
        "generationConfig": {"maxOutputTokens": 512},
    }
    for model_id in (
        "gemini-3.8-flash",
        "gemini-3.8-flash-流式",
        "gemini-3.8-flash-假流式",
        "gemini-3.8-flash-不抗截断",
    ):
        req = GeminiGenerateContentRequest.model_validate(base)
        flags = resolve_flags(model_id=model_id)
        adjusted = apply_flags_to_request(req, flags)
        assert adjusted.model_dump() == req.model_dump(), model_id
        injected, tool = inject_output_tool(adjusted, flags)
        assert tool is None, model_id
        assert injected.model_dump() == req.model_dump(), model_id
        assert inject_output_instruction(injected, flags).model_dump() == req.model_dump()


def test_anti_truncation_skips_when_client_uses_tools():
    """客户端自带 tools 时不抢工具位，请求原样透传。"""

    from aistudio_api.application.enhancements import inject_output_tool

    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "查天气"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {"name": "get_weather", "description": "查询天气"}
                    ]
                }
            ],
        }
    )
    flags = resolve_flags(model_id="gemini-3.8-flash-抗截断")
    injected, tool = inject_output_tool(req, flags)
    assert tool is None
    assert injected.model_dump() == req.model_dump()


def test_unwrap_output_tool_returns_plain_text():
    from aistudio_api.application.enhancements import (
        args_to_text,
        output_tool_text,
        unwrap_output_tool,
    )

    resp = GeminiGenerateContentResponse(
        candidates=[
            GeminiCandidateResponse(
                content=GeminiContentResponse(
                    parts=[
                        GeminiPartResponse(
                            functionCall={
                                "name": "output_text",
                                "args": {"content": "完整正文内容"},
                            },
                            thoughtSignature="sig",
                        )
                    ]
                ),
                finishReason="MAX_TOKENS",
            )
        ]
    )
    assert output_tool_text(resp, "output_text") == "完整正文内容"
    unwrapped = unwrap_output_tool(resp, "output_text")
    parts = unwrapped.candidates[0].content.parts
    assert len(parts) == 1
    assert parts[0].text == "完整正文内容"
    assert parts[0].functionCall is None
    assert parts[0].thoughtSignature == "sig"
    assert unwrapped.candidates[0].finishReason == "STOP"

    # 参数兼容：JSON 字符串 / 裸字符串 / dict
    assert args_to_text('{"content":"abc"}') == "abc"
    assert args_to_text("abc") == "abc"
    assert args_to_text({"text": "xyz"}) == "xyz"


@pytest.mark.asyncio
async def test_anti_truncation_stream_is_synthesized_from_tool_arguments(monkeypatch):
    """抗截断流式：上游一次非流式调用，正文从 content 参数取出后切成 SSE。"""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.domain.models import Candidate, ModelOutput
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    client.prepare_request = AsyncMock(
        return_value=PreparedRequest(
            url="https://example.test/rpc", headers={}, body="[]", ctx=context
        )
    )

    complete_text = "塞进函数参数里的完整正文，不续写、不重跑。"

    async def must_not_stream(**_kwargs):
        raise AssertionError("抗截断不应再走真流式上游")

    client.stream_generate_content = MagicMock(side_effect=must_not_stream)
    client.generate_content = AsyncMock(
        return_value=ModelOutput(
            candidates=[
                Candidate(
                    text="",
                    finish_reason=1,
                    function_calls=[
                        {"name": "output_text", "args": {"content": complete_text}}
                    ],
                )
            ],
            usage={"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
        )
    )

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "写长文"}]}]}
    )
    flags = resolve_flags(model_id="gemini-4-neon-抗截断")

    streaming_resp = await gemini.handle_gemini_generate_content(
        "gemini-4-neon-抗截断", req, client, stream=True, flags=flags
    )
    body_parts: list[str] = []
    async for raw in streaming_resp.body_iterator:
        line = raw if isinstance(raw, str) else raw.decode("utf-8")
        if line.startswith("data: "):
            obj = json.loads(line[6:])
            for part in (
                ((obj.get("candidates") or [{}])[0].get("content") or {}).get("parts")
                or []
            ):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    body_parts.append(part["text"])

    assert "".join(body_parts) == complete_text
    assert client.generate_content.await_count == 1
    assert activity_log.snapshot()["items"][0]["mode"] == "抗截断"
    activity_log.clear()


@pytest.mark.asyncio
async def test_anti_truncation_single_call_no_continuation(monkeypatch):
    """端到端：抗截断请求体带 output_text，正文解包，finish=MAX_TOKENS 也只调一次。"""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.api import routes_openai
    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.domain.models import Candidate, ModelOutput
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.gateway.wire_codec import encode_request_body
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(
        gemini, "resolve_model_path", AsyncMock(return_value="models/gemini-4-neon")
    )
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    captured_wires: list[list[object]] = []

    async def fake_prepare(**kwargs):
        wire_json = encode_request_body(
            model=kwargs.get("model") or "models/gemini-4-neon",
            contents=kwargs.get("contents"),
            system_instruction=kwargs.get("system_instruction"),
            system_instruction_content=kwargs.get("system_instruction_content"),
            tools=kwargs.get("tools"),
            tool_config=kwargs.get("tool_config"),
            safety_settings=kwargs.get("safety_settings"),
            temperature=kwargs.get("temperature"),
            top_p=kwargs.get("top_p"),
            top_k=kwargs.get("top_k"),
            max_tokens=kwargs.get("max_tokens"),
            generation_config_overrides=kwargs.get("generation_config_overrides"),
            snapshot="SNAP",
        )
        captured_wires.append(json.loads(wire_json))
        return PreparedRequest(
            url="https://example.test/rpc",
            headers={},
            body=wire_json,
            model=kwargs.get("model") or "models/gemini-4-neon",
            ctx=context,
        )

    expected_text = "完整抗截断输出：第一段。\n\n第二段结束。"

    client.prepare_request = AsyncMock(side_effect=fake_prepare)
    client.generate_content = AsyncMock(
        return_value=ModelOutput(
            candidates=[
                Candidate(
                    text="",
                    finish_reason=2,
                    function_calls=[
                        {"name": "output_text", "args": {"content": expected_text}}
                    ],
                )
            ],
            usage={"prompt_tokens": 1234, "completion_tokens": 567, "total_tokens": 1801},
            model="models/gemini-4-neon",
            response_id="rid-neon",
        )
    )

    payload = {
        "model": "gemini-4-neon-抗截断",
        "stream": False,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": "你是长篇故事助手。"},
            {"role": "user", "content": "请写出完整的故事。"},
        ],
    }

    class FakeRequest:
        class url:
            path = "/v1/chat/completions"

        method = "POST"

        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

        async def is_disconnected(self) -> bool:
            return False

    resp = await routes_openai.chat_completions(FakeRequest(payload), client)  # type: ignore[arg-type]
    data = json.loads(resp.body.decode("utf-8"))
    assert data["choices"][0]["message"]["content"] == expected_text
    assert "tool_calls" not in data["choices"][0]["message"]
    assert data["choices"][0]["finish_reason"] == "stop"

    # 只发一次上游请求（不续写）
    assert client.generate_content.await_count == 1

    wire = captured_wires[-1]
    assert wire[0] == "models/gemini-4-neon"
    # 客户端 max_tokens 被清掉
    assert len(wire[3]) < 4 or wire[3][3] is None
    dumped = json.dumps(wire, ensure_ascii=False)
    assert "output_text" in dumped
    assert "你是长篇故事助手。" in dumped

    snap = activity_log.snapshot(limit=5)
    assert snap["items"][0]["prompt_tokens"] == 1234
    assert snap["items"][0]["completion_tokens"] == 567
    activity_log.clear()


def test_pure_stream_and_pure_fake_stream_flags(monkeypatch):
    """-流式 永远是单纯真流式，-假流式 永远是单纯假流式，都不开启抗截断。"""
    monkeypatch.setattr(
        "aistudio_api.application.enhancements._config_section",
        lambda: (
            {"enabled": True, "ignore_client_max_tokens": True},
            {"enabled": True, "chunk_chars": 16, "chunk_delay_ms": 0},
        ),
    )

    f_stream = resolve_flags(
        model_id="gemini-4-hydrogen-流式", payload={"fake_stream": True}
    )
    assert f_stream.force_stream is True
    assert f_stream.fake_stream is False
    assert f_stream.anti_truncation is False
    assert f_stream.explicit_anti_truncation is False

    f_fake = resolve_flags(model_id="gemini-4-hydrogen-假流式")
    assert f_fake.fake_stream is True
    assert f_fake.force_stream is False
    assert f_fake.anti_truncation is False
    assert f_fake.explicit_anti_truncation is False


@pytest.mark.asyncio
async def test_gemini_native_variant_suffix_strips_before_resolve_and_keeps_thoughts(
    monkeypatch,
):
    """Gemini 原生接口带 -流式 / -假流式 时正确解析基础模型，假流式保留思考链。"""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.application import api_service_gemini as gemini
    from aistudio_api.domain.models import Candidate, ModelOutput
    from aistudio_api.infrastructure.gateway.client import (
        AIStudioClient,
        PreparedRequest,
    )
    from aistudio_api.infrastructure.gateway.model_discovery import model_discovery
    from aistudio_api.infrastructure.gateway.session import SessionContext
    from aistudio_api.infrastructure.utils import activity_log

    activity_log.clear()
    monkeypatch.setattr(gemini, "ensure_active_account", AsyncMock())
    monkeypatch.setattr(gemini.runtime_state, "account_service", None)
    monkeypatch.setattr(
        model_discovery,
        "_cached_models",
        [{"id": "gemini-4-hydrogen", "displayName": "Gemini 4 Hydrogen"}],
    )
    monkeypatch.setattr(model_discovery, "_last_fetched_at", 1e12)
    monkeypatch.setattr(model_discovery, "_is_fallback", False)

    context = SessionContext(cookies={"SID": "synthetic_sid"})
    client = MagicMock(spec=AIStudioClient)
    prepared_models: list[str] = []
    prepared_overrides: list[object] = []

    async def fake_prepare(**kwargs):
        prepared_models.append(str(kwargs.get("model")))
        prepared_overrides.append(kwargs.get("generation_config_overrides"))
        return PreparedRequest(
            url="https://example.test/rpc",
            headers={},
            body="[]",
            model=str(kwargs.get("model")),
            ctx=context,
        )

    client.prepare_request = AsyncMock(side_effect=fake_prepare)
    client.generate_content = AsyncMock(
        return_value=ModelOutput(
            candidates=[
                Candidate(
                    text="最终回答",
                    thinking="先思考一步",
                    finish_reason=1,
                )
            ],
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            model="gemini-4-hydrogen",
        )
    )

    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH"}},
        }
    )
    resp = await gemini.handle_gemini_generate_content(
        "models/gemini-4-hydrogen-假流式", req, client, stream=True
    )
    events: list[dict[str, object]] = []
    async for raw in resp.body_iterator:
        line = raw if isinstance(raw, str) else raw.decode("utf-8")
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))

    assert prepared_models == ["models/gemini-4-hydrogen"]
    assert prepared_overrides == [{"thinking_config": [1, None, None, 3]}]
    all_parts = [
        part
        for ev in events
        for cand in (ev.get("candidates") or [])
        for part in ((cand.get("content") or {}).get("parts") or [])
    ]
    assert any(p.get("thought") is True and p.get("text") == "先思考一步" for p in all_parts)
    assert any(not p.get("thought") and p.get("text") == "最终回答" for p in all_parts)
    assert activity_log.snapshot(limit=5)["items"][0]["mode"] == "假流式"
    activity_log.clear()
