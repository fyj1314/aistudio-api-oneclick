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
    merge_responses,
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


def test_output_tool_unwrap_returns_plain_text():
    from aistudio_api.application.enhancements import (
        apply_output_tool_result,
        args_to_text,
        inject_output_instruction,
        inject_output_tool,
    )

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "写长文"}]}]}
    )
    flags = resolve_flags(model_id="gemini-3.8-flash-nt")
    flags.mode = "tool_output"
    new_req, tool = inject_output_tool(req, flags)
    assert tool == "reply"
    assert new_req.tools is not None
    assert new_req.toolConfig == {
        "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["reply"]}
    }
    declarations = new_req.tools[0].functionDeclarations or []
    assert declarations[0]["name"] == "reply"
    assert "text" in (declarations[0].get("parameters") or {})["properties"]

    with_instruction = inject_output_instruction(new_req, flags)
    with_instruction_twice = inject_output_instruction(with_instruction, flags)
    assert with_instruction.systemInstruction is not None
    assert "reply" in (with_instruction.systemInstruction.parts[-1].text or "")
    assert len(with_instruction_twice.systemInstruction.parts) == len(
        with_instruction.systemInstruction.parts
    )

    resp = GeminiGenerateContentResponse(
        candidates=[
            GeminiCandidateResponse(
                content=GeminiContentResponse(
                    parts=[
                        GeminiPartResponse(
                            functionCall={
                                "name": "reply",
                                "args": {"text": "完整正文内容"},
                            },
                            thoughtSignature="sig",
                        )
                    ]
                ),
                finishReason="STOP",
            )
        ]
    )
    unwrapped = apply_output_tool_result(resp, tool)
    parts = unwrapped.candidates[0].content.parts
    assert len(parts) == 1
    assert parts[0].text == "完整正文内容"
    assert parts[0].functionCall is None
    assert unwrapped.candidates[0].finishReason == "STOP"

    # 参数兼容：JSON 字符串 / 裸字符串
    assert args_to_text('{"content":"abc"}') == "abc"
    assert args_to_text("abc") == "abc"
    assert args_to_text({"text": "xyz"}) == "xyz"


def test_text_mode_does_not_inject_tool():
    from aistudio_api.application.enhancements import inject_output_tool

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    )
    flags = resolve_flags(
        model_id="gemini-3.8-flash-nt", payload={"anti_truncation_mode": None}
    )
    flags.mode = "text"
    unchanged, tool = inject_output_tool(req, flags)
    assert tool is None
    assert unchanged.tools is None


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
                "max_rounds": 2,
                "continue_prompt": "继续",
                "ignore_client_max_tokens": True,
            },
            {"enabled": False, "chunk_chars": 8, "chunk_delay_ms": 0},
        ),
    )
    flags = resolve_flags(model_id="gemini-3.8-flash")
    assert flags.anti_truncation is True
    assert flags.max_rounds == 2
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
    flags = resolve_flags(model_id="gemini-3.8-flash")
    stripped = apply_flags_to_request(req, flags)
    assert stripped.generationConfig.maxOutputTokens is None  # type: ignore[union-attr]

    # 正常的 maxOutputTokens (>= 1024) 必须保留，防止无上限生成导致耗时翻倍
    normal_req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"maxOutputTokens": 4096},
        }
    )
    flags_with_thinking = resolve_flags(
        model_id="gemini-3.8-flash-抗截断",
        payload={"anti_truncation_thinking_level": "low"},
    )
    preserved = apply_flags_to_request(normal_req, flags_with_thinking)
    assert preserved.generationConfig.maxOutputTokens == 4096  # type: ignore[union-attr]
    assert preserved.generationConfig.reasoningEffort == "low"  # type: ignore[union-attr]

    kept = resolve_flags(
        model_id="gemini-3.8-flash", payload={"anti_truncation": False}
    )
    unchanged = apply_flags_to_request(req, kept)
    assert unchanged.generationConfig.maxOutputTokens == 64  # type: ignore[union-attr]


def test_merge_responses_concatenates_and_sums_usage():
    merged = merge_responses(
        [
            _resp("第一段", "MAX_TOKENS", prompt=10, completion=20),
            _resp("第二段", "STOP", prompt=5, completion=7),
        ]
    )
    text = "".join(part.text or "" for part in merged.candidates[0].content.parts)
    assert text == "第一段第二段"
    assert merged.candidates[0].finishReason == "STOP"
    assert merged.usageMetadata is not None
    assert merged.usageMetadata.promptTokenCount == 15
    assert merged.usageMetadata.candidatesTokenCount == 27
    assert merged.usageMetadata.totalTokenCount == 42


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
    # 中文后缀（对外）与英文后缀（兼容）都要能识别，且 -流式 必须关闭抗截断工具注入，保证真流式直通
    base_zh, flags_zh, _ = split_model_flags("gemini-3.8-flash-流式")
    assert base_zh == "gemini-3.8-flash"
    assert flags_zh == {
        "fake_stream": False,
        "force_stream": True,
        "anti_truncation": False,
    }

    base, flags, hits = split_model_flags("gemini-3.8-flash-stream")
    assert base == "gemini-3.8-flash"
    assert flags == {
        "fake_stream": False,
        "force_stream": True,
        "anti_truncation": False,
    }
    assert hits == ["-stream"]

    resolved = resolve_flags(model_id="gemini-3.8-flash-stream")
    assert resolved.force_stream is True
    assert resolved.fake_stream is False
    assert resolved.anti_truncation is False

    resolved_zh = resolve_flags(model_id="gemini-4-neon-流式")
    assert resolved_zh.force_stream is True
    assert resolved_zh.fake_stream is False
    assert resolved_zh.anti_truncation is False

    resolved_nt = resolve_flags(model_id="gemini-4-neon-抗截断")
    assert resolved_nt.anti_truncation is True
    assert resolved_nt.fake_stream is False
    assert resolved_nt.force_stream is True
    assert resolved_nt.mode == "tool_output"
    assert resolved_nt.tool_name == "reply"
    assert resolved_nt.max_rounds == 0

    resolved_bridge = resolve_flags(model_id="gemini-3.8-flash[防截断]")
    assert resolved_bridge.anti_truncation is True
    assert resolved_bridge.model_hint == "gemini-3.8-flash"

    resolved_fake = resolve_flags(model_id="gemini-4-neon-假流式")
    assert resolved_fake.fake_stream is True
    assert resolved_fake.force_stream is False
    assert resolved_fake.anti_truncation is False


def test_continue_tool_carries_thought_signature():
    from aistudio_api.application.enhancements import (
        build_continue_turns,
        response_continue_signature,
    )

    resp = GeminiGenerateContentResponse(
        candidates=[
            GeminiCandidateResponse(
                content=GeminiContentResponse(
                    parts=[
                        GeminiPartResponse(text="已完成一半"),
                        GeminiPartResponse(
                            functionCall={"name": "continue_generation", "args": {}},
                            thoughtSignature="sig-abc",
                        ),
                    ]
                ),
                finishReason="STOP",
            )
        ]
    )
    assert response_continue_signature(resp, "continue_generation") == "sig-abc"
    model_turn, user_turn = build_continue_turns(
        "已完成一半", "continue_generation", "sig-abc"
    )
    call_part = model_turn.parts[-1]
    assert call_part.functionCall is not None
    assert call_part.thoughtSignature == "sig-abc"
    assert user_turn.parts[0].functionResponse is not None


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
    flags = resolve_flags(model_id="gemini-4-neon-假流式")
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


@pytest.mark.asyncio
async def test_streaming_anti_truncation_continues_on_max_tokens_in_text_mode(
    monkeypatch,
):
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.application import api_service_gemini as gemini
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
    recorded_contents: list[list[str]] = []

    async def fake_prepare(**kwargs):
        body = kwargs.get("body")
        return PreparedRequest(
            url="https://example.test/rpc",
            headers={},
            body=str(body),
            ctx=context,
        )

    original_prepare = gemini._prepare_content_request

    async def spying_prepare(cli, normalized, cached, **kwargs):
        recorded_contents.append(
            [
                "".join(str(p.text or "") for p in c.parts)
                for c in normalized.contents
            ]
        )
        return await original_prepare(cli, normalized, cached, **kwargs)

    monkeypatch.setattr(gemini, "_prepare_content_request", spying_prepare)
    client.prepare_request = AsyncMock(side_effect=fake_prepare)

    stream_round = 0

    async def fake_stream(**_kwargs):
        nonlocal stream_round
        stream_round += 1
        if stream_round == 1:
            yield ("body", "第一段")
            yield ("finish_reason", "MAX_TOKENS")
            yield ("usage", {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30})
        elif stream_round == 2:
            yield ("body", "第二段")
            yield ("finish_reason", "MAX_TOKENS")
            yield ("usage", {"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40})
        else:
            yield ("body", "第三段")
            yield ("finish_reason", "STOP")
            yield ("usage", {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30})
        yield ("done", None)

    client.stream_generate_content = fake_stream

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "写长文"}]}]}
    )
    flags = resolve_flags(model_id="gemini-4-neon-抗截断")
    flags.mode = "text"
    flags.max_rounds = 3
    assert flags.anti_truncation is True
    assert req.tools is None

    streaming_resp = await gemini.handle_gemini_generate_content(
        "gemini-4-neon-抗截断",
        req,
        client,
        stream=True,
        flags=flags,
    )
    collected_text: list[str] = []
    async for raw in streaming_resp.body_iterator:
        line = raw if isinstance(raw, str) else raw.decode("utf-8")
        if line.startswith("data: "):
            obj = json.loads(line[6:])
            for part in (
                ((obj.get("candidates") or [{}])[0].get("content") or {}).get("parts")
                or []
            ):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    collected_text.append(part["text"])

    assert "".join(collected_text) == "第一段第二段第三段"
    # 第 3 轮历史里的 model 回合只包含上一轮的「第二段」，不能重复拼入「第一段」
    assert len(recorded_contents) == 3
    assert recorded_contents[1][1] == "第一段"
    assert recorded_contents[2][1] == "第一段"
    assert recorded_contents[2][3] == "第二段"
    activity_log.clear()


def test_stream_parser_decodes_output_tool_args_incrementally():
    from aistudio_api.infrastructure.gateway.stream_parser import (
        IncrementalJSONStreamParser,
    )

    parser = IncrementalJSONStreamParser(output_tool_name="output_text")
    pieces = [
        ")]}'\n[[[[[[[[null,null,null,[\"output_text\",[[[\"content\",[null,null,\"你好\\u4e16",
        "界\\n表情\\uD83D",
        "\\uDE0A！",
        '结尾"]]]],"call_1"]],"model"],1]],null,[5,3,8],null,null,null,null,"rid_1"]]]',
    ]
    deltas: list[str] = []
    closed_chunks = []
    for idx, piece in enumerate(pieces):
        for chunk in parser.feed(piece):
            closed_chunks.append(chunk)
        delta = parser.drain_output_tool_delta()
        if idx < len(pieces) - 1:
            assert not closed_chunks
        if delta:
            deltas.append(delta)

    assert deltas == ["你好世", "界\n表情", "😊！"]
    assert len(closed_chunks) == 1

    # 双重转义 JSON 字符串格式也应逐片解码
    parser2 = IncrementalJSONStreamParser(output_tool_name="output_text")
    for p in [
        ')]}\'\n[[[[[[[[null,null,null,["output_text","{\\"content\\":\\"第一行\\\\n',
        '第二行\\"}"]],"model"],1]]]]]',
    ]:
        list(parser2.feed(p))
        d = parser2.drain_output_tool_delta()
        if d:
            deltas.append(d)
    assert deltas[-1] == "第一行\n"


@pytest.mark.asyncio
async def test_streaming_gateway_converts_output_text_tool_to_live_body_deltas():
    from aistudio_api.infrastructure.gateway.client import PreparedRequest
    from aistudio_api.infrastructure.gateway.session import GatewaySession
    from aistudio_api.infrastructure.gateway.streaming import StreamingGateway

    wire_fragments = [
        b")]}'\n[[[[[[[[null,null,null,[\"output_text\",[[[\"content\",[null,null,\"",
        b"\xe7\xac\xac\xe4\xb8\x80\xe5\x8f\xa5",
        b"\\n\xe7\xac\xac\xe4\xba\x8c\xe5\x8f\xa5",
        b'\xe7\xbb\x93\xe5\xb0\xbe"]]]],"call_1"]],"model"],1]],null,[10,6,16],null,null,null,null,"rid_live"]]]',
    ]

    class FakeSession(GatewaySession):
        async def send_streaming_request(self, **_kwargs):
            yield ("status", 200)
            for frag in wire_fragments:
                yield ("chunk", frag)

    gateway = StreamingGateway(session=FakeSession())
    prep = PreparedRequest(
        url="https://example.test/rpc",
        headers={},
        body="[]",
        output_tool_name="output_text",
    )

    events: list[tuple[str, object | None]] = []
    async for ev in gateway.stream_chat(request=prep, model="gemini-4-neon"):
        events.append(ev)

    body_parts = [str(val) for typ, val in events if typ == "body"]
    tool_events = [val for typ, val in events if typ == "tool_calls"]
    assert body_parts == ["第一句", "\n第二句", "结尾"]
    assert "".join(body_parts) == "第一句\n第二句结尾"
    assert tool_events == []


@pytest.mark.asyncio
async def test_anti_truncation_stream_activity_mode_and_disconnect_no_recover(
    monkeypatch,
):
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

    stay_open = asyncio.Event()

    async def slow_stream(**_kwargs):
        await stay_open.wait()
        yield ("done", None)

    client.stream_generate_content = MagicMock(side_effect=slow_stream)
    disconnected = False
    recover_called = False

    class FakeRequest:
        class url:
            path = "/v1/chat/completions"

        method = "POST"

        async def is_disconnected(self) -> bool:
            return disconnected

    async def fake_recover():
        nonlocal recover_called
        recover_called = True
        return

    req = GeminiGenerateContentRequest.model_validate(
        {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    )
    gemini_resp = await gemini.handle_gemini_generate_content(
        "gemini-4-neon-抗截断",
        req,
        client,
        stream=True,
        flags=resolve_flags(model_id="gemini-4-neon-抗截断"),
    )
    openai_resp = routes_openai._build_stream_response(
        gemini_response=gemini_resp,
        requested_model="gemini-4-neon-抗截断",
        include_usage=False,
        request=FakeRequest(),  # type: ignore[arg-type]
        recover_empty=fake_recover,
    )
    iterator = openai_resp.body_iterator
    try:
        keepalive = await asyncio.wait_for(iterator.__anext__(), timeout=0.5)
        assert keepalive.startswith("data: ")
        assert '"content": ""' in keepalive
        assert activity_log.active_count() == 1
        snap = activity_log.snapshot()
        assert snap["items"][0]["mode"] == "抗截断"

        disconnected = True
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(iterator.__anext__(), timeout=0.5)

        assert recover_called is False
        assert activity_log.active_count() == 0
        assert activity_log.snapshot()["items"][0]["status"] == "aborted"
    finally:
        await iterator.aclose()
        activity_log.clear()


@pytest.mark.asyncio
async def test_anti_truncation_length_empty_skips_recover_and_keeps_caller_tools():
    import json

    from fastapi.responses import StreamingResponse

    from aistudio_api.api import routes_openai
    from aistudio_api.application.enhancements import inject_output_tool, resolve_flags

    # 1. 调用方自带工具时应保留且 toolConfig 使用 ANY
    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "call tool"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {"name": "fill_table", "description": "fill", "parameters": {"type": "object", "properties": {}}}
                    ]
                }
            ],
        }
    )
    new_req, tool = inject_output_tool(req, resolve_flags(model_id="gemini-3.8-flash-抗截断"))
    assert tool == "reply"
    assert len(new_req.tools[0].functionDeclarations or []) == 2
    assert new_req.toolConfig == {"functionCallingConfig": {"mode": "ANY"}}

    # 2. 流式下 anti_truncation 命中 length 且无正文时，不重复调用 recover_empty
    async def empty_length_stream():
        yield "data: " + json.dumps(
            {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
        ) + "\n\n"

    recover_called = False

    async def fake_recover():
        nonlocal recover_called
        recover_called = True
        return {"text": "should not run"}

    resp = routes_openai._build_stream_response(
        gemini_response=StreamingResponse(empty_length_stream(), media_type="text/event-stream"),
        requested_model="gemini-3.8-flash-抗截断",
        include_usage=False,
        recover_empty=fake_recover,
        anti_truncation=True,
    )
    chunks = []
    async for ch in resp.body_iterator:
        chunks.append(ch if isinstance(ch, str) else ch.decode("utf-8"))
    joined = "".join(chunks)
    assert recover_called is False
    assert "模型已达到输出上限" in joined
