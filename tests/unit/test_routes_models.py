import httpx
import pytest

from aistudio_api.api.app import app
from aistudio_api.config import settings


def _build_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
async def test_list_models_returns_gemini_format(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", frozenset())
    async with _build_client() as client:
        response = await client.get("/v1beta/models")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert isinstance(data["models"], list)
        assert len(data["models"]) > 0

        first = data["models"][0]
        assert first["name"].startswith("models/")
        assert "displayName" in first
        assert "supportedGenerationMethods" in first
        assert "generateContent" in first["supportedGenerationMethods"]


@pytest.mark.asyncio
async def test_get_single_model_returns_model_object(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", frozenset())
    async with _build_client() as client:
        response = await client.get("/v1beta/models/gemini-3.7-flash")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "models/gemini-3.7-flash"
        assert "displayName" in data
        assert "supportedGenerationMethods" in data


@pytest.mark.asyncio
async def test_v1_models_endpoint_speaks_openai_format(monkeypatch):
    """OpenAI 兼容层：/v1/models 必须返回 OpenAI 的 object=list 结构。"""
    monkeypatch.setattr(settings, "api_keys", frozenset())
    async with _build_client() as client:
        response = await client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert isinstance(data["data"], list)
        assert data["data"]
        first = data["data"][0]
        assert first["object"] == "model"
        assert "id" in first
        assert first["owned_by"] == "google-aistudio"


@pytest.mark.asyncio
async def test_models_endpoint_is_public_and_accepts_query_param_key(monkeypatch):
    """模型列表对客户端公开：未配 Key 时也能拉，配了 Key 也不影响 (常见于客户端先探测模型)。"""
    monkeypatch.setattr(settings, "api_keys", frozenset({"my-key"}))
    async with _build_client() as client:
        res_unauth = await client.get("/v1beta/models")
        assert res_unauth.status_code == 200
        assert "models" in res_unauth.json()

        res_auth = await client.get("/v1beta/models?key=my-key")
        assert res_auth.status_code == 200
        assert "models" in res_auth.json()

        # 少写 /v1 的客户端也能拉到（OpenAI + Gemini 双结构）
        res_compat = await client.get("/models")
        assert res_compat.status_code == 200
        payload = res_compat.json()
        assert payload["object"] == "list"
        assert payload["data"]
        assert payload["models"]


@pytest.mark.asyncio
async def test_get_single_model_not_found_returns_404(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", frozenset())
    async with _build_client() as client:
        response = await client.get("/v1beta/models/non-existent-unknown-model-12345")
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == 404
        assert data["error"]["message"] == "Model not found"
        assert data["error"]["status"] == "NOT_FOUND"


@pytest.mark.asyncio
async def test_model_discovery_falls_back_to_auth_file_cookies(tmp_path, monkeypatch):
    """测试 model_discovery 从 auth.json 读取凭据进行 HTTP 探测。"""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from aistudio_api.infrastructure.gateway.model_discovery import (
        ModelDiscoveryService,
    )

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(
        json.dumps(
            {
                "cookies": [
                    {"name": "SAPISID", "value": "test_sapisid"},
                    {"name": "SID", "value": "test_sid"},
                ]
            }
        ),
        encoding="utf-8",
    )

    service = ModelDiscoveryService()
    mock_session = MagicMock()
    mock_session._auth_file = str(auth_file)
    mock_session.get_current_auth_user = MagicMock(return_value="0")

    # Mock HTTP 探测返回
    fake_http_models = [
        {
            "id": "dynamic-gemini-test",
            "displayName": "Dynamic Gemini Test",
            "supportedGenerationMethods": ["generateContent"],
        }
    ]
    service._fetch_via_http = AsyncMock(return_value=fake_http_models)

    models = await service.get_models(session=mock_session, force_refresh=True)
    assert models == fake_http_models
    assert service._fetch_via_http.called
    call_cookies, call_auth_user = service._fetch_via_http.call_args[0]
    assert call_cookies["SAPISID"] == "test_sapisid"
    assert call_auth_user == "0"


@pytest.mark.asyncio
async def test_model_discovery_extended_fields_and_aliases():
    """Verify ListModels parses version, temperature, topP, topK, aliases, capabilities, and accessModes."""
    from aistudio_api.api.routes_models import _to_gemini_model
    from aistudio_api.infrastructure.gateway.model_discovery import (
        ModelDiscoveryService,
    )

    row: list[object] = [None] * 85
    row[0] = "models/gemini-4-ultra-preview"
    row[2] = "2.5"
    row[3] = "Gemini 4 Ultra Preview"
    row[4] = "Ultra reasoning model"
    row[5] = 2097152
    row[6] = 65536
    row[7] = ["generateContent", "countTokens"]
    row[8] = 0.7
    row[9] = 0.9
    row[10] = 40
    row[56] = [["models/gemini-ultra-latest", "alias"]]
    row[64] = [1, 9, 10, 12, 13, 25, 58]
    row[77] = 2
    row[82] = [4]  # Ultra only

    svc = ModelDiscoveryService()
    parsed = svc._parse_raw_models([[row]])
    assert len(parsed) == 1
    m = parsed[0]
    assert m["id"] == "gemini-4-ultra-preview"
    assert m["version"] == "2.5"
    assert m["temperature"] == 0.7
    assert m["topP"] == 0.9
    assert m["topK"] == 40
    assert m["aliases"] == ["gemini-ultra-latest"]
    caps = m["capabilities"]
    assert isinstance(caps, list)
    assert "google_search" in caps
    assert "google_maps" in caps
    assert "url_context" in caps
    assert m["paid"] is True
    assert m["accessModes"] == [4]

    svc._cached_models = parsed
    svc._last_fetched_at = 9999999999.0

    # Alias lookup works
    by_alias = await svc.get_model_by_id("models/gemini-ultra-latest")
    assert by_alias is not None
    assert by_alias["id"] == "gemini-4-ultra-preview"

    # Tier check works
    assert svc.is_model_allowed_for_tier("gemini-4-ultra-preview", "Free") is False
    assert svc.is_model_allowed_for_tier("gemini-4-ultra-preview", "Pro") is False
    assert svc.is_model_allowed_for_tier("gemini-4-ultra-preview", "Ultra") is True

    # _to_gemini_model preserves custom sampling parameters and version
    resp_model = _to_gemini_model(m)
    assert resp_model.version == "2.5"
    assert resp_model.temperature == 0.7
    assert resp_model.topP == 0.9
    assert resp_model.topK == 40


@pytest.mark.asyncio
async def test_model_discovery_merges_tiers_and_paginates(tmp_path, monkeypatch):
    """Multi-tier accounts + nextPageToken pagination merge into a fuller model catalog."""
    import json

    from aistudio_api.config import settings
    from aistudio_api.infrastructure.account.account_store import AccountStore
    from aistudio_api.infrastructure.gateway.model_discovery import (
        ModelDiscoveryService,
    )

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    store = AccountStore()
    store.save_account(
        name="FreeAcc",
        email="free@example.com",
        storage_state={"cookies": [{"name": "SAPISID", "value": "free_sap"}]},
        tier="Free",
    )
    store.save_account(
        name="UltraAcc",
        email="ultra@example.com",
        storage_state={"cookies": [{"name": "SAPISID", "value": "ultra_sap"}]},
        tier="Ultra",
    )

    svc = ModelDiscoveryService()
    seen_tiers: list[str] = []

    seen_pages: list[object] = []

    class FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, content="[]"):
            del url, headers
            body = json.loads(content)
            seen_pages.append(body)
            if len(body) >= 2 and body[1] == "tok_page_2":
                return FakeResp(
                    [
                        [
                            [
                                "models/gemini-embedding-001",
                                None,
                                "001",
                                "Embed",
                                "",
                                2048,
                                0,
                                ["embedContent"],
                            ]
                        ]
                    ]
                )
            return FakeResp(
                [
                    [
                        [
                            "models/veo-3.1-generate-preview",
                            None,
                            "001",
                            "Veo 3.1",
                            "",
                            1024,
                            0,
                            ["generateVideos"],
                        ]
                    ],
                    "tok_page_2",
                ]
            )

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    paginated = await svc._fetch_via_http({"SAPISID": "x"}, "0", tier="Ultra")
    assert [m["id"] for m in paginated] == [
        "veo-3.1-generate-preview",
        "gemini-embedding-001",
    ]
    assert seen_pages == [[], [None, "tok_page_2"]]

    async def fake_fetch(cookies, auth_user="0", *, tier="Free"):
        del cookies, auth_user
        seen_tiers.append(tier)
        if tier == "Ultra":
            return [
                {"id": "veo-3.1-generate-preview", "displayName": "Veo 3.1"},
                {"id": "gemini-4-carbon", "displayName": "Carbon"},
            ]
        return [
            {"id": "gemini-3.8-flash", "displayName": "Flash 3.8"},
            {"id": "gemini-4-hydrogen", "displayName": "Hydrogen"},
        ]

    svc._fetch_via_http = fake_fetch  # type: ignore[method-assign]

    async def fake_quota(*_a, **_kw):
        return {}

    svc._fetch_quota_models_via_http = fake_quota  # type: ignore[method-assign]

    models = await svc.get_models(force_refresh=True)
    ids = [m["id"] for m in models]
    assert "veo-3.1-generate-preview" in ids
    assert "gemini-4-carbon" in ids
    assert "gemini-4-hydrogen" in ids
    assert "gemini-3.8-flash" in ids
    assert set(seen_tiers) == {"Ultra", "Free"}

    # _parse_raw_models keeps embedContent & generateVideos models
    svc_parse = ModelDiscoveryService()
    parsed = svc_parse._parse_raw_models(
        [
            [
                ["models/veo-3.1-generate-preview", None, "001", "Veo 3.1", "", 1024, 0, ["generateVideos"]],
                ["models/gemini-embedding-001", None, "001", "Embedding", "", 2048, 0, ["embedContent"]],
            ]
        ]
    )
    assert [m["id"] for m in parsed] == [
        "veo-3.1-generate-preview",
        "gemini-embedding-001",
    ]


@pytest.mark.asyncio
async def test_client_lists_all_models_while_dashboard_shows_base_names(monkeypatch):
    """/v1/models 放开条数并仅返回流式/假流式/抗截断三变体（含非对话模型，不列原名）；/pool/model-quotas 仅展示原名模型。"""
    from types import SimpleNamespace

    from aistudio_api.api.routes_system import pool_model_quotas
    from aistudio_api.infrastructure.gateway.model_discovery import model_discovery

    monkeypatch.setattr(settings, "api_keys", frozenset())
    fake_models = [
        {"id": f"gemini-chat-{i}", "displayName": f"Chat {i}"} for i in range(25)
    ] + [
        {"id": "gemini-3.1-flash-image", "displayName": "Nano Banana 2"},
        {"id": "deep-research-preview-04-2026", "displayName": "Deep Research"},
    ]
    monkeypatch.setattr(model_discovery, "_cached_models", fake_models)
    monkeypatch.setattr(model_discovery, "_last_fetched_at", 1e12)
    monkeypatch.setattr(model_discovery, "_is_fallback", False)

    async with _build_client() as client:
        resp = await client.get("/v1/models")
        assert resp.status_code == 200
        ids = [item["id"] for item in resp.json()["data"]]
        # 26 个支持抗截断的模型 × 3 + 1 个图片模型 × 2（去掉 -抗截断）= 80 条，不列裸原名
        assert len(ids) == 26 * 3 + 2
        assert "gemini-chat-24" not in ids
        assert "gemini-chat-24-流式" in ids
        assert "gemini-3.1-flash-image" not in ids
        assert "gemini-3.1-flash-image-流式" in ids
        assert "gemini-3.1-flash-image-假流式" in ids
        assert "gemini-3.1-flash-image-抗截断" not in ids
        assert "deep-research-preview-04-2026" not in ids
        assert "deep-research-preview-04-2026-抗截断" in ids

    # 控制面板模型额度详情只聚合显示原名模型，不展开后缀副本
    rt = SimpleNamespace(account_service=None, rotator=None, client=None)
    quotas = await pool_model_quotas(runtime_state=rt, chat_only=False)
    quota_ids = [m["id"] for m in quotas["models"]]
    assert len(quota_ids) == 27
    assert all(
        not any(mid.endswith(s) for s in ("-流式", "-假流式", "-抗截断"))
        for mid in quota_ids
    )


@pytest.mark.asyncio
async def test_models_report_accurate_input_and_output_token_limits(monkeypatch):
    from aistudio_api.infrastructure.gateway.model_discovery import (
        ModelDiscoveryService,
        model_discovery,
    )

    monkeypatch.setattr(settings, "api_keys", frozenset())
    svc = ModelDiscoveryService()
    parsed = svc._parse_raw_models(
        [
            [
                # 上游返回 131072，但 MakerSuite 实际限制 65536：必须钳制到 65536
                ["models/gemini-3.1-flash-image", None, "001", "Nano Banana 2", "", 131072, 32768, ["generateContent"]],
                # 上游未返回上限（0）：回落到对应模型族的真实上限
                ["models/gemini-3-pro-image", None, "001", "Nano Banana Pro", "", 0, 0, ["generateContent"]],
                ["models/gemini-4-hydrogen", None, "001", "Gemini 4 Hydrogen", "", 0, 0, ["generateContent"]],
                ["models/gemma-4-31b-it", None, "001", "Gemma 4 31B IT", "", 0, 0, ["generateContent"]],
                ["models/gemini-3.8-flash-tts", None, "001", "Gemini 3.8 Flash TTS", "", 0, 0, ["generateContent"]],
            ]
        ]
    )
    by_id = {m["id"]: m for m in parsed}
    assert by_id["gemini-3.1-flash-image"]["inputTokenLimit"] == 65536
    assert by_id["gemini-3.1-flash-image"]["outputTokenLimit"] == 32768
    assert by_id["gemini-3-pro-image"]["inputTokenLimit"] == 65536
    assert by_id["gemini-3-pro-image"]["outputTokenLimit"] == 32768
    assert by_id["gemini-4-hydrogen"]["inputTokenLimit"] == 1048576
    assert by_id["gemini-4-hydrogen"]["outputTokenLimit"] == 65536
    assert by_id["gemma-4-31b-it"]["inputTokenLimit"] == 262144
    assert by_id["gemma-4-31b-it"]["outputTokenLimit"] == 8192
    assert by_id["gemini-3.8-flash-tts"]["inputTokenLimit"] == 8192
    assert by_id["gemini-3.8-flash-tts"]["outputTokenLimit"] == 16384

    monkeypatch.setattr(model_discovery, "_cached_models", parsed)
    monkeypatch.setattr(model_discovery, "_last_fetched_at", 1e12)
    monkeypatch.setattr(model_discovery, "_is_fallback", False)

    async with _build_client() as client:
        v1beta = {m["name"]: m for m in (await client.get("/v1beta/models")).json()["models"]}
        assert v1beta["models/gemini-3.1-flash-image-流式"]["inputTokenLimit"] == 65536
        assert v1beta["models/gemini-3.1-flash-image-流式"]["outputTokenLimit"] == 32768
        assert v1beta["models/gemini-4-hydrogen-流式"]["inputTokenLimit"] == 1048576
        assert v1beta["models/gemini-4-hydrogen-流式"]["outputTokenLimit"] == 65536

        v1 = {m["id"]: m for m in (await client.get("/v1/models")).json()["data"]}
        assert v1["gemini-3.1-flash-image-流式"]["context_length"] == 65536
        assert v1["gemini-3.1-flash-image-流式"]["max_output_tokens"] == 32768
