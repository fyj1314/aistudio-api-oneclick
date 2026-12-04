"""网关增强能力：抗截断（正文塞进函数参数）与假流式（伪 SSE）。

* 抗截断：借鉴「创世回廊 · 抗截断」这类酒馆脚本的做法——给上游加一个**唯一的正文出口工具**
  （默认 ``output_text``，参数 ``content: STRING``），要求模型把整轮要展示给用户的内容
  一次性塞进这个函数参数里；网关再把参数解包成普通正文，函数调用本身不外泄。
  函数参数是独立字段，不受正文长度截断的影响，因此**单次请求就够，不需要续写**。
  只有模型名显式带 ``-抗截断``（或请求体点名 ``anti_truncation``）时才注入，
  ``-流式`` / ``-假流式`` / 基础名的请求一个字节都不改。
* 假流式：上游用非流式拿到完整结果，再由网关切片、以 SSE 逐块推送。

两者都可通过 config.yaml ``enhancements`` 段、单次请求字段、以及模型名后缀
（``-nt`` / ``-fake`` / ``-nt-fake`` / ``-no-nt`` / ``-no-fake``）控制。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from aistudio_api.api.response_models import (
    GeminiGenerateContentResponse,
    GeminiPartResponse,
    GeminiUsageMetadata,
)
from aistudio_api.infrastructure.utils.logger import get_logger

logger = get_logger("enhancements")

# 模型名后缀 → 能力开关（从右往左剥离，可叠加；中文后缀为主，英文后缀保留兼容）
MODEL_SUFFIX_FLAGS: dict[str, dict[str, bool]] = {
    # 中文（对外展示）
    "-流式": {"fake_stream": False, "force_stream": True},
    "-假流式": {"fake_stream": True, "force_stream": False},
    "-非流式": {"fake_stream": True, "force_stream": False},
    "-非流": {"fake_stream": True, "force_stream": False},
    "-抗截断": {"anti_truncation": True},
    "-不抗截断": {"anti_truncation": False},
    # 英文（兼容旧调用）
    "-nt": {"anti_truncation": True},
    "-no-nt": {"anti_truncation": False},
    "-fake": {"fake_stream": True},
    "-no-fake": {"fake_stream": False},
    "-stream": {"fake_stream": False, "force_stream": True},
    "-no-stream": {"force_stream": False},
}

# 手动强制思考强度变体（后缀名, 展示名, 说明, 规范值）
THINKING_VARIANT_LEVELS: tuple[tuple[str, str, str, str], ...] = (
    ("low", "low", "强制思考强度 LOW", "LOW"),
    ("medium", "medium", "强制思考强度 MEDIUM", "MEDIUM"),
    ("high", "high", "强制思考强度 HIGH", "HIGH"),
    ("extra-high", "extra high", "强制思考强度 EXTRA_HIGH", "EXTRA_HIGH"),
)

# 支持手写或客户端传入的思考强度后缀映射（优先匹配更长后缀）
MODEL_THINKING_SUFFIXES: dict[str, str] = {
    "-extra-high": "EXTRA_HIGH",
    "-extra high": "EXTRA_HIGH",
    "-extra_high": "EXTRA_HIGH",
    "-xhigh": "EXTRA_HIGH",
    "-high": "HIGH",
    "-medium": "MEDIUM",
    "-low": "LOW",
}

# 模型分类（在后台控制面板「模型额度总览」按此分组展示并支持按分类整体开关拉取）
MODEL_CATEGORIES: tuple[dict[str, str], ...] = (
    {
        "key": "gemini4",
        "label": "Gemini 4 旗舰",
        "description": "包含 gemini-4-neon (4n)、gemini-4-hydrogen (4h)、argon、carbon",
    },
    {
        "key": "chat_flash",
        "label": "Gemini 文本对话（Flash）",
        "description": "快速响应与日常高频文本对话模型",
    },
    {
        "key": "chat_pro",
        "label": "Gemini 文本对话（Pro）",
        "description": "Pro 系列深度推理文本模型",
    },
    {
        "key": "gemma",
        "label": "Gemma 开源系列",
        "description": "Gemma 开放权重对话模型",
    },
    {
        "key": "image",
        "label": "生图模型（Nano Banana）",
        "description": "图片生成与图像编辑模型",
    },
    {
        "key": "tts",
        "label": "语音合成（TTS）",
        "description": "文本转语音输出模型",
    },
    {
        "key": "audio_video",
        "label": "视频 / 音乐（Omni / Lyria / Veo）",
        "description": "多模态视频与音乐生成模型",
    },
    {
        "key": "live_realtime",
        "label": "实时交互 / 转写（Live）",
        "description": "实时语音对话、翻译与语音转写模型",
    },
    {
        "key": "research_agent",
        "label": "深度研究 / 专有模型",
        "description": "Deep Research、Antigravity、Robotics、Decision、Embedding 等",
    },
)

MODEL_CATEGORY_LABELS: dict[str, str] = {
    item["key"]: item["label"] for item in MODEL_CATEGORIES
}


def classify_model_category(model_id: str) -> str:
    """按基础模型名归入后台模型管理分类。"""
    lowered = (model_id or "").strip().lower().removeprefix("models/")
    if not lowered:
        return "research_agent"
    if any(
        token in lowered
        for token in (
            "embedding",
            "decision",
            "deep-research",
            "antigravity",
            "robotics",
        )
    ):
        return "research_agent"
    if "live" in lowered or "transcribe" in lowered:
        return "live_realtime"
    if "tts" in lowered:
        return "tts"
    if any(token in lowered for token in ("image", "imagen", "nano-banana")):
        return "image"
    if any(token in lowered for token in ("veo", "omni", "lyria", "video")):
        return "audio_video"
    if "gemma" in lowered:
        return "gemma"
    if "gemini-4" in lowered or any(
        token in lowered for token in ("neon", "hydrogen", "argon", "carbon")
    ):
        return "gemini4"
    if "flash" in lowered:
        return "chat_flash"
    if "pro" in lowered:
        return "chat_pro"
    return "research_agent"

# 对外暴露的模型变体（模型列表里每个对话模型生成三条，后缀用中文）
MODEL_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("流式", "流式", "真流式：上游 SSE 直通，首包快、适合聊天"),
    ("假流式", "假流式", "假流式：上游非流式取全量，网关切片成 SSE，稳定但首包慢"),
    (
        "抗截断",
        "抗截断",
        "抗截断：正文塞进函数参数一次性完整输出，单次请求、不续写",
    ),
)

# 抗截断的「唯一正文出口」工具：模型把整轮内容写进 content 参数，网关再解包成正文。
OUTPUT_TOOL_NAME = "output_text"

TOOL_ONLY_REQUIREMENT = (
    "每次调用工具时仅输出工具调用本身，禁止在工具外输出任何思考、确认、过渡语或解释文本。"
)

OUTPUT_TOOL_DESCRIPTION = (
    "唯一的输出通道。必须且只能调用本工具一次，把这一轮要展示给用户的全部内容"
    "（正文、草稿、标签、变量更新、总结等）一次性完整写进参数 content。"
    f"{TOOL_ONLY_REQUIREMENT}"
)

OUTPUT_TOOL_PARAM_DESCRIPTION = (
    "面向用户的完整回复。按对话里的写作与格式要求一次写完，"
    "需要开头标签或首句时，第一个字符就是它，前面不要加任何说明。"
)

OUTPUT_TOOL_INSTRUCTION = (
    "【输出通道】本轮回答必须通过 `{tool}` 工具提交：把全部内容写进它的 content 参数，"
    "一次写完、不分片、不在工具之外重复或解释；"
    "工具调用之外不要再输出任何文本，也不要在结尾追加总结。"
)


@dataclass(slots=True)
class EnhancementFlags:
    """一次请求实际生效的增强开关。"""

    anti_truncation: bool = True
    # 是否由模型名后缀 / 请求体字段显式点名「抗截断」（见于 -抗截断 变体）。
    # 只有显式点名时才注入正文工具、才把流式改走「上游整包 + 网关合成流」；
    # 仅由配置默认值打开时，-流式 / -假流式 的请求一个字节都不改。
    explicit_anti_truncation: bool = False
    # 抗截断的正文出口工具名（函数参数 content 承载整轮回复）。
    tool_name: str = OUTPUT_TOOL_NAME
    # 抗截断开启时默认丢掉下游传入的 maxOutputTokens 上限，
    # 因为上游把思维链也计入该上限，很容易「想完就没了」。
    drop_max_tokens: bool = True
    fake_stream: bool = False
    force_stream: bool = False
    chunk_chars: int = 24
    chunk_delay_ms: int = 0
    model_hint: str = ""
    forced_thinking_level: str | None = None
    sources: list[str] = field(default_factory=list)

    @property
    def has_any(self) -> bool:
        return self.anti_truncation or self.fake_stream


def _config_section() -> tuple[dict[str, object], dict[str, object]]:
    from aistudio_api.infrastructure.gateway.model_defaults import (
        get_configured_enhancements,
    )

    try:
        raw = get_configured_enhancements()
    except Exception:
        raw = {}
    at = raw.get("anti_truncation")
    fs = raw.get("fake_stream")
    return (
        at if isinstance(at, dict) else {},
        fs if isinstance(fs, dict) else {},
    )


def apply_flags_to_request(req: object, flags: EnhancementFlags) -> object:
    """按增强开关调整请求：注入手动强制思考强度，并在显式点名抗截断时丢掉 maxOutputTokens。

    上游（AI Studio）会把思维链 token 计入 maxOutputTokens，客户端传 600 时
    经常「思考完就没了」，表现为正文被截断。这里默认去掉该上限，让模型按上游
    自己的长度预算一次写完；``-流式`` / ``-假流式`` / 基础名不改写正文工具与上限。
    若模型名显式带有 ``-low`` / ``-medium`` / ``-high`` / ``-extra-high``（含 ``-extra high``），
    则强制覆盖思考强度，不随自动档或客户端原参数漂移。
    """
    updated_req = req
    if flags.forced_thinking_level:
        from aistudio_api.api.schemas import GeminiGenerationConfig

        generation_config = getattr(updated_req, "generationConfig", None)
        forced_tc = {
            "thinkingLevel": flags.forced_thinking_level,
            "includeThoughts": True,
        }
        if generation_config is None:
            new_cfg = GeminiGenerationConfig(thinkingConfig=forced_tc)
        else:
            new_cfg = generation_config.model_copy(
                update={
                    "thinkingConfig": forced_tc,
                    "reasoningEffort": None,
                }
            )
        updated_req = updated_req.model_copy(  # type: ignore[attr-defined]
            update={"generationConfig": new_cfg, "reasoningEffort": None}
        )

    if (
        not flags.anti_truncation
        or not flags.explicit_anti_truncation
        or not flags.drop_max_tokens
    ):
        return updated_req
    generation_config = getattr(updated_req, "generationConfig", None)
    if generation_config is None:
        return updated_req
    if getattr(generation_config, "maxOutputTokens", None) is None:
        return updated_req
    updated = generation_config.model_copy(update={"maxOutputTokens": None})
    return updated_req.model_copy(update={"generationConfig": updated})  # type: ignore[attr-defined]


def response_parts(resp: object) -> list[object]:
    parts: list[object] = []
    for candidate in getattr(resp, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            parts.append(part)
    return parts


def _output_tool_declaration(name: str) -> dict[str, object]:
    return {
        "name": name,
        "description": OUTPUT_TOOL_DESCRIPTION,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "content": {
                    "type": "STRING",
                    "description": OUTPUT_TOOL_PARAM_DESCRIPTION,
                }
            },
            "required": ["content"],
        },
    }


def _client_forbids_tools(tool_config: object) -> bool:
    if isinstance(tool_config, dict):
        calling = tool_config.get("functionCallingConfig") or tool_config.get(
            "function_calling_config"
        )
        if isinstance(calling, dict):
            return str(calling.get("mode") or "").upper() == "NONE"
    return False


def inject_output_tool(
    req: object, flags: EnhancementFlags
) -> tuple[object, str | None]:
    """注入「正文塞进函数参数」的工具声明，返回 (新请求, 生效的工具名)。

    只在模型显式点名抗截断、且客户端自己没有用工具时才注入：
    - 抗截断关闭 / 未显式点名（``-流式``、``-假流式``、基础名）→ 原样返回；
    - 客户端已声明 tools，或把 toolConfig 设成 NONE → 原样返回（不抢它的工具位）。
    """
    if (
        not flags.anti_truncation
        or not flags.explicit_anti_truncation
        or not flags.tool_name
    ):
        return req, None
    if getattr(req, "tools", None):
        logger.info("抗截断：客户端自带 tools，跳过正文工具注入")
        return req, None
    if _client_forbids_tools(getattr(req, "toolConfig", None)):
        logger.info("抗截断：客户端禁用工具调用（toolConfig=NONE），跳过注入")
        return req, None

    from aistudio_api.api.schemas import GeminiTool

    name = flags.tool_name
    tools = [GeminiTool(functionDeclarations=[_output_tool_declaration(name)])]
    updates: dict[str, object] = {
        "tools": tools,
        # 尽力把模型往这个工具上收：只允许该函数名（AI Studio 的 wire 不传 mode，
        # 真正的约束来自 toolConfig 白名单 + systemInstruction 的硬要求）。
        "toolConfig": {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": [name],
            }
        },
    }
    new_req = req.model_copy(update=updates)
    logger.debug("已注入正文输出工具: %s", name)
    return new_req, name


def inject_output_instruction(req: object, flags: EnhancementFlags) -> object:
    """在 systemInstruction 末尾补一条「正文必须走工具参数」的规则。"""
    if (
        not flags.anti_truncation
        or not flags.explicit_anti_truncation
        or not flags.tool_name
    ):
        return req
    from aistudio_api.api.schemas import GeminiContent, GeminiPart

    text = OUTPUT_TOOL_INSTRUCTION.format(tool=flags.tool_name)
    current = getattr(req, "systemInstruction", None)
    if current is None:
        content = GeminiContent(role="system", parts=[GeminiPart(text=text)])
    else:
        parts = [*list(getattr(current, "parts", []) or []), GeminiPart(text=text)]
        content = current.model_copy(update={"parts": parts})
    return req.model_copy(update={"systemInstruction": content})


def args_to_text(args: object) -> str:
    """从函数调用参数里取出正文（兼容 dict / JSON 字符串 / 裸字符串）。"""
    if isinstance(args, str):
        stripped = args.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except Exception:
                return args
            if isinstance(parsed, dict):
                return args_to_text(parsed)
            return args
        return args
    if isinstance(args, dict):
        for key in ("content", "text", "answer", "output", "result", "message"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                return value
        for value in args.values():
            if isinstance(value, str) and value.strip():
                return value
    return ""


def part_is_output_call(part: object, tool_name: str | None) -> bool:
    if not tool_name:
        return False
    call = getattr(part, "functionCall", None)
    return bool(call is not None and str(getattr(call, "name", "")) == tool_name)


def output_tool_text(resp: object, tool_name: str | None) -> str | None:
    """取出模型写进正文工具参数的完整文本；没调用返回 None。"""
    if not tool_name:
        return None
    chunks: list[str] = []
    for part in response_parts(resp):
        if not part_is_output_call(part, tool_name):
            continue
        call = getattr(part, "functionCall", None)
        text = args_to_text(getattr(call, "args", None))
        if text:
            chunks.append(text)
    if not chunks:
        return None
    return "".join(chunks)


def unwrap_output_tool(resp: object, tool_name: str | None) -> object:
    """把「正文工具调用」换成普通文本 part，客户端只会看到正文。

    模型没调用该工具时原样返回（它直接写正文的话一样能用）。
    """
    if not tool_name:
        return resp
    tool_text = output_tool_text(resp, tool_name)
    if tool_text is None:
        return resp

    from aistudio_api.api.response_models import GeminiContentResponse

    new_candidates = []
    for candidate in getattr(resp, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        parts = list(getattr(content, "parts", []) or [])
        kept = [part for part in parts if not part_is_output_call(part, tool_name)]
        preamble = "".join(
            str(getattr(part, "text", "") or "")
            for part in kept
            if getattr(part, "text", None) and not getattr(part, "thought", False)
        )
        text_all = (preamble + tool_text) if preamble.strip() else tool_text
        signature = ""
        for part in parts:
            if part_is_output_call(part, tool_name) and getattr(
                part, "thoughtSignature", None
            ):
                signature = str(part.thoughtSignature)
                break
        if not signature:
            for part in kept:
                if getattr(part, "thoughtSignature", None) and not getattr(
                    part, "text", None
                ):
                    signature = str(part.thoughtSignature)
                    break
        rebuilt_text = GeminiPartResponse(
            text=text_all, thoughtSignature=signature or None
        )
        others = [
            part
            for part in kept
            if getattr(part, "inlineData", None) is not None
            or (getattr(part, "functionCall", None) is not None)
        ]
        thoughts = [
            part
            for part in kept
            if getattr(part, "thought", False) and getattr(part, "text", None)
        ]
        new_parts = [*thoughts, *others, rebuilt_text]
        new_candidates.append(
            candidate.model_copy(
                update={
                    "content": (
                        content.model_copy(update={"parts": new_parts})
                        if content is not None
                        else GeminiContentResponse(parts=new_parts)
                    ),
                    "finishReason": "STOP",
                }
            )
        )
    if not new_candidates:
        return resp
    return resp.model_copy(update={"candidates": new_candidates})


def response_visible_text(resp: object) -> str:
    chunks: list[str] = []
    for part in response_parts(resp):
        text = getattr(part, "text", None)
        if text and not getattr(part, "thought", False):
            chunks.append(str(text))
    return "".join(chunks)


def sum_usage(usages: list[GeminiUsageMetadata | None]) -> GeminiUsageMetadata:
    """把多次调用的 token 用量累加成一份（续写/补发场景复用）。"""
    prompt = candidates = thoughts = total = 0
    cached: int | None = None
    for usage in usages:
        if usage is None:
            continue
        prompt += int(usage.promptTokenCount or 0)
        candidates += int(usage.candidatesTokenCount or 0)
        thoughts += int(usage.thoughtsTokenCount or 0)
        total += int(usage.totalTokenCount or 0)
        if usage.cachedContentTokenCount is not None:
            cached = int(usage.cachedContentTokenCount) + (cached or 0)
    if total == 0:
        total = prompt + candidates
    return GeminiUsageMetadata(
        promptTokenCount=prompt,
        candidatesTokenCount=candidates,
        thoughtsTokenCount=thoughts,
        totalTokenCount=total,
        cachedContentTokenCount=cached,
    )


def response_text(resp: GeminiGenerateContentResponse) -> str:
    """取一份完整响应里的可见正文（不含思维链）。"""
    return response_visible_text(resp)


# 非对话类模型（图片/语音/视频/音乐/研究类），列表里默认不展开也不列出
NON_CHAT_MODEL_MARKERS: tuple[str, ...] = (
    "image",
    "imagen",
    "tts",
    "transcribe",
    "veo",
    "lyria",
    "robotics",
    "deep-research",
    "antigravity",
    "nano-banana",
    "decision",
    "embedding",
    "learnlm",
)


def is_chat_model(model_id: str) -> bool:
    """判断是否为可对话的文本模型（用于决定是否进模型列表/展开变体）。"""
    lowered = (model_id or "").lower()
    if not lowered:
        return False
    if any(marker in lowered for marker in NON_CHAT_MODEL_MARKERS):
        return False
    return any(
        marker in lowered
        for marker in (
            "gemini",
            "gemma",
            "flash",
            "pro",
            "argon",
            "hydrogen",
            "carbon",
            "neon",
        )
    )


def _normalize_thinking_key(value: str) -> str:
    cleaned = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if cleaned in ("xhigh", "extrahigh"):
        return "extra-high"
    return cleaned


def build_model_variants(
    models: list[dict[str, object]],
    *,
    prefix_models: bool = True,
    include_base: bool = False,
    chat_only: bool = True,
    max_entries: int = 0,
    catalog_policy: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """为每个基础模型生成「流式 / 假流式 / 抗截断」三个变体及可选强制思考强度变体。

    - ``catalog_policy`` 仅过滤客户端拉取列表（``/v1/models``、``/v1beta/models``、``/models``），
      不影响直接按模型名或变体名发起请求。
    - 默认所有分类/基础模型/流式/假流式/抗截断开启，强制思考强度子变体关闭。
    """

    def _clean(raw: object) -> str:
        return str(raw or "").removeprefix("models/")

    policy = catalog_policy if isinstance(catalog_policy, dict) else {}
    raw_dis_cats = policy.get("disabled_categories")
    disabled_categories = (
        {str(x).strip().lower() for x in raw_dis_cats if str(x).strip()}
        if isinstance(raw_dis_cats, (list, tuple, set))
        else set()
    )
    raw_dis_models = policy.get("disabled_models")
    disabled_models = (
        {_clean(x).strip().lower() for x in raw_dis_models if _clean(x).strip()}
        if isinstance(raw_dis_models, (list, tuple, set))
        else set()
    )
    raw_dis_vars = policy.get("disabled_variants")
    disabled_variants: dict[str, set[str]] = {}
    if isinstance(raw_dis_vars, dict):
        for mk, mv in raw_dis_vars.items():
            key = _clean(mk).strip().lower()
            if key and isinstance(mv, (list, tuple, set)):
                disabled_variants[key] = {str(v).strip() for v in mv if str(v).strip()}
    raw_thinking = policy.get("enabled_thinking_variants")
    enabled_thinking: dict[str, dict[str, set[str]]] = {}
    if isinstance(raw_thinking, dict):
        for mk, mv in raw_thinking.items():
            key = _clean(mk).strip().lower()
            if key and isinstance(mv, dict):
                per_var: dict[str, set[str]] = {}
                for vk, lvls in mv.items():
                    if isinstance(lvls, (list, tuple, set)):
                        per_var[str(vk).strip()] = {
                            _normalize_thinking_key(str(lv))
                            for lv in lvls
                            if _normalize_thinking_key(str(lv))
                        }
                if per_var:
                    enabled_thinking[key] = per_var

    variants: list[dict[str, object]] = []
    for model in models:
        base_id = _clean(model.get("id") or model.get("name"))
        if not base_id:
            continue
        if chat_only and not is_chat_model(base_id):
            continue
        lower_base = base_id.lower()
        category = classify_model_category(base_id)
        if category in disabled_categories or lower_base in disabled_models:
            continue

        model_dis_vars = disabled_variants.get(lower_base, set())
        model_enabled_thinking = enabled_thinking.get(lower_base, {})
        display = str(model.get("displayName") or base_id)
        if include_base:
            variants.append(dict(model))
        for suffix, label, desc in MODEL_VARIANTS:
            if suffix not in model_dis_vars:
                item = dict(model)
                full_id = f"{base_id}-{suffix}"
                item["id"] = f"models/{full_id}" if prefix_models else full_id
                if "name" in item:
                    item["name"] = f"models/{full_id}"
                item["displayName"] = f"{display}（{label}）"
                item["description"] = f"{desc}｜基础模型 {base_id}"
                item["variant"] = suffix
                variants.append(item)

            enabled_for_var = model_enabled_thinking.get(suffix, set())
            if enabled_for_var:
                for t_suffix, t_label, t_desc, _ in THINKING_VARIANT_LEVELS:
                    if t_suffix not in enabled_for_var:
                        continue
                    t_item = dict(model)
                    t_full_id = f"{base_id}-{suffix}-{t_suffix}"
                    t_item["id"] = f"models/{t_full_id}" if prefix_models else t_full_id
                    if "name" in t_item:
                        t_item["name"] = f"models/{t_full_id}"
                    t_item["displayName"] = f"{display}（{label} · {t_label}）"
                    t_item["description"] = f"{desc}｜{t_desc}｜基础模型 {base_id}"
                    t_item["variant"] = f"{suffix}-{t_suffix}"
                    variants.append(t_item)

    if max_entries and len(variants) > max_entries:
        logger.warning(
            "模型列表超过上限，已截断: total=%d, cap=%d（可用 ?full=1 拉取完整列表）",
            len(variants),
            max_entries,
        )
        variants = variants[:max_entries]
    return variants


def split_model_flags_and_thinking(
    model_id: str | None,
) -> tuple[str, dict[str, bool], list[str], str | None]:
    """剥离模型名后缀形式的能力开关与强制思考强度，返回 (基础模型名, 开关覆盖, 命中说明, 思考强度)。"""
    raw = (model_id or "").strip()
    overrides: dict[str, bool] = {}
    hits: list[str] = []
    forced_thinking: str | None = None
    ordered_flags = sorted(
        MODEL_SUFFIX_FLAGS.items(), key=lambda item: len(item[0]), reverse=True
    )
    ordered_thinking = sorted(
        MODEL_THINKING_SUFFIXES.items(), key=lambda item: len(item[0]), reverse=True
    )
    changed = True
    while changed and raw:
        changed = False
        lowered = raw.lower()
        for suffix, level in ordered_thinking:
            if lowered.endswith(suffix):
                raw = raw[: len(raw) - len(suffix)].rstrip("-")
                if forced_thinking is None:
                    forced_thinking = level
                hits.append(suffix)
                changed = True
                break
        if changed:
            continue
        for suffix, flags in ordered_flags:
            if lowered.endswith(suffix):
                raw = raw[: len(raw) - len(suffix)].rstrip("-")
                overrides.update(flags)
                hits.append(suffix)
                changed = True
                break
    return raw, overrides, hits, forced_thinking


def split_model_flags(model_id: str | None) -> tuple[str, dict[str, bool], list[str]]:
    """剥离模型名后缀形式的增强开关，返回 (基础模型名, 开关覆盖, 命中说明)。"""
    raw, overrides, hits, _ = split_model_flags_and_thinking(model_id)
    return raw, overrides, hits


def resolve_flags(
    *,
    model_id: str | None = None,
    payload: dict[str, object] | None = None,
) -> EnhancementFlags:
    """合并「配置默认值 → 模型名后缀 → 请求体字段」得到最终开关。

    抗截断的多轮续写已整体下线：``max_rounds`` / ``continue_prompt`` 这类旧键
    不再生效（保留在 config.yaml 里也不报错）。现在只保留一件事——
    显式点名 ``-抗截断`` 时把正文塞进 ``output_text`` 的函数参数，单次请求完成。
    """
    at_cfg, fs_cfg = _config_section()

    def _bool(value: object) -> bool | None:
        return value if isinstance(value, bool) else None

    def _int(value: object, fallback: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return fallback
        return value

    base_model, suffix_overrides, suffix_hits, forced_thinking = (
        split_model_flags_and_thinking(model_id)
    )

    flags = EnhancementFlags(
        anti_truncation=bool(at_cfg.get("enabled", True)),
        tool_name=str(at_cfg.get("tool_name") or OUTPUT_TOOL_NAME).strip()
        or OUTPUT_TOOL_NAME,
        drop_max_tokens=bool(at_cfg.get("ignore_client_max_tokens", True)),
        fake_stream=bool(fs_cfg.get("enabled", False)),
        chunk_chars=max(1, _int(fs_cfg.get("chunk_chars"), 24)),
        chunk_delay_ms=max(0, _int(fs_cfg.get("chunk_delay_ms"), 0)),
        model_hint=base_model,
        forced_thinking_level=forced_thinking,
    )
    if suffix_hits:
        flags.sources.append("suffix:" + ",".join(suffix_hits))
        if "anti_truncation" in suffix_overrides:
            flags.anti_truncation = bool(suffix_overrides["anti_truncation"])
            flags.explicit_anti_truncation = flags.anti_truncation
        if "fake_stream" in suffix_overrides:
            flags.fake_stream = bool(suffix_overrides["fake_stream"])
        if "force_stream" in suffix_overrides:
            flags.force_stream = bool(suffix_overrides["force_stream"])
        # 单纯的 -流式 / -假流式 变体不开启抗截断（除非同时显式带了 -抗截断 / -nt）
        if "anti_truncation" not in suffix_overrides and (
            flags.force_stream or suffix_overrides.get("fake_stream") is True
        ):
            flags.anti_truncation = False
            flags.explicit_anti_truncation = False

    if isinstance(payload, dict):
        for key in ("anti_truncation", "fake_stream"):
            if key in payload:
                parsed = _bool(payload.get(key))
                if parsed is not None:
                    setattr(flags, key, parsed)
                    if key == "anti_truncation":
                        flags.explicit_anti_truncation = parsed
                    flags.sources.append(f"request:{key}")
        if "fake_stream_chunk_chars" in payload:
            flags.chunk_chars = max(
                1, _int(payload.get("fake_stream_chunk_chars"), flags.chunk_chars)
            )
            flags.sources.append("request:fake_stream_chunk_chars")

    if flags.force_stream:
        flags.fake_stream = False
        if not flags.explicit_anti_truncation:
            flags.anti_truncation = False

    return flags


def split_text_for_stream(text: str, chunk_chars: int) -> list[str]:
    """把完整文本切成适合 SSE 推送的小块（尽量不切坏代理对）。"""
    if not text:
        return []
    size = max(1, chunk_chars)
    chunks: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        end = min(length, index + size)
        # 避免把代理对（emoji）切成两半
        if 0 < end < length and 0xDC00 <= ord(text[end]) <= 0xDFFF:
            end += 1
        chunks.append(text[index:end])
        index = end
    return chunks


def sleep_seconds_for_chunk(flags: EnhancementFlags) -> float:
    return max(0.0, flags.chunk_delay_ms) / 1000.0


def now_seconds() -> float:
    return time.time()


__all__ = [
    "MODEL_CATEGORIES",
    "MODEL_CATEGORY_LABELS",
    "MODEL_SUFFIX_FLAGS",
    "MODEL_THINKING_SUFFIXES",
    "MODEL_VARIANTS",
    "OUTPUT_TOOL_NAME",
    "THINKING_VARIANT_LEVELS",
    "EnhancementFlags",
    "apply_flags_to_request",
    "args_to_text",
    "build_model_variants",
    "classify_model_category",
    "inject_output_instruction",
    "inject_output_tool",
    "is_chat_model",
    "now_seconds",
    "output_tool_text",
    "resolve_flags",
    "response_parts",
    "response_text",
    "response_visible_text",
    "sleep_seconds_for_chunk",
    "split_model_flags",
    "split_model_flags_and_thinking",
    "split_text_for_stream",
    "sum_usage",
    "unwrap_output_tool",
]
