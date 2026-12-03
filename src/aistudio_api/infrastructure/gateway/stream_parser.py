"""Incremental parser for AI Studio streaming responses with truncated JSON repair."""

from __future__ import annotations

import json
import re
from collections.abc import Generator

from aistudio_api.infrastructure.gateway.wire_parser import (
    WIRE_RESPONSE_ID_INDEX,
    parse_chunk_usage,
    parse_response_chunk,
)

XSSI_PREFIX = ")]}'"

_TRAILING_JUNK = " \t\r\n,"
_INCOMPLETE_UNICODE_RE = re.compile(r"\\u[0-9a-fA-F]{0,3}$")

_CONTROL_ESCAPES = {
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\b": "\\b",
    "\f": "\\f",
}

_SIMPLE_JSON_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

_TOOL_ARG_KEY_NAMES = "content|text|answer|output|result|message"
_PLAIN_TOOL_ARG_RE = re.compile(
    rf'"(?:{_TOOL_ARG_KEY_NAMES})"\s*(?:,\s*\[\s*(?:null|\d+)\s*,\s*(?:null|\d+)\s*,\s*"|:\s*")'
)
_DOUBLE_ESCAPED_TOOL_ARG_RE = re.compile(
    rf'"\{{\s*\\?"(?:{_TOOL_ARG_KEY_NAMES})\\?"\s*:\s*\\?"'
)


def _decode_json_string_prefix(src: str, start: int) -> tuple[str, int, bool]:
    """增量解码 JSON 字符串（start 指向左引号后第一个字符）。

    遇到末尾不完整的转义（`\\` / `\\uXXXX` / 孤立高代理）时停在安全边界，
    等下一批 HTTP 字节到达后再继续，不丢字也不产生乱码。
    """
    n = len(src)
    i = start
    out: list[str] = []
    closed = False
    while i < n:
        ch = src[i]
        if ch == '"':
            closed = True
            i += 1
            break
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            break
        esc = src[i + 1]
        if esc in _SIMPLE_JSON_ESCAPES:
            out.append(_SIMPLE_JSON_ESCAPES[esc])
            i += 2
            continue
        if esc == "u":
            if i + 6 > n:
                break
            hex4 = src[i + 2 : i + 6]
            try:
                code = int(hex4, 16)
            except ValueError:
                out.append(esc)
                i += 2
                continue
            if 0xD800 <= code <= 0xDBFF:
                if i + 12 <= n and src[i + 6 : i + 8] == "\\u":
                    try:
                        low = int(src[i + 8 : i + 12], 16)
                    except ValueError:
                        low = 0
                    if 0xDC00 <= low <= 0xDFFF:
                        cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                        out.append(chr(cp))
                        i += 12
                        continue
                else:
                    # 末尾可能正处于高低代理对中间，先停在当前高代理前等下一包
                    tail = src[i + 6 :]
                    if len(tail) < 6 and (
                        not tail or "\\u".startswith(tail[:2]) or tail.startswith("\\u")
                    ):
                        break
            out.append(chr(code))
            i += 6
            continue
        out.append(esc)
        i += 2
    return "".join(out), i, closed


def _is_outside_string(text: str, start: int, end: int) -> bool:
    in_string = False
    escape = False
    for idx in range(start, end):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
    return not in_string


def _find_tool_content_start(fragment: str, tool_name: str) -> tuple[int, bool] | None:
    """在未闭合分块里定位 `["<tool_name>", ...]` 参数正文起始偏移。"""
    target_literal = json.dumps(tool_name, ensure_ascii=False)
    n = len(fragment)
    i = 0
    in_string = False
    escape = False
    while i < n:
        ch = fragment[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            if fragment.startswith(target_literal, i):
                prev_idx = i - 1
                while prev_idx >= 0 and fragment[prev_idx] in " \t\r\n":
                    prev_idx -= 1
                next_idx = i + len(target_literal)
                while next_idx < n and fragment[next_idx] in " \t\r\n":
                    next_idx += 1
                if (
                    prev_idx >= 0
                    and fragment[prev_idx] == "["
                    and next_idx < n
                    and fragment[next_idx] == ","
                ):
                    after_comma = next_idx + 1
                    while after_comma < n and fragment[after_comma] in " \t\r\n":
                        after_comma += 1
                    if after_comma < n:
                        if fragment[after_comma] == '"':
                            dm = _DOUBLE_ESCAPED_TOOL_ARG_RE.match(
                                fragment, after_comma
                            )
                            if dm:
                                return dm.end(), True
                        else:
                            for pm in _PLAIN_TOOL_ARG_RE.finditer(
                                fragment, after_comma
                            ):
                                if _is_outside_string(fragment, after_comma, pm.start()):
                                    return pm.end(), False
            in_string = True
        i += 1
    return None


def _escape_control_char(ch: str) -> str:
    """把字符串里的裸控制符转成合法 JSON 转义（截断流里常见）。"""
    return _CONTROL_ESCAPES.get(ch) or f"\\u{ord(ch):04x}"


def _trim_incomplete_unicode_escape(text: str) -> str:
    """裁掉末尾被切断的 \\uXXXX（不足 4 位十六进制）。"""
    match = _INCOMPLETE_UNICODE_RE.search(text)
    if not match:
        return text
    backslashes_before = 0
    index = match.start() - 1
    while index >= 0 and text[index] == "\\":
        backslashes_before += 1
        index -= 1
    if backslashes_before % 2 == 1:
        return text
    return text[: match.start()]


def _close_json_fragment(fragment: str) -> str | None:
    """补全一个截断的 JSON 片段：闭合字符串 / 数组 / 对象、处理末尾反斜杠。"""
    if not isinstance(fragment, str) or not fragment.strip():
        return None

    closers: list[str] = []
    out: list[str] = []
    in_string = False
    escape = False

    for ch in fragment:
        if in_string:
            if escape:
                escape = False
                out.append(ch)
            elif ch == "\\":
                escape = True
                out.append(ch)
            elif ch == '"':
                in_string = False
                out.append(ch)
            elif ch < " ":
                out.append(_escape_control_char(ch))
            else:
                out.append(ch)
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
        elif ch == "[":
            closers.append("]")
            out.append(ch)
        elif ch == "{":
            closers.append("}")
            out.append(ch)
        elif ch in "]}":
            if closers and closers[-1] == ch:
                closers.pop()
            out.append(ch)
        else:
            out.append(ch)

    if escape:
        out.pop()
    text = "".join(out)
    if in_string:
        text = _trim_incomplete_unicode_escape(text)
        text += '"'
    text = text.rstrip(_TRAILING_JUNK)
    text += "".join(reversed(closers))
    return text


def _cut_at_last_top_level_comma(fragment: str) -> str:
    """丢掉最深未闭合容器的半个元素，保留已收到的兄弟元素。"""
    in_string = False
    escape = False
    commas: list[int] = []
    for index, ch in enumerate(fragment):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            commas.append(-1)
        elif ch in "]}":
            if commas:
                commas.pop()
        elif ch == "," and commas:
            commas[-1] = index
    for comma in reversed(commas):
        if comma > 0:
            return fragment[:comma]
    return ""


def _repair_truncated_json(fragment: str) -> object | None:
    """把截断的 JSON 片段补全成可解析对象；救不回来返回 None。"""
    if not isinstance(fragment, str) or not fragment.strip():
        return None

    candidate = fragment
    for _ in range(8):
        repaired = _close_json_fragment(candidate)
        if repaired is not None:
            try:
                return json.loads(repaired)
            except (TypeError, ValueError):
                pass
        candidate = _cut_at_last_top_level_comma(candidate)
        if not candidate:
            break
    return None


class IncrementalJSONStreamParser:
    """增量流式 JSON 数组提取器。

    Google AI Studio 流式响应的外层结构为 XSSI 前缀后跟随二维/三维数组：
    `)]}'\\n[[ [candidate, finish_reason], null, usage, ..., response_id ]]`
    顶层包裹数组为深度 1，中间批次数组为深度 2，内部独立的每个分块为深度 3。
    因此本状态机在深度到达 3 时标记分块起始，退回深度 2 时切出完整 chunk 并反序列化。
    """

    def __init__(self, output_tool_name: str | None = None) -> None:
        self.buffer: str = ""
        self.depth: int = 0
        self.in_string: bool = False
        self.escape: bool = False
        self.chunk_start: int | None = None
        self.preamble_skipped: bool = False
        self._pos: int = 0
        self._output_tool_name: str = str(output_tool_name or "").strip()
        self._tool_val_pos: int | None = None
        self._tool_val_closed: bool = False
        self._tool_double_escaped: bool = False
        self._tool_double_inner_buf: str = ""
        self._tool_double_inner_pos: int = 0

    def _reset_tool_extractor(self) -> None:
        self._tool_val_pos = None
        self._tool_val_closed = False
        self._tool_double_escaped = False
        self._tool_double_inner_buf = ""
        self._tool_double_inner_pos = 0

    def drain_output_tool_delta(self) -> str:
        """从未闭合的流式分块里增量解码 output_tool 参数正文。"""
        if (
            not self._output_tool_name
            or self.chunk_start is None
            or self._tool_val_closed
        ):
            return ""
        if self._tool_val_pos is None:
            fragment = self.buffer[self.chunk_start :]
            found = _find_tool_content_start(fragment, self._output_tool_name)
            if found is None:
                return ""
            rel_pos, double_escaped = found
            self._tool_val_pos = self.chunk_start + rel_pos
            self._tool_double_escaped = double_escaped
            if double_escaped:
                # 补一个起始引号让内层解码器判断闭合并跳过末尾转义
                self._tool_double_inner_buf = ""
                self._tool_double_inner_pos = 0

        if not self._tool_double_escaped:
            decoded, new_pos, closed = _decode_json_string_prefix(
                self.buffer, self._tool_val_pos
            )
            self._tool_val_pos = new_pos
            self._tool_val_closed = closed
            return decoded

        outer_decoded, new_outer_pos, outer_closed = _decode_json_string_prefix(
            self.buffer, self._tool_val_pos
        )
        self._tool_val_pos = new_outer_pos
        if outer_decoded:
            self._tool_double_inner_buf += outer_decoded
        decoded, new_inner_pos, inner_closed = _decode_json_string_prefix(
            self._tool_double_inner_buf, self._tool_double_inner_pos
        )
        self._tool_double_inner_pos = new_inner_pos
        if inner_closed or outer_closed:
            self._tool_val_closed = True
        return decoded

    @staticmethod
    def _parse_chunk(chunk_str: str) -> object | None:
        try:
            return json.loads(chunk_str)
        except (TypeError, ValueError):
            return _repair_truncated_json(chunk_str)

    def feed(self, data: str) -> Generator[list[object], None, None]:
        self.buffer += data

        while True:
            if not self.preamble_skipped:
                if self.buffer.startswith(XSSI_PREFIX):
                    self.buffer = self.buffer[len(XSSI_PREFIX) :].lstrip()
                elif XSSI_PREFIX.startswith(self.buffer):
                    break
                self.preamble_skipped = True

            made_progress = False
            while self._pos < len(self.buffer):
                ch = self.buffer[self._pos]

                if self.escape:
                    self.escape = False
                    self._pos += 1
                    continue

                if ch == "\\" and self.in_string:
                    self.escape = True
                    self._pos += 1
                    continue

                if ch == '"' and not self.escape:
                    self.in_string = not self.in_string
                    self._pos += 1
                    continue

                if self.in_string:
                    self._pos += 1
                    continue

                if ch == "[":
                    self.depth += 1
                    if self.depth == 3 and self.chunk_start is None:
                        self.chunk_start = self._pos
                elif ch == "]":
                    self.depth -= 1
                    if self.depth == 2 and self.chunk_start is not None:
                        chunk_str = self.buffer[self.chunk_start : self._pos + 1]
                        parsed = self._parse_chunk(chunk_str)
                        self.buffer = self.buffer[self._pos + 1 :]
                        self._pos = 0
                        self.chunk_start = None
                        self._reset_tool_extractor()
                        made_progress = True
                        if isinstance(parsed, list):
                            yield parsed
                        continue

                self._pos += 1

            if not made_progress:
                break

    def finish(self) -> Generator[list[object], None, None]:
        """流结束：把缓冲区里最后一个不完整的分块修复后交出去，防止丢字/丢finish/丢usage。"""
        fragment = ""
        if self.chunk_start is not None:
            fragment = self.buffer[self.chunk_start :]
        self.buffer = ""
        self._pos = 0
        self.chunk_start = None
        self.depth = 0
        self.in_string = False
        self.escape = False
        self._reset_tool_extractor()

        if not fragment.strip():
            return
        repaired = _repair_truncated_json(fragment)
        if not isinstance(repaired, list):
            return
        if parse_chunk_usage(repaired):
            yield repaired
            return
        if (
            len(repaired) > WIRE_RESPONSE_ID_INDEX
            and isinstance(repaired[WIRE_RESPONSE_ID_INDEX], str)
            and repaired[WIRE_RESPONSE_ID_INDEX]
        ):
            yield repaired
            return
        container = repaired[0] if repaired else None
        has_feedback = len(repaired) > 1 and isinstance(repaired[1], list)
        if (isinstance(container, list) and container) or has_feedback:
            candidate = parse_response_chunk(repaired)
            if (
                candidate.text
                or candidate.thinking
                or candidate.reasoning_images
                or candidate.images
                or candidate.function_calls
                or candidate.thought_signature
                or candidate.thinking_signature
                or candidate.text_signature
                or candidate.standalone_signature
                or candidate.finish_reason is not None
                or candidate.finish_message
                or candidate.safety_ratings
            ):
                yield repaired


__all__ = [
    "XSSI_PREFIX",
    "IncrementalJSONStreamParser",
]
