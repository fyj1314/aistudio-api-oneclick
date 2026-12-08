"""Runtime configuration helpers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 加载 .env 文件（如果存在）
load_dotenv()

DEFAULT_TEXT_MODEL = os.getenv("AISTUDIO_DEFAULT_TEXT_MODEL", "gemini-flash-latest")


def _load_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
    return None


def _load_bool_env(*names: str, default: bool) -> bool:
    value = _load_env(*names)
    if value is None:
        return default
    return value not in ("0", "false", "False")


def _load_web_password() -> str | None:
    return os.getenv("AISTUDIO_WEB_PASSWORD") or os.getenv("AISTUDIO_ADMIN_PASSWORD")


def _load_dump_requests_env() -> bool:
    """检查 DEBUG / AISTUDIO_DEBUG 环境变量是否启用请求转储。

    注意：此环境变量专用于触发请求详细信息转储 (Dump)，不影响日志输出级别。
    """
    val = _load_env("DEBUG", "AISTUDIO_DEBUG", "AISTUDIO_DUMP_REQUESTS")
    if val is None:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on", "dump", "y", "t")


def _load_dump_to_file_env() -> bool:
    """检查 AISTUDIO_DUMP_FILE / AISTUDIO_DUMP_TO_FILE 环境变量是否启用将请求转储持久化保存到文件。"""
    val = _load_env("AISTUDIO_DUMP_FILE", "AISTUDIO_DUMP_TO_FILE")
    if val is None:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on", "dump", "y", "t")


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"
_TEMPLATE_CONFIG_PATHS = (
    _PROJECT_ROOT / "defaults" / "config.yaml",
    _DEFAULT_CONFIG_PATH,
)


def resolve_config_file(config_path: str | os.PathLike[str] | None = None) -> Path:
    """解析配置文件路径（优先使用 AISTUDIO_CONFIG_FILE 环境变量）。

    若目标路径配置文件不存在，则自动从内置配置模板初始化复制，绝不覆盖已有配置文件。
    """
    if config_path is not None:
        target = Path(config_path)
    else:
        override = os.getenv("AISTUDIO_CONFIG_FILE")
        target = Path(override) if override else _DEFAULT_CONFIG_PATH

    if not target.exists():
        for template in _TEMPLATE_CONFIG_PATHS:
            if template.is_file():
                try:
                    if template.resolve() == target.resolve():
                        break
                except OSError:
                    pass
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(template, target)
                    break
                except OSError:
                    pass
    return target


def resolve_data_dir() -> Path:
    """解析数据存储根目录（优先使用 AISTUDIO_DATA_DIR 环境变量）。"""
    override = os.getenv("AISTUDIO_DATA_DIR")
    if override:
        path = Path(override).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    _DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return _DEFAULT_DATA_DIR.resolve()


def resolve_stats_file() -> Path:
    """解析调用量与 Token 统计持久化文件路径（优先使用 AISTUDIO_STATS_FILE）。"""
    override = os.getenv("AISTUDIO_STATS_FILE")
    if override:
        path = Path(override).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return resolve_data_dir() / "stats.json"


def resolve_rotator_state_file() -> Path:
    """解析账号调度与 429 冷却状态持久化文件路径（优先使用 AISTUDIO_ROTATOR_STATE_FILE）。"""
    override = os.getenv("AISTUDIO_ROTATOR_STATE_FILE")
    if override:
        path = Path(override).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return resolve_data_dir() / "rotator_state.json"


_AUTH_SEARCH_ROOTS = [
    _DEFAULT_DATA_DIR,  # 项目内 data/ 目录
]


def discover_auth_file() -> str | None:
    override = os.getenv("AISTUDIO_AUTH_FILE")
    if override:
        return override

    for root in _AUTH_SEARCH_ROOTS:
        if not root.is_dir():
            continue
        # 优先从 registry.json 读取活跃账号
        registry_path = root / "accounts" / "registry.json"
        if registry_path.exists():
            try:
                registry = json.loads(registry_path.read_text(encoding="utf-8"))
                active_id = registry.get("active_account_id")
                if active_id:
                    auth_path = root / "accounts" / active_id / "auth.json"
                    if auth_path.exists():
                        return str(auth_path)
            except (json.JSONDecodeError, KeyError):
                pass
    return None


def _normalize_proxy_url(raw: str | None, *, default_scheme: str = "http") -> str | None:
    """将各种代理格式规范为带协议头的 URL（兼容 httpx 与 Go waa-signer）。"""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.lower() in ("none", "off", "direct", "disabled", "false"):
        return None

    # Windows 注册表 ProxyServer 可能是分协议格式：http=127.0.0.1:7890;https=127.0.0.1:7890;socks=127.0.0.1:10808
    if "=" in text and "://" not in text.split("=", 1)[0]:
        mapping: dict[str, str] = {}
        for item in text.split(";"):
            part = item.strip()
            if "=" not in part:
                continue
            key, _, val = part.partition("=")
            k = key.strip().lower()
            v = val.strip()
            if k and v:
                mapping[k] = v
        for key, scheme in (("https", "http"), ("http", "http"), ("socks", "socks5"), ("socks5", "socks5")):
            if key in mapping:
                return _normalize_proxy_url(mapping[key], default_scheme=scheme)
        return None

    if "://" in text:
        scheme, _, rest = text.partition("://")
        s = scheme.strip().lower()
        rest = rest.strip()
        if not rest:
            return None
        if s in ("socks", "socks5h", "socks4", "socks4a"):
            return f"socks5://{rest}"
        if s in ("http", "https", "socks5"):
            return f"{s}://{rest}"
        return f"{default_scheme}://{rest}"

    return f"{default_scheme}://{text}"


def _read_windows_system_proxy_signature() -> tuple[int, str] | None:
    """轻量读取 Windows 注册表系统代理原始状态（仅读内存注册表，不做任何端口扫描）。"""
    import sys

    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enabled_raw, _ = winreg.QueryValueEx(key, "ProxyEnable")
            enabled = 1 if int(enabled_raw or 0) == 1 else 0
            try:
                server_raw, _ = winreg.QueryValueEx(key, "ProxyServer")
                server = str(server_raw or "").strip()
            except OSError:
                server = ""
            return (enabled, server)
    except Exception:
        return None


def _discover_windows_system_proxy() -> str | None:
    """读取 Windows 系统代理设置（支持 Clash / Clash Verge / v2rayN 等任意端口，无需开 TUN）。"""
    sig = _read_windows_system_proxy_signature()
    if sig is not None:
        enabled, server = sig
        if enabled == 1 and server:
            normalized = _normalize_proxy_url(server)
            if normalized:
                return normalized
        return None
    try:
        import sys

        if sys.platform != "win32":
            return None
        import urllib.request

        proxies = urllib.request.getproxies()
        for k in ("https", "http", "socks", "all"):
            val = proxies.get(k)
            if val:
                normalized = _normalize_proxy_url(
                    str(val), default_scheme="socks5" if k == "socks" else "http"
                )
                if normalized:
                    return normalized
    except Exception:
        pass
    return None


def _probe_common_local_proxy_ports() -> str | None:
    """仅在首次启动且未配置环境变量/系统代理时探测一次常见本地代理端口，平时绝不重复扫描。"""
    import socket

    for port in (7890, 7897, 10808, 10809):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.05)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return f"http://127.0.0.1:{port}"
        except Exception:
            pass
    return None


def _read_env_proxy_signature() -> tuple[str | None, str | None]:
    explicit_override = os.getenv("AISTUDIO_PROXY")
    if explicit_override is not None and explicit_override.strip():
        return ("explicit", explicit_override.strip())
    for env_key in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        val = os.environ.get(env_key)
        if val and val.strip():
            return ("env", val.strip())
    return (None, None)


def discover_proxy_url(*, allow_port_probe: bool = True) -> str | None:
    kind, raw = _read_env_proxy_signature()
    if kind == "explicit":
        return _normalize_proxy_url(raw)
    if kind == "env":
        normalized_env = _normalize_proxy_url(raw)
        if normalized_env:
            return normalized_env

    # 优先读取 Windows 系统代理（兼容任意端口的 Clash / Clash Verge / v2rayN / Mihomo）
    win_proxy = _discover_windows_system_proxy()
    if win_proxy:
        return win_proxy

    if allow_port_probe:
        return _probe_common_local_proxy_ports()
    return None


_PROXY_STATE_INITIALIZED: bool = False
_PROXY_STATE_SIGNATURE: tuple[object, ...] | None = None
_PROXY_STATE_VALUE: str | None = None


def get_current_proxy_url(*, force_refresh: bool = False) -> str | None:
    """事件式感知代理变化：平时不扫描端口；仅当环境变量或 Windows 系统代理值真正发生变化时才更新。"""
    global _PROXY_STATE_INITIALIZED, _PROXY_STATE_SIGNATURE, _PROXY_STATE_VALUE

    env_sig = _read_env_proxy_signature()
    win_sig = _read_windows_system_proxy_signature()
    current_sig: tuple[object, ...] = (env_sig, win_sig)

    if _PROXY_STATE_INITIALIZED and not force_refresh and current_sig == _PROXY_STATE_SIGNATURE:
        return _PROXY_STATE_VALUE

    # 仅在首次初始化（或显式 force_refresh）时允许兜底探测本地端口；
    # 后续运行期间系统代理切换直接按注册表/环境变量值生效，绝不扫描端口。
    allow_probe = (not _PROXY_STATE_INITIALIZED) or force_refresh
    if env_sig[0] in ("explicit", "env"):
        value = _normalize_proxy_url(env_sig[1])
    elif win_sig is not None:
        enabled, server = win_sig
        value = _normalize_proxy_url(server) if (enabled == 1 and server) else None
        if value is None and allow_probe and enabled == 0:
            value = _probe_common_local_proxy_ports()
    else:
        value = discover_proxy_url(allow_port_probe=allow_probe)

    _PROXY_STATE_INITIALIZED = True
    _PROXY_STATE_SIGNATURE = current_sig
    _PROXY_STATE_VALUE = value
    return value


def resolve_timezone() -> str:
    """解析系统或配置时区（优先使用 AISTUDIO_TIMEZONE 环境变量）。"""
    override = os.getenv("AISTUDIO_TIMEZONE")
    if override and override.strip():
        return override.strip()
    try:
        from datetime import datetime

        tz = datetime.now().astimezone().tzinfo
        if tz:
            tz_str = str(tz)
            if "/" in tz_str:
                return tz_str
    except Exception:
        pass
    return "America/Los_Angeles"


@dataclass(slots=True)
class Settings:
    port: int = int(os.getenv("AISTUDIO_PORT", "8080"))
    auth_file: str | None = discover_auth_file()
    tmp_dir: str = os.getenv("AISTUDIO_TMP_DIR", tempfile.gettempdir())
    _proxy_url_override: str | None = None
    _has_proxy_url_override: bool = False
    web_password: str | None = _load_web_password()
    api_keys: frozenset[str] = frozenset()
    timezone: str = resolve_timezone()
    data_dir: str = str(resolve_data_dir())
    accounts_dir: str = os.getenv("AISTUDIO_ACCOUNTS_DIR", "")
    stats_file: str = str(resolve_stats_file())
    rotator_state_file: str = str(resolve_rotator_state_file())
    config_file: str = str(resolve_config_file())
    persist_stats: bool = _load_bool_env("AISTUDIO_PERSIST_STATS", default=True)
    persist_rotator: bool = _load_bool_env("AISTUDIO_PERSIST_ROTATOR", default=True)
    dump_requests: bool = _load_dump_requests_env()
    dump_to_file: bool = _load_dump_to_file_env()
    dump_dir: str = os.getenv("AISTUDIO_DUMP_DIR", str(_PROJECT_ROOT / "dumps"))
    log_level: str = "INFO"

    @property
    def proxy_url(self) -> str | None:
        """动态返回当前有效代理，运行期切换代理软件或端口时自动生效。"""
        if self._has_proxy_url_override:
            return self._proxy_url_override
        return get_current_proxy_url()

    @proxy_url.setter
    def proxy_url(self, value: str | None) -> None:
        self._proxy_url_override = value
        self._has_proxy_url_override = True

    @property
    def auth_enabled(self) -> bool:
        """网页管理端鉴权是否开启。"""
        return bool(self.web_password)


settings = Settings()
