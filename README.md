# AI Studio Proxy（aistudio-api 号池网关）

> 面向 **Google AI Studio (PG)** 的多账号、多浏览器号池反代网关，将网页端 AI Studio 转换为标准的 **OpenAI 兼容接口（`/v1/*`）** 与 **Google Gemini 原生接口（`/v1beta/*`）**，配套真实浏览器专用 Cookie 同步扩展、PowerShell 交互式启动器，以及支持**白天 / 夜间模式**的可视化 Web 控制台。
>
> 本项目基于 [DeconstructedCube/aistudio-api](https://github.com/DeconstructedCube/aistudio-api) 二次开发，遵循 **MIT License** 开源（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）。

---

## 核心特性

### 1. 真实浏览器无感知 Cookie 同步 + 多配置无限分池（扩展 `v2.1.0`）
- **告别 Playwright 安全拦截**：不再使用容易触发 Google「此浏览器或应用可能不安全」的无头登录弹窗，直接使用你日常登录的 **Chrome / Edge** 配合内置 MV3 扩展 [extension/](extension/manifest.json)。
- **首次启动风险确认**：双击 `start.bat` 首次运行 [scripts/launcher.ps1](scripts/launcher.ps1) 时会明确弹出权限与安全风险提示：
  - **同意安装**：选择 Chrome 或 Edge 并引导加载扩展（权限仅限读取 `*.google.com` 登录态并推送至本机网关）；
  - **不同意**：跳过扩展安装，直接进入 Web 控制台手动导入 Cookie JSON。
- **突破单浏览器 10 账号限制**：支持在多个浏览器（Chrome / Edge）或同一个浏览器的多个配置文件（`Default`、`Profile 1`、`Profile 2`…）中安装同一扩展。后端通过各配置文件独立的 `instance_id` 精确区分归属，不同浏览器会话各自归入独立的 **Cookie 凭据组 #1 / #2 / #3…**。
- **严格隔离导入与更新边界**：
  - 后台日常同步、定时续期与 `401` 自动恢复严格遵循**只更新号池中已有账号**，绝不把浏览器其他账号私自塞入号池；
  - 新登录浏览器里的全部账号（支持自动探测 `u/0`..`u/N` 多登子账号）由你在 Web 控制台点击 **「一键导入所有 Cookie」** 或针对某个浏览器点击 **「导入账号」** 才主动入池。
- **Web 端开关启动与实时生效续期**：可在后台查看每个浏览器的连接状态与名下账号、修改别名、独立开关「启动时打开 PG」，修改自动续期间隔后会立刻唤醒后台任务并通知所有在线扩展重建定时器。

### 2. 双协议代理与号池智能调度
- **OpenAI 兼容协议**：支持 `POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models`、`POST /v1/images/generations`（流式 / 非流式、Function Calling、`response_format`）。
- **Google Gemini 原生协议**：完整支持 `/v1beta/models/...:generateContent`、`:streamGenerateContent` 等原生端点。
- **精细化调度策略**（详见 [config.yaml](config.yaml)）：
  - **429 按账号与模型独立冷却**：单个模型触发 429 只冷却该账号的对应模型族，同账号其他模型照常可用；默认每日 **北京时间 `16:00`** 自动重置（可在首页直接修改）。
  - **网络故障不烧额度**：`5xx` / 传输抖动先在同账号退避重试，达到阈值后软规避换号，不计入 429 冷却。
  - **订阅等级与输出增强**：自动识别 `Free` / `Plus` / `Pro` / `Ultra` / `Ultra_20X` 等级以匹配付费模型；内置抗截断（`-nt`）、假流式（`-fake`）变体与模型别名映射。
  - **本地 WAA 签名引擎**：通过 `waa-signer` Go 守护进程经标准输入输出 IPC 完成 BotGuard/WAA 签名，资源占用极低。

### 3. 全新电光靛蓝 Web 控制台（支持白天 / 夜间模式）
内置 Vue 3 + Tailwind CSS v4 控制台，顶部与登录页右上角均提供**白天 / 夜间模式一键切换**并自动记忆偏好：
- **模型额度总览（`/`）**：首页用进度条 + 剩余次数 / 总额度卡片直观展示所有可用模型，支持筛选有余量模型、复制模型与变体名、调整额度重置时刻。
- **账号与号池（`/accounts`）**：按 `Cookie 凭据组` 与来源浏览器展示所有子账号，支持一键导入浏览器全部 Cookie、批量启用/停用/清除冷却、清理异常残留与查看每号模型冷却详情。
- **Cookie 同步与续期（`/cookies`）**：管理已装扩展的浏览器与配置文件（重命名、自动拉起开关、单配置导入），配置网关与扩展各自推送间隔并立即生效。
- **运行日志与报错排查（`/diagnostics`）**：在线查看实时后端日志（`data/gateway.log`）、持久化错误记录（`data/errors.jsonl`）与请求调用流水。
- **系统配置（`/settings`）**：API Key 管理、**局域网 / 公网 / 域名调用接入指南卡片**（自动探测本机局域网 IP，提供防火墙命令与 Nginx / Caddy / Cloudflare Tunnel 配置模板）、增强参数开关、实时模型探测与可视化 YAML 编辑。

---

## 快速开始（Windows）

### 方式一：使用一键包（内置已编译好的 `waa-signer.exe`）
1. 将压缩包解压到**路径不含特殊字符**的文件夹（例如 `D:\aistudio-api`）。
2. 双击根目录下的 **[start.bat](start.bat)** 启动网关与 PowerShell 引导控制台：
   - 首次运行会自动初始化 `.venv` 并安装 Python 依赖；
   - 按提示确认扩展安装方式后，会自动拉起已启用的浏览器打开 Google AI Studio (PG)，同时在默认浏览器打开控制台 `http://localhost:8080`。
3. 如后续更新过代码或前端，再次双击 `start.bat` 会自动识别代码更新时间并重启旧网关（也可在引导菜单选择 `9  重启网关服务`）。

### 方式二：从源码部署运行
```powershell
git clone https://github.com/sitingge/gereng-aituchuang.git
cd gereng-aituchuang

# 安装 Python 依赖与本地签名器（或运行根目录 install.bat）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.\scripts\build-signer-offline.ps1

# 启动网关
.\start.bat
```

### 常用批处理脚本
| 脚本 | 用途 |
|---|---|
| [start.bat](start.bat) | 主入口：检查/重启网关、按开关拉起浏览器打开 PG、进入交互菜单 |
| [停止服务.bat](停止服务.bat) | 停止正在运行的网关与签名器进程 |
| [设置开机自启.bat](设置开机自启.bat) | 添加到 Windows 当前用户启动项 |
| [取消开机自启.bat](取消开机自启.bat) | 从开机启动项中移除 |
| [创建桌面快捷方式.bat](创建桌面快捷方式.bat) | 在桌面创建「Google 号池网关」快捷方式 |

> Docker 与 Linux/macOS 原生启动文件（[Dockerfile](Dockerfile)、[docker-compose.yml](docker-compose.yml)、[start.sh](start.sh)、[install.sh](install.sh)）同样保留在根目录中供服务器容器化部署使用。

---

## 首次使用步骤

1. **导入账号 Cookie**：
   - **已安装专用扩展（推荐）**：在浏览器打开任意已登录 Google 账号的 [Google AI Studio](https://aistudio.google.com/prompts/new_chat)，到 Web 控制台 **「账号与号池」** 或 **「Cookie 续期」** 点击 **「一键导入所有 Cookie」**（多浏览器/多配置请分别打开后导入，将自动归入独立凭据组）。
   - **未装扩展（手动模式）**：在控制台点击手动导入，贴入 Cookie-Editor 导出的 JSON 或文本即可。
2. **设置调用密钥（如需对外开放必做）**：
   - 前往 **「系统配置 → API 密钥管理」** 添加密钥，或修改 [config.yaml](config.yaml) 中的 `api_keys`；
   - 如需暴露控制台到局域网之外，请务必在启动前设置环境变量 `AISTUDIO_WEB_PASSWORD` 为管理后台加锁（同时扩展弹窗内也要填写相同密码）。
3. **客户端接入**：
   - **OpenAI 兼容客户端**（Cherry Studio / SillyTavern / NextChat / ChatBox）：Base URL 填 `http://127.0.0.1:8080/v1`
   - **Google Gemini 原生 SDK / 客户端**：Base URL 填 `http://127.0.0.1:8080`（不要重复手动加 `/v1beta`）

---

## 局域网、公网与域名调用

服务默认绑定 `0.0.0.0:8080`，已开启反向代理头识别（`X-Forwarded-For` / `X-Forwarded-Proto`）并对 `/v1/*`、`/v1beta/*`、`/health` 放行浏览器 CORS（管理接口 `/pool/*` 仅限本机浏览器扩展跨域）。

- 可直接在 Web 控制台 **「系统配置 → API 密钥与客户端接入」** 查看本机自动检测到的局域网 IP、一键复制防火墙放行命令及 Nginx / Caddy / Cloudflare Tunnel 反代配置；
- 完整配置步骤与常见排查见 [局域网、公网与域名调用接入指南](docs/NETWORK_ACCESS_GUIDE.md)。

---

## API 调用示例

### OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="your-api-key",
)

resp = client.chat.completions.create(
    model="gemini-3.8-flash",
    messages=[{"role": "user", "content": "你好"}],
)
print(resp.choices[0].message.content)
```

### Google GenAI SDK（Python）
```python
from google import genai

client = genai.Client(
    api_key="your-api-key",
    http_options={
        "api_version": "v1beta",
        "base_url": "http://127.0.0.1:8080",
    },
)

resp = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Hello",
)
print(resp.text)
```

### cURL 快速测试
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"gemini-3.8-flash","messages":[{"role":"user","content":"Hello"}]}'
```

---

## 目录结构与运行数据说明

```text
.
├── config.yaml                  # 主配置（API Keys、轮换调度、模型别名、增强开关）
├── start.bat                    # Windows 一键启动入口
├── main.py                      # FastAPI 服务与 CLI 入口
├── extension/                   # Google PG 专用 Cookie 同步扩展源码（v2.1.0）
├── scripts/
│   ├── launcher.ps1             # PowerShell 首次风险引导与多浏览器调度脚本
│   └── build-signer-offline.ps1 # 国内镜像编译 waa-signer 脚本
├── src/aistudio_api/            # 网关后端源码与编译后静态前端（static/）
├── web/                         # Vue 3 + Vite + Tailwind v4 管理控制台源码
├── waa-signer/                  # Go + SpiderMonkey WAA 签名器源码与产物
├── docs/                        # 接入指南与架构协议文档
└── data/                        # 运行时数据目录（不纳入 Git，切勿外传）
    ├── accounts/                # 账号凭据与 Cookie（等同 Google 登录态）
    ├── browser_instances.json   # 多浏览器实例与凭据组归属绑定
    ├── launcher_prefs.json      # 风险确认、禁用自启配置与浏览器别名
    ├── rotator_state.json       # 账号 429 冷却与额度统计状态
    ├── gateway.log              # 后端实时运行日志
    └── errors.jsonl             # 持久化错误记录
```

> **安全提示**：切勿将 `data/` 目录或已填写了真实 `api_keys` 的 `config.yaml` 上传至公开仓库或分享给他人。`docs/BOTGUARD_VERIFICATION_CHAIN.md` 与前端 RPC 常量中出现过的 `AIzaSy...` 字符串仅是 Google AI Studio 网页前端自带的公开客户端标识，并非个人密钥。

---

## 相关文档与开发测试

- [局域网、公网与域名调用接入指南](docs/NETWORK_ACCESS_GUIDE.md)
- [号池与 OpenAI 双协议改造说明](docs/POOL_AND_OPENAI.md)
- [系统架构设计](docs/ARCHITECTURE.md)
- [Wire 协议逆向规范](docs/WIRE_SPECIFICATION.md)
- [BotGuard 验证链路机制](docs/BOTGUARD_VERIFICATION_CHAIN.md)
- [WAA 虚拟机内部架构规范](docs/WAA_VM_ARCHITECTURE.md)

### 前端构建与后端测试
```powershell
# 编译 Web 管理控制台（输出至 src/aistudio_api/static/）
cd web
npx vue-tsc -b
npx vite build

# 运行单元测试
cd ..
uv run --with pytest --with pytest-asyncio --python .venv\Scripts\python.exe python -m pytest -q tests/unit
```

---

## 借物表与致谢（Credits & Acknowledgments）

本项目基于以下开源项目与社区实现进行二次开发与整合，各自仍遵循其原始开源许可：

- **[DeconstructedCube/aistudio-api](https://github.com/DeconstructedCube/aistudio-api)**（MIT License）：上游基础项目，提供了 FastAPI 网关核心架构、Wire 协议编解码、账号轮换框架与 `waa-signer` 集成基础。
- **[Mag1cFall/AIStudio2API](https://github.com/Mag1cFall/AIStudio2API)**：提供了内嵌 SpiderMonkey 152 运行时、Firefox 152 DOM / WebIDL 宿主环境及 uTLS 传输层参考实现（独立模块 `waa-signer` 由其核心逻辑适配抽取）。
- **[Lianues/aistudio-pg-bridge](https://github.com/Lianues/aistudio-pg-bridge)**：开创了无浏览器 WAA 证明签名服务思路与 `/v1/proof/mint` 接口规范。
- **[spinsnow](https://waa.spinsnow.fun)**：提供了稳定的 Node.js VM WAA 证明中继方案参考。
- **[Camoufox](https://github.com/daijro/camoufox)** & **[go-browserforge](https://github.com/brainplusplus/go-browserforge)**：提供了真实浏览器指纹数据集与抗指纹生成算法。
- **[Cookie-Editor](https://github.com/Moustachauve/cookie-editor)**：内置「AI Studio PG · Cookie 同步」扩展的浏览器 Cookie 采集与导出格式仿照其机制编写，并收敛到仅读取 Google AI Studio 相关站点。

---

## 开源协议（License）

本项目采用 **[MIT License](LICENSE)** 开源：

- 上游原项目：[https://github.com/DeconstructedCube/aistudio-api](https://github.com/DeconstructedCube/aistudio-api)（`Copyright (c) 2026 DeconstructedCube`，MIT License）
- 本仓库二次开发与新增部分：`Copyright (c) 2026 sitingge`（MIT License）

完整许可正文请查看 [LICENSE](LICENSE)，上游版权声明保留与第三方组件归属说明请查看 [NOTICE](NOTICE)。

```text
MIT License

Copyright (c) 2026 DeconstructedCube
Copyright (c) 2026 sitingge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
