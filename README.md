# thcode

终端 AI 编程助手，原生兼容私有 TokenHub 网关：
- OpenAI 兼容 Chat Completions 协议
- 流式 SSE
- 工具调用循环

## 目录结构

```
thcode/
├── pyproject.toml           # 打包与入口点（thcode 命令）
├── README.md
├── thcode/
│   ├── cli.py               # 参数解析、REPL、exec、doctor 子命令
│   ├── config.py            # 配置加载：环境变量 > ~/.thcode/config.toml > 默认值
│   ├── client.py            # TokenHub HTTP 客户端：SSE 解析、tool_calls 分片合并、重试与错误提示
│   ├── agent.py             # Agent 工具调用循环、arguments 容错、最大轮次保护
│   ├── skills.py            # 技能（skill）发现与 SKILL.md frontmatter 解析
│   ├── sessions.py          # 会话持久化：JSONL 保存/加载/列表、图片资源外置
│   ├── instructions.py      # 自动读取 AGENTS.md / CLAUDE.md 并注入 system prompt
│   ├── images.py            # 图片校验、base64 编码、OpenAI image_url 多模态块
│   ├── context.py           # 历史消息中较早 tool 输出的自动截断
│   ├── tools.py             # 内置工具：read_file/write_file/replace_in_file/search_files/run_shell、审批
│   ├── security.py          # workspace 路径边界校验（含符号链接逃逸）
│   ├── diff.py              # 写文件/替换前的 diff 预览
│   └── ui.py                # rich 终端渲染与确认交互
└── tests/                   # pytest 单元测试（mock 响应，不访问真实网关）
```

## 安装

```bash
cd /home/sti/Github/thcode
.venv/bin/pip install -e .
# 之后可直接使用
.venv/bin/thcode --help
# 或激活虚拟环境后使用全局命令 thcode
source .venv/bin/activate
thcode --help
```

## 配置

优先级：**环境变量 > `~/.thcode/config.toml` > 默认值**

环境变量：

| 变量 | 说明 |
| --- | --- |
| `TOKENHUB_BASE_URL` | 网关地址，默认 `https://tokenhub.susu-ai.xyz/v1`（带不带 `/v1` 均可） |
| `TOKENHUB_API_KEY` | `Authorization: Bearer <API_KEY>` |
| `TOKENHUB_PROXY_TOKEN` | `X-Proxy-Token`（Caddy 边缘鉴权） |
| `TOKENHUB_MODEL` | 默认模型，如 `openai/gpt-6.2-sol` |

`~/.thcode/config.toml` 示例：

```toml
base_url = "https://tokenhub.susu-ai.xyz/v1"
api_key = "sk-tzbq5itn"
proxy_token = "078de6b7"
model = "openai/gpt-6.2-sol"
auto_approve = false       # 仅在明确开启时跳过写文件/执行命令的确认
max_tool_rounds = 15       # 单轮用户输入内允许的最大连续工具调用轮次
request_timeout = 120.0
max_read_lines = 2000
max_tool_output_chars = 30000
tool_history_budget_chars = 60000
keep_recent_tool_results = 4
```

> 建议把 `config.toml` 权限设为 `chmod 600 ~/.thcode/config.toml`。

## 使用

```bash
# 交互式 REPL（Alt+Enter 换行，Enter 提交；行尾加 \ 回车也可换行）
thcode
thcode --model openai/gpt-6.2-sol --auto-approve

# 单次非交互执行
thcode exec "列出当前目录的文件并总结项目结构"
thcode exec --auto-approve "把 README.md 里的 TODO 改成 DONE"

# 网关连通性自检（推荐先跑这个）
thcode doctor

# 会话持久化
thcode --continue                 # 恢复当前工作目录最近一次会话
thcode --resume <SESSION_ID>      # 恢复指定会话
thcode sessions                   # 列出当前工作目录的历史会话
thcode --no-save exec "..."       # 不保存本次会话
```

内置斜杠命令：`/help`、`/clear`（开启新会话）、`/model <name>`、`/skills`、`/sessions`、`/resume [id]`、`/image <path>`、`/exit`（`/quit`）。

### 会话持久化

- 位置：`~/.thcode/sessions/<workspace-key>/<session-id>.jsonl`，按工作目录（绝对路径的哈希）隔离，不同项目互不干扰。
- 格式：每行一条 JSON —— 首行 `_type: meta`（session_id、workspace、model、created_at、updated_at、title），其余行为完整聊天消息（含 `tool_calls`、`role: tool` 结果、多模态图片块）。写入采用临时文件 + 原子替换。
- 自动保存：`run_turn` 每轮结束后自动保存；`/clear` 会开启新会话而不是覆盖旧记录。
- 图片：多模态 `data:` URL 会外置为 `<session-id>.assets/<hash>.<ext>`，JSONL 保持小巧可读；恢复时自动重新内联，文件缺失则替换为文字提示。
- 恢复：`--continue` 恢复最近一次，`--resume <id>` 恢复指定会话；REPL 内 `/sessions` 列历史、`/resume [id]` 恢复。恢复时保留当前系统提示（技能可能已变化），并按会话记录的模型恢复。
- `--no-save` 关闭自动保存（测试脚本/一次性任务适用）。

### Token 用量统计

- 请求体自动携带 `stream_options: {"include_usage": true}`，从 SSE 结尾块解析 `usage`（`prompt_tokens` / `completion_tokens` / `total_tokens`）。
- 每轮结束在回复下方打印一行：`本轮 tokens: prompt=… completion=… total=… · 会话累计 tokens: …`（工具调用循环中多次 API 请求会累加为同一轮）。
- 网关若不支持 `stream_options` 返回 HTTP 400，自动去掉该字段重试并记住（本次会话后续请求不再发送），打印一条降级提示；与本字段无关的 400 照常报错。
- `/clear` 开启新会话时会重置会话累计值；网关完全不返回 `usage` 时不显示该行，也不报错。

### Ctrl-C 中断行为

- 流式回复过程中按 Ctrl-C：只中断当前请求并回到提示符，不会退出 CLI；本轮未完成的消息会整体回滚，历史保持合法。
- `run_shell` 执行期间按 Ctrl-C：向子进程组发送 SIGTERM/SIGKILL 终止整个进程组（`start_new_session=True` 避免信号直接杀死 thcode），返回「被用户中断」的工具结果交给模型，随后回到提示符。
- 写文件/执行命令的确认提示中按 Ctrl-C：视为拒绝，并回滚本轮。
- `exec` 模式下按 Ctrl-C：打印「已中断」并以退出码 130 结束。
- 意外的其他异常同样会回滚半截的本轮消息，不会留下悬空的 `tool_calls`。

### 撤销修改（/undo）

- `write_file` / `replace_in_file` 每次真正写入前，会把修改前的完整内容记入撤销栈（`run_shell` 不纳入，影响面不可控）。
- REPL 中 `/undo` 撤销最近一次文件修改并恢复原内容（若文件是新建的则删除）；`/undo 3` 连续撤销 3 次；`/undo list` 查看可撤销列表。
- 撤销栈落盘在会话目录 `<session-id>.undo.json`，配合 `--continue` / `--resume` 可在重启后继续撤销；`/clear` 开启新会话时清空撤销栈。
- 被拒绝的写入不会进入撤销栈。

### 项目说明（AGENTS.md）

- 启动/重置会话时自动读取当前工作区及其仓库根（含 `.git` / `pyproject.toml` / `package.json` 等标记的最近上级目录）中的 `AGENTS.md`，注入到 system prompt 的「项目说明」段；无 `AGENTS.md` 时回退读取同目录的 `CLAUDE.md`，两者都存在时优先 `AGENTS.md`。
- 仓库根与工作区两级文件可同时生效（上层在前）；单文件超过 16 KB（或 12000 字符）会截断并标注。
- 只读取固定文件名，符号链接指向搜索范围之外时会被忽略。
- 仅在创建/重置会话（启动、`/clear`、`/resume`）时读取；修改 `AGENTS.md` 后重启会话或 `/clear` 生效。

### 技能（skills）

技能是一份可复用的操作手册（Markdown + frontmatter），模型按需加载，不占用常驻上下文。

**存放位置**（同名时项目级优先于用户级）：

1. `<工作目录>/.thcode/skills/<目录>/SKILL.md`
2. `~/.thcode/skills/<目录>/SKILL.md`

**`SKILL.md` 格式**：

```markdown
---
name: commit-msg
description: 按 Conventional Commits 规范生成 Git 提交信息
---
# 提交信息生成流程

1. 运行 `git diff --staged --stat` 查看改动。
2. 按 `<type>(<scope>): <subject>` 格式生成标题。
...
```

- `name` 缺省时使用目录名；`description` 会进入系统提示的技能目录。
- 技能目录下可放 `scripts/`、`references/` 等附带文件，模型可以 `read_file` 只读访问（这些文件不影响 workspace 路径边界；写入仍被拦截）。

**工作方式**：

- 启动时（及各轮对话请求前）把技能目录（名称 + 描述 + 来源）注入系统提示；
- 存在可用技能时，向模型额外提供 `use_skill(name)` 工具，调用后返回技能完整正文；
- `/skills` 列出当前已加载的技能及来源；修改技能文件后重启会话即可生效。

### 图片（多模态输入）

支持两条看图路径（需要所选模型支持视觉输入，如 `openai/gpt-6.2-sol`）：

1. **命令行传图**：`--image` 把本地图片以 `image_url` data URL 形式随用户消息发送。
   ```bash
   thcode exec --image shot.png "这张图里的报错是什么原因？"
   thcode exec --image before.png --image after.png "对比两张图找出变化"
   ```
   REPL 中可用 `/image <path>` 预先附加（可多次），下一条消息一并发送，`/image clear` 清除待发图片。
2. **工具读图**：模型自身可以调用 `view_image(path)` 读取 workspace 内的图片（PNG/JPEG/GIF/WEBP/BMP，单张 ≤ 10 MB），
   图片随该条 `role: tool` 消息以 OpenAI 多模态 content 块回传给模型。

安全约束：两条路径都校验图片必须位于当前工作目录内（解析符号链接），越界、非图片格式、空文件或超限都会返回明确错误。

### 工具与审批

| 工具 | 说明 | 默认审批 |
| --- | --- | --- |
| `read_file` | 按行号读取文件，支持 `start_line/end_line`，限制最大行数 | 自动执行 |
| `write_file` | 新建/覆盖文件，写前展示 diff 预览 | 需确认 |
| `replace_in_file` | 精确替换唯一匹配的文本 | 需确认 |
| `search_files` | 优先 `rg`，否则 Python 搜索，自动忽略 `.git`/`node_modules`/`__pycache__` 等 | 自动执行 |
| `run_shell` | 在工作目录执行 shell，超长输出头尾截断 | 需确认 |
| `use_skill` | 加载指定技能的完整说明（仅当存在可用技能时提供） | 自动执行 |
| `view_image` | 读取 workspace 内的图片并以多模态块返回给模型 | 自动执行 |

审批提示：`[y] 执行 / [n] 拒绝 / [a] 本会话自动放行该工具`。
只对 `write_file`、`replace_in_file`、`run_shell` 生效；非交互环境（如 `exec` 且 stdin 非 TTY）默认拒绝，除非加 `--auto-approve`。
所有文件工具都会校验路径必须位于当前工作目录（解析符号链接后）内，越界一律拒绝。

## 测试

```bash
.venv/bin/python -m pytest -q
```

测试覆盖：SSE 流式 `tool_calls` 分片按 `index` 合并、并行工具调用、非法 JSON 容错（错误回传给模型）、路径越界/符号链接逃逸拦截、审批与自动放行、429/5xx 退避重试、401/403/404 错误提示、工具输出历史截断。

## 常见报错排查

- **HTTP 403（响应体为空，server: Caddy）**：Caddy 边缘层拒绝，通常是 `X-Proxy-Token` 不正确，或当前出口 IP 未在网关白名单内。先核对 `TOKENHUB_PROXY_TOKEN` 与 `config.toml`；仍为空 403 时检查网关侧该 token 是否仍有效及 IP 限制。
- **HTTP 401**：`Authorization: Bearer` 的 API Key 无效或缺失，检查 `TOKENHUB_API_KEY`。
- **HTTP 404**：`BASE_URL` 或模型名错误；BASE_URL 应类似 `https://tokenhub.susu-ai.xyz/v1`。
- **HTTP 429 / 5xx**：自动指数退避重试（默认 3 次，尊重 `Retry-After`），持续失败时打印网关错误信息。
- **工具参数解析失败**：不会崩溃，错误文本会作为 `role: tool` 回传给模型让其自我修正。
- **达到最大轮次**：默认 15 轮，可通过配置或 `--max-rounds` 调整；达到上限后会要求模型直接总结。

## 自检命令

```bash
TOKENHUB_BASE_URL="https://tokenhub.susu-ai.xyz/v1" \
TOKENHUB_API_KEY="sk-tzbq5itn" \
TOKENHUB_PROXY_TOKEN="078de6b7" \
TOKENHUB_MODEL="openai/gpt-6.2-sol" \
.venv/bin/thcode doctor
```
