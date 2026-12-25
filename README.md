# OrderAgent · 数码电商售后助手

在本地商城里查订单、问商品参数、排查耳机 / 鼠标 / 键盘故障，再到开发者调试台查看哪些建议有效、哪些问题还缺少方案。

项目使用 LangChain Deep Agents、DeepSeek、FastAPI 和 SQLite。可使用仓库自带的知识，也可接入 RAGFlow。**订单、退货入口和人工交接均为模拟，无法提交真实退款或联系真人客服。**

| 想做什么 | 从哪里开始 | 需要什么 |
| --- | --- | --- |
| 确认项目能运行 | [查一笔演示订单](#1-查一笔演示订单) | Python 3.12、uv |
| 在浏览器和客服对话 | [启动商城](#2-启动商城) | DeepSeek API Key |
| 观察记忆与经验变化 | [打开开发者调试台](#3-打开开发者调试台) | 独立管理员账号 |
| 使用自己的售后资料 | [接入 RAGFlow](#4-接入-ragflow) | 已解析的知识库、绑定的助手和 API Key |
| 用容器做本地冒烟与反代 | [Docker Compose 说明](deploy/README.md) | Docker Desktop / Compose（无密钥也可健康检查） |

## 1. 查一笔演示订单

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，下载或克隆当前分支，在含 `pyproject.toml` 的仓库根目录打开终端。下文以 PowerShell 为例。

```powershell
uv sync --locked
uv run orderagent --user-id DEMO-U-001 --order-id DEMO-HP-O-0001
```

看到 `"ok": true` 和订单信息即表示本地数据与依赖可用。这一步不调用模型，无需配置密钥。换订单时请使用[演示订单](data/orders.json)中同一条记录的 `user_id` 和 `id`。

## 2. 启动商城

**第一步，配置模型。** 首次运行时从 [.env.example](.env.example) 创建 `.env`。已有文件会保留。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

macOS / Linux 可用 `cp -n .env.example .env`。在编辑器中打开 `.env`，填入 `DEEP_API_KEY`，确认 `DEEP_MODEL` 是账号可用的模型。首次体验可将 `RAGFLOW_API_URL` 留空，使用[本地故障知识](data/support_knowledge.json)。网页对话会产生模型用量。

**第二步，生成演示账号。** 先看预览，确认 `issue_count` 为 0，再执行后两条命令。初始化只补缺失账号，重复执行不会重置密码。

```powershell
uv run orderagent-accounts init
uv run orderagent-accounts init --apply
uv run orderagent-accounts init-admin --apply
```

在本机编辑器打开 `runtime/auth/demo_credentials.json`，搜索 `demo_demo-u-004` 和 `admin`，各自复制对应的随机密码。请勿提交或分享这个文件、`.env` 和运行日志。

**第三步，启动服务。**

```powershell
uv run orderagent-web
```

保持终端运行，打开 [商城](http://127.0.0.1:8000/)，用 `demo_demo-u-004` 登录，点击「联系客服」。按顺序试试下面这几句。

| 你可以这样问 | 可以观察什么 |
| --- | --- |
| 帮我看看订单 DEMO-HP-O-0004 发货了吗？ | 只查询当前账号有权查看的订单快照 |
| 我的蓝牙耳机左耳没有声音了，怎么办？ | 根据适用资料给出排查步骤，缺少必要条件时先补问 |
| 我把声道调到中间了，左耳还是没声音。 | 区分已经给过的建议和用户确实试过的步骤 |
| 我刚才说错了，是右耳没声音。 | 保留纠正事件，按新陈述继续核对 |

新建咨询会保留历史。重启后需重新登录，旧智能客服聊天只读。右上角账号菜单里的「清除长期记忆」会清除该用户的问题记忆和记住的订单并退出其商城会话，聊天记录和售后台账会保留。

## 3. 打开开发者调试台

在**同一个浏览器的新标签页**打开 [经验演化调试台](http://127.0.0.1:8000/admin)，用 `admin` 登录。商城与调试台可同时在线，互相独立登录、退出。管理员无需切换成买家，也不会创建商城咨询。

**想先看到草案？** 点「运行 160 条合成测试」，展开分组结果，在「待审核」中检查回复。重启后结果仍在。合成测试不会增加买家咨询数或改变权重。点击「审核并发布到客服」会让实际客服使用这条经验，请先核对内容。[查看测试与回放说明](evals/EVALUATION_GUIDE.md#合成咨询回放)

**用商城对话演化**

1. 用两个不同的商城演示账号咨询相似故障，例如分别说“左耳没声音”和“耳机只有一边能听到”。可在另一个浏览器配置文件中登录第二个买家。
2. 按实际结果反馈“试过了，还是没用”或“已经解决了”。同一用户反复提问不会增加独立用户数。
3. 在后台点「运行演化分析」，或等待默认 5 分钟后刷新。先看问题频次与人数，再看方案的解决、无效、复发和转人工记录。达到人数要求也不一定生成草案，仍需满足盲区或低效条件。
4. 有草案时，检查样本、别名、适用环境和建议，点「发布前对比」。有对应的测试问法时，可逐条查看这次编辑新增或失去了哪些命中。结果只反映本地检索，不能代表真实解决率。管理员审核发布后可回滚。

定时分析只做本地统计和草案维护。主动勾选 DeepSeek 语义归类与润色会发送脱敏样本并产生模型用量。本地和 RAGFlow 模式都会在后续质量咨询中匹配已发布经验，无需手动导出。是否采用取决于问题、环境和证据。只有要让其他应用从云端知识库读到经验时，才需另行同步和解析。

**观察回答来源、回滚效果与容器隔离**

- **判断回答来源与跳过原因**：在商城发起质量排查后，切到 `/admin` →「最近回答来源」并点「刷新数据」（或用「本地匹配沙盒」先做本地试查）。表格只展示本进程最近 20 条脱敏摘要（不含原话、证据正文与账号），可直接区分本次回答来自`云端原文`、`本地静态知识`、`已发布独立经验`还是`原文优化经验`，以及经验未参与时的跳过原因（如目标原文未命中、含安全风险词、保留目标原文安全警告、已提供过或环境不兼容）。右侧分阶段耗时仅显示同请求实际采集值，未采到标为`暂无`，局部阶段耗时不代表整轮响应。
- **回滚前后观察**：发布经验并在商城提问一次，记录「最近回答来源」里出现的`已发布独立经验`/`原文优化经验`与 `EVO-*` 编号；在「经验草案与审核」执行回滚后，于商城点击新建咨询再问同一问题并刷新调试台，应观察到来源立刻切回`云端原文`、`本地静态知识`或`已转人工`，且不再出现已回滚的 `EVO-*` 编号。
- **辨别本机与容器数据隔离**：本机原生启动监听 `http://127.0.0.1:8000` 并读写仓库下 `./runtime/`；可选 Docker Compose 默认监听 `http://127.0.0.1:18000`（见 [Docker Compose 说明](deploy/README.md)），不读取宿主机 `.env`，运行库、凭据与经验状态均独立存于命名卷 `orderagent_runtime`。两边可分别对照 `/api/health`、`/admin` 草案列表与「最近回答来源」确认互不串库；容器默认停止会保留命名卷数据，不改动宿主机 `./runtime/`。

## 4. 接入 RAGFlow

已有知识库时，确认助手绑定了目标库，文档已完成解析。首次导入请按 [RAG 导入指南](data/RAG_IMPORT_GUIDE.md) 选择文档，不要上传订单文件或测评集。如需补充 Windows 蓝牙鼠标按键与休眠故障排查条目，可按 [RAGFlow 补充知识包说明](data/ragflow_knowledge/supplements/README.md) 手工上传并解析 `data/ragflow_knowledge/supplements/` 下的本地补充文档。

在 `.env` 填写以下四项，名称按自己服务里的实际值修改。保存后重启服务。

```dotenv
RAGFLOW_API_URL=https://你的服务域名
RAGFLOW_API_KEY=你的服务密钥
RAGFLOW_DATASET_NAME=售后规则知识库
RAGFLOW_ASSISTANT_NAME=售后助手
```

启用远程知识后，每次查询会核对知识库与助手的绑定。访问失败时保留转人工处理。普通故障排查默认使用快速规则选择，退货相关任务仍开启思考。经验权重只对同品类、已召回的质量候选做有限重排。

<details>
<summary>常用设置与命令行入口</summary>

系统环境变量优先于 `.env`。完整选项见 [Settings](src/orderagent/settings.py)。

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `SUPPORT_DETERMINISTIC_ROUTING` | `true` | 为明确的首轮咨询减少主模型等待，关闭后恢复原路由 |
| `RAGFLOW_BINDING_CACHE_TTL_SECONDS` | `30` | 普通排查复用已校验的知识库绑定，设为 0 可关闭复用 |
| `RAGFLOW_QUALITY_THINKING` | `false` | 设为 `true` 可恢复普通排查的思考模式 |
| `RAGFLOW_EXPERIENCE_RERANK` | `true` | 使用本地反馈调整质量候选顺序 |
| `EVOLUTION_INTERVAL_SECONDS` | `300` | Web 检查变化的间隔，0 关闭 |
| `EVOLUTION_MIN_USERS` | `2` | 自动调权及草案需要的独立用户下限 |
| `MEMORY_RETENTION_DAYS` | `180` | 以最后更新时间计算的记忆保留期 |
| `LANGFUSE_ENABLED` | `false` | 可选追踪，详见[测评指南](evals/EVALUATION_GUIDE.md) |

```powershell
# 终端多轮对话。输入 /reset 新建会话，/exit 退出
uv run orderagent --user-id DEMO-U-004

# 查看统计、手动运行分析、列出待审草案
uv run orderagent-evolve status
uv run orderagent-evolve run
uv run orderagent-evolve list --status draft

# 只预览过期记忆数量。添加 --apply 才会删除
uv run orderagent-evolve prune
```

</details>

## 常见问题

| 遇到的问题 | 先检查这里 |
| --- | --- |
| 启动失败或修改配置后没变化 | 检查根目录 `.env` 和系统环境变量。用 Ctrl+C 停止旧服务，再运行 `uv run orderagent-web` |
| 端口被占用 | 运行 `uv run orderagent-web --port 8001`，商城和调试台网址都换为 8001 |
| 无法登录 | 商城用 `demo_` 开头的账号，调试台用 `admin`。密码丢失时用 `uv run orderagent-accounts reset --username admin --apply` 重置指定账号，再查看本机凭据文件 |
| 一提售后就转人工 | 在 `runtime/logs/agent/` 查看最近记录。`RAG_AUTH_ERROR` 表示知识服务拒绝了请求，先核对 RAGFlow 密钥和权限。`RAG_NO_APPLICABLE_RULE` 表示有候选但没有选到适用规则 |
| 响应较慢 | 区分 `binding_metrics`、`retrieval_metrics`、`selection_metrics` 的秒数，分别对应绑定检查、检索和规则选择。主模型耗时另见 `steps` |
| 代码更新后网页仍是旧版 | 在启动服务的目录执行 `git status -sb` 和 `git log -1 --oneline`，核对分支和提交后重启。不同 worktree 的文件、配置和运行库相互独立 |

## 开发与验证

```powershell
uv run pytest -q
uv run ruff check src tests
uv run orderagent-eval validate
```

[Agent 组装](src/orderagent/agents/agent_factory.py) · [网页入口](src/orderagent/web.py) · [售前导购指南](docs/PRESALES_SHOPPING_GUIDE.md) · [实机 QA 修复报告](docs/BROWSER_QA_FIXES_REPORT.md) · [Codex R2 复测修复报告](docs/CODEX_R2_QA_FIXES_REPORT.md) · [Codex R3 复测修复报告](docs/CODEX_R3_QA_FIXES_REPORT.md) · [Codex R4 复测修复报告](docs/CODEX_R4_QA_FIXES_REPORT.md) · [Codex R5 复测修复报告](docs/CODEX_R5_QA_FIXES_REPORT.md) · [Codex R6 复测修复报告](docs/CODEX_R6_QA_FIXES_REPORT.md) · [RAGFlow 补充知识包](data/ragflow_knowledge/supplements/README.md) · [演化引擎](src/orderagent/evolution/engine.py) · [数据说明](data/README.md) · [记忆案例](data/evaluation/MEMORY_CASES.md) · [测评与追踪](evals/EVALUATION_GUIDE.md) · [客服响应时间和转人工对照](evals/SUPPORT_PERFORMANCE.md)
