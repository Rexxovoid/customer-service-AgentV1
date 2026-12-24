# OrderAgent 实机 Chrome 端到端测试缺陷修复与体验优化报告

> 更新日期：2026-12-24（Asia/Shanghai）· 基线分支：`codex/structure-v1`（基线 `d8e0649` → 合入代码分支 `8d1ce9b`）
> 适用范围：基于真实 Chrome 浏览器（桌面端 + 390×844 移动端视口）全链路实机测试暴露的 **12 项 P0 / P1 / P2 缺陷** 的根因剖析、代码修复、边界分层与回归验收记录。
> **重要边界声明**：当前商城商品目录源自本地 `data/products.json`（379 条 **2016 年历史记录**），订单、退货入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退款提交或真人工作台接入。

---

## 1. 修复总览与 Git 分支演进

本轮修复严格遵循 `AGENTS.md` 工程约定：全部复用官方 `deepagents 0.7.29` / `langchain 1.4.6` / `langchain-deepseek 1.1.1` / `langgraph 1.2.16` / Pydantic v2 接口，**零新增外部依赖**、**零自建平行执行框架**。团队按文件职责完全隔离为 **4 条代码修复分支 + 1 条文档归档分支** 并行推进，全部通过独立代码审查并以 `--no-ff` 合入 `codex/structure-v1`（`main` 基线 `bd91792` 保持不变）：

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>d8e0649 (售前导购合入基线)"]
    B1["fix/p0-truncation-recursion-handoff<br/>405d75c (P0-1/2/3 核心可靠性)"]
    B2["fix/p1-presales-negation-cards-price<br/>387c10d → c7a0214 (P1-4/5/6/7 售前与卡片)"]
    B3["fix/p1-safety-negation-and-rag<br/>b7c0469 (P1-8/9/10 安全否定与 RAG)"]
    B4["fix/p2-frontend-markdown-and-network<br/>c7cb3e5 (P2-11/12 前端渲染/报错/.gitignore)"]
    M["codex/structure-v1<br/>fe80340 → b1bc616 → 5f57d8e → 8d1ce9b<br/>ruff 0错 / 1164 passed / 7/7 FastAPI冒烟"]
    B5["docs/browser-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    BASE --> B3 --> M
    BASE --> B4 --> M
    M --> B5
```

### 1.1 12 项缺陷修复全景矩阵

| 编号 | 级别 | 缺陷主题 | 实机复现率（Chrome QA） | 修复分支与提交 | 合入提交 | 约束层级 |
| :---: | :---: | --- | --- | --- | :---: | --- |
| **P0-1** | P0 | 复杂退货申请触发 `MODEL_OUTPUT_TRUNCATED`（HTTP 502） | **11/12 次 502**（E50 3/3、E58 3/3、E38 1/3） | `fix/p0-truncation-recursion-handoff` (`405d75c`) | `fe80340` | 代码强制 |
| **P0-2** | P0 | 跨会话追问（E103）死循环触发 `GraphRecursionError`（HTTP 502） | **1/3 失败**（第 12 次 502：`E103-3-2`） | `fix/p0-truncation-recursion-handoff` (`405d75c`) | `fe80340` | 代码强制 + 提示词辅助 |
| **P0-3** | P0 | 含退货上下文的明确人工请求（E14）被退货流程拦截反问原因 | **2/3 失败**（`E14-2-1`、`E14-3-1`） | `fix/p0-truncation-recursion-handoff` (`405d75c`) | `fe80340` | 代码强制 + 提示词辅助 |
| **P1-4** | P1 | 售前品牌否定（“不要罗技的”）被忽略甚至反向当作偏好品牌 | **3/3 失败**（桌面与移动端 `kbd`/`mouse` 均复现） | `fix/p1-presales-negation-cards-price` (`387c10d` → `c7a0214`) | `b1bc616` | 代码强制 + 提示词辅助 |
| **P1-5** | P1 | 同轮多次调用工具时商品卡片（`turn_cards`）泄露被覆盖旧候选且含重复商品 | **3/3 失败**（`kbd-1/3`、`mouse-1/2` 出现双卡及旧罗技卡） | `fix/p1-presales-negation-cards-price` (`387c10d` → `c7a0214`) | `b1bc616` | 代码强制 |
| **P1-6** | P1 | 重复查询“罗技 M185 历史参考价”结果不一致（2/3 称目录无价格） | **2/3 失败**（`price-2-1`、`price-3-1` 缺失 14.99 USD） | `fix/p1-presales-negation-cards-price` (`387c10d` → `c7a0214`) | `b1bc616` | 代码强制 + 提示词辅助 |
| **P1-7** | P1 | 连接方式否定（“别给我推荐无线的，只要有线”）被解析为同时要求无线与有线 | **1/3 失败**（`wired-2-1` 放宽退回 2 款无线鼠标） | `fix/p1-presales-negation-cards-price` (`387c10d` → `c7a0214`) | `b1bc616` | 代码强制 + 提示词辅助 |
| **P1-8** | P1 | 明确否定安全风险（“没遇到发热进水”，E44）仍误触发热安全紧急转人工 | **3/3 失败**（`E44-1/2/3` 全部强插停充提醒并转人工） | `fix/p1-safety-negation-and-rag` (`b7c0469`) | `5f57d8e` | 代码强制 |
| **P1-9** | P1 | 退货规则咨询（E49）向用户泄露内部知识库元数据（`synthetic=true` 等 542–644 字原始分块） | **高发复现**（`E49-1/3`、`E57`、`E65` 暴露原始模板与 `场景族=R01/C11`） | `fix/p1-safety-negation-and-rag` (`b7c0469`) | `5f57d8e` | 代码强制 + 提示词约束 |
| **P1-10** | P1 | RAG 规则选择偶发异常（E49 1/3 随机转人工）与 E38 退货原因修改不稳定 | **1/3 随机转人工**（`E49-2-1`）及 E38 原因更新易误判 | `fix/p1-safety-negation-and-rag` (`b7c0469`) | `5f57d8e` | 代码强制 + 提示词约束 |
| **P2-11** | P2 | 客服回复气泡以纯文本直出原始 Markdown 语法（`**加粗**`、列表、对比表格） | **100% 复现**（所有带 Markdown 列表/表格的售前与规则回复） | `fix/p2-frontend-markdown-and-network` (`c7cb3e5`) | `8d1ce9b` | 代码强制 |
| **P2-12** | P2 | 断网或网络中断时页面向中文用户直接暴露浏览器英文报错 `"Failed to fetch"` | **100% 复现**（断网重连用例 `forget.txt`） | `fix/p2-frontend-markdown-and-network` (`c7cb3e5`) | `8d1ce9b` | 代码强制 |

> 附：`.gitignore` 同步完善 `.tmp/` 忽略规则（屏蔽实机浏览器测试临时截图、SQLite 与日志目录 `.tmp/browser-qa/`），并在 `/docs/*` 下显式新增 `!/docs/BROWSER_QA_FIXES_REPORT.md` 与既有的 `!/docs/PRESALES_SHOPPING_GUIDE.md` 一并跟踪入库，其余本地治理文档继续保持忽略。

---

## 2. P0 核心可靠性修复详解（`fix/p0-truncation-recursion-handoff` · `405d75c` → `fe80340`）

### 2.1 P0-1：复杂退货申请输出截断导致 HTTP 502（`MODEL_OUTPUT_TRUNCATED`）

- **现象与复现率**：在实机 Chrome 测试出现的全部 12 次 HTTP 502 中，有 **11 次** 集中于包含多项条件陈述（签收时间、配件完好、未激活、非定制、原因修改）的复杂退货用例——**E50 3/3 轮均触发 502（共 6 次）**、**E58 3/3 轮均触发 502（共 4 次）**、**E38 1/3 轮触发 502（共 1 次）**，前端被迫展示“本轮未能完整返回”及问题编号。
- **根因剖析**：
  1. `src/orderagent/models/deepseek_model.py` 将主模型输出硬编码为 `max_tokens=1200`，当模型为复杂退货生成完整 `handle_return` 工具参数（含较长 `reported_facts` 数组及原文 `quote`）或长回复时，极易耗尽预算触发 `finish_reason="length"`，返回 `content=""`、`tool_calls=[]` 及残缺 `invalid_tool_calls`。
  2. `src/orderagent/middleware/tool_policy.py` 的 `after_model` 钩子对所有 `finish_reason="length"` 无区分地直接抛出 `RuntimeError("MODEL_OUTPUT_TRUNCATED")`，导致 FastAPI 返回 HTTP 502。
- **修复方案与涉及代码**：
  1. `src/orderagent/models/deepseek_model.py`：引入常量 `DEFAULT_MAIN_MODEL_MAX_TOKENS = 4096`，将主模型默认输出上限由 `1200` 提升至 `4096`（与规则选择默认上限 `RAGFLOW_SELECTION_MAX_TOKENS = 4096` 对齐）；同步更新 `tests/test_rag_diagnostics.py:342` 断言从 `1200` 调整为 `4096`（保留与 `6144` 不相等的非变异隔离验证）。
  2. `src/orderagent/middleware/tool_policy.py`（`after_model`，使用官方 `@hook_config(can_jump_to=["end"])`）：
     - 始终采集并记录 `model_output_diagnostic`（绝不泄露 `reasoning_content`）；
     - 借助纯函数 `turn_tool_state()` 核对本轮是否已产生任何状态变更工具副作用：在**零前置变更执行**的前提下，若发生截断 `invalid_tool_calls` 或含正常+残缺混合的半截断批次，安全跳转 `jump_to="end"` 阻止执行残缺调用，并明确告知用户“**尚未执行任何操作**”；若发生在只读查询成功后的总结阶段且正文为空，返回友好中文兜底提示；若已有可用部分正文，则保留正文并追加诚实截断说明；
     - **安全不降级**：若在**无前置工作时出现纯空截断**，或**已执行过状态变更工具之后发生截断**，仍严格抛出 `RuntimeError("MODEL_OUTPUT_TRUNCATED")`，绝不掩盖不确定状态或伪装操作成功。
- **约束层级**：**代码强制**（输出上限与截断分级兜底）；模型单次生成仍可能因极端长上下文触及 4096 上限（已知限制）。

### 2.2 P0-2：跨会话追问死循环触发 `GraphRecursionError`（E103）

- **现象与复现率**：跨会话追问用例 **E103**（用户在上一会话咨询过左耳无声后，新建会话发送：*“你上次说的方法我试过了，把左右声道平衡调到居中还是没用，就是那副左耳不响的耳机。”*）在 3 轮实机测试中复现 **1/3 次 HTTP 502（`E103-3-2`）**。执行轨迹显示 Agent 先连续调用 `recall_issue_memory` 3 次，随后连续 3 次以非法参数调用 `query_quality_support` 返回 `INVALID_ARGUMENTS`，最终撞击 LangGraph `recursion_limit=40` 崩溃。
- **根因剖析**：
  1. LangGraph 中每轮「模型 + 工具」迭代固定消耗 7 步（`PatchToolCalls` + 5×7 = 36 步），导致第 6 次模型迭代在第 40 步直接触发 `GraphRecursionError`，早于 `ModelCallLimitMiddleware(run_limit=6)` 生效。
  2. `query_quality_support.category` 与 `handoff_to_human.topic` 仅声明为宽松 `str`（缺少 JSON Schema `enum`）；`tool_execution_policy.evaluate_batch` 将模型误传的 `issue_id` 遮盖为 `<extra_field>`，仅给出笼统的“请修正字段格式”，未告知允许字段及禁止 `null`；同时 `recall_issue_memory` 允许模型通过无关空参或反复重读已展开单候选实现死循环。
- **修复方案与涉及代码**：
  1. `src/orderagent/tools/support_tools.py`：将 `query_quality_support.category` 收紧为 `Literal["headphones", "mice", "keyboards"]`，将 `handoff_to_human.topic` 收紧为 `Literal["auto", "quality", "return"]`，并在工具 docstring 中明确 6 字段参数契约。
  2. `src/orderagent/tools/tool_execution_policy.py`：
     - 新增 schema 感知 `_invalid_arguments_message()`：清晰列明公开允许字段与错误类别（`extra_forbidden`、`string_type` `null`、`literal_error`、`string_too_long`），将 `issue_id`/`memory_id` 纳入安全诊断字段名白名单，同时保留对任意未知键名 `<extra_field>` 的脱敏遮盖；
     - 为 `recall_issue_memory` 增加规范化 `issue_id` 去重及“单候选列表已展开详情后重复读取同问题详情”拦截（返回 `TOOL_ALREADY_COMPLETED`）；
     - 新增纯函数 `turn_tool_state()` 统计本轮连续参数错误、冗余记忆读取、连续策略拒绝及工具轮次。
  3. `src/orderagent/middleware/tool_policy.py`：
     - 在 `wrap_model_call` 中，当单轮出现冗余记忆读取或已达 3 次 `recall_issue_memory` 时，通过官方 `ModelRequest.override` 暂时收敛工具列表不再暴露 `recall_issue_memory`；
     - 在 `before_model` 中新增**代码强制工具循环熔断器**（`TOOL_LOOP_BREAKER`）：当同一工具连续出现 **≥2 次 `INVALID_ARGUMENTS`**、出现 **≥2 轮冗余 `recall_issue_memory`**、出现 **≥4 轮连续策略拒绝**，或达到 **第 5 轮工具调用且以失败收尾** 时，在步数 **≤37（早于 `recursion_limit=40`）** 触发官方 `jump_to="end"` 安全收口，写入 `tool_execution_diagnostic`（`stage="tool_loop_breaker"`, `code="TOOL_LOOP_BREAKER"`）并返回无副作用的中文引导（建议简明重试或输入“转人工”），同时完整保留单次误参自我纠错能力。
  4. `src/orderagent/prompts/order_prompt.yaml`：同步补充 `query_quality_support` 仅接受 6 个合法字段（不传 `issue_id`/`null`）以及 `recall_issue_memory` 返回唯一候选详情后不再反复读取的提示词约束。
- **约束层级**：参数类型收紧、去重与熔断阈值（≥2 / ≥4 / 5 轮）为**代码强制**；模型首次传参准确性为**提示词约束**。

### 2.3 P0-3：含退货上下文的明确人工请求被退货流程拦截（E14）

- **现象与复现率**：用例 **E14** 发送 *“订单 DEMO-HP-O-0004 我要退货，请直接转人工客服。”*，实机 Chrome 测试 **2/3 失败**（`E14-2-1`、`E14-3-1`），客服未转人工，反而回复 *“办理退货还需补充：退货原因”*。
- **根因剖析**：既有 `match_explicit_handoff_request` 刻意拒绝对包含订单号（`DEMO-HP-O-0004`）或退货词（`我要退货`）的句子走快路由，导致该请求回退至主模型，而主模型多次优先调用 `handle_return(reason="", request_human=False)` 从而进入退货缺项补问。
- **修复方案与涉及代码**：
  1. `src/orderagent/middleware/tool_policy.py`（`_match_priority_explicit_handoff` 与 `wrap_model_call`）：新增**代码强制的明确转人工高优先级路径**——运行于 `_deterministic_quality_response` 之前、**不受 `SUPPORT_DETERMINISTIC_ROUTING` 开关限制**（与 `deterministic_return_confirmation` 同级，只要具备可信 `ToolContext` 与 `thread_id`、`handoff_to_human` 在当前允许工具集中且无未完成 `next_tools` 前置依赖即无条件生效），识别明确独立转人工分句（如“请直接转人工客服”“直接转人工”“转人工客服”“我要找人工”）以及**退货/订单上下文 + 明确转人工**表达（兼容标点与空格分隔），自动判定 `topic="return"`（存在退货意图）或 `"quality"`，经官方 `ModelResponse` 立即直达既有 `handoff_to_human(reason="用户明确要求人工", topic=topic, request_human=True)`；同时通过 `_PRIORITY_HANDOFF_NEGATION_RE`、`_PRIORITY_HANDOFF_BLOCK_RE`、`_PRIORITY_HANDOFF_PII_RE` 严密拦截否定（“先不转人工”“不要转人工”）、假设/条件（“如果不行再转人工”“退不了再转人工”）、引号转述、疑问/反问、不确定性及含凭据文本。原有的首轮补充直达 `match_explicit_handoff_request` 仍受 `SUPPORT_DETERMINISTIC_ROUTING` 控制。
  2. `src/orderagent/tools/support_tools.py`（`handoff_to_human`）：当首轮 `topic="return"` 且 `return_order_id`/`return_reason` 均为空时，将最新用户原文保留到 `support_issue`，避免记录空的 `"退货订单=；原因="`。
  3. `src/orderagent/prompts/order_prompt.yaml`：同步明确“即使同句含订单号或退货意图，明确要求直接转人工时也优先调用 `handoff_to_human(request_human=true)`，不先反问退货原因”。
- **约束层级**：明确高优先级直达规则与反误触守卫为**代码强制**（不依赖 `SUPPORT_DETERMINISTIC_ROUTING`，确保 E14 在开关开启或关闭时均 3/3 确定性转人工）；未命中该路径的复杂隐晦人工诉求（或关闭 `SUPPORT_DETERMINISTIC_ROUTING` 时仅由 `match_explicit_handoff_request` 覆盖的补充表达）回退主模型，属**提示词约束**。

---

## 3. P1 售前导购与商品卡片修复详解（`fix/p1-presales-negation-cards-price` · `387c10d` → `c7a0214` → `b1bc616`）

### 3.1 P1-4：品牌否定（“不要罗技的”）被忽略甚至反向当作偏好品牌

- **现象与复现率**：Chrome 桌面端与移动端实测 *“我想买把无线键盘，200块以内，不要罗技的。”* 与 *“给我推荐个无线鼠标，不要罗技，300以内”* **3/3 失败**——首轮调用直接把“罗技”解析成正向 `brand="Logitech"`，返回清一色罗技商品，迫使模型尴尬拒推或重试仍带出罗技。
- **根因剖析**：`ProductRecommender._parse_brand()` 直接在 `query_text` 上做正向品牌别名扫描，没有任何否定前缀/后置排除识别，也缺少 `excluded_brands` 结构化字段与硬过滤逻辑。
- **修复方案与涉及代码**：
  1. `src/orderagent/schemas/product_schema.py` & `src/orderagent/tools/presales_tool.py`：在 `PresalesRecommendQuery`、`PresalesDecision` 与 `PresalesRecommendTool.as_langchain_tool()` 新增 `excluded_brands: list[str] = Field(default_factory=list, max_length=10)`，更新工具描述要求否定品牌必须填入 `excluded_brands`。
  2. `src/orderagent/repositories/product_recommender.py`：
     - 新增 `_extract_negated_brands()`（配 `_mask_spans()` 掩码）在**正向品牌提取之前**运行，支持中文前缀否定（不要/别推荐/别给我推荐/不考虑/排除/不想买/不喜欢/避开/除了/不看/非）、后置否定（罗技不要/罗技除外）、多品牌并列列表（`、`、`/`、`和`、`或`）与英文否定（`no`/`not`/`exclude`/`non-`），并兼容防呆兜底（即使模型误将否定品牌填入 `brand` 或 `use_cases` 也能纠正到 `excluded_brands`）；
     - 独立代码审查（`#39`）补充修复逗号转折句过捕边界（`c7a0214`）：收紧 `_NEG_LIST_SEP_STRICT_RE_PART`，确保“**不要罗技，雷蛇就行**”“**不要罗技，索尼的可以**”“**我要雷蛇，罗技不要**”仅排除罗技而保留用户想要的品牌，同时“**不要罗技，雷蛇**”纯结尾列举仍同时排除两品牌；
     - 在严格匹配（`_matches_strict`）与放宽兜底（`no_match_relaxed`）双路径强制执行 `_violates_hard_exclusions()`：**绝不推荐任何被排除品牌**；若排除后候选为 0，则强制返回 `candidates=[]` 并透明告知 `unmet_constraints`。
  3. `src/orderagent/prompts/order_prompt.yaml`：同步补充品牌排除字段填报规范。
- **约束层级**：结构化参数、否定掩码提取与双路径硬排除为**代码强制**；口语超长复杂否定语义理解受有限正则集合边界约束（已知限制）。

### 3.2 P1-7：连接方式否定（“别给我推荐无线的，只要有线”）被误解析为双模冲突

- **现象与复现率**：实测 *“我想买个鼠标，别给我推荐无线的，只要有线，预算100块”* **1/3 失败**（`wired-2-1`），严格匹配归零并放宽返回了 `Dynex DX-WLM1401-BK` 与 `Insignia NS-PNM5003-SV` 两款无线鼠标。
- **根因剖析**：`absorb_text()` 同时在原文中命中“无线”与“有线”，将两者均加入正向必填连接集合，导致没有任何商品同时满足“既无线又有线”，触发放宽后反而把无线鼠标当“最接近候选”端给用户。
- **修复方案与涉及代码**：
  1. `src/orderagent/schemas/product_schema.py` & `src/orderagent/tools/presales_tool.py`：新增 `excluded_connections: list[str] = Field(default_factory=list, max_length=4)`。
  2. `src/orderagent/repositories/product_recommender.py`：新增 `_extract_negated_connections()` 与 `_build_connection_negation_patterns()`，在正向连接解析前优先提取并掩码否定片段（如“不要无线”“别给我推荐无线”“别推荐蓝牙”“不要有线”“非无线”），并经 `#39` 审查收紧逗号分隔符，使 *“别给我推荐无线的，只要有线”*、*“不要无线，有线就行”*、*“我要有线，无线不要”* 均精准解析为 `connections=("wired",)` + `excluded_connections=("wireless",)`；在严格与放宽路径均硬排除带被排除连接（含双模无线+有线及连接方式未记载）的商品。
- **约束层级**：**代码强制**。

### 3.3 P1-5：同轮多工具调用导致商品卡片（`turn_cards`）与最终回复矛盾且含重复商品

- **现象与复现率**：在 `kbd-1-1`、`mouse-1-1`、`mouse-2-1`、`kbd-3-1` 等实测用例中 **3/3 失败**。当模型在第 1 步错误查出罗技商品、第 2 步纠正重查非罗技商品后，聊天框下方竟同时渲染 **2 张商品资料卡片**：首张仍赫然展示已被淘汰的罗技键盘/鼠标，且两张卡片间存在重复 `product_id`（如 `Logitech M525` 重复出现），与客服正文“已为您排除罗技”严重自相矛盾。
- **根因剖析**：`src/orderagent/web_routes/shop.py` 原 `turn_cards()` 简单遍历整轮全部 `ToolMessage` 并累加商品卡片（`MAX_PRODUCT_CARDS = 2`），未区分同一轮内前后批次的覆盖关系，也未跨卡片按 `product_id` 去重。
- **修复方案与涉及代码**：
  - `src/orderagent/web_routes/shop.py`（`turn_cards`、新增 `_build_product_card` 与 `_dedupe_product_cards`）：
    1. 将商品类工具消息（`recommend_products` / `query_products`）按其所属 `AIMessage` 工具调用批次分组；
    2. 仅发射**最后一次成功（`ok=True`）的商品工具批次**所对应的卡片——即使最后一次成功调用合法返回 `candidates=[]`（例如严格排除后无匹配），也严格覆盖此前被淘汰的批次，彻底杜绝旧罗技卡片泄露；仅当后续批次调用失败（`ok=False`）时才保守回退上一有效批次；同时完整保留同轮的订单卡片，兼容裸 `ToolMessage` 列表的同类覆盖语义；
    3. 对最终发射的全部商品卡片严格按 `product_id` 跨卡去重，并保持原有白名单字段与 `MAX_PRODUCT_CARDS = 2` 上限。
- **约束层级**：**代码强制**（完全基于结构化 `ToolMessage.artifact`，不依赖解析模型自然语言）。

### 3.4 P1-6：“罗技 M185 历史参考价”重复查询结果不一致（2/3 称无价格记录）

- **现象与复现率**：连续 3 次实测 *“帮我查查罗技 M185 的历史参考价”* **2/3 失败**——`price-1-1` 调用了 `recommend_products` 准确给出 `14.99 USD`（约 107.93 元），而 `price-2-1` 与 `price-3-1` 调用了 `query_products`，回复称 *“这份 2016 年历史目录里没有记录它的参考价”*，与商城商品详情页展示的 `14.99 USD` 明显矛盾。
- **根因剖析**：`StoredProduct.historical_price` 声明了 `Field(default=None, exclude=True)` 以保证旧序列化契约不变，导致 `ProductQueryTool.execute()` 直接调用 `row.model_dump(mode="json")` 时将历史标价字段彻底剔除；同时若模型把“历史参考价”一并塞入 `query`（如 `"罗技 M185 历史参考价"`），还会导致关键词未命中。
- **修复方案与涉及代码**：
  1. `src/orderagent/schemas/product_schema.py`：新增共享格式化函数 `format_historical_price_fields()`，统一返回 `(historical_price_usd, historical_price_cny_approx, historical_price_display)`。
  2. `src/orderagent/tools/product_query_tool.py`：
     - 新增 `_format_product_payload()`：保持 `StoredProduct.model_dump()`（不含 `historical_price` 键）100% 向后兼容既有 `test_product_query_tool.py`，同时在返回字典中显式附加 `historical_price_usd`、`historical_price_cny_approx` 与 `historical_price_display`（如 `14.99 USD（2016年历史参考价，非当前售价）`）；
     - 新增 `_PRICE_QUERY_STOP_RE` 停用词回退检索，当模型把“历史参考价/多少钱/帮我查查”等词误带入 `query` 导致首次空命中时，自动剥离停用词重试精确匹配；
     - 同步更新 `ProductQueryTool.description`、`PresalesRecommendTool.description` 与 `order_prompt.yaml`，确保无论模型选择 `query_products` 还是 `recommend_products`，均返回完全一致的 `14.99 USD` 历史参考价并注明非当前售价与库存未知。
- **约束层级**：工具返回字段一致性与停用词回退为**代码强制**；模型最终口语中必附“2016 年历史参考价、非现价”免责声明为**提示词约束**。

---

## 4. P1 售后安全否定与 RAG 质量修复详解（`fix/p1-safety-negation-and-rag` · `b7c0469` → `5f57d8e`）

### 4.1 P1-8：明确否定安全风险（“没遇到发热进水”，E44）仍误触发热安全转人工

- **现象与复现率**：用例 **E44**（*“AirPods在iPhone上只有左边能听到，右边一点声音都没有；盒子电量充足，没遇到发热进水。有没有安全的初步办法？”*）在实机测试中 **3/3 全部误判**，立即返回 *“请立即停止充电和使用，断开电源并不要拆机……对接人工客服成功”*；而对照组 *“没有发热或进水”* 则可正常给出排查步骤。
- **根因剖析**：`src/orderagent/support_symptoms.py` 原 `_NEGATION_PREFIX_RE` 存在三处盲区：① 未覆盖动词桥接 `遇到/碰到/出现/发现` 与否定词 `并没有/均未/均无`；② 并列安全词强制要求存在显式连词 `[、和及与或]`，无法识别口语无连词粘连词组 `发热进水`、`发烫鼓包`、`冒烟焦味`；③ 前向回溯窗口被硬截断为 12 个字符（`clause[max(0, start-12):start]`），导致第二个词“进水”落出否定覆盖区。
- **修复方案与涉及代码**：
  - `src/orderagent/support_symptoms.py`：
    1. 扩充最长优先否定词干 `_NEGATION_STEM_PAT` 与动词/副词桥接（覆盖 `没遇到/未遇到/没发现/未发现/没出现/未出现/不存在/并没有/均未/均无/不发热/不烫/没烫` 等）及完整分句前向回溯；
    2. 新增 `_NEGATION_ADJACENT_PREFIX_RE`，严格限定仅对**裸安全名词**（`_BARE_SAFETY_CHAIN_TERMS`，如 `发热进水`、`发烫鼓包`、`发热发烫`、`冒烟焦味`、`受潮`、`沾水`、`进液`）允许无连词邻接否定，**绝不放行程度/场景谓词**（如 `很烫`、`充电发热`）；
    3. 严守**转折句安全不变量**：通过 `_CLAUSE_SPLIT_RE` 在 `但是/不过/可是/而是/反而/然而/但` 处切分分句，确保 *“没进水但是充电发烫”*、*“没有摔过，就是充着电很烫”*、*“不漏液但有焦味”*、*“以前没发热，今天突然发烫”*、*“没进水却发烫”*、*“没进水很烫”* 100% 继续返回 `True` 并执行立即停充提醒与安全转人工。
- **约束层级**：**代码强制**（纯确定性分句与正则守卫，不依赖大模型判断安全风险）。

### 4.2 P1-9：退货规则咨询（E49）泄露内部知识库元数据

- **现象与复现率**：用例 **E49**（*“先只问耳机退货规则，不申请：网上买的耳机为了检查声音拆了包装，商家能仅凭拆封就一律拒绝七天无理由吗？”*）以及 `E57`、`E65` 在实机测试中直接向用户输出长达 542–644 字的原始知识库模板（`**问题：**`、`**品类与条件：**`、`**项目处理方向：**`、`**规则与来源：**`、`**边界：**`），且 `E49-3-1` 完整泄露 `**数据性质：**synthetic=true；project_authored_conditional_policy_case；场景族=R01/C11；这是一条条件式问答，不是新的独立法律条款。` 等内部审计字段。
- **根因剖析**：`handle_return(turn_kind="policy_question")` 直接拼接 `"退货规则说明（未申请退货）：" + rule.answer` 并经 `BusinessToolPolicyMiddleware` 原样短路输出给用户，且规则选择未为 `return_policy` 生成面向用户的 `customer_reply`，也缺乏出站前元数据剥离代码守卫。
- **修复方案与涉及代码**（代码 + 提示词双层纵深防护）：
  1. `src/orderagent/integrations/ragflow.py`：
     - 新增确定性函数 `sanitize_policy_text()` 与 `has_internal_policy_markers()`：内部审计仍完整保留原始 `excerpt` 核验与 `SupportKnowledge.answer`，向用户输出前严格剥离 YAML frontmatter、内部记录标题（`## RAG-*`）、元数据/来源/流程支架字段（`数据性质`、`来源性质`、`项目处理方向`、`规则与来源`、`依据`、`边界`、`synthetic=`、`project_authored_`、`场景族=`、`核对日期` 等），并兼容单行拼接分块；
     - 若选中的段落剥离元数据后为空，抛出 `EMPTY_POLICY_CONTENT` → `RAG_EVIDENCE_INVALID` 拒绝空壳答复；若模型生成的 `customer_reply` 仍残留内部标记，自动降级为经 `sanitize_policy_text()` 净化后的摘录文本。
  2. `src/orderagent/tools/return_tools.py`：在 `policy_question` 出口复用 `sanitize_policy_text()` 作为第二道纵深防护，优先采用通过清洗核验的面向用户 `customer_reply`。
  3. `src/orderagent/prompts/order_prompt.yaml`：在 `rag_selection_prompt` 与 `order_system_prompt` 中新增 `return_policy` 专属规范，要求生成简洁自然的面向用户中文答复，严禁输出 `synthetic=true`、`project_authored_*`、`场景族`、`数据性质`、`RAG-*` 等任何内部标记。
- **约束层级**：出站元数据正则清洗与残留拦截为**代码强制**；面向用户表述的精炼度与措辞自然度为**提示词约束**。

### 4.3 P1-10：RAG 规则选择偶发异常（E49 1/3 随机转人工）与 E38 退货原因修改稳定性

- **现象与复现率**：同一退货规则问句 **E49** 在 3 轮实机测试中出现 **1/3 次随机转人工**（`E49-2-1` 回复 *“暂时没有找到适合您当前情况的处理方案……对接人工客服成功”*）；此外在 **E38** 多轮退货原因修改场景（Turn 1“佩戴不舒服” → Turn 2“退货原因改为左耳无声”）中，易误触发关系待澄清或 `UNSUPPORTED_USER_FACT`。
- **根因剖析**：
  1. `return_tools.py` 构造 `policy_question` 检索问句时使用 `args.reason or latest_user`，一旦主模型把 `reason` 概括为 `"耳机退货规则"`，原句关键条件（“拆了包装”“七天无理由”）即被丢弃，同时 `task="return_policy"` 未过滤 `_02_故障条件问答` 噪声候选。
  2. `rag_selection_prompt` 缺少对 `return_policy` 任务 `decision/handling` 的明确映射，导致选择模型偶发因缺少订单号/签收日期而误判 `human`。
  3. `ragflow.py` 中 `with_structured_output(..., include_raw=True)` 遇到模型输出 markdown 代码围栏、字符串化段落号 `"1"`、`chunk_id: null`、单字符串 `missing_information` 或 `applicable=false` 省略零范围等轻微格式毛刺时直接抛 `RAG_SELECTION_ERROR`，且 `finish_reason="length"` 未准确归类为 `RAG_SELECTION_TRUNCATED`。
  4. `return_tools.py` 在首轮未登记 `symptom` 事实时，次轮传入 `relation="correction"` 会误触发 `correction_target_uncertain`；且当用户明确要求改原因、但 `reason_quote` 省略中间订单号片段或模型漏填 `reason_quote` 时容易被误拒。
- **修复方案与涉及代码**：
  1. `src/orderagent/tools/return_tools.py`：在 `policy_question` 检索中始终保留 `latest_user`；新增 `_resolve_reason_update_quote()`（配合 `_REASON_REPLACE_HARD_BLOCK_RE` / `_REASON_REPLACE_QUOTE_CHAR_RE` 严密拦截否定/引号/假设篡改）并在既往无症状事实时正确接纳明确原因修订而不误报 `correction_target_uncertain`。
  2. `src/orderagent/integrations/ragflow.py`：`task="return_policy"` 同步过滤 `_02_故障条件问答`；新增温和 `RuleSelection` 校验器与受控原始响应恢复函数 `_try_recover_raw_selection()`（支持提取代码块/平衡 JSON、温和修复可无歧义恢复的格式毛刺，但绝不放宽 `RuleSelection` 严格模型实例化、`extra="forbid"`、枚举值、段落越界或 `INCONSISTENT_DECISION` 契约）；准确按 `finish_reason="length"` 归类 `RAG_SELECTION_TRUNCATED`。
  3. `src/orderagent/prompts/order_prompt.yaml`：补齐 `return_policy` 的 `applicable=true / decision=applicable / handling=return_eligible / missing_information=[]` 明确映射与 E38 原因修改指引。
- **约束层级**：检索词保留、`_02_故障条件问答` 过滤、受控 JSON 恢复与截断码归类、否定/引号原因修改硬阻断为**代码强制**；选择模型是否遵循规则判断为**提示词约束**。

---

## 5. P2 前端体验与仓库卫生修复详解（`fix/p2-frontend-markdown-and-network` · `c7cb3e5` → `8d1ce9b`）

### 5.1 P2-11：客服回复气泡裸露原始 Markdown 语法（含移动端对比表格）

- **现象与复现率**：所有包含 `**加粗**`、无序/有序列表及横向对比 Markdown 管道表格（如 `chinese-2-1` 的 4 款主动降噪耳机对比表）的客服回复在浏览器气泡中均 **100% 原样显示原始星号与竖线**。
- **根因剖析**：`src/orderagent/static/chat.js` 原对所有消息无差别采用 `content.textContent = text;`，虽保证 XSS 安全但未对助手消息做结构化排版渲染。
- **修复方案与涉及代码**：
  1. `src/orderagent/static/chat.js`：新增 **100% XSS 安全、零外部 CDN、纯 DOM API** 的 Markdown 渲染器 `renderSafeMarkdown()` 与 `renderInlineMarkdown()`（严格只调用 `document.createElement` + `document.createTextNode`，**全文件零 `innerHTML` / `outerHTML` / `insertAdjacentHTML`**，完全兼容严格 CSP `style-src 'self'`）：
     - 仅作用于 **assistant** 客服消息（`.md-content`）；**user** 用户消息始终保持纯文本 `textContent`；
     - 支持行内 `**加粗**`、`` `行内代码` ``（HTML 标签如 `<script>` 始终作为字面文本安全转义展示）；
     - 支持段落 `<p>`、标题、引用块、代码块、分隔线、无序列表（`-`/`*`/`•` 含嵌套）、有序列表（`1.`/`1）`/`1)`，小数如 `1.5米` 保留为普通正文不误判列表），以及 **Markdown 管道表格**（自动包裹于 `<div class="md-table-wrap"><table><thead>...</thead><tbody>...</tbody></table></div>`）。
  2. `src/orderagent/static/chat.css`：新增 `.md-content`、`.md-table-wrap`、表格/列表/粗体/行内代码响应式样式，确保 390×844 移动端聊天抽屉内对比表格可平滑横向滚动且不撑破布局。
- **约束层级**：**代码强制**（经 Node `vm` 严格禁 `innerHTML` 假 DOM 沙盒校验 XSS 载荷与渲染结构）。

### 5.2 P2-12：断网与网络异常直接暴露英文 `"Failed to fetch"`

- **现象与复现率**：实测离线断网场景（`forget.txt`）时，界面向中文买家直接显示 `"Failed to fetch 如连接中断，处理可能仍在继续……"`，体验生硬且不直观。
- **根因剖析**：`chat.js`（及 `admin.js`）的 `fetch()` 异常 `catch` 分支直接拼接了浏览器原生 `err.message`。
- **修复方案与涉及代码**：
  - `src/orderagent/static/chat.js` 与 `src/orderagent/static/admin.js`：新增 `isAbortOrTimeoutError()`、`isNetworkFetchError()` 与 `formatUserErrorMessage(err, fallback)`，并在 `request()` 的 `fetch` 拒绝路径统一封装映射，将 `TypeError` / `Failed to fetch` / `NetworkError` / `Load failed` / `ERR_INTERNET_DISCONNECTED` / `AbortError` / 超时转换为自然清晰的中文提示（如“网络连接异常，暂时无法连接客服服务，请检查网络后点击“重新连接”。”），同时**原样保留服务端返回的中文 `detail` 业务提示**与既有重连按钮流程，绝不自动重发可能已写入的请求。
- **约束层级**：**代码强制**。

### 5.3 `.gitignore` 仓库卫生加固

- 在 `.gitignore` 确认 `.tmp/`（及 `.tmp`）完整忽略本地实机浏览器 QA 截图与临时数据库目录 `.tmp/browser-qa/`；
- 在 `/docs/*` 之后新增 `!/docs/BROWSER_QA_FIXES_REPORT.md`（紧邻既有 `!/docs/PRESALES_SHOPPING_GUIDE.md`），实现“公开指南与 QA 修复报告入库、内部治理边界文档与日志本地隔离”的分层策略。

---

## 6. 边界核验与回归验证结果

### 6.1 本次实际执行（独立验证后合入 `codex/structure-v1` `8d1ce9b`）

1. **各修复分支合入前定向检查**：
   - `fix/p0-truncation-recursion-handoff`（`405d75c`）：`uv run ruff check src tests` 0 错；核心回归 `57 passed`，扩展回归 `213 passed`（新增 `tests/test_p0_qa_fixes.py` 共 **34** 项测试，同步更新 `tests/test_rag_diagnostics.py:342` `1200 → 4096`）。
   - `fix/p1-presales-negation-cards-price`（`387c10d` → 审查修复 `c7a0214`）：`uv run ruff check src tests` 0 错；关联 6 个模块回归 `223 passed`（`tests/test_presales_recommender.py` 75 → **88** 项 [+13]，`tests/test_presales_tool_and_agent.py` 33 → **37** 项 [+4]）。
   - `fix/p1-safety-negation-and-rag`（`b7c0469`）：`uv run ruff check src tests` 0 错；核心套件 `306 passed`，扩展套件 `367 passed`（新增 `tests/test_p1_safety_and_rag_fixes.py` 共 **39** 项测试）。
   - `fix/p2-frontend-markdown-and-network`（`c7cb3e5`）：`node --check src/orderagent/static/chat.js` 与 `admin.js` 均通过；`uv run ruff check src tests` 0 错；`tests/test_frontend_ux_fixes.py` + `tests/test_web.py` 共 `39 passed`（新增 `tests/test_frontend_ux_fixes.py` 共 **6** 项测试含 Node `vm` XSS 禁 `innerHTML` 沙盒校验）。

2. **合入 `codex/structure-v1`（`8d1ce9b`）后的全量自动化验收**：
   - **静态检查**：`uv run ruff check src tests` → **`All checks passed!`（0 错误）**。
   - **全量单元测试**：`uv run pytest -q` → **`1164 passed, 18 warnings in 274.36s (0:04:34)`**（较合入前基线 `1068 passed` 净增 **+96** 项口语化中文与契约回归测试，0 失败，0 跳过）。

3. **合入 `codex/structure-v1`（`8d1ce9b`）后的隔离 FastAPI 实景冒烟（临时 SQLite 目录，零写入 `./runtime/`）：7/7 全部通过**：

| 冒烟编号 | 验证场景 | 实测观测结果 | 结论 |
| :---: | --- | --- | :---: |
| 1 | `E14_explicit_handoff_return` | 输入“订单 DEMO-HP-O-0004 我要退货，请直接转人工客服。”返回 `HTTP 200`、`channel=human`、`llm_calls=0` 确定性直达转人工 | **PASS** |
| 2 | `E44_safety_negation_vs_real_risk` | “没遇到发热进水”走 `channel=agent` 正常给出 AirPods 排查且无停充警告；“没进水但是充电发烫”走 `channel=human` 且带停充安全前缀 | **PASS** |
| 3 | `P1_4_and_P1_7_negations` | “不要罗技的”返回 1 款非罗技键盘；“别给我推荐无线的，只要有线”及逗号转折“不要无线，有线就行”均返回 2 款纯有线鼠标 | **PASS** |
| 4 | `P1_6_M185_historical_price` | `query_products` 与 `recommend_products` 均一致返回 `14.99 USD` 且附 2016 年历史参考价声明 | **PASS** |
| 5 | `P1_5_turn_cards_latest_batch_dedup` | 同轮多工具调用下 `product_cards=1`、`unique_products=1`、`logitech_leaked=0` | **PASS** |
| 6 | `P1_9_E49_metadata_sanitization` | 对含 `synthetic=true` / `project_authored_conditional_policy_case` / `场景族=R01/C11` 的 `RAG-HP-A-0011` 分块清洗后 `cleaned_len=32`、`leaked_markers=0` | **PASS** |
| 7 | `P2_11_and_P2_12_static_assets` | `GET /` 200 且严格 CSP 无 `unsafe-inline`；`/static/chat.js`（57,038B）纯 DOM 渲染 + 中文网络错误映射且零 `innerHTML`；`/static/chat.css`（35,940B）含 `.md-table-wrap` | **PASS** |

### 6.2 先前已执行

- 售前导购基线（`codex/structure-v1` `d8e0649`）：`uv run ruff check src tests` 0 错、`uv run pytest -q` **1,068 passed**；
- 真实 Chrome 浏览器端到端探索性 QA（桌面 + 390×844 移动端，连接真实 DeepSeek 与在线 RAGFlow）：即发现本报告全部 12 项缺陷的基线测试。

### 6.3 尚未执行

- 本轮代码修复合入后，**尚未**再次启动真实 Chrome 浏览器并连接线上 DeepSeek / RAGFlow 对原 12 个实机场景做二次全量 UI 重放（上述 7/7 冒烟为隔离临时 SQLite 的 FastAPI 实景校验）；
- 独立 `agentStress` 并发压测与 `llmGateWay` 网关端到端联调未在本轮重复执行。

---

## 7. 尚存限制与后续建议

1. **提示词与确定性规则边界**：
   - `max_tokens=4096` 与 `TOOL_LOOP_BREAKER` 能显著降低截断 502 并消除 `GraphRecursionError` 崩溃，但大模型在极端长多轮上下文或异常指令下仍可能触发截断或偶发语义偏差；未通过代码拦截的自由文本话术忠实度仍属**提示词约束**，无全局后置 LLM 审查器。
   - 品牌/连接否定、安全风险否定及明确转人工快路由均基于确定性分句与词表/正则设计，追求“零误杀真实风险与高可解释性”，对于极端嵌套双重否定或隐晦反讽表达，仍会保守回退主模型或保守转人工。
2. **模拟与本地演示能力边界**：
   - 379 款目录仍为 2016 年本地历史静态数据（无实时现价/库存/购物车/下单），订单/退货入口/人工交接均为本地模拟实现，单进程内存会话上限 1024。
3. **后续建议**：
   - 建议在具备线上 DeepSeek + RAGFlow 凭据时，对 `E50`、`E58`、`E38`、`E103`、`E14`、`E44`、`E49`、`kbd/mouse/wired/price` 与断网重连执行一次 Chrome 实机回归重放，确认 12/12 实机全绿；
   - 可将本轮新增的 `E14`、`E44`、`E49` 及品牌/连接否定用例纳入 `agentStress` 压测脚本，持续监控上线后延迟与 502 率。
