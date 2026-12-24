# OrderAgent Codex R3 实机 Chrome 复测缺陷修复与稳定性强化报告

> 更新日期：2026-12-24（Asia/Shanghai）· 基线分支：`codex/structure-v1`（复测基线 `c6b18f4` → 代码合入 `2e1a8d5`）
> 复测证据源：`E:\Codex_TestLog\2026-12-24+OrderAgent第三轮浏览器复测-c6b18f4.md`（真实可见 Chrome `159.0.8154.113`，桌面 1280×810 / 后台 1410×925 / 窄屏 390×844，17 个独立本地库，320 条操作与逐句记录、233 次聊天请求 100% HTTP 200、269 张截图、51 条模拟人工长会话消息，基线自动化 `1231 passed`）。
> **重要边界声明**：当前商城商品目录源自本地 `data/products.json`（379 条 **2016 年历史记录**：耳机 200、鼠标 90、键盘 89），订单、退货申请入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退货提交/审批、硬件质量鉴定或真人工作台接入。

---

## 1. 修复总览、R2→R3 复测对照与 Git 分支演进

在第二轮 8 项修复（`c6b18f4`）落地后，第三轮更大规模真实 Chrome 复测（Codex R3，17 个独立本地库 + 主测与追加两轮对照）验证了 R2 的核心修复成效，同时也暴露出高并发/多轮实测下的 **RAG 选规稳定性波动、退货原文校验残余误报、复杂退货时延、售前主动降噪（ANC）卡片与正文不同步、后台合成测试受已有草案污染、以及 390px 移动端对比表格横向滚动** 等残余及新发现问题。

### 1.1 R2 → R3 八项重点复测对照总表

| R2 遗留编号与主题 | R3 主测结果 | R3 追加结果 | R3 验收判断 | R3 本轮处置结论 |
| --- | --- | --- | --- | --- |
| **1. E38 修改原因后重复澄清** | **5/5** 改为 `左耳无声` 并生成入口 | — | **通过**（3 次首句先问签收时间，5 次第二句均成功改因、第三句均 `link_ready`） | 已闭环，保持回归护栏 |
| **2. E50 复杂耳机退货及键盘原文校验** | E50 全程 **4/5**（原文报错 0 次，10 号库 1 次 `RAG_NO_APPLICABLE_RULE`）；键盘原文校验 2 次失败（`E66-3-1` `purchase_date`、`date-6` `wear`） | E50 全程 **3/3** | **部分通过**（耳机 7/8、键盘原文仍有 2 次假阳性） | **本轮已修复**（`fix/r3-rag-stability-and-return-quotes`） |
| **3. E66 空格键退货改因** | 相对日期 **3/5**、具体日期 **3/5**（10 次中 8 次走到改因且 8/8 成功，另 2 次更早转人工） | 相对日期 **3/3**、具体日期 **3/3** | **显著改善但首句有波动**（累计 12/16 全通，4/16 阻断于首句原文/选规） | **本轮已修复**（`fix/r3-rag-stability-and-return-quotes`） |
| **4. 日期表达一致性** | E58 **5/5** 全通；E66 两种日期首句各 **3/5** 待确认（失败均归因原文/选规波动） | 键盘追加 **6/6** 全通 | **鼠标通过、键盘首句波动**（模糊日期有补问、时间倒挂被拦截） | **本轮已修复**（`fix/r3-rag-stability-and-return-quotes`） |
| **5. PS202NC 入耳式误报** | 直问 **5/5**、预算导购 **5/5** 均正确 | 窄屏直问 **1/1** 正确 | **通过**（稳定归类 `Earbud & In-Ear Headphones`，未再误称头戴式） | 已闭环；新发现的 ANC 卡片问题见下表 |
| **6. 移动端刷新后误弹登录框** | 正常 **5/5**、延迟 `/api/session` 900ms **5/5** 零误弹 | 退出后访客拦截通过 | **通过**（早期与最终采样均无登录框误弹） | 已闭环，保持回归护栏 |
| **7. 鼠标左键补问遗漏蓝牙（E53）** | **3/5** 完整补问含蓝牙，**2/5** 未补问即转人工（`quality-3` `RAG_NO_APPLICABLE_RULE`、`quality-5` `RAG_SELECTION_ERROR`） | **6/6** 完整补问含蓝牙 | **已发出补问 9/9 含蓝牙，但 2/11 因选规错误转人工** | **本轮已修复**（`fix/r3-rag-stability-and-return-quotes`） |
| **8. 复杂退货响应慢** | 同题组 P95 `20.14s → 18.29s`、最长 `35.92s → 20.31s`，但中位数 `8.89s → 10.65s` | 追加中位数 `10.35s` / P95 `18.24s` / 最长 `22.80s` | **极值缩短但中位数仍高**（确认已降至 `0.88–0.92s`、进度降至 `1.0–1.7s`） | **本轮已优化**（常规显式退货安全启用非思考选规） |

### 1.2 本轮 4 条代码分支并行交付与 Git 分支图谱

本轮严格遵循 `AGENTS.md` 协作规范：全部复用官方 `deepagents` / `langchain` / `langchain-deepseek` / `langgraph` / Pydantic v2 接口，**零新增外部依赖**、**零自建平行执行框架**、**零修改既有测试断言**。团队按文件职责零重叠拆分为 **4 条代码修复分支 + 1 条文档归档分支**，经独立代码审查拦截并闭环 **2 轮共 4 项高价值缺陷**（`#80`：`rehearsal.py` 演练库遗漏 `support_path` 导致静默丢弃静态对照；`#84`：`_locate_date_clause` 跨角色/回溯窃取/否定角色/重复词边界、`_locate_descriptive_clause` 跨分句极性漏检及 `_can_use_fast_return_selector` 全文与中文超 7 天排他扫描），全部以 `--no-ff` 无冲突合入 `codex/structure-v1`（`main` 基线 `bd91792` 保持不动）：

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>c6b18f4 (R2 归档 / R3 复测基线)"]
    B1["fix/r3-rag-stability-and-return-quotes<br/>7aaabd5 → f05ae0b (#84 审查修复)"]
    B2["fix/r3-anc-cards-alignment<br/>ef1e0a0 (ANC 精准筛选 + 卡片正文强对齐)"]
    B3["fix/r3-evolution-synthetic-isolation<br/>fbf00fb → 0a019a4 (#80 审查修复)"]
    B4["fix/r3-mobile-tables-and-gitignore<br/>f82d789 (390px 堆叠卡片 + .gitignore)"]
    M["codex/structure-v1<br/>30d195e → ec01a5b → 50f7952 → 2e1a8d5<br/>ruff 0错 / 1322 passed (+91) / 7/7 真实冒烟"]
    B5["docs/codex-r3-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    BASE --> B3 --> M
    BASE --> B4 --> M
    M --> B5
```

### 1.3 Round 3 全部问题与修复全景矩阵

| 编号 | 级别 | 缺陷 / 优化主题 | R3 实机复现率与案例编号 | 修复分支与提交 | 合入提交 | 约束层级 |
| :---: | :---: | --- | --- | --- | :---: | --- |
| **R3-1** | P0 | RAG 选规稳定性波动导致正常请求直接转人工（截断 / 解析异常 / 空分块无规则） | **5 次意外转人工**：`returns-4` `#200 E66-4-1`（`RAG_SELECTION_TRUNCATED`）、`fresh-10` `#231 E50-10-1`（`RAG_NO_APPLICABLE_RULE`）、`date-10` `#249`（`RAG_NO_APPLICABLE_RULE`）、`quality-3` `#156 E53-3-1`（`RAG_NO_APPLICABLE_RULE`）、`quality-5` `#160 E53-5-1`（`RAG_SELECTION_ERROR`） | `fix/r3-rag-stability-and-return-quotes` (`7aaabd5` → `f05ae0b`) | `30d195e` | 代码强制 + 提示词约束 |
| **R3-2** | P0 | 退货原文核验残余假阳性且未指明具体缺失字段 | **2 次首句误拒**：`returns-3` `#191 E66-3-1`（`purchase_date=unsupported_quote`）、`date-6` `#241 absolute`（`wear=unsupported_quote`）；错误文案未指明字段 | `fix/r3-rag-stability-and-return-quotes` (`7aaabd5` → `f05ae0b`) | `30d195e` | 代码强制 + 提示词约束 |
| **R3-3** | P1 | 售前主动降噪（ANC）推荐商品卡片与正文不同步，展示已被正文排除的被动隔音款式 | **主测 3/5 出现**（`buy-1` `#127`、`buy-2` `#136`、`buy-5` `#147`）：正文只推 4 款真 ANC 耳机并明确排除 `Outdoor Tech Orcas (HP-P-0192)`，卡片却显示“共 59 款，展示前 5 款”并含 `HP-P-0192` | `fix/r3-anc-cards-alignment` (`ef1e0a0`) | `ec01a5b` | 代码强制 + 提示词约束 |
| **R3-4** | P1 | 后台 160 条合成测试受已有同主题草案干扰，留出命中跌至 `60/64` | **`admin-1` `#292`/`#293` 连续 2/2 仅 `60/64`**（15/16 通过，耳机无声因已有真实草案记 `0/4`） vs **`blank-17` `#125`/`#126` 空库连续 2/2 `64/64`** | `fix/r3-evolution-synthetic-isolation` (`fbf00fb` → `0a019a4`) | `50f7952` | 代码强制 |
| **R3-5** | P1 | 复杂退货选规中位数仍偏高（`10.65s` / P95 `18.29s`） | 同退货题组 65 次主测中位数 `10.65s`（`E66` `12.85s`、`E58` `12.28s`、`E50` `11.05s`）、最长 `20.31s` | `fix/r3-rag-stability-and-return-quotes` (`7aaabd5` → `f05ae0b`) | `30d195e` | 代码强制 |
| **R3-6** | P2 | 移动端 390×844 窄屏 Markdown 对比表格超出容器需横向滑动 + `.gitignore` 放行 R3 报告 | `audit-8` `#284 visible`：双型号对比表宽 `460px` > 容器 `277px`（视口 `390px`），需横向拖拽查看 | `fix/r3-mobile-tables-and-gitignore` (`f82d789`) | `2e1a8d5` | 代码强制 |

> 代码变动总计（`c6b18f4..2e1a8d5`）：**17 个文件、+4,882 / -155 行**（新增 4 个测试文件共 **+91** 项口语化中文及前端运行时回归测试），零新增外部依赖，未改动 `runtime/` 与 `.env`。

---

## 2. RAG 选规稳定性、退货原文校验与响应提速详解（`fix/r3-rag-stability-and-return-quotes` · `7aaabd5` → `f05ae0b` → `30d195e`）

### 2.1 `RAG_SELECTION_TRUNCATED`（`returns-4 / E66-4-1`，20.31s）

- **实机日志根因**：`RagflowKnowledge._find()` 对所有 `task="return"` 一律使用 `thinking: enabled` 的 `selector`（`max_tokens=4096`）。在 `E66-4-1` 中，隐藏思考阶段耗尽 4096 Token 预算触发 `LengthFinishReasonError`（`finish_reason="length"`），直接抛 `RAG_SELECTION_TRUNCATED` 迫使正常退货请求意外转人工。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`）：当思考模式 `selector` 触发 `LengthFinishReasonError` 或无法恢复的 `finish_reason="length"` 且已配置 `fast_selector` 时，记录 `selection_truncation_fallback` 诊断事件并安全改用 `fast_selector`（`thinking: disabled`）**仅重试 1 次**，重试结果严格走完全相同的 `RuleSelection` + 段落偏移提取 + `excerpt` 匹配 + 证据一致性核验，**不放宽任何安全/证据边界**；若无 `fast_selector`（如思考模式专用单测夹具），仍严格抛出 `RAG_SELECTION_TRUNCATED`。
  - **已知限制**：仅对思考预算截断做单次降级重选，不增加多次业务重试循环；若非思考模式本身仍超限或服务超时，依然诚实报错转人工。

### 2.2 鼠标故障意外转人工（`quality-3 / E53-3-1` 与 `quality-5 / E53-5-1`）

- **实机日志根因**：
  1. **`quality-3` `#156 E53-3-1`（`RAG_NO_APPLICABLE_RULE`，4,541ms）**：选规模型识别出用户未说明鼠标连接方式，输出 `decision="missing_information"`，但同时填了 `applicable=False` / 空 `chunk_id`；`ragflow.py` 与 `support_tools.py` 的 `B09_NO_RULE_LOW_RISK_CLARIFY` 原先只对 `rag_decision == "not_applicable"` 开放单次低风险补问，导致空分块的 `missing_information` 被直接转人工，错失蓝牙补问机会。
  2. **`quality-5` `#160 E53-5-1`（`RAG_SELECTION_ERROR` / `OutputParserException`，5,352ms）**：DeepSeek `json_mode` 偶发轻微格式毛刺——如把空可选字段写成字符串 `"null"`/`"none"`/`"无"`、中英文 `clarifying_slot` 别名（如 `"连接方式"`/`"connection_type"`）、附加良性说明键（`"reason"`/`"explanation"`）、尾随逗号、外层数组包裹、`clarify`/`missing_information` 互混或空分块 `paragraph_start=None`——导致解析直接失败转人工。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`、`src/orderagent/tools/support_tools.py`）：
    1. 强化 `_try_recover_raw_selection()`，在原始解析失败路径下确定性规整上述良性格式毛刺（`_NULLISH_STRINGS`、`_CLARIFYING_SLOT_ALIASES`、`_BENIGN_EXTRA_SELECTION_KEYS`、尾逗号、单元素数组解包与 `clarify`/`missing_information` 对齐），同时**零放宽**直接构造 `RuleSelection` 的 `extra="forbid"`、严格整型段落范围、非法 `handling` 枚举或 `INCONSISTENT_DECISION` 契约。
    2. 仅限 `task == "quality"`（绝不影响 `return`/`return_policy`）：当选规返回空分块 `decision="missing_information"` 时，仍按 `RAG_NO_APPLICABLE_RULE` 路由但将经清洗的 `clarifying_question` / `missing_information[0]` 透传给质量决策机；`decide_quality_action()` 的 `B09_NO_RULE_LOW_RISK_CLARIFY` 与补问后 `B10` 同步支持 `rag_decision in {"not_applicable", "missing_information"}`，完整经 `normalize_connection_clarification` 兜底补齐“蓝牙”选项，并严格维持单次补问上限（`FLAG_NO_RULE_CLARIFIED`）及安全风险 / `conflict` / `unreliable` / `None` 立即转人工红线。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：明确 `rag_selection_prompt` 禁止输出额外键（`reason`/`explanation`）、空字段填 JSON `null` 而非字符串 `"null"`，需要澄清时优先选定最相关候选并设 `applicable=true`。

### 2.3 退货偶发 `RAG_NO_APPLICABLE_RULE`（`fresh-10 / E50-10-1` 与 `date-10 / absolute`）

- **实机日志根因**：
  1. `task="return"` 检索锚词缺少 `无理由退货适用范围`；当 `page_size=12` 过滤非规则分块后截断前 5 条时，通用基石文档 `00_售后规则` 可能被 5 条窄场景分块挤出前 5 位。
  2. `rag_selection_prompt` 对七天无理由条件式退货、*“请先核对不要执行”*、模拟 `2026` 年日期以及用户未提 `purchase_date` 场景的指引尚不够显式。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`）：在 `task="return"` 检索问句补充 `无理由退货适用范围` 锚词；在 `page_size=12` 过滤后截断至 5 条前，若 `00_售后规则` 通用政策分块存在于召回窗口中却落于第 5 位之后，确定性提权至第 5 槽位保留。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：明确 7 日无理由条件式退货、*“请先核对不要执行”* 属 `return_eligible` 待确认范围，以及模拟 2026 日期和未提供 `purchase_date` 不构成无规则。

### 2.4 退货原文核验假阳性与字段提示（`returns-3 / E66-3-1` 与 `date-6 / absolute`）

- **实机日志根因**：
  1. `E66-3-1`（`#191`，`purchase_date=unsupported_quote`）：用户只说了“昨天签收今天提出”而未提购买日期，模型却在 `reported_facts` 中塞入 `field="purchase_date", status="missing", quote=""`（或占位符），触发逐字查找失败。
  2. `date-6`（`#241`，`wear=unsupported_quote`）：提示词样本写的是 `"无外观磨损"`，用户实际说 `"配件齐全无磨损"`，模型按习惯写 `quote="无外观磨损"` / `value="无外观磨损"` 导致严格子串失配；同时旧版 `_POLARITY_STEM_CHECKS` 缺少负向前瞻，导致 `"不是定制"` 误命中 `"是定制"`、`"没有磨损"` 误命中 `"有磨损"`。
  3. 发生 `UNSUPPORTED_USER_FACT` 时仅提示笼统的“部分信息缺少可核对的用户原文”，未告知具体涉及哪个字段。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/tools/return_tools.py`、`src/orderagent/schemas/return_schema.py`）：
    1. `_is_skippable_missing_fact()`：对模型误传的 `status="missing"` 且无数字的空/占位符 `quote` 记 `skipped_missing_fact` 直接跳过，绝不编造用户事实。
    2. `_locate_descriptive_clause()`（含 `#84` 审查加固 `f05ae0b`）：在域内同极性前提下容忍常规中文微调（如 `"无外观磨损"` ↔ `"配件齐全无磨损"`）并**始终回写用户逐字分句**（`grounded_quote_to_clause`）；按 `#84` 审查建议将 `_polarity_contradicts(q, clause)` / `_polarity_contradicts(v, clause)` 提至 `cue.search(clause)` 之前覆盖整句所有分句、补充 `修过` 到 `_FACT_DOMAIN_CUES["condition"]`、并为 `_POLARITY_STEM_CHECKS` 补齐负向后瞻（严拒 `"配件齐全，但修过一次"` 冒充 `"配件齐全未维修"` 等跨分句极性冲突）。
    3. `_locate_date_clause()`（含 `#84` 审查加固 `f05ae0b`）：新增 `_scan_clause_date_tokens()`（`finditer` 全量扫描公历+相对日期，消除 `"昨天签收昨天提出"` 同词漏检）与 `_scan_role_cues()` + `_NEGATED_DATE_ROLE_PREFIX_RE`（严拒 `"还没签收"`/`"未签收"`/`"没收到"` 等否定日期角色），将每个日期 token 严格绑定至自身不重叠的邻接角色段（禁止跨日期 token 或越界窃取另一角色，如拦截 `"2026年10月20日下单昨天签收"` 冒充签收日期、拦截 `"2026年10月20日签收2026年10月21日提出"` 互换签收/通知日期）；月日无年份（如 `"10月20日签收"`）自动回退逐字原文，绝不落库模型臆测年份。
    4. 真正触发 `UNSUPPORTED_USER_FACT` 时，用户回复追加具体中文字段名（如 `部分信息缺少可核对的用户原文（涉及：使用磨损情况），请重新说明相关条件。`），并在载荷返回 `missing_fields`。
  - **提示词与 Schema 约束**（`src/orderagent/schemas/return_schema.py`、`src/orderagent/prompts/order_prompt.yaml`）：要求未提及字段直接省略，绝不传 `status="missing"` 或空 `quote`。
  - **已知限制**：分句极性与日期角色绑定属确定性正则规则，用于守住防幻觉与无极性反转底线，不宣称涵盖任意修辞或跨段复杂语义推理。

### 2.5 复杂退货响应提速（中位数 `10.65s` / P95 `18.29s`）

- **实机日志根因**：即使在退货工具已完成三层日期、极性与原文代码核验且无任何争议/例外信号的常规显式退货上，每次选规仍强制走 `thinking: enabled`，单次模型思考耗去 8–18 秒。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`，含 `#84` 审查加固 `f05ae0b`）：新增高度保守的 `_can_use_fast_return_selector(query)`，**仅当全部条件同时满足**时允许 `task="return"` 使用 `fast_selector`（`thinking: disabled`）：
    1. `reported_facts` 非空且全部 `status == "explicit"`；
    2. 不含 `store_promise` 事实；
    3. 全文 `joined`（覆盖 `issue`、`environment`、`original_statements` 与所有 `reported_facts` 的 `value`/`quote`）零安全风险词（`has_safety_risk_term(joined)` 为假）；
    4. 全文 `joined` 零 `_RETURN_DISQUALIFIER_RE` 潜在排他/争议信号（含阿拉伯与中文数字超 7 天、`半个月/两周/一个月`、已激活、已维修/`修过`、磨损/划痕/破损、缺配件、定制款、已确认例外），且公历 `notice_date - receipt_date` 不超过 7 天。
    - 凡空事实退货（`reported_facts=[]`）、退货规则咨询（`task="return_policy"`）以及任何含模糊/冲突/例外/安全风险的复杂退货，**100% 维持 `thinking: enabled`**。
  - **实测提速**：隔离真实 DeepSeek + RAGFlow 冒烟中，`E66` T1/T2 分别降至 **8.28s / 5.22s**（R3 中位 `12.85s` / 最长 `20.31s`），明确日期键盘降至 **5.69s**（R3 中位 `10.59s`），`E50` 耳机降至 **5.96s**（R3 中位 `11.05s`）。
  - **已知限制**：端到端时延仍包含主 Agent 调用与上游 DeepSeek/RAGFlow 网络抖动，复杂/存在排他争议的退货保留思考模式仍会偏慢。

---

## 3. 售前主动降噪（ANC）筛选与商品卡片-正文强对齐详解（`fix/r3-anc-cards-alignment` · `ef1e0a0` → `ec01a5b`）

- **问题现象与复现率**：
  - R3 主测 `buy-1` `#127`、`buy-2` `#136`、`buy-5` `#147`（**3/5 轮**）发送 *“想买个耳机，必须支持主动降噪，预算一千块以内”*：客服正文准确筛出 4 款具备原文 ANC 依据的耳机（`HP-P-0153` Phiaton PS202NC、`HP-P-0152` Tumi T-Tech 00060、`HP-P-0111` Spracht ANC-3010、`HP-P-0069` Samson RTE X），且 `buy-2`/`buy-5` 正文明确排除 `Outdoor Tech Orcas (HP-P-0192 / OT5200-B)`（原目录仅写 `Sound isolating` 被动隔音）；但页面商品卡片却展示 **“共 59 款，展示前 5 款”**，并把被正文明确排除的 `Outdoor Tech Orcas` 摆在卡片第 5 位。
- **双端根因定位**：
  1. **推荐引擎与参数端**：3 次失败轮次中，主模型受旧 Schema 示例引导，调用了 `recommend_products(category="headphones", use_cases=["降噪"], max_budget_cny=1000, limit=5)`——将 `"主动降噪"` 简写为 `"降噪"` 并省略了 `query_text`——命中全部 59 款主动+被动隔音耳机，把被动隔音款 `HP-P-0192` 排到第 5 位。同时源码存在 4 处细节短板：① `FEATURE_QUERY_ALIASES` 缺少连字符/下划线/完整英文 ANC 变体；② `"不要只有被动隔音的"` 未上升为 `active_noise_cancelling`；③ `_parse_budget_from_text` 未解析中文数字预算（`预算一千块以内`、`不超过两百元`）且 `_RE_CNY_MIN`/`_RE_USD_MIN` 误匹配 `不超过` 里的 `超过`；④ 商品编号 `HP-P-0192` 误触发品牌 `HP`。
  2. **卡片渲染端（`web_routes/shop.py` `turn_cards`）**：原 `turn_cards()` 机械发射最后成功工具批次的全部前 5 款商品，既未核对本轮 `HumanMessage` 是否明确要求主动降噪，也未对齐最终 `AIMessage` 正文（即便正文已静默剔除或显式写明“不列入推荐/不推荐”仍照样出卡）。
- **代码修复与边界分层**：
  - **代码强制（推荐引擎 `src/orderagent/repositories/product_recommender.py`）**：
    1. 扩展 `FEATURE_QUERY_ALIASES` 覆盖全量中英文/连字符/下划线 ANC 与佩戴方式表达；新增 `_RE_EXCLUDE_PASSIVE_NC` 与单一来源函数 `query_requires_active_noise_cancelling()`（将“必须主动降噪”或“不要被动隔音”统一升格为 `active_noise_cancelling`）；
    2. 新增 `_normalize_chinese_budget_numbers()`（解析 `一千块以内`/`三百块以内`/`两百元` 等中文金额，不误改 `三四百` 模糊区间或数量/时长词），为 `_RE_CNY_MIN`/`_RE_USD_MIN` 增加 `(?<!不)` 负向后瞻并支持 `"元内"`；
    3. 品牌解析前屏蔽 `(?:HP|MS|KB)-P-\d{4}` 商品编号防误判 `HP`；将被动隔音项的 `matched_reasons` 显式标注为 `具备隔音/被动降噪设计（非主动降噪）`。
  - **代码强制（卡片强对齐 `src/orderagent/web_routes/shop.py`）**：
    1. **用户 ANC 安全网**（`_filter_card_for_user_anc_constraint`）：当 `HumanMessage` 经 `query_requires_active_noise_cancelling()` 判定要求主动降噪且 `action == "recommend"` 时，从卡片候选中硬性剔除仅具备被动隔音（无主动降噪理由）的条目并同步校正 `total_matches`。
    2. **确定性正文-卡片对齐**（`_build_product_matchers` / `_locate_card_mentions` / `_is_mention_excluded` / `_align_card_with_answer`）：基于最终 `AIMessage` 文本做精确 ID / 品牌+型号 / 型号 / 品牌+词干 / 唯一品牌定位与同品牌双系列消歧；检测前置/后置/分节排除句式，剔除被正文明确排除的条目；当正文点名推荐批次内具体子集时仅保留被推荐子集并同步收缩 `total_matches`；全部被排除时抑制出卡；正文为通用话术、`no_match_relaxed` 放宽差距说明、`needs_clarification=True` 或并行 2 张卡片批次均安全保留不误删（严格保持 `MAX_PRODUCT_CARDS=2` 与字段白名单不变）。
    3. **37 轮真实 R3 商品卡片日志离线全量回放**：34/34 原本通过轮次 100% 零改动，3/3 失败 ANC 轮次（`#127`/`#136`/`#147`）全部精确剔除 `HP-P-0192` 并将 `total_matches` 从 `59` 修正为 `4`。
  - **提示词与 Schema 约束**（`src/orderagent/schemas/product_schema.py`、`src/orderagent/tools/presales_tool.py`、`src/orderagent/prompts/order_prompt.yaml`）：明确要求用户提出主动降噪/ANC 或排除被动隔音时，`use_cases` 须填 `"主动降噪"`（不得简写为 `"降噪"`）并原样保留 `query_text`。
  - **已知限制**：正文-卡片对齐依赖确定性型号/排除句式匹配，不解析极其隐晦的代词排除（如“最后那款别买”而不提名称/型号）；同时仍遵循 2016 年本地目录证据边界。

---

## 4. 后台 160 条合成测试隔离评估修复详解（`fix/r3-evolution-synthetic-isolation` · `fbf00fb` → `0a019a4` → `50f7952`）

- **问题现象与复现率**：
  - R3 中 `admin-1`（1 号库已先运行本地演化分析生成 `耳机 · 单耳或整体无声音` 真实草案）连续两次运行 160 条合成测试（`#292 synth1`、`#293 synth2`）均仅得 **60/64**（15 条通过对比，该主题报 `0/4（已有同主题）`）；而 `blank-17`（17 号空白库，`#125`/`#126`）连续两次均得 **64/64**（16 条通过对比）。
- **根因定位**：
  1. `src/orderagent/evolution/rehearsal.py` 的 `rehearse()` 在 `if fp in existing:`（目标库已有同主题真实草案或经验）时跳过生成合成草案，转而在目标库 `target.evolution` 上调用 `lookup.find_experience(...)`；然而 `find_experience()` **只查 `status == "published"` 记录**，导致任何处于 `draft` / `rejected` / `rolled_back` 状态的既有真实提案恒得 `0/4` 且无 `passed` 标记，直接把基准总分拉低为 `60/64`。
  2. 对 `fp not in existing` 分支，`rehearse()` 在生产 `target.evolution` 上调用 `store.review_proposal(..., "preview")`，使合成基准受目标库中已有其他已发布经验、自定义权重或二次重跑时管理员手工修改过的合成草案污染。
  3. **独立代码审查 `#80` 拦截缺陷**：初版 `fbf00fb` 虽将评估迁入临时演练库 `rehearsal.evolution`，但 `seed()` 构造 `EvolutionRepository(...)` 时未传入 `support_path`，导致 `compare_retrieval()` 丢失静态 `support_knowledge.json` 对照（对照组从 `3 + 静态条目数` 静默萎缩为仅 3 条通用物流句）。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/evolution/rehearsal.py`）：
    1. `seed()` 显式解析 `support_path = target.evolution.support_path or target.support_knowledge_path`，同时传入演练库 `EvolutionRepository(..., support_path=support_path, min_users=target.evolution.min_users)` 与 `EvolutionEngine(..., support_knowledge_path=support_path)`，确保静态知识对照与回归门禁 100% 真实生效（`0a019a4` 补齐验证回归测试，证实宽泛误盖别名 `"订单"` 会被真实拦下）。
    2. 新增 `_evaluate_isolated_draft()`：在每次运行的临时 `TemporaryDirectory()` 演练库（空发布态、默认中性权重、完整静态对照）内通过既有 `upsert_proposal` + `review_proposal(..., "preview")` 路径评估全部 16 组合成草案。
    3. 当 `fp in existing` 时：**不重复创建 `synthetic:<fp>`、绝不篡改/覆盖/复活既有真实提案**；以隔离评估分值统计基准 `matched`/`passed`/`holdout_hits`（空库或含任意 `draft`/`published`/`rejected`/`rolled_back` 提案库均稳定 **64/64**），保留原有 `existing`、`proposal_id` 与 `suggestion`（维持前端“试填精简建议”能力），并额外附带只读参考字段 `existing_status` 与 `existing_matched`（仅在 `status == "published"` 时惰性计算）。
    4. 当 `fp not in existing` 时：照常向目标库同步 `synthetic:<fp>`（不覆盖人工编辑与非草稿状态），同时报告隔离基准分；真实发布 `review_proposal(..., "publish")` 仍严格在目标生产库执行全量安全对比门禁，未做任何放宽。
  - **已知限制**：合成留出指标仅反映本地静态检索与构造环境匹配基准，不代表真实买家解决率或远端 RAGFlow 检索效果；每条合成草案仍独立事务落库，未实现整批原子回滚。

---

## 5. 移动端窄屏对比表堆叠卡片化与 `.gitignore` 卫生详解（`fix/r3-mobile-tables-and-gitignore` · `f82d789` → `2e1a8d5`）

- **问题现象与复现率**：
  - R3 `audit-8` `#284 visible` 在 `390×844` 手机视口下检查 `MS-P-0002` 与 `MS-P-0067` 双型号对比表：表格实测宽度 **`460px`**，容器宽度仅 **`277px`**，用户必须横向拖动查看各列参数。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/static/chat.js`、`src/orderagent/static/chat.css`）：
    1. `renderSafeMarkdown()` 构建表头 `<th>` 时采集纯文本标签 `headerLabels.push(th.textContent.trim())`，构建数据单元格 `<td>` 时通过纯 DOM API 设置 `td.setAttribute("data-label", headerLabels[idx] || "")`（零 `innerHTML` / `outerHTML` / `insertAdjacentHTML`，XSS 负载保持字面纯文本，严格满足 CSP `style-src 'self'` / `script-src 'self'`）。
    2. 对 **2–5 列且含数据行** 的常规对比表格（`MD_RESPONSIVE_TABLE_MIN_COLS = 2`、`MD_RESPONSIVE_TABLE_MAX_COLS = 5`）自动附加 `.md-table-responsive` 与 `.md-table-wrap-responsive` 类名；1 列表、仅表头表或 ≥6 列超宽表仍保留原 `.md-table-wrap` 横向滚动容器。
    3. `chat.css` 在 `@media (max-width: 640px)`（位于 `@media (max-width: 620px)` 之后，覆盖 `390×844` 等主流窄屏）将 `.md-table-responsive` 渲染为紧凑纵向堆叠卡片：视觉隐藏 `<thead>`（保持无障碍可读）、每行 `<tr>` 呈现为带边框圆角独立卡片、每个 `<td>` 通过 `td[data-label]:not([data-label=""])::before { content: attr(data-label); }` 渲染弱化标签，配合 `width: 100%; min-width: 0; overflow-wrap: anywhere; text-align: left;` 彻底消除 390px 横向溢出；桌面端（`> 640px`）保持原清晰横排对比表格。
  - **`.gitignore` 仓库卫生**：紧接 `!/docs/CODEX_R2_QA_FIXES_REPORT.md` 新增 `!/docs/CODEX_R3_QA_FIXES_REPORT.md`，确保本报告入库追踪且其余 `/docs/*` 治理文档继续保持 Git 忽略。
  - **已知限制**：6 列及以上的超宽 Markdown 表格仍按设计回退至横向滚动容器以免窄屏堆叠过长；本轮以 Node `vm` 运行时 + CSS 静态契约 + FastAPI 静态资产验证，尚未在实体手机真机渲染截屏。

---

## 6. 完整验证结果（区分本次实际执行 / 先前已执行 / 尚未执行）

### 6.1 本次实际执行

1. **各分支合入前独立审查与缺陷闭环**：
   - `fix/r3-mobile-tables-and-gitignore`（`f82d789`）：`node --check src/orderagent/static/chat.js` exit 0、`git check-ignore` 校验通过、`ruff` 0 错、关联测试 **48 passed**（含新增 5 项 Node `vm` + CSS/CSP + `.gitignore` 测试），独立审查一次通过。
   - `fix/r3-evolution-synthetic-isolation`（`fbf00fb` → `#80` 审查修复 `0a019a4`）：独立审查捕获 `seed()` 遗漏 `support_path` 导致静态对照丢失；`0a019a4` 补齐显式传参与回归测试后，`ruff` 0 错、关联测试 **330 passed**（含新增 7 项测试）。
   - `fix/r3-anc-cards-alignment`（`ef1e0a0`）：`ruff` 0 错、关联测试 **229 passed**（含新增 34 项口语化中文单测与 Web E2E 测试），且 37 轮真实 R3 日志商品卡片离线全量回放 **34/34 通过轮零回退 + 3/3 失败 ANC 轮全修复**，独立审查一次通过。
   - `fix/r3-rag-stability-and-return-quotes`（`7aaabd5` → `#84` 审查修复 `f05ae0b`）：独立审查捕获 `_locate_date_clause` 4 处边界漏洞、`_locate_descriptive_clause` 跨分句极性漏检及 `_can_use_fast_return_selector` 全文/中文超 7 天排他覆盖；`f05ae0b` 补齐加固与 9 项对抗测试后，`ruff` 0 错、关联测试 **412 passed**（含新增 45 项 R3 测试）。

2. **四代码分支 `--no-ff` 合入 `codex/structure-v1`（`2e1a8d5`）后的全量静态与自动化验收**：
   - `uv run ruff check src tests` → **`All checks passed!`（0 错误）**
   - `node --check src/orderagent/static/chat.js` → **`exit 0`**
   - `node --check src/orderagent/static/admin.js` → **`exit 0`**
   - `uv run pytest -q` → **`1322 passed, 18 warnings in 367.16s`**（较 R2 基线 `1231 passed` 净增 **+91** 项回归测试：RAG/退货 45 + 售前/卡片 34 + 演化合成 7 + 移动表格 5；0 失败，0 跳过；18 条警告为既有上游 LangSmith 提示）。

3. **隔离临时库真实 FastAPI 实景冒烟（临时 SQLite/日志目录，零写入 `./runtime/` 与 `.env`，真实 DeepSeek + 真实 RAGFlow）：7/7 核心场景全部通过**：

| 序号 | 验证场景 | 实测关键状态与输出 | 实测耗时 | 对比 R3 基线 | 结论 |
| :---: | --- | --- | :---: | --- | :---: |
| **1** | 移动端表格 CSS/JS 资产与严格 CSP | `GET /`, `/static/chat.js`, `/static/chat.css` 均 `200`；含 `style-src 'self'`、`script-src 'self'`、`td.setAttribute("data-label", ...)`、`md-table-responsive`、`@media (max-width: 640px)`、`content: attr(data-label)` | 即时 | R3 `audit-8` 460px 横滚 → 640px 以下纵向堆叠 | **PASS** |
| **2** | `E66` 键盘退货（相对日期）+ 改因 `空格键不响应` | T1 `awaiting_confirmation`（`手感不喜欢`，`确认退货 DEMO-KB-O-0004`，0 `purchase_date=unsupported_quote`，0 `RAG_SELECTION_TRUNCATED`）；T2 `awaiting_confirmation`（`空格键不响应`） | **T1 8.28s / T2 5.22s** | R3 `E66` 中位 `12.85s` / 最长 `20.31s`、2 次首句失败 | **PASS** |
| **3** | 明确公历日期键盘退货（`2026年10月20日` / `2026年10月21日`） | `awaiting_confirmation`（`手感不喜欢`，0 `wear=unsupported_quote`，0 `RAG_NO_APPLICABLE_RULE`） | **5.69s** | R3 明确日期中位 `10.59s` / 最长 `14.33s`、2 次首句失败 | **PASS** |
| **4** | `E50` 复杂耳机退货 | `awaiting_confirmation`（`佩戴不舒服`，`确认退货 DEMO-HP-O-0004`，0 `RAG_NO_APPLICABLE_RULE`） | **5.96s** | R3 `E50` 中位 `11.05s` / 最长 `16.68s`、1 次误转人工 | **PASS** |
| **5** | `E53` 鼠标左键失灵蓝牙补问 | 返回 *“鼠标是通过有线、USB接收器还是蓝牙连接的？”*（0 提前转人工，含蓝牙） | **5.10s** | R3 主测 2/5 意外转人工（`RAG_NO_APPLICABLE_RULE` / `RAG_SELECTION_ERROR`） | **PASS** |
| **6** | 主动降噪（ANC）推荐 + 商品卡片强对齐（2 轮全新会话） | Run 1：3/4 真 ANC 卡片（`HP-P-0153`/`0152`/`0111`，`total_matches=4`，默认 `limit=3`）；Run 2：4/4 真 ANC 卡片（`HP-P-0153`/`0152`/`0111`/`0069`，`total_matches=4`）；**0/2 出现 `Outdoor Tech Orcas (HP-P-0192)`** | **2.99s / 3.08s** | R3 主测 3/5 卡片显示 59 款并含被排除的 `HP-P-0192` | **PASS** |
| **7** | 管理台含已有真实音频草案时连续 2 次合成测试 | 先 `POST /api/admin/evolution/run` 生成真实音频草案，随后 2× `POST /api/admin/evolution/rehearse`：Run 1 **`64/64`（16/16 通过）**、Run 2 **`64/64`（16/16 通过）**，既有真实草案逐字节未变 | 即时 | R3 `admin-1` 连续两次 `60/64`（15/16） | **PASS** |

### 6.2 先前已执行

- Codex R2 修复合入与归档基线（`codex/structure-v1` `c6b18f4`）：`ruff` 0 错、`uv run pytest -q` **1,231 passed**、8/8 真实冒烟通过；
- Codex R3 真实 Chrome 浏览器回归（`E:\Codex_TestLog\2026-12-24+OrderAgent第三轮浏览器复测-c6b18f4.md`）：17 库 320 条操作记录、233 次 HTTP 200、269 张截图，验证 3 项已彻底通过并精准定位本轮全部 6 组问题。

### 6.3 尚未执行

- 本轮代码合入 `2e1a8d5` 后，**尚未**通过 Playwright 驱动真实可见 Chrome 重新执行第四轮（Codex R4）320 条多库并发浏览器 UI 回归（含 390×844 实体真机视觉截屏与连续 10 轮以上高频并发压测）；
- 未在本轮重跑 `agentStress` 大规模多用户压测或 132 题完整独立测评集。

---

## 7. 尚存限制与后续建议

1. **规则与模型边界分层不变**：
   - 思考模式截断回退仅重试 `fast_selector` 一次且不放宽证据/安全校验；常规显式退货快速选规受 `_can_use_fast_return_selector` 严格排他守卫限制，任何模糊、冲突、安全风险或超期/激活/定制/磨损等潜在排他退货仍保持 `thinking: enabled` 以确保严谨度，因此此类高复杂度退货时延仍受上游模型思考耗时制约。
   - 原文分句极性/日期角色绑定、ANC 正文-卡片对齐均采用确定性规则以保障可预测与零幻觉，不宣称覆盖任意隐晦代词或开放域逻辑推理；最终自然语言表述忠实度仍属提示词约束。
2. **模拟与历史数据边界不变**：
   - 商城商品数据仍为 2016 年本地历史快照（379 款，无实时售价/库存/下单），订单、退货入口、人工客服与管理员演示账号均为本地模拟能力；退货仍按整单幂等，且后台台账暂无独立原因持久化列。
3. **后续建议**：
   - 在本机可见 Chrome 环境下执行一次聚焦型 Codex R4 复测（重点覆盖 `E66` 相对/明确日期各 5 轮、`E50` 空库 5 轮、`E53` 鼠标左键 5 轮、`buy` 主动降噪 5 轮、`admin-1` 已有草案合成测试 2 轮及 `audit-8` 390×844 对比表堆叠卡片截屏），确认端到端长尾波动收敛至目标水位。
