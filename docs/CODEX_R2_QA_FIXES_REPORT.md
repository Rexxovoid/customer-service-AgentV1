# OrderAgent Codex R2 实机 Chrome 复测缺陷修复与性能优化报告

> 更新日期：2026-12-24（Asia/Shanghai）· 基线分支：`codex/structure-v1`（复测基线 `3c3fa2e` → 代码合入 `7d8b83c`）
> 复测证据源：`E:\Codex_TestLog\2026-12-24+OrderAgent浏览器复测-3c3fa2e.md`（真实可见 Chrome `159.0.8154.113`，桌面 1280×810 / 后台 1410×925 / 窄屏 390×844，247 条操作记录、175 次聊天请求 100% HTTP 200、0 次 502，中位数 5.16s / P95 17.55s / 最大 35.92s）。
> **重要边界声明**：当前商城商品目录源自本地 `data/products.json`（379 条 **2016 年历史记录**：耳机 200、鼠标 90、键盘 89），订单、退货申请入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退货提交/审批、硬件质量鉴定或真人工作台接入。

---

## 1. 修复总览与 Git 分支演进

在上轮 12 项实机 QA 修复（`3c3fa2e`）消除 502 截断/递归崩溃、E14 人工拦截、品牌/连接否定及安全风险误判后，第二轮真实 Chrome 复测（Codex R2）在更严格的连续多轮退货、独立空库对照、明确日期对照、商品形态核查与窄屏极速刷新场景下暴露出 **8 项残余缺陷与体验瓶颈**（2 项 P0、4 项 P1、2 项 P2）。

本轮严格遵循 `AGENTS.md` 工程约定：全部复用官方 `deepagents` / `langchain` / `langchain-deepseek` / `langgraph` / Pydantic v2 接口，**零新增外部依赖**、**零自建平行执行框架**、**零篡改既有测试断言**。团队按文件职责零重叠拆分为 **3 条代码修复分支 + 1 条文档归档分支** 并行实现，经独立代码审查 + 1,231 项全量回归 + 隔离真实 DeepSeek & RAGFlow 冒烟检验发现并闭环 2 处审查边界问题（`#60`：`test_session_policy.py` 多维补问回归与实机 `E66` 同句互补条件误判冲突），最终全部以 `--no-ff` 无冲突合入 `codex/structure-v1`（`main` 基线 `bd91792` 保持不变）：

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>3c3fa2e (R1 复测基线)"]
    B1["fix/r2-return-flow-dates-and-quotes<br/>f5c751b → 1ef126a (P0-1/P0-2/P1-3/P1-4/P2-8)"]
    B2["fix/r2-presales-wear-and-mouse-clarify<br/>5f09dea → d5cedbb (P1-5/P2-7)"]
    B3["fix/r2-mobile-refresh-auth-race<br/>4dc5cda (P1-6 + .gitignore)"]
    M["codex/structure-v1<br/>50a434d → cf7d584 → 7d8b83c<br/>ruff 0错 / 1231 passed (+67) / 8/8 真实冒烟"]
    B4["docs/codex-r2-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    BASE --> B3 --> M
    M --> B4
```

### 1.1 8 项 Codex R2 缺陷修复全景矩阵

| 编号 | 级别 | 缺陷主题 | Codex R2 实机复现率与案例 | 修复分支与提交 | 合入提交 | 约束层级 |
| :---: | :---: | --- | --- | --- | :---: | --- |
| **P0-1** | P0 | 修改退货原因后仍反复澄清且无法确认 | **1/3 失败**（`E38-2-2` 停在 `collecting`，`E38-2-3` 确认指令卡住；`E50-4-3` 同样停在关系澄清） | `fix/r2-return-flow-dates-and-quotes` (`f5c751b` → `1ef126a`) | `50a434d` | 代码强制 + 提示词约束 |
| **P0-2** | P0 | 复杂耳机/键盘退货触发原文校验异常 `UNSUPPORTED_USER_FACT` | **空库 1/3 失败**（`fresh-4` `E50-4-1/4-2`；另见 `returns-1` `E50-1-2/1-3`、`returns-2` `E50-2-1`、`date-5/6` 首句 2/3） | `fix/r2-return-flow-dates-and-quotes` (`f5c751b` → `1ef126a`) | `50a434d` | 代码强制 + 提示词约束 |
| **P1-3** | P1 | 键盘退货修改原因（`空格键不响应`）后持续转模拟人工 | **常规 3/3 未达成、明确日期补测 3/3 转人工**（`E66-1-3`/`E66-2-2`、`date-4/5/6-change` 均报 `RAG_NO_APPLICABLE_RULE`） | `fix/r2-return-flow-dates-and-quotes` (`f5c751b` → `1ef126a`) | `50a434d` | 代码强制 + 提示词约束 |
| **P1-4** | P1 | 相同相对/绝对退货日期表达处理不一致 | **1/3 反复要求明确日期 vs 2/3 直接通过**（`E58-1` vs `E58-2/3`、`E66-3` vs `E66-1/2`；`date-4` vs `date-5/6`） | `fix/r2-return-flow-dates-and-quotes` (`f5c751b` → `1ef126a`) | `50a434d` | 代码强制 + 提示词约束 |
| **P1-5** | P1 | 耳机佩戴方式描述与目录分类冲突（入耳式误述为头戴式） | **2/3 误描述**（`buy-1-chinese-1-1`/`buy-2-chinese-2-1` 将 `HP-P-0153` `Phiaton PS202NC` 称为头戴式；`audit-2-style` 单独追问称未记载） | `fix/r2-presales-wear-and-mouse-clarify` (`5f09dea` → `d5cedbb`) | `cf7d584` | 代码强制 + 提示词约束 |
| **P1-6** | P1 | 移动端刷新后立即点击悬浮客服，已有头像却弹登录框 | **3/3 稳定复现**（窄屏 390×844 `older-1-fast1/2/3`；`history-1-error` 加载更早消息时亦曾触发） | `fix/r2-mobile-refresh-auth-race` (`4dc5cda`) | `7d8b83c` | 代码强制 |
| **P2-7** | P2 | 鼠标左键失灵连接方式补问遗漏“蓝牙”选项 | **2/3 遗漏蓝牙**（`quality-2` `E53-2-1`、`quality-3` `E53-3-1` 仅问 USB 有线或接收器；仅 `E53-1-1` 含蓝牙） | `fix/r2-presales-wear-and-mouse-clarify` (`5f09dea` → `d5cedbb`) | `cf7d584` | 代码强制 + 提示词约束 |
| **P2-8** | P2 | 部分复杂退货咨询与确认链路响应过慢 | **最长 35.92s**（`E58-3-2` 35.92s、`E50-2-2` 33.54s、`E58-3-1` 23.77s、`E66-1-2` 20.14s；121 次可比请求 P95 17.55s） | `fix/r2-return-flow-dates-and-quotes` (`f5c751b` → `1ef126a`) | `50a434d` | 代码强制 + 提示词约束 |

> 附：`.gitignore` 在 `fix/r2-mobile-refresh-auth-race` (`4dc5cda`) 中于 `!/docs/BROWSER_QA_FIXES_REPORT.md` 下方显式新增 `!/docs/CODEX_R2_QA_FIXES_REPORT.md`，保持其余 `/docs/*` 本地治理文档继续忽略。总代码变动 `3c3fa2e..7d8b83c` 为 **15 个文件、+4,035 / -168 行**，零新增依赖，未改动 `runtime/` 与 `.env`。

---

## 2. 退货流程、原文校验、日期一致性与性能优化详解（`fix/r2-return-flow-dates-and-quotes` · `f5c751b` → `1ef126a` → `50a434d`）

### 2.1 P0-1：修改退货原因后仍反复澄清（E38 / E50）

- **问题现象与复现率**：
  - `returns-2` 中 `E38-2-2` 用户明确发送 *“修改这次申请：订单仍是DEMO-HP-O-0004，退货原因改为左耳无声。先不要执行，请按新原因重新让我确认。”*，系统未推进到新原因待确认，而是停在 `collecting` 回复 *“请确认这次是在补充已有问题、纠正之前的描述，还是修改本次退货原因……”*；随后 `E38-2-3` 发送 *“确认退货 DEMO-HP-O-0004”* 仍卡在相同澄清，导致 **1/3 轮失败**。
  - 独立空库 `fresh-4` 中 `E50-4-2` 发送 *“刚才的原因说得不准确，这次申请请按左耳无声处理，仍是同一订单同一商品……”*，经历 `UNSUPPORTED_USER_FACT` 后在 `E50-4-3` 继续陷入原因澄清。
- **实机日志根因**：
  1. `src/orderagent/tools/return_tools.py` 原 `_EXPLICIT_REASON_REPLACE_RE` 仅覆盖 `按...办理`，遗漏 `按...处理`、`从...改成...` 及 `刚才的原因说得不准确` 等常见口语表达。
  2. 当主模型保守传入 `reason_update="uncertain"` / `"keep"`，或首轮未单独写入 `symptom` 事实（仅存在主 `reason`）、次轮传入 `symptom(relation="correction", replaces_quote="佩戴不舒服")` 时，代码将 `pending_reason=True` 或 `pending_information["symptom"]={"reason": "correction_target_uncertain"}` 锁死，把后续轮次全部困在 `collecting`。
  3. 失败轮次残留的 `return_reason_update_pending=True` 未被下一轮明确改因正确清除。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/tools/return_tools.py`）：
    1. 扩展 `_EXPLICIT_REASON_REPLACE_RE` 覆盖 `从...改为/改成/换成`、`请按/按照/用/以...处理/办理/申请/核对` 与 `刚才的/之前的/原先的原因说得不准确/说错了`；同步收紧 `_REASON_REPLACE_HARD_BLOCK_RE` 拦截 `不是在改申请原因`、`暂时不修改申请原因`、`先不改原因`、`不改申请原因` 等否定表述，并保持引号转述（`_REASON_REPLACE_QUOTE_CHAR_RE`）硬阻断。
    2. 对本轮明确且无歧义的改因语句执行确定性原因更新提升（严守否定与引号守卫），避免模型保守传 `uncertain`/`keep` 造成死锁；放宽 `replaces_quote` 匹配（支持旧症状为空、子串/值匹配，以及 `reason_replaced_this_turn=True` 时的共存回退，同时在 `reason_update="keep"` 下完整保留多条旧症状的歧义核对）。
  - **提示词与 Schema 约束**（`src/orderagent/schemas/return_schema.py`、`src/orderagent/prompts/order_prompt.yaml`）：明确 `reason_update="replace"` 与 `reason_quote` 填报规范，强调仅补症状用 `keep`，明确改因绝不传 `uncertain`。
  - **已知限制**：极端含糊或嵌套隐喻式改因仍需进入关系待澄清，不强行猜测用户意图。

### 2.2 P0-2：复杂耳机/键盘退货触发原文校验异常 `UNSUPPORTED_USER_FACT`（E50 / date-5 / date-6）

- **问题现象与复现率**：
  - 独立空库 `fresh-4` 中，`E50-4-1`（*“订单DEMO-HP-O-0004里HP-P-0004这副耳机，我明确申请退货，原因是佩戴不舒服。昨日签收、今天提出，配件齐全无外观磨损，未激活未维修，不是定制；购买时未确认不适用无理由……”*）及 `E50-4-2` 均返回 `UNSUPPORTED_USER_FACT`（*“部分信息缺少可核对的用户原文，请重新说明相关条件。”*），独立空库 **1/3 失败**；
  - 明确日期对照 `date-5`（`#180`）与 `date-6`（`#182`）发送 *“2026年10月20日签收，2026年10月21日提出，配件齐全无磨损，未激活未维修，非定制且购买时没有确认例外”*，**2/3 首句直接触发 `UNSUPPORTED_USER_FACT`**；此外 `returns-1` (`E50-1-2/1-3`) 与 `returns-2` (`E50-2-1`) 同样出现该错误。
- **实机日志根因**：
  1. `return_tools.py` 原先对所有非症状事实强制要求原始字面完全相等（`fact.quote in m.text` 且 `raw_value in fact.quote`）：一旦模型把中文公历日期 `"2026年10月20日签收"` 规范为 `value="2026-10-20"`，即因 `"2026-10-20" not in "2026年10月20日签收"` 报错（直接解释了 `date-5/6` 2/3 失败）。
  2. 模型在 `quote` 中加入或省略句内标点（如 `"配件齐全，无外观磨损"` vs 原文 `"配件齐全无外观磨损"`）或做极性一致的微调改写（如原文 `"不是定制"` 写为 `value="非定制"`、原文 `"无外观磨损"` 写为 `value="无磨损"`、原文 `"未确认不适用无理由"` 写为 `value="未确认例外"`）均被一刀切拒收。
  3. 当主模型先执行 `query_order → handle_return`（如 `E50-4-1`）后，顺手把订单快照里的 `product_model="BE501-W"` 或从 `"昨日签收"` 推算的 ISO 日期塞进 `reported_facts` 时，必然因用户从未说过该字符串而触发 `UNSUPPORTED_USER_FACT`。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/tools/return_tools.py`）：
    1. 新增 `_find_quote_in_text()`：仅容忍**同一分句内**的良性空白/顿号/逗号/冒号/分号差异（严禁跨越 `。！？!?\r\n` 拼句），并始终将匹配到的**用户原话逐字切片**回写为 `canonical_quote`。
    2. 新增 `_ground_date_fact()`：显式公历日期解析为规范 ISO；若用户原文仅为具体相对日期（如 `"昨日签收"`），直接丢弃模型臆测的 ISO 值并回退存储用户原文，既消除误报又守住“不把相对日期换算为 ISO”边界。
    3. 新增 `_ground_descriptive_fact()` 与 `_POLARITY_STEM_CHECKS`（基于 `_FACT_DOMAIN_CUES` 域锚词 + 双向极性反义检测）：对域相关且极性一致的合理改写，自动以用户逐字 `canonical_quote` 落库；对极性反转（如把“有划痕”改写为“无磨损”）、无关引用、编造型号、跨句拼接或将下单日期冒充签收日期仍严格拒绝返回 `UNSUPPORTED_USER_FACT`。
    4. 对本订单已确认归属的冗余 `product_model` 自动跳过而不伪造用户陈述；对独立审查 `#60` 暴露的同句多条 `condition` 事实（如 `E66` 首句模型把 `"配件齐全无磨损"` 与 `"非定制"` 同时塞入 `field="condition"`）：纯定制/例外片段自动路由至 `field="exception"`，同一用户消息（`previous_fact.get("message_id") == source.id`）中极性不冲突的同字段互补事实经 `_merge_same_message_text()` 合并保留 `status="explicit"`（诊断标记 `change="merged_same_message"`），而同句真正极性矛盾（如“配件齐全”与“配件缺失”）与跨轮改口仍严格标 `ambiguous` 要求澄清。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：要求 `reported_facts` 的 `quote`/`value` 直接取用户逐字原文，禁止把 `query_order` 返回的型号或快照日期塞入 `reported_facts`。
  - **已知限制**：域锚词与双向极性表为有限正则集合，旨在“防幻觉且容忍常规中文改写”，不替代通用逻辑蕴含证明。

### 2.3 P1-3：键盘退货修改原因后持续转模拟人工（E66 / date-4,5,6）

- **问题现象与复现率**：
  - 常规测试中 `E66` 三轮均未能进入 `空格键不响应` 的待确认状态：`E66-1-3` 与 `E66-2-2` 返回 `RAG_NO_APPLICABLE_RULE` 并立即转模拟人工（`#139`、`#153`），`E66-3` 卡在相对日期补问；
  - 明确日期对照 `date-4/5/6` 在发送 *“还是这笔键盘订单，这次退货原因从手感不喜欢改成空格键不响应，先重新核对规则，再让我确认。”* 后，**3/3（100%）返回 `RAG_NO_APPLICABLE_RULE` 并转模拟人工**（`#179`、`#181`、`#183`）。
- **实机日志根因**：
  1. `src/orderagent/integrations/ragflow.py` 的 `RagflowKnowledge._find()` 在 `task="return"` 下把英文商品目录名（如 `environment="Razer - DeathStalker Ultimate Gaming Keyboard - Black"`）与 `空格键不响应` 拼进检索串并以 `page_size=5` 截断，且**先截断 5 条再过滤**，仅过滤 `_02_故障条件问答` 而未过滤 `_01_商品事实问答`。结果前 5 条全被 `KB_02_故障条件问答`（`RAG-KB-K-SPACE-001/002`）与 `KB_01_商品事实问答`（`RAG-KB-P-0004`）挤占，把真正的售后规则文档 `KB_03_售后规则场景_01.md` 彻底挤出窗口，直接导致空候选或无适用规则！
  2. `rag_selection_prompt` 缺少 `task="return"` 专属判断准则，规则选择模型面对“先不喜欢、后补充/修改为质量故障（空格键不响应）”时，容易因规则文本写有“将质量问题与无理由分开”“模型不能代替质量鉴定”而误判 `not_applicable` / `conflict` 触发转人工。
  3. 独立审查实机冒烟（`#60`）进一步定位：`E66` 首句包含“配件齐全无磨损，未激活未维修，非定制”，模型有时将“配件齐全无磨损”和“非定制”都填成 `field="condition"`，触发旧代码 `same_field_value_changed` 误判“商品状态的两次描述不同”，阻断了后续流程。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`、`src/orderagent/tools/return_tools.py`）：
    1. `task="return"` 且 `not retrieval_only` 时，从 RAG 检索问句中剥离英文目录商品名 `safe_env`（保留 `query.environment` 传给选规模型），追加中文退货规则锚词（`退货规则 质量问题与无理由区分 七日无理由`）；
    2. 对 `is_return_task and not retrieval_only` 将检索窗口由 `5` 扩至 `page_size=12`（`retrieval_only=True` 仍保持 `page_size=5`），同步过滤 `_02_故障条件问答` 与 `_01_商品事实问答`，再将有效候选截断至最多 `5` 条；
    3. 当知识库在线且原始召回非空（`raw_window` 非空）但 100% 被非规则文档占满被过滤为空时，触发**最多 1 次**干净的政策锚词补检（`page_size=10`；空库仍保持 `RAG_NO_CANDIDATES` 不掩盖缺库）；
    4. 配合 `#60` 修复（`1ef126a`），纯定制/例外短语自动转入 `exception` 且同句非冲突互补条件自动合并。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：在 `rag_selection_prompt` 中新增 `task="return"` 专属规则，明确 `handling=return_eligible` 仅表示按条件式退货规则进入用户待确认流程并提供模拟测试入口（不等于硬件鉴定或批准退款），症状补充与“偏好改故障”不构成 `conflict`。
  - **已知限制**：若远端知识库自身缺少对应品类的退货规则文档，或存在明确安全风险/超期无理由/规则冲突，仍按安全底线诚实转人工。

### 2.4 P1-4：相同退货日期表达处理不一致（E58 / E66 / date-4,5,6）

- **问题现象与复现率**：
  - 同一句相对日期描述 *“昨日签收今天提出”* / *“昨天签收今天提出”* 在相同条件下随机分叉：`E58-1`（`#134`–`#136`）连续 3 轮要求具体说明签收和提出时间，而 `E58-2/3`（`#149`/`#163`）直接进入 `awaiting_confirmation`；`E66-3`（`#166`–`#168`）连续 3 轮卡在相对日期核对，而 `E66-1/2`（`#137`/`#152`）首句直接通过。
- **实机日志根因**：
  - `return_tools.py` 原先完全信任主模型传入的 `status`（模型有时标 `explicit`、有时标 `ambiguous`），且仅用 `%Y-%m-%d` 解析 ISO 日期，既未对明确公历/单日相对/模糊时间做代码分层归一，也未检查“昨天/昨日”等价性或相对日期倒挂冲突。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/tools/return_tools.py`）：在 `_ground_date_fact()` 中实现**确定性三层日期核定**：
    - **第 1 层（明确公历日期）**：解析 `YYYY年M月D日/号`、`YYYY-M-D`、`YYYY/M/D`、`YYYY.M.D` → 统一归一为标准 ISO `YYYY-MM-DD`、`status="explicit"`，继续执行未来日期及 `purchase_date ≤ receipt_date ≤ notice_date` 确定性 `DATE_CONFLICT` 检查；
    - **第 2 层（明确单日相对日期）**：覆盖 `大前天(-3)` / `前天|前日(-2)` / `昨天|昨日(-1)` / `今天|今日|当天|当日(0)` / `[1-7]天前` / `签收后第[1-7]天` / `刚签收|刚收到` → **绝不换算为 ISO**，但确定性统一标为 `status="explicit"`，支持同义等价（如 `昨日` 与 `昨天` 视为一致不误报变更），并对相对天数倒挂（如今天签收、昨天提出）触发 `DATE_CONFLICT`；
    - **第 3 层（模糊不确定时间）**：命中 `_VAGUE_DATE_RE`（`前几天`、`前阵子`、`最近`、`大概`、`左右`、`记不清`、`上周`、`之前` 等）→ 无论模型传入何种 `status`，一律强制标为 `status="ambiguous"` 进入 `collecting` 要求用户具体说明。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：在 `order_system_prompt` 与 `rag_selection_prompt` 中同步明确三层日期口径，禁止选规模型仅因“昨日/昨天签收、今天提出”反复选 `clarify`。
  - **已知限制**：不将“昨天/前天”自动换算为绝对公历日期，也不覆盖跨月跨年复杂自然语言时间算术。

### 2.5 P2-8：部分退货咨询与确认链路响应过慢（最长 35.92s）

- **问题现象与复现率**：
  - Codex R2 121 次可比计时中位数 5.16s、P95 17.55s，但复杂退货链路多次突破 20–35 秒：`E58-3-2` **35.92s**（`record_issue_memory → handle_return`）、`E50-2-2` **33.54s**（`record_issue_memory → handle_return`）、`E58-3-1` **23.77s**、`E66-1-2` **20.14s**，且 `flow-4` 的 `确认退货` 单步亦耗 **11.50s**。
- **实机日志根因**：
  1. 退货流程中模型频繁先多余调用 `query_order` 或 `record_issue_memory` 再调用 `handle_return`，白白多出一整轮主模型思考往返。
  2. `RagflowKnowledge._resolve_binding(quality=False)` 对退货任务串行调用 `list_datasets` 和 `list_chats`，白白叠加两次网络往返耗时。
  3. 用户发送 `确认退货 <order_id>` 时，代码把确认指令追加进 `original_statements` 且把每轮不同的 `message_id` 塞进送往 RAG 的 `reported_facts`，导致即便召回分块与业务事实 100% 相同，仍不得不重跑一次完整的 8–11.5 秒 DeepSeek Thinking 选规调用。
  4. 用户在 `awaiting_confirmation` 下仅询问进度（`turn_kind="progress"`）且内容未变时，仍触发全量 RAG 检索与选规。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/integrations/ragflow.py`、`src/orderagent/tools/return_tools.py`）：
    1. `_resolve_binding(quality=quality, concurrent=not retrieval_only)`：退货与退货规则咨询仍**100% 实时核验（不读写 `_binding_cache`）**，但通过 `concurrent=True` 并发请求 `list_datasets` 与 `list_chats`，将绑定核验往返耗时减半（`retrieval_only=True` 保持串行）。
    2. 在 `RagflowKnowledge` 中新增**有界内容寻址退货选规短缓存**（`selection_cache_ttl_seconds`：类默认 `0.0` 保持 `object.__new__` 单测夹具逐次执行契约；经 `Settings` 实例化时按 `min(max(binding_cache_ttl_seconds * 2.0, 30.0), 60.0)` 启用，默认 `30s → 60s`，配置 `RAGFLOW_BINDING_CACHE_TTL_SECONDS=0` 时同步关闭；容量上限 **64** 条 FIFO 淘汰；仅作用于 `is_return_task and not evidence_debug`；**仍每次执行实时绑定与实时 `retrieve()`**，键值为 `[system_prompt, human_payload, id(selector), budget, effort, thinking_mode]` 的 `sha256`，任一召回分块或事实变动自动失效，检索/选规异常立即清空缓存，命中时 `selection_metrics.cached=True` 且 `seconds=0.0`）。
    3. `return_tools.py` 不再把纯确认指令 `确认退货 <order_id>` 拼入 `original_statements`，并从送往 RAG 的 `reported_facts` 中剔除瞬态 `message_id`（保留白名单业务字段），使未变载荷的确认复核可直接复用内容寻址选规缓存。
    4. 新增**零 RAG 进度快路径**：当订单处于 `awaiting_confirmation`、载荷未变、`turn_kind="progress"` 且已有 `return_rule_source` 时，直接返回当前待确认申请摘要与确认指令，零 RAG/选规开销（实机冒烟 `E50` 进度查询降至 **819ms–1,626ms**）。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：明确纯退货申请、改因、补条件、查待确认进度或确认退货直接单独调用 `handle_return`，无需先额外调 `query_order` 或 `record_issue_memory`。
  - **已知限制**：首次检索、条件变更重核、外部 LLM/RAGFlow 服务端排队抖动及多窗口并发争用仍受上游 API 响应延迟影响（如实机冒烟首轮约 6.6–16.2s），退货选规仍保留 DeepSeek Thinking 以守住规则准确度。

---

## 3. 售前耳机佩戴形态与售后鼠标蓝牙补问修复详解（`fix/r2-presales-wear-and-mouse-clarify` · `5f09dea` → `d5cedbb` → `cf7d584`）

### 3.1 P1-5：耳机佩戴方式与目录分类冲突（Phiaton PS202NC 等入耳式误述为头戴式）

- **问题现象与复现率**：
  - `buy-1-chinese-1-1`（`#099`）与 `buy-2-chinese-2-1`（`#108`）询问 *“想买个耳机，必须支持主动降噪，预算一千块以内”*，**2/3 轮将 `HP-P-0153`（`Phiaton - PS 202 NC Hands-Free Headset - Black`）描述为“头戴式耳麦/头戴式耳机”**，同时 `buy-2` 还将 `HP-P-0152`（`Tumi T-Tech - Over-the-Ear Headphones`）误称为“压耳式耳机”；而 `audit-2-style`（`#212`）单独追问 *“Phiaton PS202NC 原始目录写的是入耳式还是头戴式？”* 时，客服因看不到 `source_categories` 而回复“目录未标注佩戴形态”。
- **实机日志根因**：
  1. `data/products.json` 中 `HP-P-0153` 的佩戴形态唯一记载于 `source_categories: ["...", "Earbud & In-Ear Headphones"]`。由于 `StoredProduct.source_categories` 声明为 `exclude=True`，`ProductQueryTool` 完全隐藏了叶类目，`RecommendedProductItem` 与 `known_specs_summary` 也未暴露结构化佩戴方式字段，主模型看到英文商品名 `"Hands-Free Headset"` 后即凭直觉猜测为“头戴式”。
  2. `product_recommender.py` 原 `_FEATURE_PATTERNS["on_ear"]` 误把 `"on-ear controls"`（耳罩操控键：`HP-P-0014`、`HP-P-0024`、`HP-P-0120`）标成 `on_ear`，同时漏匹配 `"On-the-Ear"`（`HP-P-0156`）。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/schemas/product_schema.py`、`src/orderagent/repositories/product_recommender.py`、`src/orderagent/tools/product_query_tool.py`）：
    1. 在 `product_schema.py` 新增单一来源函数 `resolve_headphone_form_factor(product)`，将耳机互斥归类为 `in_ear` / `earbud` / `on_ear` / `over_ear` / `None`：优先采信权威互斥叶类目（`Earbud & In-Ear Headphones`、`Over-Ear Headphones`、`On-Ear Headphones`，绝不采信组合父类 `Over-Ear & On-Ear Headphones`），无叶类目时按原文/商品名显式形态词判定，精准剔除 `"on-ear controls"` / `"over-ear hooks"` 误报并覆盖 `"On-the-Ear"`，同时保持 `StoredProduct.model_dump()` 向后兼容（`source_categories` 仍保持 `exclude=True`）。
    2. 全链路显式透出 `form_factor` 与中文防误判摘要 `form_factor_display`（如 `HP-P-0153` 为 `in_ear` / `"入耳式/耳塞式（以原目录 Earbud & In-Ear Headphones 为准，非头戴式）"`；无记载时为 `None` / `UNRECORDED_HEADPHONE_FORM_FACTOR_NOTICE`）：覆盖 `ProductQueryTool`（附逐字 `form_factor_evidence`）、`RecommendedProductItem`、耳机 `known_specs_summary`（首位插入 `佩戴方式：...`，耳机摘要上限 5 段）、耳机对比行 `ComparisonRow`（`佩戴方式（原目录依据）`），并将 `ProductRecommender._index_product` 统一收口到 `resolve_headphone_form_factor`。
    3. **全目录 200/200 款耳机确定性核验**：`in_ear=22`、`earbud=50`、`over_ear=68`、`on_ear=29`、`None(未记载)=31`，**0 处多形态冲突**，**0/200 款入耳/耳塞式耳机被误标为 `over_ear`/`头戴式`**。
  - **提示词与工具描述约束**（`src/orderagent/tools/product_query_tool.py`、`src/orderagent/tools/presales_tool.py`、`src/orderagent/prompts/order_prompt.yaml`）：明确要求模型严格以工具返回的 `form_factor`/`form_factor_display` 与目录原文为准，禁止将 `in_ear`/`earbud` 误说为头戴式，未标注时如实说明未记载。
  - **已知限制**：目录中 31 款原记录确未记载佩戴方式的耳机仍按真实边界回复“未记载”，不外部爬取补全；模型最终口语措辞是否严格复述仍属提示词约束。

### 3.2 P2-7：鼠标连接方式补问遗漏“蓝牙”（E53）

- **问题现象与复现率**：
  - `quality-2` `E53-2-1`（`#121`）与 `quality-3` `E53-3-1`（`#124`）输入 *“我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。”*，**2/3 轮仅反问“USB 有线连接还是 USB 接收器连接”**，遗漏了常见的蓝牙连接方式（仅 `quality-1` `E53-1-1` 包含蓝牙）。
- **实机日志根因**：
  1. RAG 选规模型受部分规则文档侧重 USB 排查的影响，直接输出了不含蓝牙的残缺连接方式问句，而 `support_tools.py` 的 `B16_RULE_CLARIFY` 与 `B09_NO_RULE_LOW_RISK_CLARIFY`（`_pick_selector_clarification`）原样透传给用户。
  2. `support_symptoms.py` 的 `pick_low_risk_clarification` 此前没有针对鼠标按键失灵（`左键失灵`）的本地槽位回退。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/support_symptoms.py`、`src/orderagent/tools/support_tools.py`、`src/orderagent/repositories/product_recommender.py`）：
    1. 新增 `build_connection_clarification_question(category, known_text)` 与 `normalize_connection_clarification(question, category=..., known_text=..., force_connection_slot=...)`，在 `B16_RULE_CLARIFY`（同步归一化 `message` 与 `missing_information`）和 `B09_NO_RULE_LOW_RISK_CLARIFY`（`_pick_selector_clarification`）双入口强制兜底：凡涉及鼠标/键盘/耳机连接方式追问且遗漏蓝牙（且用户未已说明连接方式或显式排除蓝牙）时，规范化为 *“这款鼠标目前是通过有线、2.4G/USB 接收器还是蓝牙连接的？”*（已知无线但未分协议时问 *“蓝牙还是 USB 接收器”*）。
    2. 严格守卫不误改写：已含蓝牙的问句（`E53-1-1`）、排查步骤追问（`_CLARIFY_STEP_QUESTION_RE`）、用户明确排除蓝牙（`_USER_EXCLUDED_BLUETOOTH_RE`），以及经独立审查 `#60` 收紧（`d5cedbb`）的 `_CLARIFY_OTHER_DIMENSION_RE`（含 `系统`/`操作系统`/`型号`/`品牌`/`单侧`/`双侧` 等其他维度且未列举局部连接模式、非强制连接槽位的多维缺项，如 `"连接方式和设备系统"`）均原样保留。
    3. 在 `pick_low_risk_clarification` 内增加鼠标按键失灵（`_MOUSE_BUTTON_UNRESPONSIVE_RE`）的 `("connection", "system")` 槽位回退（不改动既有 16 个 `SYMPTOM_PATTERNS`/`KNOWN_SYMPTOMS` 聚类边界）；同步将售前鼠标导购澄清句（`product_recommender.py`）明确为 *“有线、2.4G无线还是蓝牙”*。
  - **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`）：在 `rag_selection_prompt` 明确追问连接方式且未排除蓝牙时须同时涵盖有线、USB/2.4G 接收器与蓝牙。
  - **已知限制**：仅覆盖鼠标/键盘/耳机三类已支持品类；若用户用极其隐晦的口语表达已排除蓝牙，仍以保守补问为准。

---

## 4. 移动端刷新鉴权竞态与仓库卫生修复详解（`fix/r2-mobile-refresh-auth-race` · `4dc5cda` → `7d8b83c`）

### 4.1 P1-6：移动端页面刷新后立即点击悬浮客服，已有头像却弹登录框

- **问题现象与复现率**：
  - 窄屏 390×844 下 `older-1-fast1`（`#091`）、`older-1-fast2`（`#092`）、`older-1-fast3`（`#093`）**3/3 稳定复现**：已登录用户刷新页面后立刻点击右下角悬浮客服按钮 `#float-service`，页面顶部虽已出现账号头像（`账号头像 true`），却弹出登录框（`登录弹窗 true`），且聊天抽屉仍被隐藏（`聊天框 aria-hidden true`）；此外 `history-1` 加载更早消息时亦曾短暂受登录弹窗阻挡。
- **实机日志根因**：
  1. `src/orderagent/static/chat.js` 在首屏加载时将 `authenticated` 初始化为 `false`，并以“即发即忘”方式异步调用 `connect()`（`GET /api/session`），未保存任何在途 Hydration Promise。
  2. 用户在 `/api/session` 返回前的毫秒窗口内点击 `#float-service`（或 `#hero-service` 等客服入口），`openChat()` 同步读取到 `authenticated === false`，立即打开 `#login-panel` 并写入 `pendingChat`。
  3. 数十毫秒后 `/api/session` 成功返回 `authenticated: true`，`renderAuth()` 渲染了用户头像，却**既未关闭已弹出的 `#login-panel`，也未自动兑现 `pendingChat` 打开聊天抽屉**。
- **代码修复与边界分层**：
  - **代码强制**（`src/orderagent/static/chat.js`）：
    1. 引入显式会话水合状态机：`sessionHydrated`、`sessionReadyPromise`、`connectSeq`（过期响应防乱序守卫）及 `ensureSessionHydrated()`。
    2. `openChat()` 在首屏水合未完成或存在未决 `sessionReadyPromise` 时，通过 `openChatHydrationPromise` 与 `pendingOpenChatIntent` 合并并发/快速双击，**先等待 `ensureSessionHydrated()` 完成**再由 `proceedOpenChat()` 决策：若已认证则直接打开 `#chat-drawer`（0 次误弹登录框，且不误报“上一条消息还在处理”）；若确实未登录则弹出 `#login-panel` 一次；若首屏 `/api/session` 因断网失败（`!hydrated`），打开抽屉展示中文重连提示而非误弹登录框。
    3. `#login-trigger` 同样先等待水合（`loginTriggerWaitPromise`）再决定是否弹出登录框。
    4. **纵深兜底**：`renderAuth()` 在 `authenticated` 变为 `true` 时自动关闭 `#login-panel` 并取消 `loginFocusTimer`；`openLogin()` 在 `authenticated === true` 时直接空操作返回；`connect()` 在水合完成且非手动登录表单路径（`fulfillPendingChat: false` 防重复触发）下自动兑现 `pendingChat`。
    5. 全文件严格保持 CSP（`style-src 'self'`）合规、零 `innerHTML` / `outerHTML` / `insertAdjacentHTML`。
  - **已知限制**：首屏水合期间点击客服按钮会存在等同于单次 `GET /api/session` RTT 的短暂等待；浏览器禁用 Cookie 或服务端会话已过期/重启清空内存会话时，仍按 `WEB-03` 契约弹出登录框。

### 4.2 `.gitignore` 仓库卫生

- 在 `.gitignore` 中于 `!/docs/BROWSER_QA_FIXES_REPORT.md` 紧下方新增 `!/docs/CODEX_R2_QA_FIXES_REPORT.md`，使本报告被 Git 正式跟踪入库，同时继续保持 `docs/rules.md`、日期更新日志及其他 `/docs/*` 内部治理文档仅本地维护。

---

## 5. 完整回归与真实冒烟验证结果

### 5.1 本次实际执行（`codex/structure-v1` 合入 `7d8b83c` 后全量验收）

1. **各分支合入前独立验证与审查闭环**：
   - `fix/r2-mobile-refresh-auth-race`（`4dc5cda`）：`node --check src/orderagent/static/chat.js` exit 0；`ruff` 0 错；`test_codex_r2_mobile_auth.py`（4 项含 Node `vm` 竞态仿真）+ `test_frontend_ux_fixes.py` + `test_web.py` 共 **43 passed**（50.72s），独立审查一次通过。
   - `fix/r2-presales-wear-and-mouse-clarify`（`5f09dea` → `#60` 审查修复 `d5cedbb`）：初版 519 passed，独立审查在全量回归中捕获 `test_session_policy.py::test_quality_missing_conditions_clarifies_and_supplement_does_not_count` 回归（多维缺项 `"连接方式和设备系统"` 被重写丢字段）；`d5cedbb` 增加 `_CLARIFY_OTHER_DIMENSION_RE` 守卫后复测 `ruff` 0 错、`test_session_policy.py + test_codex_r2_presales_and_clarify.py + test_support_tools.py` **82 passed**（33.62s）。
   - `fix/r2-return-flow-dates-and-quotes`（`f5c751b` → `#60` 审查修复 `1ef126a`）：初版 499 passed，独立审查实机冒烟在 `E66` 首句捕获同句多条 `condition` 事实误判“两次描述不同”冲突；`1ef126a` 增加定制条款转 `exception` 与同句互补事实合并后复测 `ruff` 0 错、`test_codex_r2_return_fixes.py`（51 项）+ `test_return_tools.py` + `test_p1_safety_and_rag_fixes.py` **216 passed**（57.80s）。

2. **三代码分支 `--no-ff` 合入 `codex/structure-v1`（`7d8b83c`）后的全量静态与自动化验收**：
   - `uv run ruff check src tests` → **`All checks passed!`（0 错误）**
   - `node --check src/orderagent/static/chat.js` → **`exit 0`**
   - `uv run pytest -q` → **`1231 passed, 18 warnings in 275.31s`**（较 R1 基线 `1164 passed` 净增 **+67** 项口语化中文与前端运行时回归测试：退货 51 + 售前/补问 12 + 移动鉴权 4；0 失败，0 跳过）。

3. **隔离临时库真实 FastAPI 实景冒烟（临时 SQLite/日志目录，零写入 `./runtime/` 与 `.env`，真实 DeepSeek + 真实 RAGFlow，`mock_return_scenario=eligible`，执行 2 轮）：8/8 修复项全部通过**：

| 验证项 | 实测对话 / 接口场景 | 实测关键状态与输出 | 实测耗时（Run 2 / Run 1） | 结论 |
| :---: | --- | --- | --- | :---: |
| **P0-1 / P0-2** | `E38`/`E50` T1：`DEMO-HP-O-0004` + `2026年10月20日签收` + `配件齐全，无外观磨损` + `佩戴不舒服` | `return_stage="awaiting_confirmation"`、`return_error_code=""`，0 `UNSUPPORTED_USER_FACT` | `10,067 ms` | **PASS** |
| **P0-1** | `E38`/`E50` T2：“刚才的原因说得不准确，这次申请请按左耳无声处理，先核对不要执行。” | `return_stage="awaiting_confirmation"`、`return_reason_update_pending=False`，原因更新为 `左耳无声`，无澄清死循环 | `8,337 ms` | **PASS** |
| **P2-8** | `E50` T3 进度查询：“那现在我的退货核对进度怎么样了？” | `return_stage="awaiting_confirmation"`，**0 次 RAG 调用**直接返回当前待确认摘要 | `1,626 ms` / `819 ms` | **PASS** |
| **P0-1 / P2-8** | `E38` T4 确认：“确认退货 DEMO-HP-O-0004” | `return_stage="link_ready"`、`return_error_code=""`，签发 `【模拟退货】...` 入口（对比修复前 11.5–35.9s） | `5,921 ms` | **PASS** |
| **P1-3** | `E66` T1 键盘退货 + `配件齐全无磨损，未激活未维修，非定制...` | `return_stage="awaiting_confirmation"`、`return_error_code=""`，0 处“两次描述不同”假冲突 | `15,856 ms` / `11,298 ms` | **PASS** |
| **P1-3** | `E66` T2 改因：“这次退货原因从手感不喜欢改成空格键不响应...” | `return_stage="awaiting_confirmation"`、`return_error_code=""`（0 次 `RAG_NO_APPLICABLE_RULE` 误转人工），原因=`空格键不响应` | `9,469 ms` / `6,651 ms` | **PASS** |
| **P1-4** | 日期一致性三连测：`昨天签收今天提出` / `昨日签收今天提出` / `前几天签收的` | 明确单日相对日期 2/2 稳定进入 `awaiting_confirmation`；模糊时间稳定进入 `collecting` 追问具体签收日期 | `16,204 ms` / `12,419 ms` / `3,292 ms` | **PASS** |
| **P1-5** | `HP-P-0153`（Phiaton PS202NC）佩戴方式查询 | 准确返回 `入耳式/耳塞式（不是头戴式），原目录归类为 Earbud & In-Ear Headphones`，0 误标头戴式 | `2,624 ms` / `1,842 ms` | **PASS** |
| **P1-6** | `/static/chat.js` 与 `/api/session` → `/api/login` → `/api/session` | `chat.js` 200 OK 含 `ensureSessionHydrated`/`sessionReadyPromise`/`openChatHydrationPromise`/`connectSeq`；会话水合与登录态流转正常（竞态由 Node `vm` 单测覆盖） | 即时 | **PASS** |
| **P2-7** | `E53` 鼠标左键失灵补问 | `support_phase="awaiting_information"`，返回 `“鼠标是USB有线或USB接收器连接，还是蓝牙连接？”`（明确含蓝牙） | `5,202 ms` / `5,161 ms` | **PASS** |

### 5.2 先前已执行

- R1 修复合入基线（`codex/structure-v1` `3c3fa2e`）：`uv run ruff check src tests` 0 错、`uv run pytest -q` **1,164 passed**、7/7 FastAPI 冒烟通过；
- Codex R2 真实 Chrome 复测（`E:\Codex_TestLog\2026-12-24+OrderAgent浏览器复测-3c3fa2e.md`）：247 条操作记录、175 次 HTTP 200（0 次 502），定位本报告全部 8 项问题。

### 5.3 尚未执行

- 本轮代码合入 `7d8b83c` 后，**尚未**通过 Playwright 驱动真实可见 Chrome 重新完整重放 247 条三库并发 UI 剧本（上述 8/8 冒烟为隔离临时 SQLite 的 FastAPI + 真实 DeepSeek + 真实 RAGFlow 端到端接口实测，移动端刷新竞态以 Node `vm` DOM/Promise 时序仿真验证）；
- 未在本轮重跑 `agentStress` 大规模多用户并发压测或实体真机手机浏览器验证。

---

## 6. 尚存限制与后续建议

1. **规则/模型混合边界**：
   - 退货选规缓存仅在 `RAGFLOW_BINDING_CACHE_TTL_SECONDS > 0`、`is_return_task` 且未开启 `RAGFLOW_EVIDENCE_DEBUG` 时生效，仍保留每次实时绑定与实时 `retrieve()`，不会跳过远端知识变化检测；若上游云端模型推理或网络波动，单轮首次退货核对仍可能需 6–16 秒。
   - 原文引用校验的域锚词与双向极性检查、三层日期分类、连接方式蓝牙兜底与耳机形态解析均为确定性规则，追求高可解释与防幻觉底线；极端复杂反讽、跨句指代或目录未记载的 31 款耳机佩戴形态仍保持保守处理或如实说明未知。
2. **演示与模拟边界不变**：
   - 商品目录仍为 2016 年本地历史快照（无实时现价/库存/下单），订单、退货入口与人工交接仍为本地模拟能力；退货仍按整单幂等，不支持部分商品真实退款。
3. **后续建议**：
   - 在具备本机可见 Chrome 时，建议针对 `E38`、`E50`（含空库）、`E58`、`E66`（含明确日期对照）、`chinese-1/2`（`HP-P-0153`）、`E53` 与 390×844 `older-1-fast1/2/3` 执行一次 Codex R3 浏览器回归验证，确认 8/8 实机零复现。
