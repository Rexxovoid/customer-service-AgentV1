# OrderAgent Codex R5 实机 Chrome 复测缺陷修复报告

> 更新日期：2026-12-25（Asia/Shanghai）· 基线分支：`codex/structure-v1`（复测基线 `f758dc8` → 代码合入 `7f5734d`，`main` 基线 `bd91792` 未改动）
> 复测证据源：`E:\Codex_TestLog\2026-12-24+OrderAgent第五轮浏览器复测-f758dc8.md`（2026-12-24 22:31:10—22:39:47 上海时间，真实可见 Chrome `159.0.8154.113`，Playwright 驱动，20 个独立本地库，511 条操作与对话、389 次聊天请求全部 HTTP 200、460 张截图，新增 150 条口语场景消息；基线自动化 `1356 passed, 18 warnings in 514.72s`）。
> **重要边界声明**：商城商品目录仍为本地 `data/products.json`（379 条 **2016 年历史记录**），订单、退货申请入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退货提交/审批或真人工作台接入。

---

## 1. 修复总览、R4→R5 复测对照与 Git 分支演进

第四轮 2 条代码分支（`73c0adb`，文档合入 `f758dc8`）落地后，第五轮 20 库 511 条真实 Chrome 复测（新增 150 条省略主语、语气词、改口、否定、补症状与纠正客服等口语场景）确认：登录框焦点回跳、鼠标未问连接方式直接给 USB 步骤、退货选规解析失败直接中断转人工**均未复现**。本轮共定位并闭环 **5 项复测问题 + 1 项 `fast_selector` 解析降级频次/时延优化**（另经实景冒烟拦截并加固 2 项多轮退货边界）：

| 编号 | 级别 | 问题 | R5 实机复现与证据 | 本轮处置 |
| :---: | :---: | --- | --- | --- |
| **R5-1** | P1 | 省略“想买/推荐”的口语预算与使用场景被误判为售后故障 | `train-14..16 / commute`、`clarify-11..13 / first` **6/6** 误调 `record_issue_memory → query_quality_support` 追问品牌型号（原句：“我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。”） | `fix/r5-intent-routing-and-return-guard`（`6ae3690` → `b979864`，合入 `bb54c04`）：纯售前预算/场景意图代码强制守卫 + 活动质量澄清作用域隔离 + 提示词加固 |
| **R5-2** | P1 | 通勤/被动隔音否定短语注入未指定“便携/入耳式”限制，且无 ANC 依据的 `Marley Zion` 混入商品卡片 | `casual-11..13 / shopping1` 3/3 误报“无严格匹配”并引入便携/入耳式限制，其中 `casual-12/13` 正文已注明 `Marley Zion` 无主动降噪依据但卡片仍列出该款；去地铁背景保留“光靠耳塞堵住声音的不算”的 `train-14..16 / plain` 3/3 仅剩 2 款入耳式（对照“千元内的主动降噪耳机”返回 **4** 款） | `fix/r5-presales-constraints-and-cards`（`d5e5ed4`，合入 `c88133c`）：移除“通勤”→`portable`硬特征、佩戴提取前遮蔽被动隔音否定短语、放宽路径硬排除无 ANC 候选、加固 `shop.py` 卡片 ANC 安全网与正文排除对齐 |
| **R5-3** | P2 | 明确退货申请结尾带“请先核对不要执行”被误判为纯规则咨询 | `returns-1 / E66-1-1..3`（1/8）：首句明确“我明确申请退货……请先核对不要执行”，连同后续两句均停在 `guided`（“退货规则说明（未申请退货）”） | `fix/r5-intent-routing-and-return-guard`（`6ae3690` → `b979864`，合入 `bb54c04`）：代码分离“申请意愿”与“暂缓最终执行”，强纠误传 `policy_question` 并严保反向纯咨询/条件式问句 |
| **R5-4** | P2 | 待确认退货期间补充故障但保留原原因时偶发切入质量排查（及实景冒烟捕获 2 项多轮退货边界） | `talk-15 / M3`（1/18）：已处 `awaiting_confirmation`，用户说“还有个事，左键按了没反应。这只是补一句，还是按握着不舒服退。”被转调 `query_quality_support`（`active_support_topic="quality"`）追问鼠标连接方式；首轮实景冒烟另捕获 `talk#3 t4` 口语改因改写拒收与 `E50#2 t3` 纯查原因误切 `collecting` | `fix/r5-intent-routing-and-return-guard`（`6ae3690` → `93814a9`，合入 `bb54c04` → `7f5734d`）：活动退货补充症状流向守卫（保留安全风险与显式排查请求）+ 口语改因逐字落地与纯查当前原因防误切 |
| **R5-5** | P2 | `fast_selector` `parser_error` 触发备用选规频次偏高（21/169 = 12.4%），拉高退货 P95 时延 | R5 退货主测 P95 `8.27s → 12.60s`；169 条退货请求中 21 次 `selection_fallback`（`parser_error`）中位数 `11.24s`（其余 148 条 `4.80s`）；只读实测复现 2/15 定位真凶为 DeepSeek 非思考 `json_mode` 输出顶层 `"quality": null` | `fix/r5-rag-fastpath-and-bluetooth-audit`（`887c829`，合入 `41b5f97`）+ `order_prompt.yaml` 同步（`6ae3690`）：安全剥离/提升 `"quality"` 空容器与常见轻微格式毛刺，提示词禁输顶层 `"quality"` 键，保留 `extra="forbid"` 与单次降级安全网 |
| **R5-6** | P2 / 核验 | 蓝牙鼠标左键失灵 12/12 触发 `RAG_NO_APPLICABLE_RULE` 转模拟人工 | `mouse-11..16`（先问再答 6 组 + 首句明说 6 组）共 12 组全部转模拟人工；只读核验远端 `评测基础知识库`（20 份文档 / 2,669 分块）证实：通用蓝牙鼠标左键失灵确为 **0 分块知识缺口**（仅有 3 块蓝牙配对/断连、USB 左键显式排除蓝牙、罗技专用左键），符合 `SUP-06` | `fix/r5-rag-fastpath-and-bluetooth-audit`（`887c829`，合入 `41b5f97`）：严禁编造步骤，保持安全转人工，新增 `has_positive_bluetooth_connection()`、透明告知蓝牙知识暂未覆盖（不套用 USB 步骤）及白名单 `BLUETOOTH_MOUSE_KB_GAP` 诊断 + `.gitignore` 放行本报告 |

### 1.1 R4 修复项在 R5 的回归结果（均通过）

| R4 修复主题 | R5 实测结果 |
| --- | --- |
| 快速登录焦点回跳 | 桌面与 390px 窄屏各 10 次立即填 + 5 次延时 150ms 对照（共 **20/20** 快速 + **10/10** 延时）全通过；聚焦密码框 110ms 后键入 `TEST`，账号恒为 `demo`、密码长度 4 |
| 登录态水合恢复 | 正常与延迟会话请求 900ms 各 5 次（**10/10**）均无误弹登录框；退出后访客仍需登录 |
| 鼠标左键未说明连接方式先补问 | 原题 **13/13**、口语补问 **12/12** 均先问有线、接收器或蓝牙；有线/接收器各 6 组均给对应步骤 |
| 多轮退货 `RAG_SELECTION_ERROR` 防中断 | 21 次首次选规解析异常均由 R4 备用选规恢复（20 次进入待确认、1 次继续收集），0 次因解析失败中断转人工（R4 曾中断 6 组） |

### 1.2 Git 分支图谱

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>f758dc8 (R4 归档 / R5 复测基线)"]
    B1["fix/r5-presales-constraints-and-cards<br/>d5e5ed4 (售前约束净化 + Marley Zion 卡片防护)"]
    B2["fix/r5-intent-routing-and-return-guard<br/>6ae3690 → b979864 (Gate 1C) → 93814a9 (冒烟加固)"]
    B3["fix/r5-rag-fastpath-and-bluetooth-audit<br/>887c829 (fast_selector 恢复 + 蓝牙缺口交接 + .gitignore)"]
    M["codex/structure-v1<br/>c88133c → bb54c04 → 41b5f97 → 7f5734d<br/>ruff 0错 / 1470 passed (+114) / 双模式实景冒烟全绿"]
    B4["docs/codex-r5-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    BASE --> B3 --> M
    M --> B4
```

> 代码变动总计（`f758dc8..7f5734d`）：**14 个文件、+3,343 / -102 行**（新增 3 个口语化测试文件共 **+114** 项测试：`test_codex_r5_presales_constraints.py` 32 项 + `test_codex_r5_rag_and_bluetooth.py` 30 项 + `test_codex_r5_routing_and_returns.py` 52 项），零新增外部依赖，零修改既有测试断言，未改动 `runtime/`、`.env`、远端 RAGFlow 知识库与 `main` 分支（`bd91792`）。

---

## 2. 售前约束幻觉与 `Marley Zion` 卡片泄露修复详解（`fix/r5-presales-constraints-and-cards` · `d5e5ed4` → `c88133c`）

### 2.1 现象与证据

- 本地目录 `data/products.json` 中满足 `≤ ¥1,000`（按固定参考汇率 7.2 折合 `≤ $138.89`）且有明确原文主动降噪证据的耳机共 **4 款**：`HP-P-0153` Phiaton `PS202NC`（`$89.00 ≈ ¥641`，`in_ear`）、`HP-P-0152` Tumi T-Tech `00060`（`$124.99 ≈ ¥900`，`over_ear` + `carrying case`）、`HP-P-0111` Spracht `ANC-3010`（`$79.99 ≈ ¥576`，`in_ear`）、`HP-P-0069` Samson `SARTEX`（`$99.99 ≈ ¥720`，`over_ear` + `zippered carrying case`）。
- 实测中：“千元内的主动降噪耳机，推荐几款呗”稳定返回 **4 款**；但口语通勤原句（`casual-11..13 / shopping1`，请求 `d66ece86ad0c409980c91193ca74afc3`、`2790ced77dfd44caae161b595402dcf4`、`fcc6f5bf08644398965178ea998a397e`）3/3 返回 `no_match_relaxed` 并附带未要求的“便携/入耳式”限制，`casual-12/13` 正文已明确说明 `HP-P-0103` Marley Zion `EM-FE023-MI` 无主动降噪依据，卡片却仍展示该款；去掉地铁背景仅留“光靠耳塞堵住声音的不算”（`train-14..16 / plain`，如 `ce37268a4df94e388d18d95b4aca6a02`）3/3 仅剩 2 款入耳式；`clarify-11..13` 纠正/直说后也在 2 款与 4 款之间波动。

### 2.2 根因

1. `product_recommender.py` `FEATURE_QUERY_ALIASES["portable"]` 包含 `"通勤"`，导致每次出现“通勤”都注入硬特征 `portable`，过滤掉无便携盒记载的 `PS202NC` 与 `ANC-3010`。
2. `_RE_EXCLUDE_PASSIVE_NC` 未覆盖口语“光靠耳塞堵住声音的不算”，导致其中的“耳塞”穿透到 `FEATURE_QUERY_ALIASES["in_ear"]` 注入硬特征 `in_ear`；叠加 `portable` 后与 4 款真 ANC 交集为 0，触发 `no_match_relaxed` 并把仅具 `in_ear + portable` 的无 ANC 款 `HP-P-0103` Marley Zion 拉入候选。
3. `web_routes/shop.py` `_filter_card_for_user_anc_constraint()` 跳过 `no_match_relaxed` 且在 `applied_features` 已含 ANC 时放行；`_is_mention_excluded()` 在放宽动作下跳过部分排除模式，且在 `casual-12` 因空行 `\n\n` 提前截断后文，未命中“不建议优先考虑”“无主动降噪依据”“按你的要求这不合适，列出来仅作对比”等表述。

### 2.3 修复方案与边界分层

- **代码强制**（`src/orderagent/repositories/product_recommender.py`、`src/orderagent/tools/presales_tool.py`、`src/orderagent/web_routes/shop.py`）：
  1. 将 `"通勤"` 移出 `portable` 硬特征（新增 `"轻巧"` 承接显式便携需求）；引入 `_SOFT_SCENE_CONTEXT_RE` 与 `presales_tool._normalize_presales_query()`，使 `通勤`/`地铁`/`坐地铁用` 等纯场景词既不构成硬过滤也不写入 `unverified_requirements`。
  2. 扩展 `_RE_EXCLUDE_PASSIVE_NC`（覆盖“光靠耳塞堵住声音的不算”“不是靠耳塞堵”“被动隔音不算”等），并在佩戴形态提取前先遮蔽被动隔音否定短语，杜绝其中“耳塞”误触发 `in_ear`。
  3. 新增 `_RE_MANDATORY_ACTIVE_NC`、`query_excludes_non_anc()` 与 `exclude_non_anc` 硬约束：在 `_violates_hard_exclusions()`（含严格推荐与 `no_match_relaxed` 放宽双路径）硬性排除无主动降噪依据的商品（中性未强制要求 ANC 的查询保留原放宽逻辑）。
  4. 扩展口语预算解析（`千元内`/`百元内`/`别超一千`/`一千块打住`），为裸“入耳式/头戴式/主动降噪”推断 `category="headphones"`，并对照 `query_text` 清洗模型在 `use_cases` 中由通勤场景、被动隔音否定句或“别的都无所谓”臆造的 `portable`/`in_ear`/`over_ear`/`on_ear`（用户显式要求“入耳式主动降噪”或“轻巧便携”的正向对照仍严格过滤）。
  5. `web_routes/shop.py`：在 `_filter_card_for_user_anc_constraint()` 中接入 `user_excludes_non_anc` 与耳机专属 `candidate_relaxed_gaps` 守卫（覆盖 `no_match_relaxed`，不影响并行鼠标/键盘卡片）；加固 `_RE_POST_EXCLUSION_STRONG`（覆盖“无主动降噪依据/缺少主动降噪依据/未明确标注主动降噪/无明确主动降噪/非主动降噪/不建议优先考虑/按你的要求这不合适/列出来仅作对比”等），并支持单条目跨空行细节延续判定。
- **提示词约束**（`presales_tool.py` 工具描述 + `order_prompt.yaml`）：明确禁止将“通勤/地铁”映射为“便携/轻巧”或将“光靠耳塞堵住声音的不算”映射为“入耳式”，对开放多款/“别的都无所谓”推荐建议传 `limit=5`。
- **已知限制**：仍属确定性词典与正则规则，受限于 2016 年本地 379 款目录与已覆盖措辞，不能替代开放域语义推理或实时现价/库存查询。

---

## 3. 意图分流与退货流向守卫修复详解（`fix/r5-intent-routing-and-return-guard` · `6ae3690` → `b979864` → `93814a9` → `7f5734d`）

### 3.1 问题现象与根因

1. **省略“想买/推荐”误走售后排查（6/6）**：`train-14..16 / commute`（如 `05f7b6276786404e84134e44f508005a`，1.74s）与 `clarify-11..13 / first`（如 `baed2f6dbb51404b800db2bbcc3ee4ce`，1.68s）输入“我坐地铁用，耳机别超一千，主动降噪是必须的，别的都无所谓。”。`tool_policy._is_presales_shopping_intent()` 未命中无“想买/推荐/元/块”的“别超一千”句式，而 `support_symptoms.match_single_category_quality()` 因 `SYMPTOM_PATTERNS` 将裸“降噪”直接映射为故障“降噪异常或通透失效”，触发确定性快路由 `record_issue_memory → query_quality_support` 并由低风险补问追问已有耳机品牌型号。
2. **明确退货带“请先核对不要执行”误降级为规则咨询（1/8）**：`returns-1 / E66-1-1..3`（`39bce9b6787a44c1bbc7d26a4f01d48d` 等 3 轮）首句“我明确申请退货……请先核对不要执行”触发主模型传入 `handle_return(turn_kind="policy_question", is_return_request=False)`，`return_tools.py` 未二次核验用户原文即按纯咨询返回 `guided`（`return_has_request=False`），导致第 2、3 轮均提示“尚未收到明确退货申请”。
3. **待确认退货期间补充症状偶发切入质量排查（1/18）**：`talk-15 / M3`（`6bc4f56f7d4240389b8bddcd26d9e84b`）处于 `return_stage="awaiting_confirmation"`，用户说“还有个事，左键按了没反应。这只是补一句，还是按握着不舒服退。”，主模型误调 `record_issue_memory → query_quality_support`，导致 `active_support_topic` 切为 `"quality"` 并追问连接方式。
4. **审查与实景冒烟拦截的 4 项细粒度边界**：
   - **Gate 1C 独立审查拦截（`#132` → `b979864`）**：① 活动质量澄清答复（如“办公用的无线鼠标，Win11”“200块左右的无线鼠标，Win11”）若不按会话状态限定作用域，可能被纯售前守卫误拦；② 条件式/售后时效与运费规则问句（如“想退货的话运费怎么算？”“申请退货后多久能退款？”“我不太想退货，就是问问政策”）须严格保留为 `policy_question` / `guided`。
   - **首轮实景冒烟拦截（`#136` → `93814a9`）**：① `R5_TALK_MOUSE_RETURN#3 t4`（“我想了下，还是按左键没反应退吧，你改下，先别提交。”）中模型改写原因为上轮“左键按了没反应”导致 `unsupported_reason_update`；② `R5_E50_REGRESSION#2 t3` 纯追问当前退货原因时模型保守传 `reason_update="uncertain"`，将 `awaiting_confirmation` 误切回 `collecting`。

### 3.2 修复方案与边界分层

- **代码强制（`src/orderagent/middleware/tool_policy.py`）**：
  1. 扩展 `_is_presales_shopping_intent(text, state)` 并新增 `_is_pure_presales_shopping_query(text, state)`：对“品类 + 预算上限（`别超一千`/`一千块打住` 等）/ 特性偏好 / 使用场景且零故障、零售后、零已有设备及零安全风险词”的纯售前问句，跳过确定性质量快路由、在 `wrap_model_call` 隐藏 `query_quality_support`/`record_issue_memory`，并在 `wrap_tool_call` 以 `PRESALES_ROUTE_REQUIRED` 拦截误调 `query_quality_support`。
  2. 新增 `_is_active_quality_session(state)` 与 `_PRESALES_ACTIVE_QUALITY_OVERRIDE_RE`：在活动质量澄清/追问期间，仅当用户显式表达买/推荐/选或“还没买/没买过/还没入手”等明确纠正时才切换售前，确保“办公用的无线鼠标，Win11”等澄清补答正常留在质量排查。
  3. 新增 `_is_active_return_supplement_turn(state, text)`：当 `return_stage in {"collecting", "awaiting_confirmation"}` 且用户继续退货或仅补充症状并保留原因（“还是按...退”“这只是补一句”“顺嘴说下”“退的理由先别改”“原因先不变”“不是在改申请原因”等），且不含安全风险词（`has_safety_risk_term`）亦未显式请求排查（“排查/怎么修/能修好吗”）时，跳过确定性质量路由、在 `wrap_model_call` 隐藏质量/记忆写工具并在 `wrap_tool_call` 以 `ACTIVE_RETURN_FLOW_GUARD` 拦截误调 `query_quality_support` 引导回 `handle_return`；真实物理/用电安全风险与“退货前能先帮我排查一下吗？”完全放行。
- **代码强制（`src/orderagent/tools/return_tools.py`）**：
  1. 新增 `_is_explicit_return_application(text)`、`_POLICY_ONLY_NO_APPLY_RE`、`_EXPLICIT_RETURN_APPLY_RE` 负向前瞻及无单问句守卫：将明确申请意图与“请先核对不要执行/先别提交/不要创建入口”分离，对误传的 `turn_kind="policy_question"` 或未建单前 `is_return_request=False` 强制纠正为 `request` + `is_return_request=True`（经 `repository.find_owned` 单本人订单校验与本轮逐字原因兜底），照常进入 `awaiting_confirmation` 且绝不直接生成入口；反向纯咨询（“先只问……不申请”“还没想好退不退，就想问问”“想退货的话运费怎么算？”“申请退货后多久能退款？”等）全部保持 `policy_question` / `guided`。
  2. 加固 `_REASON_REPLACE_HARD_BLOCK_RE`（新增“这只是补一句/顺嘴说一下/顺便补一句/不过还按/原因先不变/理由先不动”）、扩展 `_EXPLICIT_REASON_REPLACE_RE` 覆盖口语“还是按 `<X>` 退吧 / 你改下”（阻断疑问式“按什么原因处理”），并新增 `_extract_explicit_replace_reason()` 将轻微改写的改因目标严格逐字落库到本轮 `latest_user`（`grounded_replace_reason_to_utterance`）。
  3. 新增 `_PURE_CURRENT_REASON_INQUIRY_RE`：在 `awaiting_confirmation`、无待确认更新、`effective_reason_update="uncertain"`、`reported_facts` 为空、无改因措辞且为 `progress` 或纯追问当前原因时，强制保持 `keep` 并按 `progress` 返回当前原因（`kept_reason_on_progress_inquiry`），保留真正含糊新症状的 `uncertain` 澄清路径。
- **提示词与 Schema 约束**（`src/orderagent/prompts/order_prompt.yaml`、`src/orderagent/schemas/return_schema.py`、`return_tools.py` 文档字符串）：同步强化无显式“想买/推荐”售前路由、禁用未指定 `wear_style`/`portable`、活动退货补症状留守 `handle_return`、区分明确申请与“请先核对不要执行”，并在 `rag_selection_prompt` 明确禁止输出顶层 `"quality"` 键或外层包裹对象（同时保留 R3/R4 既有提示词断言子串）。
- **已知限制**：自然语言意图与边界守卫为确定性正则 + 提示词双层协同，不宣称覆盖任意复杂隐喻或反讽表达。

---

## 4. `fast_selector` 解析降级优化与蓝牙鼠标知识缺口核验（`fix/r5-rag-fastpath-and-bluetooth-audit` · `887c829` → `41b5f97`）

### 4.1 `fast_selector` `parser_error` 降级频次优化

- **现象与真凶定位**：R5 复测 169 条退货请求中 21 次（**12.4%**）触发 `selection_fallback`（`parser_error`），降级子集中位数 `11.24s`（其余 148 条 `4.80s`），拉高主测退货 P95（`8.27s → 12.60s`）。只读实测脚本直接调用 DeepSeek 非思考 `json_mode` + 真实 RAGFlow 退货分块，复现 **2/15（13.3%）** 原始失败 JSON，精准定位根因：
  - `order_prompt.yaml` 原文提到 `quality可选字段last_advice_feedback...`，诱发 DeepSeek 非思考 `json_mode` 偶发输出顶层额外键 `"quality": null`，触发 `RuleSelection` 的 `extra="forbid"` 拒绝并回退至思考模式（单次多耗 ~6—10s）。
- **代码强制（`src/orderagent/integrations/ragflow.py`）**：
  - 加固 `_try_recover_raw_selection()`：安全剥离顶层 `"quality"` / `"quality_fields"` / `"quality_optional"` 空值容器（`None`/`False`/`[]`/`{}`/空语义字符串），或在容器仅含严格白名单 4 个质量可选字段时将其无覆盖提升至顶层（嵌套未知键或非空标量仍由 `extra="forbid"` 拒绝）；同时支持解包单键外层包裹对象（`result`/`selection`/`rule_selection`/`RuleSelection`/`data`/`output`/`response`）、去 UTF-8 BOM、枚举大小写/空白规范化、可选字段空容器归空、整数值浮点（`1.0 → 1`，拒绝 `1.5`）、连续 `paragraph_range`（`"P1-P2"`/`"1-6"`）、`applicable=false` 允许空段落边界、丢弃超长（>200 字）`clarifying_question` 而不截断。
  - **契约零退化**：直接实例化 `RuleSelection` 仍保持 `extra="forbid"`、严格整数段落与 `max_length=200`；原文分块/段落/摘录证据校验（`RAG_EVIDENCE_INVALID`）、单次 `fast_selector` 正常路径与单次有界 `fast → thinking` 降级安全网均保持不变。
- **提示词约束**（`order_prompt.yaml` `rag_selection_prompt`，由 `6ae3690` 同步）：显式禁止输出顶层 `"quality"` 键或将 4 个可选字段嵌套在 `"quality"` 对象下。

### 4.2 蓝牙鼠标知识覆盖只读核验与透明交接

- **远端知识库事实核验（零修改远端 KB、零编造排查步骤）**：只读核验远端 RAGFlow `评测基础知识库`（20 份文档 / 2,669 个分块）确认：
  - 知识库**已有** 3 份 Windows 蓝牙鼠标**连接/配对**分块（`MS_02_故障条件问答.md` 的 `RAG-MS-K-0004` 蓝牙搜不到、`RAG-MS-K-0005` 已存不连、`RAG-MS-K-0006` 时断时续）+ 2 份无线电量分块（`RAG-MS-K-0002`/`0009`）+ 1 份演化配对分块；
  - 知识库**尚无任何**通用蓝牙鼠标**左键失灵**分块：召回前 3 项中 `RAG-MS-K-LEFT-001`（`sim=0.5314`）与 `RAG-MS-K-0001`（`sim=0.4581`）均显式排除仅蓝牙连接，`RAG-MS-K-LEFT-002`（`sim=0.4254`）限定仅适用于已确认的 Logitech/罗技鼠标。
  - 因此 R5 中 `mouse-11..16` 12/12 蓝牙左键场景触发 `RAG_NO_APPLICABLE_RULE` 转模拟人工**属于真实知识覆盖缺口**，完全符合 `SUP-06` 防幻觉边界，不能算作误发 USB 步骤。
- **代码强制（`src/orderagent/support_symptoms.py`、`src/orderagent/tools/support_tools.py`）**：
  - 新增 `has_positive_bluetooth_connection()`（并在 `_ENV_NEGATION_PREFIX_RE` 补充 `排除(?:了|掉)?`），严格排除“确定不是蓝牙的”“排除了蓝牙”“我还没说是不是蓝牙的”等否定/疑问句。
  - 在 `decide_quality_action()` `B10_RETRIEVAL_ERROR_HANDOFF` 与 `transfer_support()` 中，对正向蓝牙鼠标的非安全 `RAG_NO_APPLICABLE_RULE`（`decision in {"not_applicable", "missing_information"}`）维持安全转人工、记录 `BLUETOOTH_MOUSE_NO_RULE_REASON`（补问后与 `POST_CLARIFY_GENERAL_REASON` 组合）、向用户透明提示“当前知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤（不套用USB鼠标排查）”（补问后前缀“已核对您补充的信息，”），并发出白名单脱敏诊断 `rag_diagnostic`（`stage="no_applicable_rule_handoff"`, `error_code="RAG_NO_APPLICABLE_RULE"`, `failure_reasons=["BLUETOOTH_MOUSE_KB_GAP"]`）。安全风险、规则冲突、有线/接收器排查、蓝牙配对排查与 `E53` 三模式补问均不受影响。
- **`.gitignore`**：紧接 `!/docs/CODEX_R4_QA_FIXES_REPORT.md` 新增 `!/docs/CODEX_R5_QA_FIXES_REPORT.md`，其余 `/docs/*` 治理文档继续 Git 忽略。
- **已知限制**：通用蓝牙鼠标单键/左键失灵的自助排查仍需后续补充经核验的官方知识库资料；在此之前维持安全转模拟人工。

---

## 5. 完整验证结果（区分本次实际执行 / 先前已执行 / 尚未执行）

### 5.1 本次实际执行

1. **三分支独立审查与合入前验证**：
   - **Gate 1A（`fix/r5-presales-constraints-and-cards` @ `d5e5ed4`，合入 `c88133c`）**：独立审查 `#131` 通过；worktree `ruff check src tests` 0 错，7 套件（含新增 32 项）**261 passed in 62.19s**，4 种口语通勤/ANC 问法均严格命中相同 4 款真 ANC 耳机、0 `Marley Zion`，显式“入耳式”/“轻巧便携”正向对照保持有效。
   - **Gate 1B（`fix/r5-rag-fastpath-and-bluetooth-audit` @ `887c829`，合入 `41b5f97`）**：独立审查 `#131` 通过；worktree `ruff check src tests` 0 错，新增 `test_codex_r5_rag_and_bluetooth.py` **30 passed in 2.04s**，5 核心套件 **196 passed in 17.83s**，10 扩展套件 **340 passed in 68.57s**。
   - **Gate 1C（`fix/r5-intent-routing-and-return-guard` @ `6ae3690` → `b979864` → `93814a9`，合入 `bb54c04` → `7f5734d`）**：独立审查 `#132` 拦截 2 项边界（活动质量澄清作用域 + 条件式/售后运费时效纯咨询）并于 `b979864` 修复通过（10 套件 **415 passed in 117.68s**）；首轮实景冒烟 `#136` 拦截 2 项多轮退货边界并于 `93814a9` 加固（新增至 52 项测试，6 套件 **343 passed in 78.35s**）。

2. **最终合入 `codex/structure-v1`（`7f5734d`，`main` `bd91792` 未改动）后的全量静态与自动化验收**：
   - `uv run ruff check src tests` → **`All checks passed!`（exit 0）**
   - `node --check src/orderagent/static/chat.js` → **`exit 0`**
   - `node --check src/orderagent/static/admin.js` → **`exit 0`**
   - `uv run pytest -q` → **`1470 passed, 18 warnings in 306.88s (0:05:06)`**（较 R4 基线 `1356 passed` 净增 **+114** 项 R5 口语化测试：`test_codex_r5_presales_constraints.py` 32 项 + `test_codex_r5_rag_and_bluetooth.py` 30 项 + `test_codex_r5_routing_and_returns.py` 52 项；0 失败，0 跳过；18 条警告为既有上游提示）。

3. **隔离临时库真实 FastAPI 实景冒烟（真实 DeepSeek `deepseek-v4-flash` + 真实远端 RAGFlow `评测基础知识库`，每条链隔离临时 SQLite/日志目录，`--expect-bt-handoff`，`runtime/` 与 `evals/debug/` 零写入）**：
   - *前置冒烟注记*：合入前 3 分支至 `41b5f97` 后执行的首轮 `--workers 3` 冒烟取得 **31/33 链、56/58 请求通过、0/42（0.00%）`selection_fallback`**（总体中位 `3.85s` / P95 `7.50s` / 最长 `9.66s`），并暴露 `R5_TALK_MOUSE_RETURN#3 t4` 口语改因改写与 `R5_E50_REGRESSION#2 t3` 纯查当前原因 2 项边界；随后于 `93814a9` 加固并合入 `7f5734d` 复跑。
   - **最终基线 `7f5734d` 双模式合计**：**66/66 条会话链（100%）、116/116 次真实请求（100%）全部通过**；**`selection_fallback` = `0 / 86（0.00%）`**（较 R5 实测基线 `21 / 169 = 12.4%`［降级中位 `11.24s` vs 正常 `4.80s`］降至零）；**26/26 次售前推荐均为 `[cards=4/4]`**（稳定返回 4 款已核验真 ANC 耳机 `HP-P-0069`/`0111`/`0152`/`0153`，0 次混入 `Marley Zion` `HP-P-0103`，0 次误走售后）；**4/4 次蓝牙鼠标左键失灵**均按 `SUP-06` 透明转模拟人工（返回：“当前知识库暂未覆盖蓝牙鼠标该故障的自助排查步骤（不套用USB鼠标排查），无需重复描述刚才的情况。【模拟客服】对接人工客服成功，由工号001为你服务。”，错误码 `RAG_NO_APPLICABLE_RULE`）；**116/116 份 Agent 日志脱敏审计 0 泄露**（`raw_content=0`、`reasoning_content=0`、`secrets=0`），所有临时目录已清理。

   **Run A — 并发模式（`--workers 3`，墙钟 `102.2s`，exit 0）**

| 场景 | 链路通过 | 请求通过 | 中位数(s) | P95(s) | 最大(s) | `selection_fallback` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R5_PRESALES_NO_BUY` | 5/5 | 5/5 | 3.94 | 4.46 | 4.46 | 0/0 |
| `R5_PRESALES_COMMUTE_ANC` | 5/5 | 5/5 | 4.22 | 4.25 | 4.25 | 0/0 |
| `R5_PRESALES_NO_SUBWAY_ANC` | 3/3 | 3/3 | 3.68 | 4.92 | 4.92 | 0/0 |
| `R5_TALK_MOUSE_RETURN` | 3/3 | 12/12 | 4.60 | 5.86 | 5.86 | 0/12 |
| `R5_E66_EXPLICIT_RETURN` | 4/4 | 12/12 | 4.23 | 8.49 | 8.49 | 0/12 |
| `R5_POLICY_ONLY_CONTROL` | 2/2 | 2/2 | 6.16 | 6.82 | 6.82 | 0/2 |
| `R5_E58_REGRESSION` | 2/2 | 6/6 | 4.66 | 4.81 | 4.81 | 0/6 |
| `R5_E50_REGRESSION` | 2/2 | 6/6 | 5.83 | 6.26 | 6.26 | 0/4 |
| `R5_MOUSE_E53_CLARIFY` | 3/3 | 3/3 | 5.24 | 5.88 | 5.88 | 0/3 |
| `R5_MOUSE_WIRED` | 2/2 | 2/2 | 4.65 | 5.07 | 5.07 | 0/2 |
| `R5_MOUSE_BLUETOOTH` | 2/2 | 2/2 | 5.54 | 6.14 | 6.14 | 0/2 |
| **合计** | **33/33** | **58/58** | **4.51** | **6.26** | **8.49** | **0/43 (0.00%)** |

   **Run B — 串行模式（`--workers 1`，墙钟 `269.3s`，exit 0）**

| 场景 | 链路通过 | 请求通过 | 中位数(s) | P95(s) | 最大(s) | `selection_fallback` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R5_PRESALES_NO_BUY` | 5/5 | 5/5 | 3.13 | 3.66 | 3.66 | 0/0 |
| `R5_PRESALES_COMMUTE_ANC` | 5/5 | 5/5 | 3.64 | 3.87 | 3.87 | 0/0 |
| `R5_PRESALES_NO_SUBWAY_ANC` | 3/3 | 3/3 | 3.83 | 3.86 | 3.86 | 0/0 |
| `R5_TALK_MOUSE_RETURN` | 3/3 | 12/12 | 3.92 | 9.72 | 9.72 | 0/12 |
| `R5_E66_EXPLICIT_RETURN` | 4/4 | 12/12 | 3.78 | 6.69 | 6.69 | 0/12 |
| `R5_POLICY_ONLY_CONTROL` | 2/2 | 2/2 | 4.88 | 5.81 | 5.81 | 0/2 |
| `R5_E58_REGRESSION` | 2/2 | 6/6 | 5.39 | 7.20 | 7.20 | 0/6 |
| `R5_E50_REGRESSION` | 2/2 | 6/6 | 3.98 | 6.59 | 6.59 | 0/4 |
| `R5_MOUSE_E53_CLARIFY` | 3/3 | 3/3 | 4.44 | 5.02 | 5.02 | 0/3 |
| `R5_MOUSE_WIRED` | 2/2 | 2/2 | 5.59 | 6.31 | 6.31 | 0/2 |
| `R5_MOUSE_BLUETOOTH` | 2/2 | 2/2 | 4.87 | 5.46 | 5.46 | 0/2 |
| **合计** | **33/33** | **58/58** | **3.81** | **7.01** | **9.72** | **0/43 (0.00%)** |

### 5.2 先前已执行

- Codex R4 修复合入与归档基线（`codex/structure-v1` `f758dc8`）：`ruff` 0 错、`uv run pytest -q` **1356 passed**、3 轮 102/102 真实冒烟通过；
- Codex R5 真实 Chrome 浏览器复测（`E:\Codex_TestLog\2026-12-24+OrderAgent第五轮浏览器复测-f758dc8.md`）：20 库 511 条操作与对话、389 次 HTTP 200、460 张截图，确认 R4 三项缺陷均未复现并定位本轮问题。

### 5.3 尚未执行

- 本轮代码合入（`7f5734d`）后，**尚未**以 Playwright 驱动真实可见 Chrome 重新执行第六轮多库 UI 回归；
- 尚未向远端 RAGFlow 知识库补充通用蓝牙鼠标左键失灵自助排查文档（属知识内容建设，本轮严格保持远端 KB 只读）；
- 未重跑 132 题完整独立测评集或 `agentStress` 大规模压测。

---

## 6. 尚存限制与后续建议

1. **知识库覆盖边界**：远端 `评测基础知识库` 当前仅覆盖蓝牙鼠标连接/配对、USB 有线/接收器左键及罗技专用左键，尚无通用蓝牙鼠标左键失灵的官方排查规则；在补充经核验的知识文档并完成远端解析前，持续按 `SUP-06` 透明转模拟人工，绝不套用 USB 步骤或编造排查建议。
2. **规则与模型分层不变**：售前场景/否定净化、纯售前防误转售后、活动退货防误切排查、明确申请防误降级与 `_try_recover_raw_selection()` 均为确定性代码守卫 + 提示词协同；无法穷举任意复杂修辞、反讽或隐含上下文，`fast_selector` → `selector` 降级仍限 1 次且两次失败仍转人工。
3. **模拟与历史数据边界不变**：商品为 2016 年本地 379 款快照，订单、退货申请入口、人工客服与管理员账号均为本地模拟；退货按整单幂等，后台台账暂无独立原因列。
4. **后续建议**：在可见 Chrome 下开展第六轮聚焦复测，重点回归通勤/去地铁/无“想买”三类口语导购、`returns-1 / E66` 明确退货含“请先核对不要执行”、`talk-15 / M3..M4` 补症状与改因、反向纯咨询对照及 `selection_fallback` 触发率与退货 P95 时延；后续若补充蓝牙鼠标左键官方排查资料，可同步更新知识库与对应回归案例。
