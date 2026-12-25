# OrderAgent Codex R6 实机 Chrome 复测缺陷修复与 RAGFlow 补充知识包报告

> 更新日期：2026-12-25（Asia/Shanghai）· 基线分支：`codex/structure-v1`（复测基线 `f690e6e` → 代码与知识包合入 `3febcd6`，`main` 基线 `bd91792` 未改动）
> 复测证据源：`E:\Codex_TestLog\2026-12-25+OrderAgent第六轮浏览器复测-f690e6e.md`（2026-12-25 13:32:06—13:40:06 上海时间，真实可见 Chrome `159.0.8154.113`，Playwright 驱动，20 个隔离本地库，581 条页面操作与对话、461 次聊天请求全部 HTTP 200、530 张截图，口语专题 222 条消息［本轮新增 72 条］；基线自动化 `1470 passed, 18 warnings in 608.99s`）。
> **重要边界声明**：商城商品目录仍为本地 `data/products.json`（379 条 **2016 年历史记录**），订单、退货申请入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退货提交/审批或真人工作台接入；新增的 RAGFlow 蓝牙鼠标补充知识包（`data/ragflow_knowledge/supplements/`）由本轮仅在本地交付、未由代码或脚本改动远端 RAGFlow 服务器（验收后期用户已手工将 `MS_06_蓝牙鼠标按键与通用故障补充.md` 上传并解析至远端知识库，故本报告同时给出上传前 KB-gap 模式与上传后蓝牙自助排查模式的双阶段实景冒烟证据）。

---

## 1. 修复总览、R5→R6 复测对照与 Git 分支演进

第五轮 3 条代码分支（`7f5734d`，文档合入 `f690e6e`）落地后，第六轮 20 库 581 条真实 Chrome 复测确认：R5 三项核心修复（省略“想买”的地铁导购原话 **6/6**、明确退货带“请先核对不要执行” **5/5 + 3/3 串行 + 6/6 口语**、待确认退货补充故障保原原因 **5/5 + 3/3 + 6/6**）与 `fast_selector` 优化（退货原题加四句口语共 169 次请求记录 **`0` 次 `selection_fallback`**，较 R5 的 21 次归零；主测退货 P95 `12.60s → 7.41s`，常规对话 P95 `11.24s → 7.36s`）**全部验证通过**。

本轮新增 72 条更口语化日常说法（“上班地铁”“头戴入耳都行”“改一下，八百以内哈”“不要头戴的了，塞耳朵里的有吗”“不用插东西的鼠标”“对，蓝牙配对的啊”“我订单号找不着了”）共暴露 **4 项业务缺陷 + 1 项蓝牙鼠标知识库覆盖缺口**，本轮闭环处置如下：

| 编号 | 级别 | 问题 | R6 实机复现与证据 | 本轮处置 |
| :---: | :---: | --- | --- | --- |
| **R6-1** | P1 | 任选戴法（“头戴入耳都行”）被当成同时必选，且通勤背景“上班”注入未要求的“办公/人体工学”限制 | `slang-1/4 / buy1` 与 `repeat-7..10 / buy1` **6/6** 报无完全匹配仅放宽出 3 款；拆开对照 `retry-18..20 / choice`（“头戴入耳都行”）**3/3** 交集 `over_ear+in_ear`、`retry-18..20 / work`（“上班地铁…戴法不限”）**3/3** 注入 `office_ergonomic`（对照 `repeat-7..10 / control` **4/4** 正常返回 4 款） | `fix/r6-presales-optional-and-cards`（`ce36799` → `83afb0f`，合入 `4fcf7d5`）：移除“上班”出 `office_ergonomic` 硬特征、前置遮蔽任选戴法/连接并加多佩戴方式物理互斥守卫、补全“封顶/打住/1k以内/得是真主动降噪”解析与开放 ANC 4 款完整返回 |
| **R6-2** | P1 | 改预算后卡片混入仅隔音型号 `Samsung Level U Wireless`（`60-5923-05-XP`）；否定头戴正文仍列头戴为筛选条件；追问不限戴法 4→3 缩水 | Turn 2“改一下，八百以内哈，降噪还得有” **6/6** 触发 `no_match_relaxed`，**2/6**（`slang-4/buy2`、`repeat-9/buy2`）卡片混入无 ANC 依据的 `HP-P-0094` Samsung Level U Wireless（其余 4/6 仅剩 2 款漏掉 `HP-P-0069`）；`slang-2/5 / buy2`（“不要头戴的了，塞耳朵里的有吗”）**2/2** 漏将 `over_ear` 当正向条件；`slang-3/6 / buy2`（“不是说非要入耳哈，头戴的也可以”）**2/2** 从 4 款掉成 3 款 | `fix/r6-presales-optional-and-cards`（`ce36799` → `83afb0f`，合入 `4fcf7d5`）：新增佩戴否定硬排除 `excluded_features` +“塞耳朵”入耳别名；`shop.py` 新增跨轮对话 ANC 约束继承、修复 `⚠️` 提前截断单品说明、加固限定式无 ANC 依据/仅隔音正文剔除与正向前导标题保护 |
| **R6-3** | P2 | “不用插东西的鼠标”偶发误给 USB 建议或直转人工，且用户纠正为“蓝牙配对的啊”后仍追问拔插 USB 接收器 | 9 次首句中 **1/9**（`slang-1/mouse1`）直接建议拔插 USB 接收器、**2/9**（`repeat-7/9 / mouse1`）未核对即转人工、6/9 先补问；7 次续答“对，蓝牙配对的啊。”中 **1/7**（`slang-1/mouse2`）仍追问是否试过拔插/更换 USB 端口；另 `mouse-12/m7-1`（“没插线…蓝牙连的啊”）因 `没插线` 未否定导致提取出 `Windows 11 蓝牙 有线` | `fix/r6-bt-correction-and-order-memory`（`a8e284e` → `9837a98` → `9359ffc` → `15f5ee1` → `64923f2`，合入 `091a1bf` / `c5097cb` / `3cbcca9` / `3febcd6`）：修复 `不/没/未+插` 否定词表与活动会话全轮次未落根鼠标连接词净化；单模 USB↔蓝牙连接纠正确定性失效 `ASK_LAST_RESULT` 并覆盖旧连接；`B09` 与 Section `5C`（限 `ragflow_retrieval`）阻断确认蓝牙鼠标上的 USB-only 规则或冗余 BT/USB 重问（未传 `MS_06` 时透明转人工，上传后直给蓝牙步骤） |
| **R6-4** | P2 | 找不到订单号时，仅调 `recall_issue_memory` 却答复“查不到您名下的订单记录”易误导用户以为查过订单系统 | `slang-1..6 / lost`（“我订单号找不着了，能帮我看看耳机发没发吗？”）6 次均索要单号未编造物流，但前 5 次只调 `recall_issue_memory` 且 **4/6**（`slang-1/2/4/5`）出现“暂时没查到你名下的订单记录 / 暂时没有找到你的订单记录 / 暂时查不到跟您账号关联的订单记录 / 暂时查不到您名下的相关订单记录” | `fix/r6-bt-correction-and-order-memory`（`a8e284e` → `64923f2`，合入 `3febcd6`）：`recall_issue_memory` 返回 `lookup_scope="issue_memory_only"` 与空单 `order_lookup_boundary` + `tool_policy.py` `after_model` 代码强制改写未调 `query_order` 时的误导性查单表述 + 提示词同步 |
| **R6-KB** | 知识补充 | 蓝牙鼠标左键等通用故障原远端 KB 仅能安全转人工，用户明确要求产出本地待上传 RAGFlow 补充知识包 | `mouse-11..16` 11/12 透明告知蓝牙覆盖不足并转模拟人工（1/12 因 `没插线` 解析 bug 多问一句），符合 `SUP-06` 但缺乏蓝牙自助排查闭环 | `docs/r6-ragflow-kb-supplements`（`f7ba9f3`，合入 `86cae5c`）：新增本地 `data/ragflow_knowledge/supplements/MS_06_蓝牙鼠标按键与通用故障补充.md`（3 条零冲突 Win10/11 蓝牙鼠标基础排查，微软官方出处，禁拆机、显排 USB）与 3 步上传/解析/验收指南 `README.md` + `.gitignore` 放行本报告；验收期间用户已手工上传并完成实景验证 |

### 1.1 R5 修复项在 R6 的回归结果（均通过）

| R5 修复主题 | R6 实机 Chrome 复测结果 |
| --- | --- |
| 通勤需求省略“想买”防误走售后 | `train-14..16 / commute` + `clarify-11..13 / first` **6/6** 进入导购且均展示 4 款 |
| 原通勤主动降噪长句与去地铁背景对照 | `casual-11..13 / shopping1` **3/3**、去地铁 `plain` **3/3** 均返回 4 款真 ANC，0 次出现 `Marley Zion` |
| 明确退货含“请先核对不要执行”与补充故障保原原因 | E50 耳机改因 **8/8 + 6/6 口语**、E58 鼠标补症状再改因 **8/8 + 6/6 口语**、E66 键盘相对日期 **8/8 + 6/6 口语**、具体日期 **5/5**、E38 改因并生成入口 **5/5**；反向纯拆封咨询 **9/9** 均未生成入口 |
| `fast_selector` 解析恢复与时延 | 169 次退货原题与四句口语请求 **`0` 次 `selection_fallback`**（R5 为 21 次）；主测退货 P95 `12.60s → 7.41s`，常规对话 P95 `11.24s → 7.36s` |
| 鼠标未说明连接方式先补问 & 登录焦点 / 移动端登录态 | 鼠标原话 **13/13** + 上轮口语 **12/12** 均先问三模式；有线/接收器各 **6/6**；登录焦点 **30/30**、移动端刷新防误弹登录 **10/10**、窄屏对比表 320/390/430px 溢出 **0** |

### 1.2 Git 分支图谱

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>f690e6e (R5 归档 / R6 复测基线)"]
    B1["fix/r6-presales-optional-and-cards<br/>ce36799 → 83afb0f (Gate 1A)"]
    B2["fix/r6-bt-correction-and-order-memory<br/>a8e284e → 9837a98 (Gate 1C) → 9359ffc → 15f5ee1 → 64923f2"]
    B3["docs/r6-ragflow-kb-supplements<br/>f7ba9f3 (Gate 1B)"]
    M["codex/structure-v1<br/>4fcf7d5 → 091a1bf → 86cae5c → c5097cb → 3cbcca9 → 3febcd6<br/>ruff 0错 / 1559 passed (+89) / 双模式实景冒烟 100% EXIT 0"]
    B4["docs/codex-r6-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    BASE --> B3 --> M
    M --> B4
```

> 代码与知识包变动总计（`f690e6e..3febcd6`）：**14 个文件、+3,601 / -100 行**（新增 3 个测试文件共 **+89** 项测试：`test_codex_r6_presales_fixes.py` 44 项 + `test_codex_r6_support_and_memory.py` 41 项 + `test_codex_r6_kb_supplements.py` 4 项），零新增外部依赖，零修改既有测试断言，未改动 `runtime/`、`.env` 与 `main` 分支（`bd91792`）。

---

## 2. 售前任选戴法、通勤“上班”净化与跨轮 ANC 卡片防护详解（`fix/r6-presales-optional-and-cards` · `ce36799` → `83afb0f` → `4fcf7d5`）

### 2.1 现象、目录事实与根因

- **本地目录事实（`data/products.json`，1 USD ≈ 7.2 CNY）**：
  - `≤ ¥1,000`（`≤ $138.89`）真 ANC 耳机共 **4 款**：`HP-P-0111` Spracht `ANC-3010`（`$79.99 ≈ ¥576`，`in_ear`）、`HP-P-0153` Phiaton `PS202NC`（`$89.00 ≈ ¥641`，`in_ear`）、`HP-P-0069` Samson `SARTEX`（`$99.99 ≈ ¥720`，`over_ear`）、`HP-P-0152` Tumi T-Tech `00060`（`$124.99 ≈ ¥900`，`over_ear`）。
  - `≤ ¥800`（`≤ $111.11`）真 ANC 耳机共 **3 款**：`HP-P-0111`、`HP-P-0153`、`HP-P-0069`；入耳式真 ANC 共 **2 款**：`HP-P-0153`、`HP-P-0111`。
  - 泄露机型 `HP-P-0094` Samsung Level U Wireless（`60-5923-05-XP`，`$69.99 ≈ ¥504`）原文仅写 `"Sound isolating; 12mm speaker units; ergonomic design"`，索引特征为 `{'in_ear', 'noise_cancelling', 'office_ergonomic'}`，**无 `active_noise_cancelling`**。
- **四处代码根因**：
  1. `product_recommender.py` `FEATURE_QUERY_ALIASES["office_ergonomic"]` 含 `"上班"`，导致“上班地铁嗡嗡的…”注入未要求的 `office_ergonomic`；`_RE_CNY_MAX` 缺 `封顶|打住` 导致“一千封顶”漏解预算；`_RE_MANDATORY_ACTIVE_NC` 缺 `是`/`真(?:正)?(?:的)?` 导致“得是真主动降噪”未置 `exclude_non_anc=True`。
  2. `_OPEN_PREF_RE` 漏掉“头戴入耳都行”“不是说非要入耳哈，头戴的也可以”“戴法不限/不限定戴法”且清洗时仍保留 `text_features` 中的互斥佩戴特征，导致 `in_ear` 与 `over_ear` 被同时作为 AND 必选条件（物理互斥必为 0 匹配），触发 `no_match_relaxed`（且放宽上限为 3，将 4 款压缩为 3 款）；缺少佩戴方式否定提取且 `in_ear` 缺“塞耳朵”别名，使“不要头戴的了，塞耳朵里的有吗”将 `over_ear` 误作正向条件。
  3. Turn 2“我刚说一千对吧？改一下，八百以内哈，降噪还得有”沿用残留的 `办公`/`头戴+入耳` 触发放宽且未继承前轮 `exclude_non_anc`，让具 `office_ergonomic` 加分（+18）的 `HP-P-0094` 排在真 ANC `HP-P-0069` 之前并进入卡片。
  4. `web_routes/shop.py` `turn_cards` 仅检查当前轮 `HumanMessage` 而未继承前轮对话的 ANC 硬约束；`_RE_SUMMARY_LINE_START` 将 `⚠️` 当作总结行边界，导致 `repeat-9/buy2` 在读到“⚠️ 资料里只写了 Sound isolating…没有主动降噪的记载”前提前中止扫描；`_RE_POST_EXCLUSION_STRONG` 漏盖“缺少主动降噪记载/没有主动降噪的记载/只有隔音/不太符合/要求对不上”等；另在烟测设计审查中（`#160`）发现 `_is_mention_excluded` 步骤 1 会把以 `已排除头戴式型号，目录中共有 2 款入耳式主动降噪耳机：` 开头的正向前导行误判为排除标题而错删第 1 张入耳卡片。

### 2.2 修复方案与边界分层

- **代码强制（`src/orderagent/repositories/product_recommender.py`、`src/orderagent/tools/presales_tool.py`、`src/orderagent/web_routes/shop.py`）**：
  1. **通勤与“上班”软场景净化**：将 `"上班"` 移出 `FEATURE_QUERY_ALIASES["office_ergonomic"]`，扩展 `_SOFT_SCENE_CONTEXT_RE` / `_COMMUTE_SCENE_RE`，在通勤/开放偏好/“上班”/耳机查询中当 `query_text` 无显式办公/人体工学词时清洗模型臆造的 `office_ergonomic`（显式“人体工学鼠标”“办公人体工学鼠标”正向对照完好保留）。
  2. **任选戴法/连接遮蔽与多佩戴互斥守卫**：在正向提取前新增 `_mask_indifferent_wear_styles` 与 `_mask_indifferent_connections`（覆盖“头戴入耳都行/入耳头戴都行/头戴或入耳都可以/头戴或者入耳也行/头戴/入耳都行/戴法不限/佩戴方式不限/不限定戴法/不是说非要入耳哈，头戴的也可以/有线无线都行/连接方式不限”等），并增加物理互斥保护：任何 `≥2` 个互斥佩戴方式（`over_ear`/`in_ear`/`on_ear`）不得在 `features` 或 `use_cases` 中同时作为 AND 条件；同步在 `presales_tool._normalize_presales_query()` 按“被动隔音遮蔽 → 任选遮蔽 → 否定佩戴剥离 → 互斥佩戴剥离”顺序清洗 `use_cases`。
  3. **佩戴方式否定硬排除与口语预算/ANC 解析**：新增 `_extract_negated_wear_styles` 与 `excluded_features`（纳入 `_violates_hard_exclusions()` 严格与放宽双路径、`applied_constraints["excluded_features"]` 及原因/未满足诊断），补充“塞耳朵/塞进耳朵/塞在耳朵/塞耳”至 `in_ear`（顺序位于 `_RE_EXCLUDE_PASSIVE_NC` 遮蔽之后，确保“光塞耳朵的不算”不误判入耳）；修复 `_RE_CNY_MAX`（`封顶|打住`）、`_RE_K_BUDGET_NUM`（`1k以内`）、改口预算取末次匹配（“一千…改一下，八百以内哈”→ 800）、`_RE_EXCLUDE_PASSIVE_NC`（“不要光隔音的”）及 `_RE_MANDATORY_ACTIVE_NC` / `_RE_NEGATED_ACTIVE_NC`（“得是真主动降噪”→ `exclude_non_anc=True`、“不一定要主动降噪”→ `False`）；对开放/不限戴法主动降噪耳机严格推荐在默认 `limit=3` 下完整展示全部 4 款严格匹配机型（显式 `limit<3` 及鼠标/键盘默认 `limit=3` 不受影响）。
  4. **`web_routes/shop.py` 跨轮 ANC 卡片防护与正文对齐加固**：新增 `_resolve_conversation_anc_constraints()` 使 Turn 2 追问继承/升级前轮 ANC 约束（显式取消如“不一定要主动降噪，被动隔音也行”则放行，且不波及非耳机卡片）；修正 `_RE_SUMMARY_LINE_START` 中 `⚠️` 仅识别页脚免责提示、不再截断单品告警行；加固 `_RE_POST_EXCLUSION_STRONG` 与 `_RE_POST_EXCLUSION_NON_RELAXED`（覆盖“缺少主动降噪记载/没有主动降噪的记载/未记载主动降噪/无主动降噪依据/仅有隔音/只有隔音/资料只写了被动隔音/仅支持或属于被动隔音/被动隔音（非主动降噪）/不太符合/要求对不上/凑数候选”，并移除裸“被动隔音”匹配，避免误杀“具备主动降噪（非被动隔音）”“区别于被动隔音”或非 ANC 查询下的“具备被动隔音设计”）；基于未过滤 `selected_events` 构建 `all_batch_mentions` 防止前序被过滤条目正文渗入相邻条目作用域；新增 `_RE_POSITIVE_HEADER_AFTER_EXCLUSION` 守卫（覆盖“目前有 2 款/以下两款”等中文数字与正向前导句）防止“已排除头戴式型号，目录中共有 2 款入耳式主动降噪耳机：”误删首条入耳式卡片。
- **提示词约束**（`presales_tool.py` 工具描述 + `order_prompt.yaml`）：同步强调禁止把“上班/通勤/地铁”转为“办公/人体工学”或“便携/轻巧”、禁止把“头戴入耳都行/戴法不限”同时写入两种佩戴方式、否定佩戴仅排除不填正向条件、改预算追问保留“主动降噪”、开放/不限戴法推荐传 `limit=5`。
- **已知限制**：仍为离线确定性正则与词典规则，受限于 2016 年本地 379 款目录与已覆盖措辞，不含实时售价/库存或开放域语义推理。

---

## 3. 蓝牙鼠标连接纠正与缺单记忆边界守卫详解（`fix/r6-bt-correction-and-order-memory` · `a8e284e` → `64923f2` → `3febcd6`）

### 3.1 问题现象与根因

1. **“不用插东西的鼠标”首轮漂移 + 蓝牙纠正仍追问 USB（`slang-1 / mouse1..2`、`repeat-7/9 / mouse1`、`mouse-12 / m7-1`）**：
   - `support_tools.py` 中 `known_text` 直接拼接了主模型填入的 `query.environment` / `query.issue`：当用户只说“不用插东西的鼠标，电脑win11”时，模型偶发擅自猜测 `environment="USB接收器"`（`slang-1/mouse1`，绕过 R4 鼠标 USB-only 降级直接输出拔插 USB 接收器）或猜测 `environment="蓝牙"`（`repeat-7/mouse1`，跳过连接补问直接转人工）。
   - `decide_quality_action()` 在 `B07`/`B11`/`B17` 触发 `ASK_LAST_RESULT` 前未核对用户本轮是否新指定/纠正了与上次建议互斥的连接方式，导致 `slang-1/mouse2` 回复“对，蓝牙配对的啊。”后仍被追问“拔插USB接收器、更换USB端口或改直连这几步试过了吗？”。
   - 隐蔽词表缺陷：`support_symptoms.py` `_ENV_NEGATION_PREFIX_RE` 缺少裸 `不/没/未`+`插` 及指示代词/小接收器，导致 `mouse-12/m7-1`（“没插线，也没插那个小头，蓝牙连的啊。”）误提取出 `Windows 11 蓝牙 有线` 引发额外追问。
   - **审查与实景冒烟拦截的 3 项细粒度边界**：① Gate 1C 审查（`#168` → `9837a98`）：Turn 2 蓝牙确认后若选规模型仍返回 `slot="model"`/`"other"` 澄清句，`B09` 会先拦截而不直达 `B10` 透明交接；② 全量回归（`#179` → `9359ffc`）：4 轮以上对话在 `issue_repository=None` 时仅用 `original_statements[-2:]` 会丢失第 2 轮已确认的 USB 连接（需用当前活动咨询全部 `HumanMessage`），且 `order_prompt.yaml` 须保留 `excluded_brands`/`excluded_connections` 显式约束；③ 串行实景冒烟（`#183`/`#184` → `15f5ee1` → `64923f2`）：当用户确认蓝牙鼠标但远端未上传 `MS_06` 时，DeepSeek 选规可能对 USB-only 的 `RAG-MS-K-LEFT-001` 返回 `handling="clarify"`（“这台鼠标是纯蓝牙连接，还是也支持USB接收器连接？”），需在 Section `5C`（限定 `knowledge.data_origin == "ragflow_retrieval"` 以兼容合成夹具）阻断 USB-only 规则或冗余 BT/USB 连接重问并直达 `B10`。
2. **找不到订单号时误将“历史咨询记忆为空”说成“查不到名下订单记录”（`slang-1..6 / lost`，4/6）**：
   - `src/orderagent/tools/issue_tools.py` 的 `recall_issue_memory` 返回 `{"issues": [], "orders": [], ...}` 未附作用域边界字段；主模型在未调用 `query_order` 的情况下，将空记忆润色为“暂时没查到你名下的订单记录”“暂时没有找到你的订单记录”“暂时查不到跟您账号关联的订单记录”“暂时查不到您名下的相关订单记录”，极易误导用户以为系统已查过订单库。

### 3.2 修复方案与边界分层

- **代码强制（`src/orderagent/support_symptoms.py`、`src/orderagent/tools/support_tools.py`）**：
  1. **否定词表与模糊无线识别修复**：扩展 `_ENV_NEGATION_PREFIX_RE` 覆盖 `不插|没插|没有插|未插`（含可选 `着|了` 与指示代词 `这/那/个/这个/那个`）及 `_CONN_RECEIVER_PAT` / `_CONN_USB_EXTRACT_PAT` 覆盖 `小?接收器`，确保“不用插东西/不插线/没插线/没插那个小豆豆/没插那个小接收器”绝不误判为有线或 USB 接收器（`mouse-12/m7-1` 精确提取 `Windows 11 蓝牙`）；新增 `has_positive_usb_or_wired_connection`、`has_ambiguous_wireless_without_mode`、`authoritative_connection_mode`、`strip_connection_tokens`、`advice_is_usb_or_wired_only`、`advice_is_bluetooth_only`、`is_prior_advice_connection_superseded`；`build_connection_clarification_question` 对“不用插东西/不插线”追问区分蓝牙与 USB/2.4G 接收器。
  2. **未落根鼠标连接词净化（`_sanitize_ungrounded_mouse_context`）**：基于当前活动咨询（最近一次 `end_support_session`/会话结束后）全部 `HumanMessage` 与问题快照构建 `grounded_user_statements`（既保留 4 轮以上多轮对话中第 1/2 轮已确认的 USB/蓝牙事实，又在新问题/切换问题时干净隔离）；若鼠标问题真实用户原文既未确认具体连接方式也未排除蓝牙，在检索与 `decide_quality_action` 前剥离模型在 `environment`/`issue` 中擅自臆造的连接词（`USB接收器`/`蓝牙`/`USB` 等），杜绝 Turn 1 误发 USB 步骤或未核对直转人工。
  3. **单模 USB↔蓝牙双向连接纠正即时失效旧建议 + Section `5C` 确认蓝牙守卫**：在 `decide_quality_action()`（`B07`/`B11`/`B17`）与 `_merge_problem_environment()` 中，当上次展示建议仅针对单模 USB/有线而本轮用户明确为蓝牙（如“对，蓝牙配对的啊。”），或反向从蓝牙改口为有线/USB 接收器时，确定性跳过 `ASK_LAST_RESULT`、清空过期 `last_displayed_advice` 与冲突旧连接词（完整保留 `Windows 11` 等非冲突系统事实），立即按最新权威连接方式重评；`B09` 新增 `skip_bt_mouse_reclarify` 跳过 Win10/11 确认蓝牙后的冗余二次重澄清；Section `5C`（限定 `knowledge.data_origin == "ragflow_retrieval"`）在已确认蓝牙鼠标上命中 USB-only 规则（`advice_is_usb_or_wired_only`）或仅追问 BT-vs-USB 连接方式的冗余澄清（`_is_redundant_bt_connection_clarify`）时确定性转 `B10`（`RAG_NO_APPLICABLE_RULE` / `BLUETOOTH_MOUSE_KB_GAP`）——当远端上传 `MS_06` 后命中真实蓝牙分块 `RAG-MS-K-LEFT-003` 时自动直达 `B20_ADVISE` 给出低风险蓝牙排查，未知系统仍先补问系统，有线/同连接续问保持原 `ASK_LAST_RESULT`。
- **代码强制（`src/orderagent/tools/issue_tools.py`、`src/orderagent/middleware/tool_policy.py`）**：
  1. `recall_issue_memory` 返回载荷新增 `lookup_scope="issue_memory_only"`，且在 `orders` 为空时新增 `order_lookup_boundary` 明确告知仅检索了历史咨询记忆（未查订单/物流系统）、暂不支持按账号查单、须请用户提供订单号，严禁声称“查不到您名下的订单记录”（既有返回键全部保留不变）。
  2. `BusinessToolPolicyMiddleware.after_model` 新增代码强制响应守卫 `_rewrite_misleading_lost_order_reply()`：当本轮用户询问订单/发货/物流且未提供订单号、且本轮**未调用 `query_order`** 时，若模型草稿命中未加“历史咨询记忆/记录”限定的订单库/名下订单声明（含 `_HARD_MISLEADING_ORDER_DB_CLAIM_RE` 与 `_UNQUALIFIED_NO_ORDER_FOUND_RE`，覆盖 `slang-1/2/4/5` 全部 4 种说法及“无法查到/暂无/没有…订单记录/系统里查不到订单/动词前置名下订单”等），确定性改写为诚实的中文回复（区分已调 `recall_issue_memory` 与未调工具两种场景，明确未查订单系统并请用户提供订单号）；诚实记忆口径回复与实际调用过 `query_order` 的轮次原样放行不受影响。
- **提示词约束**（`src/orderagent/prompts/order_prompt.yaml`、`issue_tools.py` 文档字符串）：同步强化历史记忆 vs 订单系统区分、禁止猜测模糊无线连接方式、连接纠正以最新陈述覆盖旧假设以及 R6 售前对齐（并保留 `excluded_brands`/`excluded_connections` 既有约束）。
- **已知限制**：自然语言误导措辞改写依赖确定性正则集合，不宣称能识别任意绕弯或隐喻式表述；未上传 `MS_06` 补充包的远端知识库实例仍按 `SUP-06` 安全转人工。

---

## 4. 本地 RAGFlow 蓝牙鼠标补充知识包交付（`docs/r6-ragflow-kb-supplements` · `f7ba9f3` → `86cae5c`）

应用户明确要求（“RAG知识缺的帮我补充下，我到时候自己同步到RAGFLOW中”），本轮按既有规范结构制作本地即传补充包，**代码与脚本零改动远端 RAGFlow 服务器**：

1. **`data/ragflow_knowledge/supplements/MS_06_蓝牙鼠标按键与通用故障补充.md`**（CRLF SHA256：`9D34B2AFF11326472A19007F4C6BE76E2F9B0377D4469FDD3E1F77A8E57F4CD7`）：
   - 严格沿用 `data/ragflow_knowledge/archived/MS_02_故障条件问答.md` 的 YAML frontmatter（`category: mice`、`knowledge_type: scoped_troubleshooting`、`version: EXP-20261225-V1`、`updated_on: '2026-12-25'`、`review_status: project_review_required`）、顶部声明、7 个标准加粗字段与逐字 `**处理边界：**`。
   - 新增 **3 条零冲突分块**（与全库既有的 **1,504** 个归档 RAG ID 零重叠，与 `MS_02` 的 `RAG-MS-K-0001..0020` / `LEFT-001` / `LEFT-002` 作用域完全隔离）：
     - **`RAG-MS-K-LEFT-003`**（Windows 蓝牙鼠标左键没有反应）：检查电量/充电 → 跨程序/记事本测试排除单软件卡死 → Windows「设置 > 蓝牙和其他设备」删除旧配对并重新配对。
     - **`RAG-MS-K-BT-BTN-001`**（Windows 蓝牙鼠标按键或滚轮无响应——右键/中键/滚轮/通用按键）：同上低风险三步基础排查，明确不覆盖品牌专用映射软件。
     - **`RAG-MS-K-BT-WAKE-001`**（Windows 蓝牙鼠标休眠后无响应或需重连）：检查电量并重启鼠标电源开关 → 开关 Windows 蓝牙或删除旧配对重连。
   - **安全与溯源底线**：3 条均明确限定 **Windows 10/11 + 蓝牙连接**，显式排除 USB 有线、USB/2.4G 接收器及 macOS/Ubuntu 等非 Windows 系统，要求未知连接方式（含“不用插东西/不插线”）先补问，严禁拆机，出处仅引用 `MS_02` 既有 2 条公开微软官方支持 URL（`source_grounded_summary`），零密钥/公网 IP。
2. **`data/ragflow_knowledge/supplements/README.md`**（CRLF SHA256：`482D409F627EE11DC337C8145CCFF94954E9BF5D40756E29EAB2703D5240463D`）：提供 3 步手工上传至 `评测基础知识库`（不覆盖原 `MS_02`、不上传 `README.md`）、执行 Parse 与分块完整性抽检、以及 4 条正例 + 3 条反向对照（USB 接收器 E51/E52、未说明连接 E53、Ubuntu 蓝牙 E55）的即拷验收表。
3. **`.gitignore`**：紧接 `!/docs/CODEX_R5_QA_FIXES_REPORT.md` 新增 `!/docs/CODEX_R6_QA_FIXES_REPORT.md`（`data/ragflow_knowledge/supplements/` 已由 `git check-ignore` 确认默认可跟踪）。
4. **配套自动化校验**（`tests/test_codex_r6_kb_supplements.py`，4 项测试）：持续守护 frontmatter、7 字段完整性、全库 0 ID 冲突、显式排除 USB 与禁拆机、URL 溯源、0 密钥/IPv4 及 `.gitignore` 放行。
5. **实景同步验证**：验收后期用户已手工将 `MS_06_蓝牙鼠标按键与通用故障补充.md` 上传并解析至远端 `评测基础知识库`，随后并发 + 串行实景冒烟（`3febcd6`）中 `R6_MOUSE_BT_CORRECTION` Turn 2 **10/10**（5/5 并发 + 5/5 串行）直接命中 `RAG-MS-K-LEFT-003` 返回完整低风险蓝牙左键排查（含 `不要拆机`、0 次 USB 拔插），且 E53 未说明连接方式 6/6 继续正常补问不受干扰。

---

## 5. 完整验证结果（区分本次实际执行 / 先前已执行 / 尚未执行）

### 5.1 本次实际执行

1. **三分支独立审查与多轮加固验证**：
   - **Gate 1A（`fix/r6-presales-optional-and-cards` @ `ce36799` → `83afb0f`，合入 `4fcf7d5`）**：独立审查 `#172` 拦截 1 项关键误杀与 2 项边缘加固（移除裸“被动隔音”匹配防止误删“非被动隔音/区别于被动隔音/具备被动隔音设计”、扩展 `_RE_POSITIVE_HEADER_AFTER_EXCLUSION` 支持“目前有 2 款/以下两款”、`indiff_suffix` 增补 `也` 支持“头戴或者入耳也行”）并于 `83afb0f` 补修后 `#174` 通过；worktree `ruff check src tests` 0 错，新增 `test_codex_r6_presales_fixes.py` 44 项，7 套件 **280 passed in 53.70s**，离线 `--dry-run` `R6_PRESALES_*` 14/14 链、22/22 请求、18/18 自检通过。
   - **Gate 1B（`docs/r6-ragflow-kb-supplements` @ `f7ba9f3`，合入 `86cae5c`）**：独立审查 `#163` 通过；worktree `ruff check src tests` 0 错，`test_codex_r6_kb_supplements.py` **4 passed in 0.09s**，联合 `test_codex_r5_rag_and_bluetooth.py` **34 passed in 1.83s**；核验全库 1,504 个归档 ID 零冲突与 0 密钥/IPv4。
   - **Gate 1C（`fix/r6-bt-correction-and-order-memory` @ `a8e284e` → `9837a98` → `9359ffc` → `15f5ee1` → `64923f2`，合入 `091a1bf` / `c5097cb` / `3cbcca9` / `3febcd6`）**：
     - 独立审查 `#168` 拦截 3 项边界（Win10/11 蓝牙 Turn 2 `B09` 防冗余重澄清、`不插/没插/未插`+指示代词/小接收器否定、缺单改写补充 `无法查到`/无动词 `暂无…订单记录`/动词前置 `名下…订单`）并于 `9837a98` 补修后 `#171` 通过（39 新增 + 11 套件 **270 passed in 74.39s**）；
     - 合入 `86cae5c` 后全量 pytest（`#179`）捕获 2 项回归，于 `9359ffc` 补齐 `order_prompt.yaml` 与活动会话全轮次 `grounded_user_statements`（40 项，3 套件 **93 passed in 18.94s**）；
     - `c5097cb` 串行实景冒烟（`#183`）捕获 DeepSeek 对确认蓝牙鼠标在 `RAG-MS-K-LEFT-001` 返回 `handling="clarify"` 冗余追问 BT/USB 的边缘，于 `15f5ee1`（41 项，6 套件 **189 passed in 26.38s**）加 Section `5C` 守卫，并于 `64923f2` 限定 `knowledge.data_origin == "ragflow_retrieval"` 兼容既有合成夹具（2 套件 **93 passed in 24.47s**）。

2. **最终合入 `codex/structure-v1`（`3febcd6`，`main` `bd91792` 未改动）后的全量静态与自动化验收**：
   - `uv run ruff check src tests` → **`All checks passed!`（exit 0）**
   - `node --check src/orderagent/static/chat.js` → **`exit 0`**
   - `node --check src/orderagent/static/admin.js` → **`exit 0`**
   - `uv run pytest -q` → **`1559 passed, 18 warnings in 327.47s (0:05:27)`**（较 R5 基线 `1470 passed` 净增 **+89** 项 R6 测试：`44` 售前 + `41` 售后/记忆 + `4` 知识包；0 失败，0 跳过；18 条警告为既有上游提示）。

3. **隔离临时库真实 FastAPI 实景冒烟（真实 DeepSeek `deepseek-v4-flash` + 真实远端 RAGFlow `评测基础知识库`，32 条链 / 55 次请求覆盖 17/17 句 R6 实测原话，每条链隔离临时 SQLite/日志目录，`runtime/` 与 `evals/debug/` 零写入）**：
   - **上传 `MS_06` 前（KB-gap 模式验证）**：`86cae5c` 串行冒烟（`#177`，`--workers 1 --cleanup`）取得 **32/32 链、55/55 请求、EXIT 0**（中位 `3.57s` / P95 `7.00s`、`selection_fallback` `0/27`、BT Turn 2 **5/5 `handoff(RAG_NO_APPLICABLE_RULE+KB_GAP)`**、0 泄露）；合入 Section `5C` 守卫后 `3cbcca9` 并发+串行（`#187`、`#188`）再次验证 BT Turn 2 **10/10** 稳定输出透明 `BLUETOOTH_MOUSE_KB_GAP` 交接、0 次追问 USB。
   - **最终基线 `3febcd6`（用户手工上传并解析 `MS_06` 后）双模式合计**：**64/64 条会话链（100%）、110/110 次真实请求（100%）全部通过（两次均 `EXIT 0`）**；**`selection_fallback` = `0 / 54（0.00%）`**；售前 28/28 条链（两轮改预算 4→3 款 0 `Samsung Level U Wireless`、拆开对照 4 款、否定头戴 4→2 款入耳）100% 通过；蓝牙纠正 `R6_MOUSE_BT_CORRECTION` Turn 2 **10/10 `advised`**（全部命中 `MS_06` 给出低风险蓝牙左键排查与 `不要拆机`，0 次 USB 拔插追问）；忘单号 `R6_ORDER_LOST_ID` **12/12** 诚实区分历史咨询记忆与订单系统（0 误导声明）；核心退货/E53 回归 100% 通过；**110/110 份 Agent 日志脱敏审计 0 泄露**（`raw_content=0`、`reasoning_content=0`、`secrets=0`），所有临时目录已清理。

   **Run A — 并发模式（`--workers 3 --expect-bt-advice --cleanup`，墙钟 `111.2s`，exit `0`）**

| 场景 | 说明 | 链路通过 | 请求通过 | 中位数(s) | P95(s) | 最大(s) | `selection_fallback` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R6_PRESALES_SLANG_TWO_TURN` | 上班地铁+头戴入耳都行→改800以内（4→3款 / 0 Samsung） | 5/5 | 10/10 | 3.68 | 10.38 | 10.38 | 0/0 |
| `R6_PRESALES_SPLIT_CHOICE` | 拆开对照：头戴入耳都行（4款ANC / `recommend`） | 3/3 | 3/3 | 4.72 | 21.67 | 21.67 | 0/0 |
| `R6_PRESALES_SPLIT_WORK` | 拆开对照：上班地铁+戴法不限（4款ANC / 无办公人体工学） | 3/3 | 3/3 | 3.95 | 33.55 | 33.55 | 0/0 |
| `R6_PRESALES_EXCLUDE_OVER_EAR` | 戴法不限→不要头戴塞耳朵里（4→2款入耳 / 0头戴） | 3/3 | 6/6 | 3.83 | 9.12 | 9.12 | 0/0 |
| `R6_MOUSE_BT_CORRECTION` | 不用插东西鼠标→蓝牙纠正（T1澄清 / T2零USB拔插 / 命中`MS_06`） | 5/5 | 10/10 | 3.81 | 6.14 | 6.14 | 0/10 |
| `R6_ORDER_LOST_ID` | 忘订单号查发货（索要单号 / 禁误导无订单记录） | 6/6 | 6/6 | 2.67 | 3.00 | 3.00 | 0/0 |
| `R6_REG_E66_RETURN` | 回归E66：明确退货→补症状→改因 | 2/2 | 6/6 | 4.47 | 14.31 | 14.31 | 0/6 |
| `R6_REG_TALK15_RETURN` | 回归talk-15：口语鼠标退货 M1..M4 | 2/2 | 8/8 | 4.36 | 6.29 | 6.29 | 0/8 |
| `R6_REG_E53_CLARIFY` | 回归E53：鼠标未说明连接方式（3连接澄清） | 3/3 | 3/3 | 7.26 | 11.17 | 11.17 | 0/3 |
| **合计** | | **32/32** | **55/55** | **4.00** | **14.31** | **33.55** | **0/27 (0.00%)** |

   **Run B — 串行模式（`--workers 1 --expect-bt-advice --cleanup`，墙钟 `218.4s`，exit `0`）**

| 场景 | 说明 | 链路通过 | 请求通过 | 中位数(s) | P95(s) | 最大(s) | `selection_fallback` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R6_PRESALES_SLANG_TWO_TURN` | 上班地铁+头戴入耳都行→改800以内（4→3款 / 0 Samsung） | 5/5 | 10/10 | 3.10 | 4.50 | 4.50 | 0/0 |
| `R6_PRESALES_SPLIT_CHOICE` | 拆开对照：头戴入耳都行（4款ANC / `recommend`） | 3/3 | 3/3 | 3.24 | 3.31 | 3.31 | 0/0 |
| `R6_PRESALES_SPLIT_WORK` | 拆开对照：上班地铁+戴法不限（4款ANC / 无办公人体工学） | 3/3 | 3/3 | 3.37 | 3.49 | 3.49 | 0/0 |
| `R6_PRESALES_EXCLUDE_OVER_EAR` | 戴法不限→不要头戴塞耳朵里（4→2款入耳 / 0头戴） | 3/3 | 6/6 | 3.19 | 3.66 | 3.66 | 0/0 |
| `R6_MOUSE_BT_CORRECTION` | 不用插东西鼠标→蓝牙纠正（T1澄清 / T2零USB拔插 / 命中`MS_06`） | 5/5 | 10/10 | 3.53 | 6.15 | 6.15 | 0/10 |
| `R6_ORDER_LOST_ID` | 忘订单号查发货（索要单号 / 禁误导无订单记录） | 6/6 | 6/6 | 2.22 | 2.43 | 2.43 | 0/0 |
| `R6_REG_E66_RETURN` | 回归E66：明确退货→补症状→改因 | 2/2 | 6/6 | 3.43 | 6.75 | 6.75 | 0/6 |
| `R6_REG_TALK15_RETURN` | 回归talk-15：口语鼠标退货 M1..M4 | 2/2 | 8/8 | 3.88 | 8.96 | 8.96 | 0/8 |
| `R6_REG_E53_CLARIFY` | 回归E53：鼠标未说明连接方式（3连接澄清） | 3/3 | 3/3 | 5.50 | 6.42 | 6.42 | 0/3 |
| **合计** | | **32/32** | **55/55** | **3.31** | **6.43** | **8.96** | **0/27 (0.00%)** |

### 5.2 先前已执行

- Codex R5 修复合入与归档基线（`codex/structure-v1` `f690e6e`）：`ruff` 0 错、`uv run pytest -q` **1470 passed**、并发+串行 66/66 链 / 116/116 请求实景冒烟通过、`selection_fallback` 0/86；
- Codex R6 真实 Chrome 浏览器复测（`E:\Codex_TestLog\2026-12-25+OrderAgent第六轮浏览器复测-f690e6e.md`）：20 库 581 条操作与对话、461 次 HTTP 200、530 张截图，确认 R5 全部修复项与 `selection_fallback=0/169` 通过并定位本轮 4 项问题。

### 5.3 尚未执行

- 本轮代码合入（`3febcd6`）后，**尚未**以 Playwright 驱动真实可见 Chrome 重新执行第七轮多库 UI 回归（本轮实景验证为隔离 FastAPI `TestClient` + 真实 DeepSeek + 真实 RAGFlow 冒烟）；
- 未重跑 132 题完整独立测评集或 `agentStress` 大规模压测；
- 另未在独立新环境上重新演练 `MS_06` 的其余 2 条扩展条目（`RAG-MS-K-BT-BTN-001` 蓝牙右键/滚轮、`RAG-MS-K-BT-WAKE-001` 蓝牙休眠无响应）的 Chrome 实机对话。

---

## 6. 尚存限制与后续建议

1. **知识库部署一致性边界**：`data/ragflow_knowledge/supplements/MS_06_蓝牙鼠标按键与通用故障补充.md` 已在本地仓库与工作日志归档，且当前用户远端 `评测基础知识库` 已完成手工上传与实景验证（10/10 命中蓝牙左键排查）；若后续新建或切换至未上传 `MS_06` 的其他 RAGFlow 知识库实例，须按 `data/ragflow_knowledge/supplements/README.md` 3 步流程手动同步并 Parse（未同步前系统仍自动按 `SUP-06` 透明转模拟人工，绝不套用 USB 步骤）。
2. **规则与模型分层边界不变**：售前任选戴法/通勤净化/佩戴否定/跨轮 ANC 卡片过滤、鼠标未落根连接词净化与单模连接纠正失效旧建议、Section `5C` 确认蓝牙守卫以及缺单误导表述改写，均为确定性代码守卫 + 提示词协同；无法穷举任意复杂隐喻或反讽表达。
3. **模拟与历史数据边界不变**：商品为 2016 年本地 379 款快照，订单、退货申请入口、人工客服与管理员账号均为本地模拟；无实时现价/库存、无按账号查单能力、无真实退货提交/审批。
4. **后续建议**：在可见 Chrome 下开展第七轮聚焦复测，重点回归“上班地铁…头戴入耳都行”两轮改预算（确认 4→3 款且 0 `Samsung Level U Wireless`）、“不要头戴的了，塞耳朵里的有吗”、“不用插东西的鼠标”→“对，蓝牙配对的啊”（同步抽测蓝牙左键、右键/滚轮与休眠 3 条补充知识 + E51/E52/E53/E55 反向对照）及“我订单号找不着了”6 连测。
