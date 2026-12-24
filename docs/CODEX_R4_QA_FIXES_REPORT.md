# OrderAgent Codex R4 实机 Chrome 复测缺陷修复报告

> 更新日期：2026-12-24（Asia/Shanghai）· 基线分支：`codex/structure-v1`（复测基线 `9eb61ab` → 代码合入 `73c0adb`，`main` 基线 `bd91792` 未改动）
> 复测证据源：`E:\Codex_TestLog\2026-12-24+OrderAgent第四轮浏览器复测-9eb61ab.md`（真实可见 Chrome `159.0.8154.113`，Playwright 驱动，20 个独立本地库，392 条页面操作与对话、291 次聊天请求全部 HTTP 200、342 张截图、51 条模拟人工长会话；基线自动化 `1322 passed, 18 warnings in 580.97s`）。
> **重要边界声明**：商城商品目录仍为本地 `data/products.json`（379 条 **2016 年历史记录**），订单、退货申请入口与人工客服交接均为**本地模拟能力**，不含真实平台下单、实时现价/库存、正式退货提交/审批或真人工作台接入。

---

## 1. 修复总览、R3→R4 复测对照与 Git 分支演进

第三轮 6 组修复（`2e1a8d5`）合入后，第四轮 20 库真实 Chrome 复测确认：复杂退货耗时显著下降（主测同题组中位数 `10.65s → 4.84s`、P95 `18.29s → 8.27s`），主动降噪卡片混入被动隔音款、已有草案导致合成测试失分、窄屏表格横向溢出、退货原文误报**均未复现**。本轮剩余 3 项问题：

| 编号 | 级别 | 问题 | R4 实机复现与证据 | 本轮处置 |
| :---: | :---: | --- | --- | --- |
| **R4-1** | P0 | 多轮退货偶发 `RAG_SELECTION_ERROR`（`OutputParserException`）直接转人工 | 4 组退货共 44 次，38 次全通、**6 次意外转人工**：`returns-1 / E58-1-2`、`returns-13 / E66-13-2`、`returns-13 / E58-13-2`、`returns-14 / E58-14-2`、`returns-19 / E58-19-1`（串行单窗口**首句**）、`fresh-15 / E50-15-2`；其中 5 次在第二句补症状/改因时中断 | `fix/r4-rag-parser-and-mouse-clarify`（`e2f096a` → `7afe690`，合入 `5651cc5` → `73c0adb`）：受控 JSON 恢复扩展 + `fast_selector` → `selector` 单次有界降级 + 12 项脱敏诊断白名单 |
| **R4-2** | P1 | 鼠标左键故障未确认连接方式即给 USB 排查 | `quality-16 / E53-16-1`：用户明确“连接方式我还没说明”，回复直接建议拔插、换 USB 端口（仅附“此步骤仅适用于USB有线鼠标或USB接收器”），遗漏蓝牙用户下一步；其余 13/14 次完整补问含有线/接收器/蓝牙 | `fix/r4-rag-parser-and-mouse-clarify`（`e2f096a`，合入 `5651cc5`）：鼠标 USB-only 回复降级为连接方式补问 |
| **R4-3** | P1 | 登录框打开后焦点回跳账号栏，快速填表时密码明文落入账号框 | `focus-17`：打开后立即填 `demo`、聚焦密码框、110ms 后键入 `TEST`，**5/5 次账号变成 `demoTEST`、密码长度 0**；打开后等 150ms 再填 3/3 正常；根因指向 `chat.js` 打开后 50ms 聚焦账号框的定时器 | `fix/r4-login-focus-race-and-gitignore`（`7269970`，合入 `64cded5`） |

### 1.1 R3 修复项在 R4 的回归结果（均通过）

| R3 修复主题 | R4 实测结果 |
| --- | --- |
| 退货原文/日期误报（`purchase_date`、`wear`） | 未复现；模糊日期补问、签收晚于通知被拦、错误商品提示重选均正常 |
| 主动降噪卡片混入被动隔音款 | 原问 8 次 + 强调排除被动隔音 3 次均“共 4 款”，0 次出现 `Outdoor Tech Orcas` |
| 后台合成测试受已有草案影响 | 已有同主题与空白库各 3 次均 `64/64`（耳机无声组 4/4，上轮 0/4） |
| 390px 窄屏表格横向溢出 | 320/390/430 像素均为带标签堆叠卡片，溢出单元格 0 |
| 复杂退货时延 | 主测同题组中位数 `4.84s`、P95 `8.27s`、最长 `13.25s`（R3：`10.65s` / `18.29s` / `20.31s`） |

### 1.2 Git 分支图谱

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>9eb61ab (R3 归档 / R4 复测基线)"]
    B1["fix/r4-login-focus-race-and-gitignore<br/>7269970 (登录焦点竞争 + .gitignore)"]
    B2["fix/r4-rag-parser-and-mouse-clarify<br/>e2f096a → 7afe690 (#107 诊断白名单)"]
    M["codex/structure-v1<br/>64cded5 → 5651cc5 → 73c0adb<br/>ruff 0错 / 1356 passed (+34) / 102/102 真实冒烟"]
    B3["docs/codex-r4-qa-fixes-report<br/>本报告与 README 导航"]

    BASE --> B1 --> M
    BASE --> B2 --> M
    M --> B3
```

> 代码变动总计（`9eb61ab..73c0adb`）：**9 个文件、+2,669 / -50 行**（新增 2 个测试文件共 **+34** 项测试：`test_codex_r4_login_focus.py` 4 个测试函数含多场景 Node `vm` 运行时套件 + `test_codex_r4_rag_and_mouse.py` 30 项），零新增外部依赖，零修改既有测试断言，未改动 `runtime/`、`.env` 与 `main` 分支（`bd91792`）。

---

## 2. 多轮退货 `RAG_SELECTION_ERROR` 恢复与单次降级详解（`fix/r4-rag-parser-and-mouse-clarify` · `e2f096a` → `7afe690` → `73c0adb`）

### 2.1 现象与证据

| 用例 | 请求编号 | 耗时 | 触发句 |
| --- | --- | :---: | --- |
| `returns-1 / E58-1-2` | `95409a17a2ac416ca6b9f6b9caffef11` | 3.92s | 第 2 句：“补充一下，它的左键也点不动，这是新增症状，不是在改申请原因。” |
| `returns-13 / E58-13-2` | `ffe4072bff5f4a9ca1051260e7d80b97` | 3.77s | 同上 |
| `returns-14 / E58-14-2` | `40ac7d6f9cea4ce68eca0dea44fea8e4` | 4.81s | 同上 |
| `returns-13 / E66-13-2` | `3cb5aaf2c07140a2b487010d934bc53c` | 4.11s | 第 2 句：“之前描述补充一下：空格键也没有响应，但暂时不修改申请原因。” |
| `returns-19 / E58-19-1` | `308810e0413b45bb83be336ccc3d9d72` | 6.33s | **首句**（串行单窗口）：E58 申请原句 |
| `fresh-15 / E50-15-2` | `dc878a6523a34624b0d39bca17a10b61` | 5.51s | 第 2 句改因：“刚才的原因说得不准确，这次申请请按左耳无声处理……” |

- 6 次均记录 `OutputParserException · handle_return · handoff · RAG_SELECTION_ERROR`，页面提示“暂时无法核实可靠的售后处理依据”并进入模拟人工。
- 6 条触发句与其他库中**逐字相同且通过**的输入一致（如 E66 第 2 句另有 10 个库通过、E58 首句另有 13 个库通过），19 号库单窗口首句也复现，说明是模型输出的偶发格式问题，而非输入或多窗口并发导致。复测目录只有截图与 `pytest.txt`，`RAGFLOW_EVIDENCE_DEBUG` 关闭，无法还原每次的原始选规输出。

### 2.2 根因

- 6 条输入均通过 R3 新增的 `_can_use_fast_return_selector()`（无安全风险词、无排他信号），走 `fast_selector`（`thinking: disabled`、`json_mode`、`include_raw=True`）。
- DeepSeek 非思考 `json_mode` 偶发输出：空白内容、枚举漂移（如 `decision="return_eligible"`、质量可选字段填 `"not_applicable"`）、良性额外键（`excerpt`/`reasoning` 等）、`paragraphs: [1,2]` 形式段落、JSON 前带含 `{...}` 的说明文字等。旧 `_try_recover_raw_selection()` 未覆盖这些写法；直接抛出的 `OutputParserException` 也不会尝试从 `llm_output` 恢复。
- R3 的截断降级只在思考路径（`not fast`）生效。`fast_selector` 一旦解析失败，**0 次补救**直接抛 `RAG_SELECTION_ERROR` 转人工。

### 2.3 修复方案与边界分层

- **代码强制**（`src/orderagent/integrations/ragflow.py`）：
  1. **受控 JSON 恢复扩展**：`_extract_balanced_json_objects()` 按序提取所有平衡 JSON 对象，优先选含 `RuleSelection` 字段名的对象；良性额外键白名单新增 `reasoning`/`summary`/`remarks`/`document`/`document_name`/`excerpt`；质量可选字段（`last_advice_feedback`、`clarifying_slot`）的 `"not_applicable"`/`"不适用"`/`False` 归一为 `null`；`decision` 与 `handling` 同为 `return_eligible`/`basic_troubleshooting` 时纠正为 `applicable`，同为 `human` 且不适用时纠正为 `not_applicable`；空 `missing_information`/`unconfirmed_steps` 清洗；`P1`/`第1段` 及连续 `paragraphs: [1..N]` 转换为段落范围；`decision="applicable"` 且分块与段落范围合法时补 `applicable=true`。**仍保持** `RuleSelection` 直接构造的 `extra="forbid"`、严格整数段落、未知枚举拒绝与非白名单键拒绝。
  2. `_invoke_and_parse()` 对 `invoke` 直接抛出的 `OutputParserException` 也尝试用 `exc.llm_output` 恢复。
  3. **单次有界降级**：`fast_selector` 仅在 `OutputParserException`、`ValidationError`、`LengthFinishReasonError` 或 `RAG_SELECTION_TRUNCATED` 时，记录 `selection_fallback` 诊断并改用思考模式 `selector` **重试 1 次**；通用 `ValueError`、超时、鉴权错误不重试。降级结果仍走相同的 `RuleSelection` + 段落范围 + 原文证据校验；两次均失败时仍抛 `RAG_SELECTION_ERROR` / `RAG_SELECTION_TRUNCATED` 并转人工。正常成功路径仍为 **1 次 `fast_selector` 调用**，不回退 R3 的提速效果。R3 的思考路径截断 → `fast_selector` 降级保持不变。
  4. **脱敏诊断**：`selection_metrics` 新增 `selector_tier`、`finish_reason`、`raw_recovered`、`fallback_used`、`first_error_type`、`fallback_outcome`，`selection_fallback` 事件记录 `fallback_reason`、`original_tier`/`fallback_tier`、`original_thinking`/`fallback_thinking`、`first_error_type`、`first_finish_reason`，解析错误分类新增 `empty_content`。合入后实测发现网页 Agent 日志的 `RAG_DIAGNOSTIC_FIELDS` 白名单会丢弃这些字段（审查 `#107`），已在 `src/orderagent/web_routes/diagnostics.py` 补入上述 12 个标量字段并加测试，确认 `raw_content`、`reasoning_content`、`extracted_excerpt`、`messages` 仍被剔除；不记录密钥、用户隐私或隐藏推理。
- **提示词约束**（`order_prompt.yaml` `rag_selection_prompt`）：`return`/`return_policy` 任务省略或置空 4 个质量可选字段；`decision` 只能取 5 个枚举值，禁止填 `return_eligible`/`human`。
- **已知限制**：这是业务层新增的 1 次模型重试（与 SDK `max_retries` 无关），触发时该请求多一次思考模式耗时；空白输出或两次均违反 schema 时仍会转人工；思考路径自身的解析失败不额外重试。

---

## 3. 鼠标未说明连接方式时禁止只给 USB 排查（`fix/r4-rag-parser-and-mouse-clarify` · `e2f096a` → `5651cc5`）

- **问题现象**：`quality-16 / E53-16-1` 输入“我的电脑是Windows 11，鼠标左键失灵了，先怎么检查？连接方式我还没说明。”，返回 `advised`：“Windows 11下先拔下鼠标稍等再插回，换一个电脑USB端口；若经过集线器，改为直连电脑。此步骤仅适用于USB有线鼠标或USB接收器……”。同一输入其余 13/14 次返回“有线、USB接收器还是蓝牙”补问（如 `quality-18 / E53-18-1`）。
- **根因**：该次选规返回 `handling="basic_troubleshooting"` 与仅适用 USB 的步骤，绕过 `B16_RULE_CLARIFY` 与 `B09_NO_RULE_LOW_RISK_CLARIFY` 两个补问入口。选规后的唯一代码守卫是 R2 的未说明操作系统降级（`detect_assumed_unstated_os`），用户已说明 Windows 11，故不生效；`decide_quality_action()` 的 `B20_ADVISE` 无连接方式检查；原提示词只要求“追问连接方式时须含蓝牙”，未禁止直接给 USB-only 步骤。
- **修复方案与边界分层**：
  - **代码强制**（`src/orderagent/support_symptoms.py`）：
    1. `_USER_EXCLUDED_BLUETOOTH_RE` 加固：`(?<!是)不是` 防止“是不是蓝牙”误判为排除，新增 `不带`/`排除了`/`没有连`/`未连`；导出 `has_excluded_bluetooth()`。
    2. 新增 `detect_assumed_unstated_mouse_usb_connection(reply, user_context)`：用户既未说明连接方式（`has_known_connection` 为假）也未排除蓝牙时，回复命中 USB/有线/接收器/集线器/扩展坞/拔插/换端口等表达，且**未正向覆盖蓝牙**（“不适用于蓝牙”之类排除说明不算覆盖）即判定为 USB-only 假设。回复自带“仅适用于USB”限定语**不豁免**（这正是失败回复的写法）。
  - **代码强制**（`src/orderagent/tools/support_tools.py` `decide_quality_action()`）：在 `B20_ADVISE` 之前，仅当 `query.category == "mice"`、本问题尚未问过连接方式（`_already_asked_connection(ctx.asked_questions)` 为假，防止反复补问）且上述检测为真时，改走 `B16_RULE_CLARIFY`（`QualityAction.CLARIFY`、`missing_slot="connection"`、`clarification_reason="unstated_mouse_connection_usb_only"`、诊断 `reply_downgraded_to_clarify` / `UNSTATED_MOUSE_CONNECTION_USB_ONLY`），问句由 `build_connection_clarification_question("mice", known_text)` 生成（未知时问有线、2.4G/USB 接收器还是蓝牙；已知无线时问蓝牙还是 USB 接收器）。被拦下的 USB 步骤不计入已展示方案；用户补答连接方式后照常给对应排查。
  - **不受影响的对照**：`control-9 / exclude`（“确定不是蓝牙的”）仍直接给 USB 排查；`control-9 / multi`（同时问系统和连接方式）仍走原澄清路径并保持先问系统；明确说明有线/接收器/蓝牙、回复已覆盖蓝牙或与连接方式无关的排查均不触发。
  - **提示词约束**（`order_prompt.yaml` `rag_selection_prompt`）：鼠标故障在未说明连接方式且未排除蓝牙时，禁止直接返回仅适用 USB 有线/接收器的步骤（即使附“仅适用于USB”），须 `decision=missing_information`、`handling=clarify` 并同时问三种连接方式。
- **已知限制**：守卫只覆盖鼠标品类（非鼠标品类未启用）；USB/蓝牙表达识别基于确定性正则，不能理解任意改写；本问题已问过一次连接方式后（如用户答“不知道”）不再重复拦截，以免循环补问。

---

## 4. 登录框焦点回跳修复详解（`fix/r4-login-focus-race-and-gitignore` · `7269970` → `64cded5`）

- **问题现象**：`focus-17` 打开登录框后立即录入 `demo`、聚焦密码框、110ms 后键入无敏感含义的 `TEST`，5/5 次结果为 `password,username,demoTEST,0`（焦点被抢回账号框，密码框长度 0，未提交）；打开后先等 150ms 再填则 3/3 保持密码焦点。快速填表时存在密码以明文进入账号框的风险。
- **根因**：`src/orderagent/static/chat.js` `openLogin()` 在打开 `#login-panel` 后注册一个不受保护的 `setTimeout(..., 50)`，只要面板可见就无条件聚焦 `#username`，与用户已开始的输入竞争。
- **修复（代码强制，前端）**：
  1. 移除 50ms 延迟聚焦定时器；新增 `loginModalOpenSeq`、`loginModalInteracted`、`isInsideLoginModal()`、`cancelLoginFocus()`、`markLoginModalInteracted()`、`canAutoFocusLoginUsername()`。
  2. 首屏会话水合已完成（`sessionHydrated && !sessionReadyPromise`，即所有常规用户点击打开）时，在 `openModal("#login-panel")` 后**同步**聚焦 `#username`，不留定时器与竞争窗口。
  3. 水合仍在进行时（保留 R2 场景：已认证水合完成会先关闭登录框），改用受保护的 0ms 定时器；面板或输入框出现 `focusin`/`focus`/`input`/`pointerdown`/`keydown`、面板关闭、已认证、面板隐藏、打开序号过期、焦点已在面板内或输入值已变化时立即取消，不再抢焦点。
  4. `closeModal("#login-panel")` 递增 `loginModalOpenSeq`、重置交互标记、取消 `loginFocusTimer`，保留关闭后焦点还给触发按钮（触发元素不可聚焦时安全 `blur()`）。
- **`.gitignore`**：紧接 `!/docs/CODEX_R3_QA_FIXES_REPORT.md` 新增 `!/docs/CODEX_R4_QA_FIXES_REPORT.md`，其余 `/docs/*` 治理文档继续 Git 忽略。
- **测试**：新增 `tests/test_codex_r4_login_focus.py`（CSP/语法/FastAPI 静态资产/`.gitignore` 检查 + Node.js `vm` 受控时钟运行真实 `chat.js`），覆盖 50/110/150ms 快速登录 0 泄漏、水合中打开、无事件 `activeElement` 守卫、正常打开初始聚焦、关闭重开旧定时器失效、Esc 焦点归还与 `pointerdown` 取消。独立审查（`#101`）以同一 `vm` 脚本回放旧版 `9eb61ab` 的 `chat.js`，复现 `username / demoTEST / 密码为空`，新版全部为 `password / demo / TEST`。
- **已知限制**：以 Node `vm` 运行时测试和静态契约验证；未验证浏览器密码管理器自动填充，未在实体手机上复测。

---

## 5. 完整验证结果（区分本次实际执行 / 先前已执行 / 尚未执行）

### 5.1 本次实际执行

1. **各分支独立审查与合入前验证**：
   - `fix/r4-login-focus-race-and-gitignore`（`7269970`，Gate 1 独立审查 `#101` 通过，合入 `64cded5`）：以同一 Node `vm` 套件回放旧版 `9eb61ab` 的 `chat.js` 精确复现 `username / demoTEST / 密码为空`，新版全部保持 `password / demo / TEST`；`node --check src/orderagent/static/chat.js` exit 0、`ruff check` 0 错，分支关联测试 **52 passed**（审查独立复跑焦点/前端 4 套件 **19 passed in 2.13s**）。
   - `fix/r4-rag-parser-and-mouse-clarify`（`e2f096a` 合入 `5651cc5`；实测审查 `#107` 捕获网页日志 `RAG_DIAGNOSTIC_FIELDS` 丢失新诊断字段，追加 `7afe690` 合入 `73c0adb`）：`ruff check` 0 错，新增 `test_codex_r4_rag_and_mouse.py` 共 **30 项**（含 `summarize_rag()` 12 字段留存与敏感内容剔除测试），关联 16 套件既有测试 **561/561** 零回归，追加提交后关联测试 **82 passed in 53.26s**。

2. **代码合入 `codex/structure-v1`（`73c0adb`）后的全量静态与自动化验收**：
   - `uv run ruff check src tests` → **`All checks passed!`（exit 0）**
   - `node --check src/orderagent/static/chat.js` → **`exit 0`**
   - `node --check src/orderagent/static/admin.js` → **`exit 0`**
   - `uv run pytest -q` → **`1356 passed, 18 warnings in 348.12s (0:05:48)`**（较 R3 基线 `1322 passed` 净增 **+34** 项 R4 测试：`test_codex_r4_login_focus.py` 4 个测试函数 + `test_codex_r4_rag_and_mouse.py` 30 项；0 失败，0 跳过；18 条警告为既有上游 LangSmith 提示）。

3. **隔离临时库真实 FastAPI 实景冒烟（真实 DeepSeek `deepseek-v4-flash` + 真实 RAGFlow，隔离临时 SQLite/日志目录，`runtime/` 与 `evals/debug/` 零写入）**：
   - 3 轮合计 **48/48 条会话链、102/102 次真实请求 100% 功能通过**，**0 次 `RAG_SELECTION_ERROR`**、**0 次意外转人工**；实测捕获并由单次有界 `fast → thinking` 降级静默恢复 **13/13** 次真实 `fast_selector` `OutputParserException`（Run 1：3 次、Run 2：6 次、Run 3：4 次）；**15/15** 次 `E53` 鼠标左键故障完整补问涵盖有线 / USB 接收器 / 蓝牙；**6/6** 次 `control-9` 排除蓝牙对照直接给出 USB 排查步骤。

| 轮次 | 代码基线与模式 | 墙钟耗时 | 通过链 / 请求 | E58（3×3） | E66（3×3） | E50（3×3） | E53（×5） | control-9（×2） | 总体中位数 / P95 / 最长 | 实时降级恢复 |
| :---: | --- | :---: | :---: | --- | --- | --- | --- | --- | :---: | :---: |
| **Run 1** | `5651cc5` · `--workers 3` 并发 | 71.8s | **16/16** · **34/34** | 3/3（9/9，中位 6.61s / P95 11.85s） | 3/3（9/9，中位 5.25s / P95 10.54s） | 3/3（9/9，中位 4.84s / P95 9.56s） | 5/5（中位 4.77s / P95 5.52s） | 2/2（中位 5.01s / P95 5.37s） | **5.17s / 10.54s / 11.85s** | 3 次成功 |
| **Run 2** | `5651cc5` · `--workers 1` 串行 | 214.7s | **16/16** · **34/34** | 3/3（9/9，中位 5.76s / P95 10.33s） | 3/3（9/9，中位 6.36s / P95 9.73s） | 3/3（9/9，中位 4.73s / P95 10.74s） | 5/5（中位 5.06s / P95 5.18s） | 2/2（中位 6.67s / P95 6.98s） | **5.26s / 10.33s / 10.74s** | 6 次成功 |
| **Run 3** | `73c0adb` · `--workers 3`（白名单后） | 70.9s | **16/16** · **34/34** | 3/3（9/9，中位 3.99s / P95 9.61s） | 3/3（9/9，中位 6.38s / P95 10.71s） | 3/3（9/9，中位 4.37s / P95 11.17s） | 5/5（中位 5.90s / P95 5.95s） | 2/2（中位 6.28s / P95 6.68s） | **5.62s / 10.71s / 11.17s** | 4 次成功 |

   - **Run 3 全量 34 份 Agent 日志脱敏与诊断审计**：`fast_1call_ok=27`、`fallback_ok=4`（`E50#2 t1`、`E58#3 t3`、`E66#1 t2`、`E66#2 t3`，4 份日志均完整持久化 `first_error_type: "OutputParserException"`、`first_finish_reason: "stop"`、`original_tier: "fast"`、`fallback_tier: "thinking"`、`fallback_used: true`、`fallback_outcome: "succeeded"`）、`fallback_fail=0`、`error_codes=0`、`unhandled_errors=0`、`leaks=0`（0 条 `raw_content` / `reasoning_content` / `extracted_excerpt`）。（注：另 3 条 `E50` 第 3 轮直接读待确认状态，不触发 RAG 选规；冒烟脚本的裸字符串 grep 因匹配到上述 4 份已恢复日志中的 `first_error_type: "OutputParserException"` 而给出告警提示，实际 4 条均 HTTP 200、`awaiting_confirmation`、`fallback_outcome="succeeded"`、`error_code=None`。）

### 5.2 先前已执行

- Codex R3 修复合入与归档基线（`codex/structure-v1` `9eb61ab`）：`ruff` 0 错、`uv run pytest -q` **1322 passed**、7/7 真实冒烟通过；
- Codex R4 真实 Chrome 浏览器回归（`E:\Codex_TestLog\2026-12-24+OrderAgent第四轮浏览器复测-9eb61ab.md`）：20 库 392 条操作、291 次 HTTP 200、342 张截图，确认 R3 修复项未复现并定位本轮 3 项问题。

### 5.3 尚未执行

- 本轮代码合入后，**尚未**以 Playwright 驱动真实可见 Chrome 重新执行第五轮多库 UI 回归（含登录焦点手动速度、密码管理器与实体手机）；
- 未重跑 132 题完整独立测评集或 `agentStress` 大规模压测。

---

## 6. 尚存限制与后续建议

1. **规则与模型分层不变**：`fast_selector` → `selector` 降级仅 1 次，触发时该请求会多一次思考模式选规耗时；两次都无法解析仍转人工。受控 JSON 恢复与鼠标 USB-only 守卫均为确定性规则，不覆盖任意语义改写；最终回复措辞忠实度仍属提示词约束。
2. **登录焦点**：未覆盖浏览器密码管理器自动填充，普通手动速度下的原发生率未知，未在实体手机上复测。
3. **模拟与历史数据边界不变**：商品为 2016 年本地快照，订单、退货入口、人工客服与管理员账号均为本地模拟；退货按整单幂等，后台台账暂无独立原因列。
4. **后续建议**：在可见 Chrome 下做一次聚焦复测——E58/E66/E50 多轮退货各 ≥10 轮（观察 `selection_fallback` 触发率与降级耗时）、E53 鼠标左键 ≥10 轮、`control-9` 对照、登录框 0/50/110/150ms 快速填表；排障时可临时开启 `RAGFLOW_EVIDENCE_DEBUG` 以保留选规原始输出。
