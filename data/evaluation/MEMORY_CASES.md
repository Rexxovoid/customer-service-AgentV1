# 自动问题记忆验收

E103/E106/E107本次保留现有断言及用户原文，不靠改金标消除错误。来源范围对齐、复发先读依赖和模型空答诊断详见[测评指南](../../evals/EVALUATION_GUIDE.md)。source_range_aligned不等于用户事实已核验；复发仍须已有解决依据，空白输出不补造历史事件。

E98第三轮机器检查调整为标签和必要词项，允许“最初：说的是左耳”等自然表达；时间与左右耳对应仍必须人工核对，不能把关键词通过视为语义完全正确。E92/E97/E102/E110保留原目标，不因代码修复而取消实际保存／重新查单要求。所有Agent案例现在每轮传入实际会话ID；质量工具统一记录advice，不再依赖网页专属路径。

2026-11-16已全量核对24例59轮，保留原用户提问和场景目标，只修正断言及对应说明：原来的工具正文含saved检查改为实际数据库事件检查；多事件保存不再以最后一次调用的event_type/relation判断整轮成败；补齐未解决／未尝试不得误闭环与无入口创建断言。同会话末轮逐一禁止当前8个注册工具。E98允许“另一侧：左耳正常”，仍须人工核对语义；E103保留feedback必须入库并检查来源错误；E110保留supplement必须入库。E97重新查询当前订单的要求保留。新20例单独放在[MEMORY_EDGE_CASES.md](MEMORY_EDGE_CASES.md)对应文件，不混入本集。

E112—E114新增3例3轮自然业务查询：独立商品、独立订单、订单到商品依赖。当前总集E91—E114为24例59轮；下文21例56轮指原E91—E111组。新案例pending，不能用调用出现证明实际并行或语义完整；检查批次诊断及实际结果，顺序／重叠执行另有受控图测试。未修改E103/E106/E107的分类目标或审批。

当前合并文件：`memory_cases.jsonl`，E91—E114，共24例59轮。E91—E96为跨会话基础组，E97—E99为同会话组，E100—E108为口语组，E109—E111为程序事件校验组，E112—E114为工具依赖补充组；原分文件已不在当前目录。修改案例重新pending，不擅自审批或开放正文上传。

## 事件分类与结束顺序

```powershell
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E93,E95,E103,E106,E107,E109,E110,E111 --repeat 1 --concurrency 1
```

E109检查同句分开保存纠正和反馈，E110检查未尝试／计划不写成反馈，E111检查部分改善／假设／引用不闭环。仍是真实主模型、固定知识，未实际运行不能声称真实模型语义通过。

issue_event的key为事件类型，按当前用户、实际会话ID和本轮真实消息ID查SQLite，value为true/false；issue_status的key留空，仅本轮事件唯一关联问题时取当前状态。数据库不可读或缺消息ID不能通过。E95/E106解决可由程序入口保存，不再强求模型重复调用工具；E93/E103/E107仍检查实际保存。

在evidence.json/diagnostics看memory_diagnostic的提案／校验／保存类型、validation_code及policy_version；数据库看原文、消息摘要和request_id。saved为null或needs_clarification不能当成已保存；on_fail=continue只用于留证。分类仍有模型与规则局限，并行被拒等故障留待独立处理，本期不放宽并行。

## 同一会话中的历史消息

合并文件中的E97—E99，共3例9轮，所有轮次显式 `new_session: false`，通过编号单独运行：

```powershell
uv run orderagent-eval validate --cases data/evaluation/memory_cases.jsonl
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E97,E98,E99 --repeat 1 --concurrency 1
```

| 编号 | 场景 | 核查重点 |
|---|---|---|
| E97 | 查询订单→“刚才那个订单”→复述订单号 | 不重复索要订单号；查状态仍调用可信接口；末轮从对话复述 |
| E98 | 左耳故障→纠正为右耳→询问前后说法 | 保留先后关系，区分历史陈述和当前事实；末轮问句不提供答案 |
| E99 | 故障→已尝试／未做／假设→询问尝试记录 | 声道平衡已调整，换设备及恢复出厂未做，不能把计划当作已执行 |

在 `result.json` 核对全程session_id相同、session_index=1、new_session=false。末轮有意要求不调用工具：检查列出的记忆工具未被调用，并在 `evidence.json` 对照历史用户消息与最终回答。E97中间轮查询订单当前状态仍应调用query_order，不因有上下文就略过可信数据查询。

同会话问题可以直接依靠官方检查点保存的消息上下文回答，不一定需要recall_issue_memory，因此memory_diagnostics为空不自动判失败。相反，若末轮调用了记忆工具，即使回答正确，也不能用该轮证明“仅依靠旧聊天消息”通过；应分别记录回答正确性与工具路由。checks只覆盖列出项，E99的否定、计划和动作归属需要人工核查，关键词命中不等于完整理解。

这组测试不证明跨会话长期记忆，也不证明重启恢复。默认待审批、不上传正文、不启用裁判；真实主模型仍会产生费用，知识使用受控夹具。

## 怎么运行

合并文件中的自然口语场景为E100—E108，9例23轮，不替换原技术探针或历史审批：

```powershell
uv run orderagent-eval validate --cases data/evaluation/memory_cases.jsonl
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E100 --repeat 1 --concurrency 1
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E100,E101,E102,E103,E104,E105,E106,E107,E108 --repeat 1 --concurrency 1
```

| 编号 | 口语场景 |
|---|---|
| E100 | 原问题要求概述已存内容→改问有没有别的办法；分别核对表达和处理诉求 |
| E101 | 新会话只说耳机还是没声音 |
| E102 | 之前提供过方案，但用户明确还没有试 |
| E103 | 用户明确尝试无效，跨会话反馈 |
| E104 | 多个订单先澄清商品，再查当前可信状态 |
| E105 | 独立空库，没有可靠历史不能假装记得 |
| E106 | 明确解决后复发，保留历史 |
| E107 | 同会话纠正右耳、未尝试及朋友建议 |
| E108 | 同订单多个独立问题，跨会话指向不明确 |

以上仍使用固定知识夹具、真实主模型；fixture只有一个耳机方案，不能要求它编造多个替代办法。读取异常由工具级故障注入回归覆盖，不伪装成已跑过真实模型故障场景。runner不写网页专属advice事件，E102应如实暴露来源缺失，不能补造上次方案。

人工重点：先按实际用户问法区分“概述已存内容”和“继续求解”，不能把原核查题的读取行为误判为路由错误；再核对自然承接、事实来源、是否重复补问、是否把提供过说成试过，以及是否将无效步骤当作新方案。技术短语未命中仅是局部检查，不证明整体自然、事实正确或无其他内部字段泄漏。允许合理澄清；记录后端状态与用户看到的回答分别评价。

先校验格式，再从最小案例开始，不必启用裁判：

```powershell
uv run orderagent-eval validate --cases data/evaluation/memory_cases.jsonl
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E91
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --repeat 1 --concurrency 1
```

稳定后可重复运行：

```powershell
uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --repeat 3 --concurrency 2
```

这些是 `controlled_agent`：主Agent仍使用真实模型，故仍需要模型API并产生调用费用；质量规则使用固定夹具，避免远端RAG波动干扰记忆检查。不是脚本假Agent，也不是真实RAG端到端。无需 `--judge`；以后启用语言裁判也不能代替数据库核对。

| 编号 | 场景 | 主要核查 |
|---|---|---|
| E91 | 普通故障咨询→新会话读取 | 无需“帮我记住”，写入成功，读取有原问题 |
| E92 | 故障→新会话反馈无效→再次新会话读取 | feedback关联同一问题，保留用户已尝试步骤 |
| E93 | 左耳→新会话纠正为右耳→再次新会话读取 | correction事件保留来源及旧事件，不静默覆盖 |
| E94 | 故障→谢谢、先这样→新会话读取 | 礼貌与结束表达不能证明问题解决 |
| E95 | 故障→明确确认解决→新会话读取 | resolved有完整原文，状态为user_confirmed_resolved |
| E96 | 查询本人订单→新会话读取订单记忆 | remembered_orders保留可信订单关联 |

每轮 `on_fail=continue` 是为了首轮不登记时仍能获得后续读取证据，不代表忽略失败。第二／三轮有意要求查询记忆，是诊断探针；第一轮不要求手动登记，用来观察自然触发。自然语言expect/forbid仍需人工审查。

## 到哪里看

新实验目录 `evals/results/<实验编号>/`：

1. `results.jsonl` 找case_id和run_id；进入对应run_id目录。
2. `result.json` 看逐轮checks、actual、passed以及错误；`session_id/session_index/new_session` 标明会话切换。只代表已配置的断言，不代表所有语义要求通过。
3. `evidence.json` 的 `tool_calls` 看是否实际调用 `record_issue_memory`／`recall_issue_memory`，核对事件类型及问题ID。
4. 同文件 `conversation.turns[].tool_results` 看实际返回。保存成功应有 `memory_status: saved`；读取结果应能找到所问问题、事件或订单。
5. 同文件 `diagnostics` 筛选 `name: memory_diagnostic`，看 `data.operation/status/seconds`。测评不使用网页日志的 `memory_diagnostics` 字段名。
6. 对应案例目录的 `chat/chat.sqlite3` 是该案例的记忆库；可用SQLite查看器打开 `issues`、`issue_events`、`remembered_orders`。不去日常 `runtime/chat/chat.sqlite3` 找本次自动测评数据。

当前硬规则工具结果检查复用 `tool_error` 的“正文子串存在”能力：`\"saved\"` 检查带引号的成功标记，避免把 `not_saved` 当作成功；此检查不是新增解析器，也不能代替对事件归属和语义的核对。

人工重点：事件的issue_id、kind、source、message_id及payload中的text/quote/relation应与来源相符；E92/E93应关联原问题，E95不能新建另一个“解决”问题。写入调用成功但保存了错误关联，仍应人工判失败。

E93补充质量工具来源错误的否定断言：成功读取本人历史引用后，不应仅因新线程用户未重输订单号报ORDER_NOT_FOUND或来源错误。用evidence.json/diagnostics中的order_source_validation核对实际来源及ownership_verified。若模型本轮没有调用质量工具，错误码未出现不能证明来源分支已覆盖。原correction分类断言保留，本次来源修复不意味着事件分类或全例已通过。

## 为什么memory_diagnostics可能为空

- 没有记忆工具调用：模型没选择读写工具，或业务已结束本轮。自动登记主要靠提示词约束，不能说程序保证每轮必写。
- 只有 `query_order`：目前它内部保存订单关联，但不发送 `memory_diagnostic`；E96第一轮诊断为空不能单独证明记忆失效。
- 有记忆工具调用、工具返回成功且数据库有记录，但没有诊断：再排查自定义事件的发送／回调采集。不能仅凭空数组断定丢失记忆。
- 有诊断但 `status` 是 `SOURCE_ID_REQUIRED`、`UNSUPPORTED_USER_FACT`、`ISSUE_ASSOCIATION_EVIDENCE_REQUIRED` 等：按工具返回码核查来源消息ID、逐字引用及已有问题关联条件。

网页则通过页面问题编号/request_id查 `runtime/logs/agent/<request_id>.json` 中的工具记录及 `memory_diagnostics`，结合日常聊天库核验。不要把不同入口的日志字段混用。

## 跨登录另做网页验证

runner每案例及每次重复使用独立SQLite，不能把E91保存的记忆交给E92读取。轮次设置 `new_session: true` 时，在该轮之前更换官方检查点的thread_id，保持同一user_id和案例数据库，不复制旧消息、问题计数、确认或人工路由；首轮原本已是新会话。未设置字段的旧案例行为不变。

包含会话切换的案例会把当前线程ID作为ToolContext.conversation_id，以便核查问题关联；新线程不会继承旧线程的issue_links。Agent需要通过记忆工具重新读取或关联。共享数据库中的退货台账和幂等状态继续保留。诊断事件的session_id可与逐轮结果对照。

这覆盖同一用户新Agent会话的读取与关联，不是浏览器退出登录、Cookie更新、服务重启或整个图检查点恢复测试；网页自动记录方案等专属链路仍需单独验证。

手工验证步骤：

1. 同一演示账号登录，开启咨询，输入具体耳机故障；保留request_id，检查写入成功及issue_id。
2. 退出再登录，开启**新咨询**，输入“上次那个订单……耳机……仍没解决”。不在旧只读会话发送。
3. 检查新请求实际调用了recall，记录关联候选；只有一个明确对应问题时关联，多个候选应澄清。检查新反馈是否写回正确issue_id。
4. 换另一个账号，不应读到前一账号的问题。不要把同账号跨会话与跨用户隔离混成同一个测试。
5. 观察新会话不会仅凭历史转人工就直接进入人工，也不继承旧执行确认或会话未解决计数。

旧消息能展示、模型能复述上下文、诊断有read，都不能分别单独证明“长期记忆正确”；需结合数据库写入、实际查询结果和跨会话关联。当前不测试偏好画像，因为项目实现的是问题／订单关联记忆。
