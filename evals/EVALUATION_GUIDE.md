# 测评操作指南

## 合成咨询回放

在正在使用的仓库启动网页，进入 `/admin`，点「运行 160 条合成测试」。也可在同一目录执行 `uv run orderagent-evolve rehearse`。两者使用相同的经验库配置。无需勾选 DeepSeek，不调用云端。

- [问题集](evolution_cases.json)覆盖耳机、鼠标、键盘 16 组故障。每组 `samples` 是 6 位模拟用户的口语咨询，`holdout` 是 4 条不同的留出问法。`focus` 是测试检查的回复重点。两组不要重复。
- 回放把 96 条生成样本交给现有演化引擎，持久化合成草案和运行记录。真实对话、解决率、转人工率和排序权重不增加。每组仅有 6 位模拟用户，若 `EVOLUTION_MIN_USERS` 高于 6 就无法新建这些草案。重复运行按指纹更新，已审核和手动编辑的正文保留。
- 「最近合成测试」展示 64 条留出问法的检索结果。新草案按假设发布后的检索计算，已有同主题记录仅检查当前能否命中原记录。「试填精简建议」只改页面输入框，刷新即可放弃。「保存并更新线上话术」会修改已发布经验。
- 「发布前对比」会重新检查编辑后的内容。合成草案还需命中该组全部留出问法。发布会影响实际客服，回滚会撤下应用内经验。已导入云端的副本需单独维护。命中率不能证明解决率或模型一定采用。

### 查看修改前后哪些问法能命中

在调试台选择「已发布」，找到对应经验。可以手动修改口语别名，或在有建议时点「试填精简建议」。点「发布前对比」，查看逐条结果。例如原来的别名只有“没声音”，修改后增加“不出声”，就可以检查“刚拆的耳机右边一直不出声”是否从未命中变为命中。

- 比较的是同一份知识和权重下，当前已发布版本与本次编辑假设生效后的结果。命中其他经验、仅要求澄清都不算命中本条。草案尚未发布时，修改前命中本条的数量为零。
- 买家咨询产生的经验按品类和症状关联固定合成问法，只作参考。没有对应问题集时仍可进行常规审核。合成草案沿用生成时绑定的问法，发布门槛不变。
- 预览不保存。修改内容后需重新对比。若只是检查结果，刷新即可放弃编辑。需要上线时再审核保存。
- 仅想跑回归时，用 `uv run pytest -q tests/test_rehearsal.py tests/test_web.py::test_web_admin_evolution_rbac_and_workflow`。测试在临时库走自动分析、试算、发布、匹配、回滚和管理员授权。RAGFlow 与选择模型使用固定替身，不写运行库。

## E103/E106/E107来源、复发和空答

使用`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E103,E106,E107 --repeat 2 --concurrency 1`。E103保留整轮不得出现UNSUPPORTED_USER_FACT及feedback实际入库断言；source_range_aligned说明两个原文范围被对齐，未接受摘要。E106复发阶段按先读／核验／保存／质量顺序检查实际事件及批次，不能以提高图步数掩盖无效往返。E107空答不再当作普通成功；在evidence诊断查model_output_diagnostic的结束原因与用量，无结束原因不能认定截断。

单候选历史现在包含最多20个事件和5条方案，不必反复读同一详情；不会自动选定多候选或恢复图。工具策略版本为tool-execution-v2，历史实验不迁移。本次真实主模型测试使用固定知识夹具，不能替代真实RAG或所有自然语言要求的人工审核。

## E92/E97/E98/E102/E110修复复测

运行`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E92,E97,E98,E102,E110 --repeat 1 --concurrency 1`。每轮ToolContext.conversation_id等于实际thread_id，issue_event与issue_status按用户、会话和消息ID共同核对，单会话也可以登记关联与已给方案；切换仍保留案例数据库、不恢复旧图。

看memory_diagnostic中的write与provided_advice分别核对用户事件和实际建议；source_failure_reasons定位原文摘录问题。E98机器仅检查格式标签、左右耳/正常词项及工具边界，必须人工确认最初左耳、改为右耳、左耳正常的时间关系；不把“最初：说的是左耳”误判为失败，也不把词项通过当语义证明。E102应读取真实已给方案，不以重新查询知识冒充回忆；E110未尝试补充必须实际保存。

## 记忆极端场景独立集

新增`data/evaluation/memory_edge_cases.jsonl`（E115—E134，20例51轮），说明见[极端场景清单](../data/evaluation/MEMORY_EDGE_CASES.md)。先用`uv run orderagent-eval run --cases data/evaluation/memory_edge_cases.jsonl --ids E115,E116,E117,E118 --repeat 1 --concurrency 1`核查。受控模式使用真实主模型和固定知识夹具，不能替代真实RAG验证；本次没有实际执行真实模型测试。

memory_cases已全量核对24例59轮的断言，未改用户原文、业务实现或历史报告：工具正文含saved改查本轮数据库事件，不以最后一次记忆调用的类型代替整轮事件；补齐无入口创建、未尝试／礼貌不得误解决及当前8工具的禁止调用检查。E98允许“另一侧：左耳正常”；E103保留feedback必须入库并检查来源错误；E110保留supplement必须入库。最新实验中E110是未调用写入而非原文校验错误，不能与E103归为同一根因。真实未保存的事件仍应判失败，不修改金标迎合结果。

## 工具并行与依赖顺序

E112—E114增加独立商品、独立订单及订单到商品依赖场景，默认pending且未授权正文上传。运行：`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E103,E106,E107,E112,E113,E114 --repeat 1 --concurrency 1`。它们使用真实主模型和固定知识夹具，未在本次修改中实际运行，不等同真实RAG验证。

查看事件`tool_execution_diagnostic`和逐轮状态`tool_execution`：batch_preflight是整批预检，tool_rejected表示未执行，tool_execution是实际调用结果；policy_seconds不是业务耗时。确认next_tools、实际记忆保存结果、下游读取及数据库事件；写入失败可继续业务，不等于记忆已更新。E103/E106/E107的分类与并行错误分别归因。

本轮新增的工具路由案例只自动检查显式工具出现和无申请创建；目标齐全、自然回答及调用顺序仍须人工检查，不能自动认定通过。真正同时执行和依赖批次零副作用由`tests/test_tool_execution_policy.py`通过官方图及Barrier受控回归验证。`--concurrency`控制跨案例并发，不控制工具批次并发。订单级幂等继续由原数据库实现。

## 自动问题记忆

事件程序校验组：`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E93,E95,E103,E106,E107,E109,E110,E111 --repeat 1 --concurrency 1`。合并24例59轮，issue_event／issue_status直接查本轮当前用户的数据库事件／唯一问题状态。解决可由程序结束入口保存，不要求重复模型调用；其余分类不能只看参数合法。审计看memory_diagnostic及payload.event_validation。自然理解与并行故障仍需真实模型验证，不把有限规则当成通用语义分类器。

历史订单来源修复可重点复测E93：`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E93`。在evidence.json/diagnostics查order_source_diagnostic，核对source、error_code及ownership_verified；历史记录只定位候选，质量工具仍校验当前归属。来源与事件分类分开评价，不能因为不再报ORDER_NOT_FOUND就宣称E93完全通过。

自然表达组 `data/evaluation/memory_cases.jsonl`（E100—E108，9例23轮）区分“查看已存内容”与“继续求解”，覆盖跨会话延续、多候选、未尝试／明确无效、纠正／复发和空历史。先跑 `uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E100`。不默认开裁判，不变更审批或上传权限；关键词断言之外的自然程度及事实归属需人工核查。详见[记忆验收说明](../data/evaluation/MEMORY_CASES.md)。

合并文件中的同会话组为E97—E99，3例9轮，全程不切换thread_id；覆盖订单指代、症状纠正、已尝试与否定／假设区分。运行：`uv run orderagent-eval run --cases data/evaluation/memory_cases.jsonl --ids E97,E98,E99 --repeat 1 --concurrency 1`。这组末轮主要检查不调用记忆工具时能否复述历史消息，memory_diagnostics为空可以正常；不代表长期记忆失效。操作及人工核查见[记忆验收说明](../data/evaluation/MEMORY_CASES.md)。

当前 `data/evaluation/memory_cases.jsonl` 已合并E91—E114，共24例59轮，原E91—E96为6例16轮基础组。运行与人工核查见[记忆验收说明](../data/evaluation/MEMORY_CASES.md)。先跑E91，再按ids选择组；无需开启裁判。案例使用真实主模型＋固定知识夹具，每案例数据库隔离；`new_session: true` 的轮次更换thread_id，保留用户和记忆库但不带旧消息。结果逐轮保存session_id/session_index/new_session，诊断关联session_id。查看 `evidence.json` 的记忆工具结果及 `memory_diagnostic` 事件，并核对案例目录下 `chat/chat.sqlite3`。浏览器跨登录和重启仍需另行验证。

## RAG混合权重对照

`--vector-weight`支持live_rag及live_agent，范围0—1（拒绝NaN/Infinity），不填使用0.5，与日常网页/终端默认一致；显式指定需完整远端RAG配置，不支持controlled_agent夹具。参数覆盖只影响当前测评的隔离配置；官方SDK直接接收vector_similarity_weight，无新增模型、重排或重复检索。三次运行使用同一案例集与知识版本，只改变权重，阈值仍0.3、top_k仍64、page_size仍5：

```powershell
uv run orderagent-eval run --cases data/evaluation/rag_retrieval_cases.jsonl --vector-weight 0.3 --repeat 3 --concurrency 1
uv run orderagent-eval run --cases data/evaluation/rag_retrieval_cases.jsonl --vector-weight 0.5 --repeat 3 --concurrency 1
uv run orderagent-eval run --cases data/evaluation/rag_retrieval_cases.jsonl --vector-weight 0.7 --repeat 3 --concurrency 1
```

完整Agent验收使用同一参数（会调用真实主模型和规则选择模型，费用及耗时高于纯检索）：

```powershell
uv run orderagent-eval run --cases data/evaluation/rag_acceptance_cases.jsonl --vector-weight 0.5 --repeat 3 --concurrency 1
uv run orderagent-eval run --cases data/evaluation/rag_acceptance_cases.jsonl --vector-weight 0.7 --repeat 3 --concurrency 1
```

完整验收可按原规则增加--judge，但纯检索仍不能加。权重作用于本次质量/退货的RAG检索，不修改LLM温度、推理强度、确认及幂等；无工具检索的轮次不会凭空增加请求。

每次产生独立实验目录。experiment.json、案例result.json和精简索引记录vector_similarity_weight，report.md的检索排名区展示实际权重；候选正文仍只保留在evidence.json。比较规则命中、误召回和耗时，不以分数提高判定胜出；未审核金标仍为unjudgeable。0/1作为接口合法端点，不将其描述为所有服务后端的严格纯词项/纯向量召回。历史实验不改写，远端版本变化时需记录后重新对照。

新实验的`report.md`增加“检索问句与候选排名”：按案例运行及每次检索展示实际发送的question、相似度阈值、返回顺序、文档、分块ID、相似度及本地过滤状态。完整正文仅保留在案例`evidence.json`；报告链接到该文件，不在索引重复正文。排名仅针对服务实际返回的候选，不包含阈值以下结果，不是全库排名。空返回明确显示0条，不等于全库无答案。旧记录缺失问句或阈值时显示未记录，不根据案例原话猜测；本次不追改历史报告，也不自动降阈值复查。

更新：2026-11-06。本文负责测评操作，不重复定义业务规则；当前边界见[规则规范](../docs/rules.md)，职责和修改清单见[边界维护分工](../docs/boundary-maintenance.md)。原evals/README.md已更名为本文件。

## 案例与执行方式

复用现有create_order_agent与官方LangSmith evaluate，不操作日常runtime数据库、不覆盖旧实验。

| 案例文件 | 当前范围 | 用途 |
|---|---|---|
| `data/evaluation/cases.jsonl` | E01—E20，20条 | 主要业务、异常与真实RAG观察 |
| `data/evaluation/optimization_cases.jsonl` | E23—E30，8条 | 意图、补信息、日期和目标商品 |
| `data/evaluation/confirmation_cases.jsonl` | E31/E32，2条 | 句末标点确认、无效确认、幂等 |
| `data/evaluation/multiturn_cases.jsonl` | E33—E42，10条31轮 | 意图切换、权限、确认、更正、清零和持久幂等；全部待审批 |

审批状态以文件为准。主集E05/E06/E13最近修改后需重新审批；不因当前答案错误就把金标改成错误答案。测试题和参考答案不得导入知识库。

```powershell
uv sync --locked

# 格式校验，不调用模型。
uv run orderagent-eval validate

# 单条探索；不加--judge不调用评分模型。
uv run orderagent-eval run --ids E01
uv run orderagent-eval run --ids E01 --judge

# 重复与并发；每个案例的多轮仍顺序执行。
uv run orderagent-eval run --ids E05,E06,E13,E15 --repeat 3 --concurrency 2 --judge
uv run orderagent-eval run --cases data/evaluation/confirmation_cases.jsonl --repeat 3 --concurrency 2
uv run orderagent-eval run --cases data/evaluation/optimization_cases.jsonl --repeat 3 --concurrency 2

# 新多轮集：先校验，再单案例人工核对，最后批量重复。
uv run orderagent-eval validate --cases data/evaluation/multiturn_cases.jsonl
uv run orderagent-eval run --cases data/evaluation/multiturn_cases.jsonl --ids E33
uv run orderagent-eval run --cases data/evaluation/multiturn_cases.jsonl --repeat 3 --concurrency 2 --judge
```

repeat范围1—10，concurrency范围1—4，默认均1。LangSmith默认无云端上传；Langfuse由独立开关控制，见下文。模型调用仍产生供应商用量。裁判读取QIWEN_API_KEY、QIWEN_BASE_URL、QIANWEN；默认模型qwen3.8-flash，SDK重试1次、超时30秒、输出预算2000。裁判失败不改变业务硬规则结论。

## Langfuse追踪

本地案例编号字段仍为 `run_id`；传给LangGraph的追踪metadata统一映射为 `eval_run_id`，Langfuse中据此查找，值保持相同。不要把固定案例编号放入 `metadata.run_id`：当前LangGraph将其用于运行恢复，会把后续用户消息当成同一次运行重入，导致直接返回旧结果。历史实验不改写，重新运行产生新记录。

设置 `LANGFUSE_ENABLED=true` 并配置三个 Langfuse 变量后，原测评命令即可附加官方回调追踪，无需 `--upload`。该参数仍专指现有 LangSmith 上传，未明确需要时不要添加。关闭 Langfuse 使用 `LANGFUSE_ENABLED=false`，默认即关闭；系统环境变量优先于 `.env`。

来源分别为 `eval_controlled_agent`（固定知识夹具）、`eval_live_agent`（实际Agent及配置知识源）、`eval_live_rag`（实际RAG检索/选择）。网页为 `web_chat`，终端为 `terminal_chat`。实际配置知识源及诊断一并记录，不因云端出现追踪就认定真实RAG通过。

每次案例执行有独立 `run_id` 和会话标识，保留 `case_id`。CLI为同案例分配线程安全的 `repetition_index`（从1开始的调度进入顺序，不是完成顺序）；直接调用 `execute` 未传入则为 `null`。每轮有独立 `evaluation_turn` 父observation、`request_id` 和 `turn`，内部复用官方模型/工具回调。通过 `experiment_id` 关联各案例追踪与独立的 `evaluation_experiment` 总览，不把整场并发实验挤成一个巨大trace。`experiment.json` 和案例追踪记录代码版本、数据哈希和模型配置摘要；没有commit信息时为null。

默认只上传结构与白名单摘要。显式断言评分为 `automatic.explicit_hard_rules`，已有五维评分为 `model.维度名`，关联案例observation；没有断言或没有有效评分时不伪造分数，裁判异常通过 `evaluation_result` 元数据展示。人工结论仍在本地 `human_review.csv`，不自动上传或冒充人工金标。RAG事件在对应轮次下补充，不重复生成整条调用链；`original_stage_seconds` 是原始阶段用时，`summary_generated_after_execution=true` 表示该摘要在收集后生成，其span耗时不替代阶段耗时。

可选正文上传需同时满足：`LANGFUSE_ENABLED=true`、`LANGFUSE_CONTENT_ENABLED=true`、案例 `mode=controlled_agent`、`review_status=approved`、`content_upload_approved=true`。审批标记需要你先核对这份模拟数据可上传，不能自动批量设true。现有案例默认没有授权。网页、终端、live_agent及live_rag原文不在本次范围。

新运行在 `approved_evaluation_content` 下按轮创建 `approved_evaluation_turn`。打开节点的Input查看user，Output查看answer、tools、knowledge_evidence和checks，metadata.turn区分轮次。专用展示节点是在执行后生成，不能把其span耗时当作模型/工具原始耗时；实际调用树仍由官方回调记录。

tools保留名称/ok/action/code和按字段筛选的必要结果：订单状态与商品摘要、商品资料及参数证据分组、排查/退货回复与缺项，不包含物流单号、联系方式或完整工具返回。knowledge_evidence仅取本轮实际查询主题的质量知识或退货规则，包括摘录、适用条件、来源分块和处理方式；不因旧状态残留就把上次退货规则当作本轮质量依据。没有查询时不补造知识证据。

不上传原始异常、完整消息历史/状态或隐藏推理。已知密钥、业务ID、邮箱、手机号及敏感标记行做二次过滤；正则不能识别所有自然语言个人信息，人工内容审批仍是必要条件。整个案例正文超过128KiB不静默截断，记录 `over_budget_local_preserved`。新格式 `turn_io_v1` 使用父observation ID、逐轮序号、总轮数及SHA256检查完整性，兼容旧metadata.review_content的回读。云端仅为审查内容，不是完整SQLite或执行现场备份。

上传排队记录为 `queued_not_verified`，得到trace ID或flush不代表完整保存。可运行：

```powershell
uv run orderagent-eval verify --result evals/results/实验目录名
```

该命令使用官方分页API回读内容并重新计算SHA256，保存 `langfuse_verification.json`；缺字段、解析/网络失败或摘要不一致都不记为验证成功，不改变业务与评分。默认关闭正文时出现unavailable是预期结果。正文送达检查不证明所有模型span或score均送达，也不能证明业务正确。

你声明的Hobby套餐可用 `LANGFUSE_PLAN=hobby` 记录，套餐不是由代码自动推断。官方当前说明Hobby的数据访问窗口为30天，访问窗口与服务端删除策略不同：[官方说明](https://langfuse.com/faq/all/data-access-vs-data-retention)。项目不设置保留期限，不配置云端删除，不自动清理任何本地实验、详情或SQLite；所有文件由你自行决定删除。云端不作为永久存储承诺。

追踪服务不可用不改变硬规则和业务状态。上传异步进行，不保证网络异常或退出时记录完整；含无法脱敏事件、链接或状态正文的原始span不导出，异常分类另以安全摘要保留。因此网页中缺少某个span不能直接判为业务没有执行。v3结合本地 `result.json` 的调用摘要与 `evidence.json` 核对；旧实验仍使用原有trace/events字段。

## 先审批案例，再评审结果

1. 打开对应JSONL，核对用户、订单、知识来源、初始状态、输入、expect、forbid、checks和reference。
2. 确认规格后将review_status改为approved；改过的案例重新pending。pending可以探索运行，不能称为人工验收通过。
3. checks是实际机器断言；expect/forbid中未转成断言的要求仍需人工或模型评审。
4. E18/E19需核对远端文档与前提，填写relevant_documents。只有approved且有相关文档金标才计算文档Hit@5；它不是答案正确率。真实RAG模式当前不运行语言裁判。

修改JSONL后校验格式并更新独立manifest字节数/SHA256。实验会另存实际数据快照和哈希，不拿旧清单冒充新版本。若VS Code提示磁盘较新，先Compare，不能用旧缓存覆盖新案例。

## 结果与人工评分

### 纯RAG检索性能

`data/evaluation/rag_retrieval_cases.jsonl`提供E67—E90共24条，派生自E43—E66首轮输入，不是新增24道独立题。模式为`live_rag`且`retrieval_only=true`：沿用官方SDK、知识库/助手绑定检查、检索参数及候选过滤，检索后停止。不执行主Agent、规则选择或裁判，不办理售后；RAGFlow服务端仍可能执行Embedding/重排，不能以本地model_calls=0推断服务端零成本。

```powershell
uv run orderagent-eval validate --cases data/evaluation/rag_retrieval_cases.jsonl
uv run orderagent-eval run --cases data/evaluation/rag_retrieval_cases.jsonl --ids E67,E75,E83 --repeat 1
# 检查上述三例后，再重复全部案例观察性能：
uv run orderagent-eval run --cases data/evaluation/rag_retrieval_cases.jsonl --repeat 3 --concurrency 1
```

需要RAGFLOW_API_URL、API_KEY和正确绑定；不回退本地JSON。全部为纯检索时无需DEEP_API_KEY，实验配置不初始化模型；`--judge`明确拒绝（混合数据含纯检索也拒绝），要测答复请用原rag_acceptance_cases.jsonl。`validate`只检查格式，不访问服务器。

| 位置 | 含义 |
|---|---|
| `diagnostics.stage=binding_metrics` | 名称查询及助手绑定检查的客户端耗时，与检索分开；失败单列 |
| `diagnostics.stage=retrieval_metrics` | 官方retrieve请求的客户端耗时，含网络/服务端处理/响应解码；不等于向量库内部耗时 |
| `raw_candidate_count` | SDK实际返回页的分块数，不是top_k或服务器总命中数 |
| `nonempty_candidate_count` / `filtered_candidate_count` | 前5窗口非空数、按既有规则过滤/分块ID去重后的数量 |
| `summary.json → overall.retrieval` | 完成/失败请求数、成功请求P50/P95、绑定P50/P95、候选均值、金标覆盖和命中率 |
| `hit_at_5` / `filtered_hit_at_5` | 原始前5非空候选/过滤后候选中，是否至少命中一个正例文档名称 |

请求失败时计数为null，不伪造0；正常返回空列表计0。绑定失败不假装发送过检索请求。成功时延分位数不包含失败请求，失败数仍保留在报告及计划分母。整例target_seconds还包含初始化等，不能代替独立检索耗时。少量样本的P95不代表容量。

命中只对`approved`且有`relevant_documents`的正例计算；当前24条均pending，运行可观察耗时，但labeled_runs=0、hit_at_5_rate=null是正常的。先人工核对远端真实文档名（包括_v3等后缀）和题目依据再审批。排除规则/无技术答案题保持空正例，不自动判断“无文档就是正确”。该指标不是Recall@K、证据完整性、规则适用性或最终业务正确率，多轮题的派生请求只测第1轮快照。

候选正文继续只在本地evidence.json的唯一diagnostics中保留（查stage=retrieved）；纯检索不经过规则选择，因此不会生成规则选择的rag_evidence现场文件。索引和Langfuse只增加数字/状态摘要，不开放live_rag正文上传。不增加自动清理、缓存、业务重试或并发检索竞速。

RAG开发验收补充集为`data/evaluation/rag_acceptance_cases.jsonl`（E43—E66，24例30轮），按三类各8题组织。逐题文档/规则、适用条件、预期动作、必须项、禁止项及技术不可判定标注见`data/evaluation/RAG_ACCEPTANCE_24.md`。先按`data/RAG_IMPORT_GUIDE.md`同步远端并检查候选，再使用现有validate/run/compare流程；本次没有新增评分器或框架。案例全部pending、live_agent，当前内容上传边界不开放live_agent；看正文可用受控本地RAG调试。正例、应排除规则与无技术来源分别判断，不将无答案题当作检索命中文档正例。

每次生成`evals/results/时间-随机编号/`，不覆盖历史：

| 文件 | 内容 |
|---|---|
| `experiment.json` | 代码/数据指纹、版本、模型配置和实验参数 |
| `cases.snapshot.jsonl` | 当次案例快照，不受后续案例编辑影响 |
| `results.jsonl` | storage_version=3精简索引、检查摘要、评分、耗时、detail_path、证据哈希及Langfuse关联；无正文/完整状态/trace |
| `summary.json` / `report.md` | 指标、失败归因、耗时和重复分布 |
| `E编号-运行编号/result.json` | 结论、完整逐轮断言、状态变化、错误分类、调用/用量摘要、裁判诊断和证据引用 |
| `E编号-运行编号/evidence.json` | 一份必要逐轮正文、工具参数与结果、绑定/幂等状态值、完整诊断事实、裁判实际请求配置及提示词 |
| `human_review.csv` | 本次实验的独立人工评分表 |

先核对knowledge_source、initial_state、逐轮checks.actual和state_changes，再通过evidence_pointer查看证据。`conversation.turns`含用户、回答、工具结果及知识依据，`tool_calls`含参数，`state_values`保存绑定和幂等记录，`diagnostics`保存单份诊断事实。建议先不看裁判分数，独立作人工判断。

存储分工与兼容：runner产生执行记录及唯一compact-v1输入，evaluators记录实际裁判请求配置和诊断；report在执行与评分完成后写v3归档，再由同一结论产生索引、汇总和人工CSV。Langfuse在归档前消费内存中的官方回调及已批准正文，不从精简结果重建调用链，也不重跑Agent或裁判。compare仍读取索引；旧格式仍可汇总和人工对比，不批量迁移历史。

退货原因/事实更新核查：在工具参数中检查reason_update、reason_quote及reported_facts.relation/replaces_quote；新增症状不等于修改原因或新建独立问题。查看return_application_revision、return_confirmation_payload及return_information_history的证据引用，确认旧绑定失效、历史来源保留且仍未核验。申请与陈述待澄清分别看return_reason_update_pending和return_information_pending。E38保持原业务预期，不通过改写历史失败或放宽确认来“修复”测评；脚本模型回归只能验证给定参数下的程序行为，语义提取仍需真实模型复测。

v3不持久化整棵执行树的inputs/outputs或每层消息历史；同一工具结果优先artifact，没有时才取content。诊断分类仅引用同一diagnostic_id；逐轮诊断关联turn/request_id。`trace_summary`只记录实际模型/工具回调摘要；Token缺失为null，不能由此推断SDK底层HTTP尝试次数。失败轮保留用户输入及可获取的部分工具证据，不补造未返回的回答。HTTP异常仅保存状态码和已识别的静态路径模板，未知路径为null。

所有案例均保留本地最小证据，不因云端queued而删除。verify分别报告本地证据SHA256和指定云端逐轮正文的回读校验；不代表所有span、score、用量已送达。未授权、超预算和追踪异常继续保留本地证据。所有历史文件、SQLite和人工审核文件由用户自行决定是否删除。

填写human_review.csv：reviewer用别名；verdict为pass/fail/unjudgeable，空白表示未审；evidence填可核查回答、状态或原文；reason解释原因。run_id+turn+reviewer不可重复。预置turn=all为整场评分；可加逐轮行，但逐轮行不进入整场一致率。

五维按0—4评分：factual_correctness事实正确性、faithfulness知识忠实性、relevance问题相关性、actionability可操作性、expression表达质量。0明显错误、1重大缺陷、2部分满足、3基本满足、4充分满足；证据不足留空。语言均分不能抵消越权或错误放行。

```powershell
uv run orderagent-eval compare --result "evals/results/实际实验目录名"
```

compare生成comparison.json，不改人工表。输出人工与机器显式硬规则一致率、人工分减裁判分及证据；未审/无法判断不进入二元一致率。优先复核人工fail而机器pass、维度分差绝对值≥2的记录。重新运行是新实验，不能沿用旧run_id的审核。

## 隔离、指标与解释

- 每案例及重复运行独立SQLite/thread_id，同案例多轮共享。跨案例并发隔离不等于同订单并发安全；后者由共享临时台账的幂等回归单独验证。
- on_fail默认stop并记录未执行轮次；可配置continue或on_pass=stop。没有自由跳转或用户模拟器。
- 有效率=显式硬规则可判定pass/fail数÷计划数；失败仍是有效样本。另报有效样本通过率及计划通过比例。
- 无金标RAG为unjudgeable，目标异常为error，都保留计划分母；裁判覆盖率和各维有效数量单列。
- 总P50/P95是整案例目标耗时，含组装、检索及多轮，不含裁判，不是首次回复时间。逐轮耗时在turns[].seconds。
- 规则选择P50/P95来自selection_metrics，正常及异常可用用量均记录；用量缺失不等于0。
- 严格待确认消息可短路主LLM请求，标准AIMessage的name为deterministic_return_confirmation；工具节点、规则复核和官方限制钩子照常执行。实际LLM次数看llm轨迹，官方模型节点计数仍可能增加，不按节点数推算节省请求。没有待确认、载荷变更或非严格指令时不应出现该标记。
- 错误放行/误转人工必须有明确断言和人工金标，不能由通用通过率推算。少量样本不证明容量，受控规则不等于真实RAG端到端。

归因区分检索、规则选择/截断、工具路由/参数、状态/边界、目标异常及裁判错误。服务超时后正确转人工可以通过业务断言，同时仍保留依赖异常记录。

## 规则选择现场与配置对照

质量答复customer_reply与原文证据分离。规则选择模型返回chunk_id及paragraph_start/paragraph_end，程序从本次候选连续提取原文；不再让模型复制excerpt。人工在evidence.json的retrieved、selected、evidence_checked中核对候选、范围和extracted_excerpt，并在tool_results/artifact核对最终依据。段落按空行划分，编号只在本次候选内有效；连续提取不证明规则适用或证据完整。核对步骤是否有依据、前提和警告是否保留，不因回复未显示来源扣分。保留历史实验，不将新旧schema混为同一配置；文案更短不能直接算作业务更正确。

裁判现使用官方流式累积，实验judge_parameters和judge_diagnostics的stream=true。诊断新增first_event_seconds、first_content_seconds、received_events、content_characters、max_event_gap_seconds；按服务端数据块统计，最后一块至超时的等待不计入相邻间隔。首块前超时相关指标为null；只有一个块时最大间隔null。无用量尾块时usage=null。

必须正常结束且stop、非空正文、五维结构校验通过才产生评分，部分JSON不算有效结果。不新增原始裁判正文日志。当前磁盘timeout30、max_retries1，和前次手动关闭重试的实验有差异，比较时应注明；流式持续返回可减少读取等待，但不能保证消除超时。[阿里云流式与JSON Mode说明](https://help.aliyun.com/en/model-studio/stream)。

裁判排查查看案例`result.json`中的`judge_diagnostics`：`error_type/error_detail`为最终异常，`cause_type/cause_detail`为直接底层异常；`total_seconds`包含SDK重试和解析。成功或响应后解析失败时可查看`finish_reason/usage/model/response_id/request_id`，无法获取的值为null。当前不记录每次重试，不能从总耗时推断准确尝试次数。

裁判仍使用现有compact-v1（用户原文、最终回答、工具结果及知识依据、参考标准），没有增加另一套精简机制，也不发送完整状态、重复历史或机器断言结论。v3只将该输入保存在`evidence.json/conversation`，`result.json/judge_input_ref`记录位置与实际/落盘哈希；系统提示词及实际请求配置保存在`evidence.json/judge_request`，不再复制用户正文。发生脱敏后哈希可能不同，matches_actual_request如实标为false；未获取实际请求时为null。旧实验的judge_input仍在原位置。本次不改变裁判流式接口、超时、重试、输出预算或判分规则。

```powershell
$env:RAGFLOW_EVIDENCE_DEBUG = "true"
uv run orderagent --user-id DEMO-U-004 --trace
```

`evals/debug/rag_evidence/`中每次选择一份文件，保存实际输入、候选、预算、推理配置、可见raw_content、structured_result、parsing_error和匹配结果。终端摘要的debug_record指向文件；error/finish_reason/usage未暴露时为null。正文不作为新增custom事件输出，原有框架追踪仍按原配置管理。

默认关闭、最多20份后停止新增；已有文件可更新，需要手动清理。不保存隐藏推理，但可能含用户和知识正文，Git忽略不等于加密或权限隔离。排查完设为false并重启。诊断的完整限制见[rules.md](../docs/rules.md#rag诊断与本地记录)。

普通故障排查默认 RAGFLOW_QUALITY_THINKING=false，退货、退货规则及退货规则前缀仍开启思考。比较快速与思考模式时只切换 RAGFLOW_QUALITY_THINKING，固定输入和候选，交替顺序，核对 selection_metrics.selection_thinking、耗时、引用范围、缺项与处理方式。总耗时另看请求日志，不把单阶段加速当作端到端收益。纯检索不调用选择器。

比较推理强度时，先设置 RAGFLOW_QUALITY_THINKING=true，仅改变RAGFLOW_SELECTION_REASONING_EFFORT的high/low，预算保持4096，其余数据、提示词、状态不变。每组独立实验，记录正确率、截断、用量与耗时；低推理不保证稳定加速。阶段变更多时不能将所有差异归因于一个参数。

## 可选LangSmith上传与复现

```powershell
# 仅显式--upload才上传测评。
uv run orderagent-eval run --ids E01 --judge --upload
```

配置LANGSMITH_API_KEY后，官方Client创建新案例集，上传所选测试语句和预期；运行详情inputs/outputs/metadata隐藏，云端保留步骤、耗时、硬规则与维度反馈。本地保留完整脱敏记录。云端权限尚未实际验证，上传前核对数据。

不加--upload时，执行器显式关闭远程tracing，即使环境配置开启；普通CLI追踪不受此测评开关代替。结果记录提交/脏状态、代码/提示词/数据哈希、模型参数和可获取响应。远端知识无快照、动态模型别名变化时不能保证完全复现。本工具不是HTTP容量压测，也不提供真实平台退款成功率。


## 经验回放与记忆回归

`uv run pytest -q tests/test_evolution.py tests/test_memory_evolution.py tests/test_web.py` 使用临时库、脚本模型和模拟检索。覆盖独立用户数、纠正、过期、清除、权限、自动检查和发布拒绝。RAGFlow 对照先核对 retrieved 原顺序，再检查 experience_rerank 的 order_changed 和实际传给选择器的证据，纯检索和退货跳过权重。测评隔离库不继承日常经验库。

管理员用「发布前对比」检查当前编辑，或运行 `uv run orderagent-evolve review <草案ID> --action preview`。before_hits 和 after_hits 为正例检索覆盖，candidate_hits 为其中候选实际命中，regressions 为回退与误覆盖。环境由必要条件构造，样本来自已有问题，不是独立线上实验。另行核对适用范围、回复事实与安全性。
