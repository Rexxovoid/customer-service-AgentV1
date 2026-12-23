# OrderAgent 多约束防幻觉售前导购指南

> 更新日期：2026-12-23（Asia/Shanghai）· 基线分支：`codex/structure-v1`
> 适用范围：OrderAgent 本地数码电商商城（耳机 / 鼠标 / 键盘）多约束售前选品、单轮澄清、多型号隔离横向对比与透明放宽兜底。
> **重要边界声明**：当前商品目录来源于本地 `data/products.json`（379 条 **2016 年历史商品记录**），所有标价均为历史参考价，**非当前售价且无实时库存/下单/支付能力**。

---

## 1. 团队完成的功能清单与 Git 分支演进

本次售前导购能力沿用项目既有架构（官方 `deepagents` / `create_deep_agent` + 官方 LangChain `@tool` + Pydantic v2 + 纯 Python 确定性领域层），**零新增外部依赖**、**零自建平行执行框架**，在保留全部既有 960 项售后/订单/记忆/演化测试行为的前提下，由三个职责隔离的分支协作演进并合入 `codex/structure-v1`：

```mermaid
flowchart LR
    BASE["codex/structure-v1<br/>2bb3f16 (Round 3 收官基线)"]
    B1A["feat/presales-catalog-engine<br/>a855a59 初始引擎 + 66 单测"]
    B1B["feat/presales-catalog-engine<br/>6d59010 独立审查修复5项 + 9回归 (75单测)"]
    B2A["feat/presales-agent-integration<br/>74d6a01 工具/中间件/提示词/卡片 + 24单测"]
    B2B["feat/presales-agent-integration<br/>47b3618 审查收紧售前守卫 + 9回归 (33单测)"]
    M1["codex/structure-v1<br/>b357650 + 9dd0de7 (--no-ff 合入代码分支)<br/>ruff 0错 / 1068 passed / FastAPI 冒烟通过"]
    B3["docs/presales-shopping-guide<br/>指南文档与 .gitignore 显式放行"]
    MERGED["codex/structure-v1<br/>合入文档分支并推送远端"]

    BASE --> B1A --> B1B --> M1
    B1B --> B2A --> B2B --> M1
    BASE --> B3 --> MERGED
    M1 --> MERGED
```

### 1.1 分支与功能交付清单

| 所属分支 | 提交哈希 | 涉及文件 | 核心交付功能 | 约束层级 |
| --- | --- | --- | --- | --- |
| `feat/presales-catalog-engine` | `a855a59` → `6d59010` | `src/orderagent/schemas/product_schema.py` | 保持 `ProductQuery`/`StoredProduct` 100% 向后兼容（新增 `source_categories`/`historical_price` 并设 `exclude=True`）；新增 `HistoricalPrice`、`PresalesRecommendQuery`、`RecommendedProductItem`、`ComparisonRow`、`PresalesDecision`、`PresalesRecommendationResult` 及 `CNY_TO_USD_REFERENCE_RATE = 7.2` 等常量 | 代码强制 |
| `feat/presales-catalog-engine` | `a855a59` → `6d59010` | `src/orderagent/repositories/product_recommender.py` | 纯 Python 确定性目录索引与推荐引擎 `ProductRecommender`；原文逐字证据提取与历史目录误报陷阱防护；中英文品牌/品类/预算/型号解析；纯函数四动作决策层 `decide_presales_action`；8 维度按 `product_id` 隔离横向对比；无严格匹配时的透明放宽与差距说明 | 代码强制 |
| `feat/presales-catalog-engine` | `a855a59` → `6d59010` | `tests/test_presales_recommender.py` | 75 项口语化中文表驱动单测，覆盖 379 条商品逐字证据校验、防误报陷阱、品牌/预算/型号解析、四动作路由及审查回归 | 自动测试 |
| `feat/presales-agent-integration` | `74d6a01` | `src/orderagent/tools/presales_tool.py`、`src/orderagent/tools/__init__.py` | `PresalesRecommendTool` 封装官方 `@tool("recommend_products", args_schema=PresalesRecommendQuery, response_format="content_and_artifact")`，公开只读、无需订单号或身份参数 | 代码强制 + 工具说明 |
| `feat/presales-agent-integration` | `74d6a01` | `src/orderagent/agents/agent_factory.py` | 复用同一只读 `JsonProductRepository` 实例构造 `ProductQueryTool` 与 `PresalesRecommendTool`，在官方 `create_deep_agent` 中注册为第 9 个业务/记忆工具 | 代码强制 |
| `feat/presales-agent-integration` | `74d6a01` → `47b3618` | `src/orderagent/middleware/tool_policy.py` | 在 `argument_schemas` 注册 `recommend_products`；将其排除出 `before_model` 售后直出收口；在 `_deterministic_quality_response` 阶段 1 新增 `_is_presales_shopping_intent(text) and not has_safety_risk_term(text)` 保守守卫（覆盖“买个/入一把/帮我找一款/想看/看看/推荐”等购前口语并排除过去式如“刚买/新买/买了”与复合词如“输入一个”），防止首轮及售后追问期间的购前问句被售后快路由劫持，同时保障真实故障与安全风险不降级 | 代码强制 |
| `feat/presales-agent-integration` | `74d6a01` | `src/orderagent/tools/tool_execution_policy.py` | 保持 `recommend_products` 在 `STATEFUL`/`BUSINESS` 之外；放行其与 `recommend_products`/`query_products`/独立 `query_order`/`recall_issue_memory` 并行；同批含订单内容指代时以 `TOOL_DEPENDENCY_REQUIRED` 要求先查单；与 `record_issue_memory`（或含记忆工具的状态变更批次）混批返回 `TOOL_DEPENDENCY_REQUIRED`，与 `query_quality_support`/`handle_return`/`handoff_to_human`/`end_support_session`（不含记忆工具）混批返回 `TOOL_PARALLEL_CONFLICT` | 代码强制 |
| `feat/presales-agent-integration` | `74d6a01` | `src/orderagent/prompts/order_prompt.yaml` | 在 `order_system_prompt` 增加 `【售前导购】` 规则，约束路由边界、四动作应答策略、未记载参数坦诚披露、2016 历史参考价声明及与售后的严格隔离 | 提示词约束 |
| `feat/presales-agent-integration` | `74d6a01` | `src/orderagent/web_routes/shop.py` | 扩展 `turn_cards`：将 `recommend_products` 非空 `candidates` 映射为与 `query_products` 完全一致的 `"type": "products"` 卡片白名单（`MAX_PRODUCT_CARDS = 2`），前端零破坏性改动 | 代码强制 |
| `feat/presales-agent-integration` | `74d6a01` → `47b3618` | `tests/test_presales_tool_and_agent.py`、`tests/test_order_agent.py` | 新增 33 项端到端口语化集成单测（含针对独立审查收紧售前守卫的 9 项首轮/追问/真故障回归）；按约定同步更新 `tests/test_order_agent.py` 中 3 处精确绑定工具集断言（加入 `"recommend_products"`，其余既有断言零改动） | 自动测试 |
| `docs/presales-shopping-guide` | 本分支 | `.gitignore`、`docs/PRESALES_SHOPPING_GUIDE.md`、`README.md`（及本地 `docs/rules.md`、`docs/2026-12-23+多约束防幻觉售前导购功能.md`） | 按项目文档分工同步业务边界总表、日期更新日志及本使用指南；通过 `/docs/*` + `!/docs/PRESALES_SHOPPING_GUIDE.md` 仅放行公开指南入库 | 文档治理 |

---

## 2. 多约束防幻觉售前导购核心架构与逻辑思路

### 2.1 设计思路：为什么采用“纯 Python 确定性引擎 + 官方薄工具层”

传统大模型导购直接把商品目录或自由文本交给 LLM 生成推荐，极易产生**规格编造**（如给无记录鼠标编造 16000 DPI/静音微动）、**跨型号串参**（把 A 型号的蓝牙和 B 型号的价格拼在一起）、**价格/库存误导**（把 2016 年历史标价当现价现货）以及**售前/售后状态串台**（把“想买降噪耳机”误入售后故障排查计数）。

OrderAgent 售前导购遵循“**确定性检索与证据校验交给代码，自然语言交互交给主 Agent**”的分层原则：

1. **离线确定性结构化索引（启动期完成，0 模型调用）**：复用 `JsonProductRepository` 一次性加载 `data/products.json`（379 款商品），通过严格正则与排除守卫提取连接方式、场景特性与规格证据，每条特征都绑定原文逐字子串（`evidence_quotes`）。
2. **纯函数状态决策层（`decide_presales_action`）**：与质量咨询状态机同构，将决策拆分为无 IO、无副作用的纯函数，在 `clarify`、`recommend`、`compare`、`no_match_relaxed` 四种明确动作间确定性路由。
3. **官方薄工具封装（`PresalesRecommendTool`）**：采用 LangChain 官方 `@tool(..., response_format="content_and_artifact")`，通过 `content` 把严格结构化 JSON 交给主模型组织口语化回复，通过 `artifact` 把同源结构化结果交给 `turn_cards` 渲染商城商品卡片，前后端均不从模型自然语言里反解析商品信息。
4. **中间件安全隔离**：复用既有 `BusinessToolPolicyMiddleware` 与 `tool_execution_policy.evaluate_batch`，确保售前工具始终公开只读、无状态、不污染售后计数与问题记忆，同时不削弱真实设备故障与安全风险的快路由保护。

### 2.2 端到端数据流架构图

```mermaid
flowchart TD
    U["用户口语提问 (商城 /api/chat 或 CLI)"] --> MW1["BusinessToolPolicyMiddleware<br/>Stage 1 确定性快路由检查"]
    MW1 -->|"真实故障 / 含安全风险词<br/>(充电发烫、鼓包、焦味等)"| QS["既有售后快路由 /<br/>query_quality_support"]
    MW1 -->|"_is_presales_shopping_intent=True<br/>且无安全风险词 (或复杂多轮)"| LLM["官方 create_deep_agent 主模型<br/>(9 个注册业务/记忆工具)"]
    LLM -->|"单型号已知详情"| QP["query_products"]
    LLM -->|"选品 / 预算 / 场景 / 多型号对比"| BATCH["tool_execution_policy.evaluate_batch<br/>校验 PresalesRecommendQuery(extra=forbid)<br/>并检查只读并发 / 订单依赖 / 状态冲突"]
    BATCH -->|"INVALID_ARGUMENTS /<br/>TOOL_DEPENDENCY_REQUIRED /<br/>TOOL_PARALLEL_CONFLICT"| LLM
    BATCH -->|"预检通过 (官方 ToolNode)"| TOOL["PresalesRecommendTool<br/>recommend_products (content_and_artifact)"]
    TOOL --> ENGINE["ProductRecommender<br/>379条目录原文索引 + 约束解析 + decide_presales_action"]
    ENGINE --> RES["PresalesRecommendationResult<br/>action: clarify / recommend / compare / no_match_relaxed"]
    RES -->|"content (结构化 JSON)"| LLM2["主模型按【售前导购】提示词<br/>组织自然中文答复 (不走 before_model 直出)"]
    RES -->|"artifact (ok=True 且 candidates 非空)"| CARDS["web_routes/shop.py :: turn_cards<br/>白名单映射为 type=products 卡片 (最多2张)"]
    LLM2 --> OUT["返回用户可见答复 + 商品卡片"]
    CARDS --> OUT
```

---

## 3. 防幻觉证据绑定与状态决策机制详解

### 3.1 数据底座与向后兼容设计

- **数据规模**：`data/products.json` 共收录 **379 款** 2016 年历史数码商品，其中耳机（`headphones`）200 款、鼠标（`mice`）90 款、键盘（`keyboards`）89 款；历史参考标价区间为 **2.99–1145.98 USD**。
- **向后兼容策略**：`StoredProduct` 新增 `source_categories: list[str]` 与 `historical_price: HistoricalPrice | None`，但均标记 `Field(default=..., exclude=True)`。因此：
  - `ProductRecommender` 可直接从 `StoredProduct` 实例读取历史参考价和源分类；
  - 既有 `query_products` 调用 `row.model_dump(mode="json")` 时序列化字段与历史行为 **100% 保持不变**。

### 3.2 原文逐字证据绑定与历史目录误报防护

`ProductRecommender` 在初始化阶段对全部 379 款商品执行 `_index_product` 确定性建索引。所有写入 `evidence_quotes` 的摘录都**必须是商品原始字段（`name` / `description` / `evidence_groups` / `source_categories`）中的逐字子串**（包含 HTML 实体原貌，例如 `HP-P-0059` 不做失真改写），全量 379 款商品由单元测试 `test_all_379_indexed_trait_quotes_are_strictly_verbatim` 逐条校验零伪造摘录。

针对 2016 年历史目录中的真实噪声与常见误报陷阱，代码层实施了以下确定性防护（均已在独立代码审查与回归测试中验证）：

| 误报陷阱类型 | 真实目录案例 | 确定性防护机制 |
| --- | --- | --- |
| BestBuy 组合/误归类目桶 | `MS-P-0002`、`KB-P-0042`、`KB-P-0008`、`HP-P-0001` | 不盲信组合分类名（如把普通办公鼠标归入混合桶），仅按正文/有效证据分句确认连接方式与特性 |
| 麦克风降噪 vs 主动降噪 | `HP-P-0008`（Logitech G930，仅麦克风降噪） | `_RE_MIC_ONLY_NC` 拦截仅修饰麦克风的 noise-canceling，不归入耳机主动降噪 |
| 被动隔音 vs 主动降噪 | `HP-P-0086`（Silver Label BSH560，`passive noise-cancelation technology`） | `_RE_PASSIVE_NC` 守卫在 `_RE_ACTIVE_NC` 之前拦截，被动降噪仅索引为 `noise_cancelling`，绝不误标 `active_noise_cancelling` |
| 可充电 vs 续航时长 | `HP-P-0012`、`HP-P-0038`、`MS-P-0042` 等仅写 `rechargeable battery` | `_SPEC_PATTERNS["battery_life"]` 严格要求存在实际时长/播放时间/通话时间描述（如 `MS-P-0004`、`MS-P-0080`），仅可充电商品必须将续航标入 `unverified_requirements` |
| 颜色名误判静音 | `HP-P-0173`（含颜色词 `"Quiet"`） | 过滤颜色命名上下文，避免把配色词当作静音特性 |
| 加速度单位误判重量 | `"4G"` / `"50G"` 传感器加速度 | 排除加速度语境，不误当作克重/轻量化证据 |
| 音频模式误判三模连接 | `HP-P-0022`（`"tri-mode operation"` 音频模式） | `_SPEC_PATTERNS["tri_mode"]` 要求明确连接语境（`connect/wireless/bluetooth`），不把声学模式当三模连接 |
| 无线充电误判无线连接 | 含 `"无线充电"` / `"wireless charging"` | 连接方式正则与无线充电规格解耦，避免有线或未说明连接的设备因充电方式被误判为无线连接 |
| 纯品牌词误触发对比 | “罗技鼠标和雷蛇鼠标哪个好” / `compare_models=["罗技", "雷蛇"]` | `_resolve_single_product` 拒绝仅含品牌词元的目标（`search_tokens <= set(item.brand_key.split())`），防止随机抽取两款未指定型号冒充对比 |

### 3.3 未记载参数显式披露与 2016 历史参考价边界

- **11 类常见未记载规格追踪（`SPEC_TRAIT_META`）**：`silent`（静音/低噪音）、`high_dpi`（高 DPI）、`dpi`（DPI 参数）、`battery_life`（长续航/续航时长）、`polling_rate`（高回报率）、`low_latency`（超低延迟）、`lightweight_spec`（超轻量化/具体重量）、`hot_swap`（轴体热插拔）、`tri_mode`（三模连接）、`bluetooth_5`（蓝牙 5.x 版本）、`wireless_charging`（无线充电）。
- **未核实需求透明化**：只要用户显式或口语提出了上述规格（或任意目录未收录的自定义需求词），而候选商品的原文未查到对应证据，该项必写入 `RecommendedProductItem.unverified_requirements`，同时每款商品按品类附带精准的 `unknown_specs_notice`（例如鼠标标注未记载的 DPI/回报率/续航，键盘标注回报率/续航/热插拔，耳机标注续航/延迟/完整声学与售后参数）。
- **预算与汇率透明化**：
  - 全部标价均附带 `2016年历史参考价，非当前售价` 与 `CATALOG_PRICE_AND_STOCK_NOTICE`；
  - 支持结构化参数（`min/max_budget_usd`、`min/max_budget_cny`）及口语化中文区间/上下限解析（兼容中英文相邻字符与“不超过2款”等数量词守卫，且同时支持“至少 X 不超过 Y”双边界）；
  - 人民币预算按固定常量 `CNY_TO_USD_REFERENCE_RATE = 7.2` 近似换算为美元历史参考价，并在 `budget_conversion_note` 明确说明**非实时汇率及当前售价**。

### 3.4 纯函数四动作状态决策机制（`decide_presales_action`）

```mermaid
flowchart TD
    IN["PresalesRecommendQuery<br/>+ parse_presales_constraints"] --> Q1{"是否指定或文本推断出<br/>compare_models?"}
    Q1 -->|"是，但不足 2 款"| C1["action = clarify<br/>补问还想与哪款对比 (candidates=[])"]
    Q1 -->|"是，2–4 款"| Q1B{"目录内可唯一匹配的不同商品 ≥ 2 款?"}
    Q1B -->|"否 (含纯品牌词拒绝)"| R1["action = no_match_relaxed<br/>列出 unresolved_compare_models<br/>不编造缺失型号参数"]
    Q1B -->|"是"| CMP["action = compare<br/>按 product_id 严格隔离输出 8 维度 ComparisonRow"]

    Q1 -->|"否"| Q2{"是否为明确目录外品类<br/>(显示器/手机/平板/音箱等)?"}
    Q2 -->|"是"| R2["action = no_match_relaxed<br/>说明目录仅收录耳机/鼠标/键盘<br/>candidates=[]"]
    Q2 -->|"否"| Q3{"缺品类且无品牌/型号?<br/>或仅有品类但零偏好约束?"}
    Q3 -->|"是"| C2["action = clarify<br/>输出单句口语 clarifying_question<br/>与 clarifying_slots (candidates=[])"]
    Q3 -->|"否"| FILTER["按品类/品牌/连接/特性/预算/型号<br/>执行严格过滤 (_matches_strict)"]
    FILTER --> Q4{"strict_match_count > 0?"}
    Q4 -->|"是"| REC["action = recommend<br/>确定性综合评分排序<br/>返回最多 limit (默认3, 上限5) 款"]
    Q4 -->|"否 (0 匹配)"| R3["action = no_match_relaxed<br/>诊断 unmet_constraints<br/>放宽返回最多 min(limit, 3) 款 + relaxed_gaps"]
```

- **确定性排序公式（`_score_candidate`）**：
  - 精确品类匹配 `+30.0`、品牌匹配 `+25.0`、每项连接方式命中 `+20.0`、每项场景特性命中 `+18.0`（请求降噪且命中主动降噪额外 `+6.0`）、每项规格证据命中 `+16.0`（高 DPI 且实测记录 ≥ 5000 DPI 额外 `+4.0`）、每项自由需求词命中 `+12.0`、历史参考价贴合度加减分（区间内 `+10.0 ~ +15.0`，超界惩罚最低 `-25.0`）、证据丰富度最多 `+5.0`；
  - 排序键固定为 `(-score, price_distance, product_id)`，保证同输入每次返回完全可复现。
- **8 维度隔离横向对比（`ComparisonRow`）**：
  - `商品名称与型号`、`品牌`、`品类`、`2016年历史参考价`、`连接方式（原文证据）`、`核心特性（原文证据）`、`已知参数摘要`、`未记载/未知字段`；
  - 每行 `values` 为 `dict[product_id, str]`，物理上按 `product_id` 隔离，空证据分组注明“不代表不支持”。

### 3.5 强制层级严格区分表

| 类别 | 具体机制 | 说明与已知限制 |
| --- | --- | --- |
| **代码强制** | `PresalesRecommendQuery(extra="forbid")` 参数与预算上下限校验；`ProductRecommender` 逐字证据索引、误报守卫、纯函数四动作路由与确定性排序；`evaluate_batch` 并发/依赖/冲突/重复拦截；`tool_policy` 排除直出收口与 Stage 1 购前意图守卫（且安全风险优先）；`turn_cards` 白名单卡片映射与 `MAX_PRODUCT_CARDS=2`；零状态写入（不改售后计数、交接与记忆库） | 属于程序硬约束，不依赖模型自觉；但正则守卫与词典规则覆盖有限，不能替代通用语义理解 |
| **提示词约束** | `order_prompt.yaml` `【售前导购】` 与 `PresalesRecommendTool.description`：引导模型区分选品（`recommend_products`）vs 单品详情（`query_products`）vs 售后（`query_quality_support`/`handle_return`），要求严守四动作结果、不编造未记载规格、必带 2016 历史参考价与未知库存提示、纯售前不写售后问题记忆 | 依赖主模型遵循指令，无全局自然语言后置审核过滤器，不作为程序绝对保证 |
| **已知限制 / 尚未实现** | 仅覆盖本地 2016 年 379 款历史目录（耳机/鼠标/键盘）；无实时售价、实时库存、实时汇率、购物车、下单或支付；无向量语义召回或个性化协同过滤；每轮导购仍依赖主模型总结回复并受既有 `ModelCallLimit(6)`/`ToolCallLimit(8)` 约束 | 明确能力边界，绝不将历史目录或模拟商城表述为真实电商平台 |

---

## 4. 与现有售后/订单/记忆模块及 llmGateWay / agentStress 的边界与联动

### 4.1 与 OrderAgent 既有业务模块的边界矩阵

| 关联模块 / 工具 | 联动方式 | 严格边界与防串台机制 |
| --- | --- | --- |
| **商品参数查询 (`query_products`)** | 共享同一个只读 `JsonProductRepository` 实例；共享 `turn_cards` 的 `"type": "products"` 卡片结构、去重键与每轮上限 `MAX_PRODUCT_CARDS = 2`，商城前端无需任何改动 | 单一已知型号查详情/参数继续走 `query_products`；多约束选品、模糊澄清、2–4 款对比与透明放宽走 `recommend_products`；两工具可同批并行 |
| **订单查询 (`query_order`)** | 用户同时问独立订单和独立选品时允许同批并行 | `recommend_products` 公开只读，**无需订单号与登录态即可执行**；若本轮出现“订单里的/中的/内的/其中/里面/买的/买过的”等订单内容指代且与 `query_order` 同批，代码以 `TOOL_DEPENDENCY_REQUIRED` 拒绝并要求先单独查单；售前绝不修改 `AfterSalesRepository` |
| **质量排查 (`query_quality_support`) 与安全快路由** | 共用官方 `create_deep_agent` 与 `BusinessToolPolicyMiddleware` | 1. 售前工具永不推进 `support_question_count`、不写 `active_support_topic`、不触发 `handoff_to_human`；<br>2. `before_model` 确定性直出收口显式跳过 `recommend_products`；<br>3. Stage 1 快路由增加 `_is_presales_shopping_intent(text) and not has_safety_risk_term(text)`：如“想买降噪耳机”“200块以内长续航鼠标”回退主模型走导购，而“耳机没声音”“充电特别烫/鼓包/焦味”**始终保持原有质量/安全快路由** |
| **退货引导 (`handle_return`) 与人工交接 (`handoff_to_human`)** | 同属主 Agent 注册工具，独立路由 | `recommend_products` 与 `query_quality_support`/`handle_return`/`handoff_to_human`/`end_support_session`（不含记忆工具）混批调用时触发 `TOOL_PARALLEL_CONFLICT` 拒绝；若同批包含 `record_issue_memory`（或含记忆工具的状态变更批次），则触发 `TOOL_DEPENDENCY_REQUIRED` 拒绝，禁止同一批混用读/写副作用 |
| **问题记忆 (`recall/record_issue_memory`) 与经验演化 (`EvolutionEngine`)** | 允许与只读 `recall_issue_memory` 并行（例如核对历史设备后再给选品建议） | `recommend_products` 不调用、不写入 `IssueRepository`（`chat.sqlite3` 问题事件表），不产生售后问题记录，也不进入 `EvolutionEngine` 的症状聚类或草案演化管线 |

### 4.2 与 `llmGateWay`（独立大模型网关）的边界与联动

- **解耦架构**：OrderAgent 不内置自定义网关框架，主模型通过 `Settings` 的 `DEEP_BASE_URL`、`DEEP_API_KEY`、`DEEP_MODEL` 调用兼容接口（见 `CFG-01`：`DEEP_BASE_URL` 须为不含凭据、查询串与片段的 HTTPS 地址）。
- **零额外网关开销**：`ProductRecommender` 与 `PresalesRecommendTool` 全程纯本地内存确定性执行，**本身发起 0 次 LLM 调用、0 次外部 HTTP 请求**。接入 `llmGateWay` 时，只有主 Agent 的对话轮次（参数提取与结果润色）经过网关，路由、限流、审计与多模型切换均留在 `llmGateWay` 侧。
- **已知兼容性提示（`RAG-09`）**：若将 `DEEP_BASE_URL` 指向自建 `llmGateWay` 而非官方 `api.deepseek.com`，需注意既有远端 `RagflowKnowledge` 选规适配器在构造时会校验推理强度参数仅支持官方 `api.deepseek.com`（其他主机名会抛出 `ConfigurationError`）；纯本地售前导购与本地知识模式不受该远端校验限制，后续如统一走 `llmGateWay` 需按 `RAG-09` 单独适配。

### 4.3 与 `agentStress`（独立压测工程）的边界与联动

- **运行时零侵入**：OrderAgent 不在生产/服务代码内耦合任何压测逻辑，对外提供标准只读健康检查 `GET /api/health`、只读目录 `GET /api/catalog` 以及对话入口 `POST /api/chat`。
- **售前链路压测特征**：由于 `recommend_products` 不读写 SQLite、不访问 RAGFlow，压测售前选品场景（如单轮澄清、多约束推荐、横向对比）时，本地工具计算耗时通常在毫秒级，端到端 P50/P95 延迟主要由上游 LLM / `llmGateWay` 往返时间决定。
- **压测必须遵守的现有 Web 边界**：
  - 单进程部署与内存会话上限：商城区域最多 1024 个内存会话（`WEB-02`、`WEB-03`），不代表实测并发容量；
  - 同会话串行锁：同一登录会话并发发送 `/api/chat` 会被非阻塞锁直接拒绝并返回 `409`（`WEB-05`），压测需使用多账号/多会话模拟并发用户；
  - 登录限流与 Argon2 串行保护：失败登录按单账号 10 次/5 分钟、单来源 100 次/5 分钟限流（`429`），且登录哈希验证进程内串行（`WEB-AUTH-01`），压测应先完成登录态准备再对 `/api/chat` 施压；
  - 隔离数据目录：压测应使用独立临时 SQLite 目录或容器命名卷（`compose.yaml`），避免污染本机 `./runtime/`。

---

## 5. 完整测试验证结果

> 口径说明（遵循 `AGENTS.md`）：严格区分已实际执行的验证与待集成阶段执行的验收，不编造或提前宣称未运行结果。

### 5.1 本次各分支实际执行的验证结果

| 验证阶段 / 分支 | 执行命令 | 实际结果 | 说明 |
| --- | --- | --- | --- |
| `feat/presales-catalog-engine` (`a855a59` 初版) | `uv run ruff check src tests`<br>`uv run pytest tests/test_presales_recommender.py -q`<br>`uv run pytest -q` | 0 错误<br>**66 passed**<br>**1026 passed** | 960 既有 + 66 新增 |
| `feat/presales-catalog-engine` (`6d59010` 审查修复版) | `uv run ruff check src tests`<br>`uv run pytest tests/test_presales_recommender.py -q`<br>`uv run pytest -q` | 0 错误<br>**75 passed**<br>**1035 passed** | 针对独立审查发现的 5 项缺陷（被动降噪误标 ANC、仅可充电误标续航、纯品牌对比随机挑款、中文预算边界与双边界、中文相邻 `model_hint` 与 `relaxed_gaps`）补充 9 项回归测试，已获独立审查通过 |
| `feat/presales-agent-integration` (`74d6a01` 初版) | `uv run ruff check src tests`<br>`uv run pytest -q tests/test_presales_tool_and_agent.py`<br>`uv run pytest -q` | 0 错误<br>**24 passed**<br>**1059 passed, 18 warnings** | 960 既有 + 75 推荐引擎 + 24 工具/中间件/卡片集成，0 失败；耗时 212.59s；仅按审批更新 `tests/test_order_agent.py` 3 处精确绑定工具集断言 |
| `feat/presales-agent-integration` (`47b3618` 审查修复版) | `uv run ruff check src tests`<br>`uv run pytest -q tests/test_presales_tool_and_agent.py`<br>`uv run pytest -q`（7 个关联路由/策略/工具测试模块定向回归） | 0 错误<br>**33 passed**<br>**90 passed** | 针对独立审查发现收紧 `_PRESALES_SHOPPING_RE`（补齐“买个/入一把/找一款/想看/看看/推荐”并排斥过去式与复合词），新增 9 项首轮/售后追问/真故障回归测试（共 33 项） |
| `docs/presales-shopping-guide`（本分支） | `git check-ignore -v docs/...`<br>敏感词/密钥/IP 正则扫描 | 仅放行 `docs/PRESALES_SHOPPING_GUIDE.md`<br>0 密钥 / 0 真实 IP / 0 PII | 验证 `docs/rules.md`、日期日志与 `docs/archive/*` 仍保持 Git 忽略 |
| **`codex/structure-v1` 合入代码分支后全量验收**（`--no-ff` 合入 `b357650` [`6d59010`] 与 `9dd0de7` [`47b3618`]） | `uv run ruff check src tests`<br>`uv run pytest -q`<br>隔离临时 SQLite 库 FastAPI 实景冒烟（零写入 `./runtime/`） | **0 错误**（`All checks passed!`）<br>**1068 passed, 18 warnings**（216.96s）<br>**冒烟全部 200 OK 且卡片校验通过** | 960 既有 + 75 推荐引擎 + 33 集成测试 0 失败；`GET /api/health` (`status="ok", storage="ok", catalog_loaded=true`)、`GET /api/catalog` (379 条)、`POST /api/chat`（`clarify` 0 卡；`recommend` 1 张 `products` 卡片 `["MS-P-0061", "MS-P-0058", "MS-P-0078"]` 附 2016 历史价声明；`compare` 1 张 `products` 卡片 `["MS-P-0002", "MS-P-0067"]`） |

### 5.2 新增测试覆盖范围明细（共 108 项口语化中文测试）

- **`tests/test_presales_recommender.py`（75 项）**：
  - 参数校验与非法/额外字段拦截（拒绝 `user_id`、布尔预算、反转上下限等）；
  - `StoredProduct` 隐藏字段与 `query_products` 序列化向后兼容；
  - 379 款商品全量 `evidence_quotes` 逐字一致性检验与 HTML 实体原样保留；
  - 防误报目录陷阱（BestBuy 混合桶、麦克风降噪、被动降噪、颜色名 Quiet、加速度 4G/50G、音频 tri-mode、无线充电、仅可充电非续航）；
  - 中英文品牌别名、中文口语单/双边界预算（USD/CNY）、中文相邻 `model_hint` 解析；
  - 纯函数 `decide_presales_action` 路由、四动作（`clarify`/`recommend`/`compare`/`no_match_relaxed`）与确定性排序；
  - 多型号隔离对比、缺失型号诚实报告、纯品牌词拒绝随机对比、目录外品类空候选降级。
- **`tests/test_presales_tool_and_agent.py`（33 项）**：
  - 官方 LangChain `@tool` schema 与 `content_and_artifact` 结构验证；
  - 四种业务流在工具层与 `create_deep_agent` 图内的完整执行；
  - 无 `order_id`/无用户身份公开只读运行，验证售后状态/计数/记忆库零污染；
  - 中间件额外字段遮盖拦截（`INVALID_ARGUMENTS`）、只读并发（与 `query_products`/独立 `query_order`）、订单内容依赖拦截（`TOOL_DEPENDENCY_REQUIRED`）、状态变更混批拒绝（`TOOL_PARALLEL_CONFLICT`）、同轮重复与重放拦截；
  - 售前口语问句（含降噪/麦克风/续航/RGB 及“买个/入一把/找一款/想看/看看/推荐”等首轮与活动售后追问场景）不被售后快路由劫持，而真实故障（含“刚买的/新买的/帮我看看/输入一个字连击”）与发热/焦味安全风险保持原质量/安全快路由；
  - `order_system_prompt` 售前边界词条检查、`turn_cards` 白名单映射与 `/api/chat` 卡片返回及 SQLite 历史持久化。

### 5.3 尚未执行（待最终收口与外部扩展阶段）

- 本分支 `docs/presales-shopping-guide` 合入 `codex/structure-v1` 及推送全部相关分支至远端仓库：待独立验收角色完成终审后执行；
- 真实线上 LLM（DeepSeek / `llmGateWay`）大规模端到端对话评测与 `agentStress` HTTP 压力测试不在本阶段受控回归范围内。

---

## 6. 使用指南与口语化示例对话

### 6.1 启动与调用方式（PowerShell）

```powershell
# 1. 安装/同步锁定依赖（零新增依赖）
uv sync --locked

# 2. 运行售前专项测试与静态检查
uv run ruff check src tests
uv run pytest tests/test_presales_recommender.py tests/test_presales_tool_and_agent.py -q

# 3. 启动本地商城（浏览目录/健康检查无需密钥；网页对话需在 .env 配置 DEEP_API_KEY）
uv run orderagent-web
```

启动后访问 `http://127.0.0.1:8000/`，登录本地演示买家账号（如 `demo_demo-u-004`），点击「联系客服」即可用自然口语体验售前导购，推荐或对比返回非空候选时聊天框会自动渲染既有商品卡片。

#### `recommend_products` 工具参数速查

| 参数名 | 类型 | 默认值 / 范围 | 用途 |
| --- | --- | --- | --- |
| `category` | `str \| None` | `None`（≤64 字） | 品类：鼠标/`mice`、键盘/`keyboards`、耳机/`headphones` |
| `brand` | `str \| None` | `None`（≤80 字） | 品牌别名：罗技/Logitech、雷蛇/Razer、索尼/Sony、Bose 等 |
| `connection` | `str \| None` | `None`（≤64 字） | 连接方式：无线/`wireless`、蓝牙/`bluetooth`、有线/`wired`/USB |
| `use_cases` | `list[str]` | `[]`（最多 10 项） | 场景/需求：办公、游戏、降噪、便携、机械、背光、带麦、静音、高DPI、长续航等 |
| `min_budget_usd` / `max_budget_usd` | `float \| None` | `[0, 10000]` / `(0, 10000]` | 2016 年历史参考价美元区间 |
| `min_budget_cny` / `max_budget_cny` | `float \| None` | `[0, 100000]` / `(0, 100000]` | 人民币参考预算（按固定汇率 `7.2` 近似换算） |
| `query_text` | `str \| None` | `None`（≤300 字） | 补充口语诉求，供确定性解析预算、型号与未记载需求 |
| `compare_models` | `list[str]` | `[]`（最多 4 项） | 需横向对比的 2–4 款商品 ID、型号或名称 |
| `limit` | `int` | `3`（`1–5`） | 最多返回的候选数量（放宽兜底时上限进一步收敛至 `min(limit, 3)`） |

### 6.2 典型口语化示例对话（基于真实目录商品）

#### 示例 1：需求过宽触发单轮澄清（`action = "clarify"`）

> **用户**：我想买个鼠标，有啥推荐吗？
> **工具内部行为**：`recommend_products(category="鼠标", query_text="我想买个鼠标，有啥推荐吗？")` → `action="clarify"`，`candidates=[]`（不盲目堆砌无关商品，不出商品卡片）。
> **客服回复示例**：想挑鼠标的话，您平时主要是办公还是打游戏用呀？更想要无线/蓝牙还是有线的，大概预算多少？告诉我之后我马上按资料帮您筛。

#### 示例 2：多约束选品 + 坦诚披露未记载规格（`action = "recommend"`）

> **用户**：平时在办公室用，想买个 300 块钱以内的罗技无线鼠标，最好静音一点、续航长点。
> **工具内部行为**：按固定参考汇率 `7.2` 将 `300 CNY` 近似换算为 `41.67 USD`，严格匹配罗技无线鼠标并按原文证据与历史价贴合度排序，命中 `MS-P-0067`（Logitech M535，39.99 USD）与 `MS-P-0002`（Logitech M185，14.99 USD）等真实记录；同时将目录未记载的「静音/低噪音」「长续航/续航时长」写入 `unverified_requirements`，`turn_cards` 自动渲染商品卡片。
> **客服回复示例**：按 2016 年历史目录筛选，以下两款罗技无线鼠标在预算与连接方式上有原文依据：
> 1. **Logitech M535（`MS-P-0067`，型号 `910-004432`）**：2016 年历史参考价 39.99 USD（约合人民币 288 元），原文记载支持蓝牙连接（`Bluetooth connectivity`）、光学传感（`Optical technology`）、导航键（`navigation button`）与倾斜滚轮（`tilt wheel`）；
> 2. **Logitech M185（`MS-P-0002`，型号 `910-004426`）**：2016 年历史参考价 14.99 USD（约合人民币 108 元），原文记载无线 USB 连接（`wireless USB connectivity`）、左右手对称设计（`ambidextrous design`）、开关按键（`on/off switch`）、智能休眠模式（`smart sleep mode`）及光学传感（`Optical technology`、`20 ips speed`）。
> **需要提前说明**：这两款的历史资料中**均未记载按键是否静音以及具体续航时长**，无法向您确认静音与长续航表现；以上均为 2016 年历史参考价（人民币按参考汇率 7.2 近似换算，非实时汇率），当前实际售价和库存均未知。

#### 示例 3：多型号严格隔离横向对比（`action = "compare"`）

> **用户**：帮我对比一下 MS-P-0002 和 MS-P-0067，看看两款连接方式和特点有什么区别？
> **工具内部行为**：`recommend_products(compare_models=["MS-P-0002", "MS-P-0067"])` → `action="compare"`，按 `product_id` 独立生成 8 维度 `comparison_rows`，绝不混参。
> **客服回复示例**：这两款罗技鼠标按 2016 年历史目录原文对比如下：
> - **Logitech M185（`MS-P-0002` / `910-004426`）**：历史参考价 14.99 USD；原文记载无线 USB 连接（`wireless USB connectivity`）、光学传感（`Optical technology; 20 ips speed`）、电源开关（`on/off switch`）、智能休眠模式（`smart sleep mode`）、滚轮与左右手对称设计（`ambidextrous design`）；未记载 DPI、回报率及具体续航时长；
> - **Logitech M535（`MS-P-0067` / `910-004432`）**：历史参考价 39.99 USD；原文记载蓝牙连接（`Bluetooth connectivity`）、光学传感（`Optical technology`）、导航键（`navigation button`）与倾斜滚轮（`tilt wheel`）；未记载 DPI、回报率及具体续航时长。
> 如果您偏好蓝牙连接与倾斜滚轮/导航键，可重点看 M535；若看重更低的历史参考价、无线 USB 连接与左右手对称设计，可重点看 M185。两款当前售价、库存及未记载参数均未知。

#### 示例 4：严格无匹配时的透明放宽（`action = "no_match_relaxed"`）

> **用户**：有没有 100 块钱以内的索尼主动降噪头戴耳机？
> **工具内部行为**：`100 CNY ≈ 13.89 USD`，目录中严格满足“索尼 + 主动降噪 + 头戴 + ≤13.89 USD”的商品为 0 → `action="no_match_relaxed"`，显式列出 `unmet_constraints`，放宽部分条件返回最多 3 款最接近的耳机候选并逐条说明 `relaxed_gaps`（如“历史参考价超出预算上限”或“品牌非 Sony”或“历史资料未记载主动降噪”）。
> **客服回复示例**：在 2016 年历史目录里没有同时满足“索尼 + 主动降噪 + 头戴 + 约 100 元以内（≤13.89 USD）”的商品。若放宽品牌或预算限制，以下为最接近的参考候选（均已标出具体放宽的差距，且价格仅为 2016 年历史参考价，当前售价和库存未知）……

#### 示例 5：售前与售后安全风险严格防串台

> **用户**：我买的耳机充电特别烫还闻到焦味了，想换一个新的。
> **系统内部行为**：句子包含购前意向词“想换一个新的”（`_is_presales_shopping_intent(text)` 为 `True`），但 `has_safety_risk_term(text)` 同时检出物理/用电安全风险词（“充电特别烫”“焦味”），因此 `not has_safety_risk_term(text)` 门禁不放行售前退回路径，系统直接按既有安全风险规则转人工并在回复开头固定附带「停止充电使用、不要拆机」安全提醒，保障用户人身与设备安全。
