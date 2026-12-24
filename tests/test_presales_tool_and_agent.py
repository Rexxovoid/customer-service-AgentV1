"""售前导购工具、DeepAgents图接入、中间件策略、卡片渲染与售后边界隔离测试。"""

from __future__ import annotations

import json
import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from orderagent.accounts import AccountStore, initialize
from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector, FixtureKnowledge
from orderagent.middleware.tool_policy import BusinessToolPolicyMiddleware
from orderagent.prompts.order_prompt import ORDER_SYSTEM_PROMPT
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.repositories.product_recommender import ProductRecommender
from orderagent.repositories.product_repository import JsonProductRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.product_schema import PresalesRecommendQuery, ProductQuery
from orderagent.settings import Settings
from orderagent.tools import PresalesRecommendTool, ProductQueryTool
from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX
from orderagent.tools.tool_execution_policy import evaluate_batch
from orderagent.web import create_web_app
from orderagent.web_routes.shop import MAX_PRODUCT_CARDS, turn_cards
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_clarification_and_escalation import _make_no_rule_rag
from tests.test_support_tools import RecordingGateway


def _batch(*calls):
    return AIMessage(content="", tool_calls=[c.tool_calls[0] for c in calls])


@pytest.fixture(scope="module")
def repository() -> JsonProductRepository:
    return JsonProductRepository(Settings().products_path)


@pytest.fixture(scope="module")
def presales_tool(repository: JsonProductRepository) -> PresalesRecommendTool:
    return PresalesRecommendTool(ProductRecommender.from_repository(repository))


def _graph_for(
    tmp_path,
    responses,
    *,
    memory=None,
    deterministic_quality_routing: bool | None = None,
    support_repository=None,
    handoff_gateway=None,
):
    model = ScriptedChatModel(responses=responses)
    settings = Settings(after_sales_db_path=tmp_path / "business.sqlite3")
    memory = memory or IssueRepository(tmp_path / "chat.sqlite3")
    graph = create_order_agent(
        settings,
        model=model,
        issue_repository=memory,
        support_repository=support_repository or FixtureKnowledge("basic_headphone_rule"),
        handoff_gateway=handoff_gateway,
        deterministic_quality_routing=deterministic_quality_routing,
    )
    return graph, model, memory


def _invoke(graph, text: str, *, thread: str = "presales-thread", context=None, collector=None):
    return graph.invoke(
        {"messages": [HumanMessage(content=text, id=f"msg-{abs(hash((thread, text))) % 10**9}")]},
        {
            "configurable": {"thread_id": thread},
            "callbacks": [collector] if collector else [],
        },
        context=context,
    )


# =============================================================================
# 1. 官方 LangChain @tool 封装、Schema 严格校验与 4 种核心动作流
# =============================================================================


def test_presales_tool_constructor_and_official_langchain_schema(repository, presales_tool):
    tool_from_repo = PresalesRecommendTool(repository).as_langchain_tool()
    tool_from_engine = presales_tool.as_langchain_tool()
    for tool_obj in (tool_from_repo, tool_from_engine):
        assert tool_obj.name == "recommend_products"
        assert tool_obj.response_format == "content_and_artifact"
        props = set(tool_obj.tool_call_schema.model_json_schema()["properties"])
        assert props == {
            "category",
            "brand",
            "excluded_brands",
            "connection",
            "excluded_connections",
            "use_cases",
            "min_budget_usd",
            "max_budget_usd",
            "min_budget_cny",
            "max_budget_cny",
            "query_text",
            "compare_models",
            "limit",
        }
        assert tool_obj.args_schema.model_json_schema()["additionalProperties"] is False
        with pytest.raises(ValidationError):
            tool_obj.invoke({"category": "鼠标", "user_id": "attacker"})
        with pytest.raises(ValidationError):
            tool_obj.invoke({"category": "鼠标", "min_budget_usd": 100, "max_budget_usd": 20})
        with pytest.raises(ValidationError):
            tool_obj.invoke({"category": "鼠标", "excluded_brands": "罗技"})
        with pytest.raises(ValidationError):
            tool_obj.invoke({"category": "鼠标", "excluded_connections": "无线"})


def test_presales_tool_four_flows_clarify_recommend_compare_and_relaxed(presales_tool):
    lc_tool = presales_tool.as_langchain_tool()

    # 1) clarify：空参数及需求过宽均先澄清
    empty_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {},
            "id": "call-empty",
            "type": "tool_call",
        }
    )
    assert empty_msg.artifact["ok"] is True
    assert empty_msg.artifact["data"]["action"] == "clarify"
    assert empty_msg.artifact["data"]["clarifying_question"]

    clarify_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"query_text": "我想买个鼠标，帮忙看看"},
            "id": "call-clarify",
            "type": "tool_call",
        }
    )
    assert isinstance(clarify_msg, ToolMessage)
    assert clarify_msg.artifact["ok"] is True
    assert json.loads(clarify_msg.content) == clarify_msg.artifact
    clarify_data = clarify_msg.artifact["data"]
    assert clarify_data["action"] == "clarify"
    assert clarify_data["clarifying_question"]
    assert clarify_data["candidates"] == []
    assert "2016年历史参考价" in clarify_data["price_and_stock_notice"]

    # 2) recommend：品牌+连接+人民币预算，带逐字原文证据与汇率说明
    rec_result = presales_tool.execute(
        PresalesRecommendQuery(
            category="鼠标",
            brand="罗技",
            connection="无线",
            max_budget_cny=360,
            query_text="平时办公室用，360块钱以内给我挑个罗技无线鼠标",
            limit=3,
        )
    )
    assert rec_result.ok is True
    rec_data = rec_result.data
    assert rec_data["action"] == "recommend"
    assert 1 <= len(rec_data["candidates"]) <= 3
    assert rec_data["budget_conversion_note"] and "7.2" in rec_data["budget_conversion_note"]
    for item in rec_data["candidates"]:
        assert item["brand"] == "Logitech"
        assert item["category"] == "mice"
        assert item["matched_reasons"] and item["evidence_quotes"]
        assert "2016年历史参考价" in item["historical_price_display"]
        assert "未知" in item["unknown_specs_notice"]

    # 3) compare：多款横向对比按 product_id 严格隔离
    cmp_result = presales_tool.execute(
        PresalesRecommendQuery(
            compare_models=["MS-P-0002", "MS-P-0067"],
            query_text="罗技M185和MS-P-0067对比一下哪款合适",
        )
    )
    assert cmp_result.ok is True
    cmp_data = cmp_result.data
    assert cmp_data["action"] == "compare"
    assert [c["product_id"] for c in cmp_data["candidates"]] == ["MS-P-0002", "MS-P-0067"]
    assert cmp_data["comparison_rows"]
    for row in cmp_data["comparison_rows"]:
        assert set(row["values"]) == {"MS-P-0002", "MS-P-0067"}

    # 4a) no_match_relaxed：目录外品类明确拒绝，不胡乱推荐
    oos_result = presales_tool.execute(
        PresalesRecommendQuery(query_text="我想买台27寸4K游戏显示器，预算两千以内")
    )
    assert oos_result.ok is True
    assert oos_result.data["action"] == "no_match_relaxed"
    assert oos_result.data["candidates"] == []
    assert any("显示器" in u for u in oos_result.data["unmet_constraints"])

    # 4b) no_match_relaxed：极端苛刻/未记载需求透明放宽并列明未核验项
    relaxed_result = presales_tool.execute(
        PresalesRecommendQuery(
            category="鼠标",
            brand="雷蛇",
            connection="蓝牙",
            use_cases=["静音", "高DPI"],
            max_budget_usd=5,
            query_text="有没有5美元以内安静又不吵人的高DPI雷蛇蓝牙鼠标",
        )
    )
    assert relaxed_result.ok is True
    relaxed_data = relaxed_result.data
    assert relaxed_data["action"] == "no_match_relaxed"
    assert relaxed_data["unmet_constraints"]
    assert relaxed_data["candidates"]
    assert all(c["relaxed_gaps"] for c in relaxed_data["candidates"])
    assert any(c["unverified_requirements"] for c in relaxed_data["candidates"])


# =============================================================================
# 2. DeepAgents 图执行：无身份公开只读、多轮澄清推荐、不污染售后状态与记忆
# =============================================================================


def test_presales_tool_runs_in_deep_agent_without_order_or_identity_and_keeps_state_clean(
    tmp_path,
):
    graph, model, memory = _graph_for(
        tmp_path,
        [
            tool_call("recommend_products", {"query_text": "想买个耳机，有什么建议吗"}, "call-1"),
            AIMessage(content="您主要用来办公通勤、听歌还是打游戏呢？大概预算多少？"),
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["降噪"],
                    "max_budget_usd": 150,
                    "query_text": "通勤听歌用，要降噪耳机，预算150美元以内",
                },
                "call-2",
            ),
            AIMessage(content="按2016年历史目录为您筛出几款带降噪记载的耳机，当前售价和库存未知。"),
        ],
    )
    cfg = {"configurable": {"thread_id": "t-public-presales"}}

    # 第一轮：不传 ToolContext（公开只读）触发 clarify，before_model 绝不短路为售后澄清
    s1 = graph.invoke(
        {"messages": [HumanMessage(content="想买个耳机，有什么建议吗", id="m-p-1")]},
        config=cfg,
    )
    tm1 = next(m for m in s1["messages"] if isinstance(m, ToolMessage))
    assert tm1.name == "recommend_products"
    assert tm1.artifact["ok"] is True
    assert tm1.artifact["data"]["action"] == "clarify"
    assert s1["messages"][-1].text == "您主要用来办公通勤、听歌还是打游戏呢？大概预算多少？"
    assert "recommend_products" in model._bound_tools[0]

    # 第二轮：同一线程补条件后进入 recommend
    s2 = graph.invoke(
        {"messages": [HumanMessage(content="通勤听歌用，要降噪耳机，预算150美元以内", id="m-p-2")]},
        config=cfg,
    )
    tm2 = [m for m in s2["messages"] if isinstance(m, ToolMessage)][-1]
    assert tm2.artifact["data"]["action"] == "recommend"
    assert tm2.artifact["data"]["candidates"]

    # 绝不污染售后计数器、主题、转人工状态或问题记忆
    assert not s2.get("active_support_topic")
    assert not s2.get("support_question_count")
    assert not s2.get("return_request_count")
    assert not s2.get("support_handoff")
    assert not s2.get("return_stage")
    assert memory.list("DEMO-U-004") == []


def test_presales_argument_spoofing_and_private_extra_field_are_blocked_in_middleware(tmp_path):
    graph, _, _ = _graph_for(
        tmp_path,
        [
            tool_call(
                "recommend_products",
                {"category": "鼠标", "user_id": "other", "PRIVATE_SECRET_KEY": "SECRET-123"},
                "spoof",
            ),
            AIMessage(content="参数格式不正确，请重新说明您的选品需求。"),
        ],
    )
    state = _invoke(
        graph,
        "帮我挑一款办公鼠标",
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-spoof"),
    )
    tm = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert tm.artifact["ok"] is False
    assert tm.artifact["error"]["code"] == "INVALID_ARGUMENTS"
    fields = tm.artifact["data"]["validation_fields"]
    assert {"field": "user_id", "type": "extra_forbidden"} in fields
    assert {"field": "<extra_field>", "type": "extra_forbidden"} in fields
    assert "SECRET-123" not in json.dumps(tm.artifact)


# =============================================================================
# 3. 工具执行策略：只读并发、依赖查单、与有状态售后工具冲突拦截
# =============================================================================


def test_presales_parallel_read_only_execution_in_official_tool_node(tmp_path, monkeypatch):
    barrier = threading.Barrier(2)
    threads: set[int] = set()
    original_recommend = ProductRecommender.recommend

    def traced_recommend(self, query):
        threads.add(threading.get_ident())
        barrier.wait(timeout=3)
        return original_recommend(self, query)

    monkeypatch.setattr(ProductRecommender, "recommend", traced_recommend)
    c1 = tool_call(
        "recommend_products",
        {"category": "鼠标", "brand": "罗技", "connection": "无线", "query_text": "罗技无线鼠标"},
        "rec-mouse",
    )
    c2 = tool_call(
        "recommend_products",
        {"category": "键盘", "use_cases": ["机械"], "query_text": "机械键盘"},
        "rec-kb",
    )
    graph, _, _ = _graph_for(tmp_path, [_batch(c1, c2), AIMessage(content="鼠标和键盘都挑好了")])
    collector = Collector()
    state = _invoke(
        graph,
        "帮我分别推荐一款罗技无线鼠标和一款机械键盘",
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-par"),
        collector=collector,
    )
    assert len(threads) == 2
    outputs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(outputs) == 2 and all(m.artifact["ok"] for m in outputs)
    executed = [
        e["data"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic" and e["data"].get("stage") == "tool_execution"
    ]
    assert len(executed) == 2 and all(e["executed"] for e in executed)


def test_presales_parallel_with_query_products_and_independent_order(tmp_path):
    ctx = ToolContext(user_id="DEMO-U-004", conversation_id="conv-mix")
    # 1) recommend_products + query_products 允许并行
    h1 = HumanMessage(content="看看罗技M185怎么样，顺便推荐一款50美元以内的蓝牙耳机", id="h1")
    a1 = _batch(
        tool_call("query_products", {"query": "罗技 M185"}, "p1"),
        tool_call(
            "recommend_products",
            {"category": "耳机", "connection": "蓝牙", "max_budget_usd": 50},
            "r1",
        ),
    )
    a1.id = "a1"
    d1 = evaluate_batch(
        {"messages": [h1, a1]}, ctx, "t1", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert d1["allowed"] is True

    # 2) 互不依赖的 query_order + recommend_products 允许并行
    h2 = HumanMessage(content="帮我查下DEMO-HP-O-0004发货了吗，另外推荐一款罗技无线鼠标", id="h2")
    a2 = _batch(
        tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "o2"),
        tool_call(
            "recommend_products",
            {"category": "鼠标", "brand": "罗技", "connection": "无线"},
            "r2",
        ),
    )
    a2.id = "a2"
    d2 = evaluate_batch(
        {"messages": [h2, a2]}, ctx, "t2", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert d2["allowed"] is True

    # 3) 明确依赖订单商品的 query_order + recommend_products 须先查单
    h3 = HumanMessage(content="查下订单DEMO-HP-O-0004里面买的耳机，顺便照着推荐一款升级款", id="h3")
    a3 = _batch(
        tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "o3"),
        tool_call("recommend_products", {"category": "耳机", "use_cases": ["降噪"]}, "r3"),
    )
    a3.id = "a3"
    d3 = evaluate_batch(
        {"messages": [h3, a3]}, ctx, "t3", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert d3["allowed"] is False
    assert d3["next_tools"] == ["query_order"]
    assert all(err["code"] == "TOOL_DEPENDENCY_REQUIRED" for err in d3["errors"].values())

    # 4) recommend_products + 有状态售后工具同批禁止执行
    h4 = HumanMessage(content="耳机左耳没声音，顺便给我推荐款蓝牙鼠标", id="h4")
    a4 = _batch(
        tool_call(
            "query_quality_support",
            {"category": "headphones", "issue": "左耳没声音"},
            "q4",
        ),
        tool_call("recommend_products", {"category": "鼠标", "connection": "蓝牙"}, "r4"),
    )
    a4.id = "a4"
    d4 = evaluate_batch(
        {"messages": [h4, a4]}, ctx, "t4", BusinessToolPolicyMiddleware.argument_schemas
    )
    assert d4["allowed"] is False
    assert all(err["code"] == "TOOL_PARALLEL_CONFLICT" for err in d4["errors"].values())


def test_presales_duplicate_call_and_same_turn_replay_are_blocked(tmp_path):
    rec = tool_call(
        "recommend_products",
        {"category": "鼠标", "brand": "罗技", "connection": "无线"},
        "rec-1",
    )
    dup = tool_call(
        "recommend_products",
        {"category": "鼠标", "brand": "罗技", "connection": "无线"},
        "rec-2",
    )
    graph, _, _ = _graph_for(
        tmp_path,
        [
            _batch(rec, dup),
            rec,
            tool_call(
                "recommend_products",
                {"category": "鼠标", "brand": "罗技", "connection": "无线"},
                "rec-replay",
            ),
            AIMessage(content="已基于首次结果推荐。"),
        ],
    )
    state = _invoke(
        graph,
        "给我挑个罗技无线鼠标",
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-dup"),
    )
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.artifact["error"]["code"] for m in tool_msgs[:2]] == [
        "DUPLICATE_TOOL_CALL",
        "DUPLICATE_TOOL_CALL",
    ]
    assert tool_msgs[2].artifact["ok"] is True
    assert tool_msgs[3].artifact["error"]["code"] == "TOOL_ALREADY_COMPLETED"


# =============================================================================
# 4. 售前 vs 售后边界严格隔离（开启 deterministic_quality_routing=True）
# =============================================================================


@pytest.mark.parametrize(
    "query",
    [
        "我想买个降噪耳机",
        "买个降噪耳机",
        "入一把背光机械键盘",
        "帮我找一款支持主动降噪的头戴耳机",
        "想看下你们店里的降噪耳机",
        "想看续航久一点的蓝牙耳机",
        "看看背光机械键盘",
        "想买一款带麦克风的游戏耳机",
        "预算50美元买个续航长的鼠标",
        "想买一把RGB背光机械键盘",
        "帮我挑一个降噪耳机",
        "帮我选一副降噪耳机",
        "想换一款无线带麦耳机",
        "300块钱以内有没有带降噪的耳机",
        "推荐个适合办公的静音鼠标",
    ],
)
def test_presales_colloquial_queries_never_hijacked_by_quality_fast_route(tmp_path, query):
    """即使售前问句含降噪/麦克风/续航/RGB等重叠词，也不得误入售后快路由或写故障记忆。"""
    graph, model, memory = _graph_for(
        tmp_path,
        [
            tool_call("recommend_products", {"query_text": query}, "call-pre"),
            AIMessage(content="已为您按2016年历史目录筛选参考候选。"),
        ],
        deterministic_quality_routing=True,
    )
    state = _invoke(
        graph,
        query,
        thread=f"t-pre-{abs(hash(query))}",
        context=ToolContext(user_id="DEMO-U-004", conversation_id=f"c-pre-{abs(hash(query))}"),
    )
    assert len(model._requests) == 2
    executed_tools = [m.name for m in state["messages"] if isinstance(m, ToolMessage)]
    assert executed_tools == ["recommend_products"]
    assert memory.list("DEMO-U-004") == []
    assert not state.get("active_support_topic")
    assert not state.get("support_question_count")


@pytest.mark.parametrize(
    "fault_query,expected_category",
    [
        ("我的耳机左耳没有声音", "headphones"),
        ("键盘背光不亮了", "keyboards"),
        ("我的耳机降噪不好使了，帮我看看", "headphones"),
        ("新买的鼠标刚用两天滚轮失灵了", "mice"),
        ("刚买的耳机降噪没效果", "headphones"),
        ("我花了300块钱买的鼠标滚轮乱跳", "mice"),
        ("键盘输入一个字老是连击", "keyboards"),
    ],
)
def test_actual_device_faults_still_route_to_quality_support_not_presales(
    tmp_path, fault_query, expected_category
):
    """真实已购设备故障（含金额/刚买等口语表达）必须继续路由到质量支持，绝不被售前劫持。"""
    graph, model, memory = _graph_for(
        tmp_path,
        [AIMessage(content="不应绕过质量快路由")],
        deterministic_quality_routing=True,
    )
    state = _invoke(
        graph,
        fault_query,
        thread=f"t-fault-{abs(hash(fault_query))}",
        context=ToolContext(
            user_id="DEMO-U-004", conversation_id=f"c-fault-{abs(hash(fault_query))}"
        ),
    )
    assert len(model._requests) == 0
    executed_tools = [m.name for m in state["messages"] if isinstance(m, ToolMessage)]
    assert executed_tools == ["record_issue_memory", "query_quality_support"]
    assert state["active_support_topic"] == "quality"
    assert state["support_question_scope"].startswith(f"{expected_category}:")
    assert state["support_question_count"] == 1
    assert len(memory.list("DEMO-U-004")) == 1


def test_safety_fault_and_followup_presales_turn_stay_strictly_isolated(tmp_path):
    """安全风险仍直达安全转人工；质量咨询后插问售前选品不误当环境补充也不加售后计数。"""
    # 1) 安全故障（充电很烫）即使提到预算词也不得落入售前
    gw = RecordingGateway()
    g_risk, model_risk, _ = _graph_for(
        tmp_path / "risk",
        [AIMessage(content="不应调用主模型")],
        deterministic_quality_routing=True,
        support_repository=_make_no_rule_rag(),
        handoff_gateway=gw,
    )
    s_risk = _invoke(
        g_risk,
        "我的耳机充电的时候很烫",
        thread="t-risk",
        context=ToolContext(user_id="DEMO-U-004", conversation_id="c-risk"),
    )
    assert len(model_risk._requests) == 0
    assert s_risk["support_phase"] == "transferred"
    assert s_risk["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)

    # 2) 先走一轮质量咨询，再在同会话里插问多种售前口语表达，均不得误判为环境补充
    for idx, followup in enumerate(
        [
            "我想买个新的蓝牙耳机",
            "买个蓝牙耳机",
            "帮我找一款蓝牙耳机",
            "推荐一款蓝牙耳机",
        ]
    ):
        g_seq, model_seq, memory_seq = _graph_for(
            tmp_path / f"seq_{idx}",
            [
                tool_call(
                    "recommend_products",
                    {"category": "耳机", "connection": "蓝牙", "query_text": followup},
                    f"rec-new-hp-{idx}",
                ),
                AIMessage(content="如果您打算另买一副蓝牙耳机，以下是2016年历史目录里的参考款式。"),
            ],
            deterministic_quality_routing=True,
        )
        ctx = ToolContext(user_id="DEMO-U-004", conversation_id=f"c-seq-{idx}")
        s1 = _invoke(g_seq, "我的耳机左耳没有声音", thread=f"t-seq-{idx}", context=ctx)
        assert s1["support_phase"] == "advised"
        assert s1["support_question_count"] == 1

        s2 = _invoke(g_seq, followup, thread=f"t-seq-{idx}", context=ctx)
        assert len(model_seq._requests) == 2, f"售前追问被售后快路由劫持：{followup}"
        assert s2["support_question_count"] == 1
        assert not s2.get("support_handoff")
        last_tool = [m for m in s2["messages"] if isinstance(m, ToolMessage)][-1]
        assert last_tool.name == "recommend_products"
        assert last_tool.artifact["data"]["action"] == "recommend"
        assert len(memory_seq.list("DEMO-U-004")) == 1


# =============================================================================
# 5. Prompt 约束核对与商城 turn_cards / /api/chat 卡片渲染兼容
# =============================================================================


def test_order_system_prompt_contains_presales_rules_and_boundaries():
    for token in (
        "【售前导购】",
        "recommend_products",
        "clarify",
        "compare",
        "no_match_relaxed",
        "unverified_requirements",
        "2016年历史参考价",
        "query_quality_support",
        "handle_return",
    ):
        assert token in ORDER_SYSTEM_PROMPT


def test_turn_cards_renders_presales_artifacts_with_identical_frontend_card_schema(presales_tool):
    lc_tool = presales_tool.as_langchain_tool()

    # 1) recommend -> 生成标准 products 卡片，字段与 chat.js 完全兼容且不含 user_id
    rec_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "鼠标",
                "brand": "罗技",
                "connection": "无线",
                "max_budget_usd": 50,
                "limit": 3,
            },
            "id": "call-card-rec",
            "type": "tool_call",
        }
    )
    human = HumanMessage(content="预算50美元以内推荐几款罗技无线鼠标", id="h-card-1")
    cards = turn_cards([human, rec_msg], "h-card-1")
    assert len(cards) == 1
    card = cards[0]
    assert set(card) == {"type", "needs_clarification", "total_matches", "notice", "products"}
    assert card["type"] == "products"
    assert card["needs_clarification"] is False
    assert card["total_matches"] >= len(card["products"]) >= 1
    assert "2016年历史参考价" in card["notice"]
    for product in card["products"]:
        assert set(product) == {"id", "name", "brand", "model", "category_name"}
        assert product["id"] and product["brand"] == "Logitech"

    # 2) clarify（无候选）与 error 状态不输出空商品卡片
    clarify_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"query_text": "想买个键盘"},
            "id": "call-card-clarify",
            "type": "tool_call",
        }
    )
    h_clarify = HumanMessage(content="想买个键盘", id="h-card-2")
    assert turn_cards([h_clarify, clarify_msg], "h-card-2") == []

    err_msg = ToolMessage(
        content=rec_msg.content,
        artifact=rec_msg.artifact,
        tool_call_id="call-err",
        name="recommend_products",
        status="error",
    )
    assert turn_cards([h_clarify, err_msg], "h-card-2") == []

    # 3) no_match_relaxed（total_strict_matches=0 但有放宽候选）total_matches 回落为展示数
    relaxed_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "鼠标",
                "brand": "不存在品牌XYZ",
                "max_budget_usd": 5,
            },
            "id": "call-card-relaxed",
            "type": "tool_call",
        }
    )
    h_relaxed = HumanMessage(content="5美元以内不存在品牌鼠标", id="h-card-3")
    relaxed_cards = turn_cards([h_relaxed, relaxed_msg], "h-card-3")
    assert len(relaxed_cards) == 1
    assert relaxed_cards[0]["total_matches"] == len(relaxed_cards[0]["products"]) > 0

    # 4) 去重 + MAX_PRODUCT_CARDS 上限生效
    cmp_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"compare_models": ["MS-P-0002", "MS-P-0067"]},
            "id": "call-card-cmp",
            "type": "tool_call",
        }
    )
    kb_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "键盘", "use_cases": ["机械"], "limit": 2},
            "id": "call-card-kb",
            "type": "tool_call",
        }
    )
    h_cap = HumanMessage(content="多组推荐对比", id="h-card-4")
    capped_cards = turn_cards([h_cap, rec_msg, rec_msg, cmp_msg, kb_msg], "h-card-4")
    assert len(capped_cards) == MAX_PRODUCT_CARDS


def test_web_chat_api_returns_presales_product_cards_without_breaking_history(tmp_path):
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "recommend_products",
                {
                    "category": "耳机",
                    "use_cases": ["降噪"],
                    "max_budget_usd": 200,
                    "query_text": "200美元以内帮我挑款降噪耳机",
                    "limit": 2,
                },
                "web-rec-1",
            ),
            AIMessage(
                content=(
                    "按2016年历史目录筛出两款带降噪记载的耳机，"
                    "所列均为2016年历史参考价，当前售价和库存未知。"
                )
            ),
        ]
    )
    graph = create_order_agent(settings, model=model)
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    initialize(
        accounts,
        {"DEMO-U-004": {"order_count": 1, "example_order_ids": []}},
        tmp_path / "credentials.json",
        True,
    )
    accounts.reset("demo_demo-u-004", "test-password")
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]
        assert (
            client.post(
                "/api/login",
                json={"username": "demo_demo-u-004", "password": "test-password"},
            ).status_code
            == 200
        )
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]

        resp = client.post("/api/chat", json={"message": "200美元以内帮我挑款降噪耳机"})
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["cards"]) == 1
        card = payload["cards"][0]
        assert card["type"] == "products"
        assert 1 <= len(card["products"]) <= 2
        assert all(p["category_name"] == "耳机" for p in card["products"])
        assert "user_id" not in json.dumps(card)

        # 会话历史持久化与前端刷新复用同一卡片结构
        session_msgs = client.get("/api/session").json()["messages"]
        assert session_msgs[-1]["cards"] == payload["cards"]


# =============================================================================
# 6. P1-4 / P1-5 / P1-6 / P1-7 真实 Chrome QA 端到端回归测试
# =============================================================================


def test_p1_4_and_p1_7_langchain_tool_enforces_brand_and_connection_exclusions(presales_tool):
    lc_tool = presales_tool.as_langchain_tool()

    kb_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "键盘",
                "connection": "无线",
                "excluded_brands": ["罗技"],
                "max_budget_cny": 200,
                "query_text": "我想买把无线键盘，200块以内，不要罗技的。",
            },
            "id": "call-no-logi-kb",
            "type": "tool_call",
        }
    )
    kb_data = kb_msg.artifact["data"]
    assert kb_data["action"] == "recommend"
    assert kb_data["candidates"]
    assert all(c["brand"] != "Logitech" for c in kb_data["candidates"])
    assert any(c["product_id"] == "KB-P-0030" for c in kb_data["candidates"])

    mouse_msg = lc_tool.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "鼠标",
                "connection": "有线",
                "excluded_connections": ["wireless"],
                "max_budget_cny": 100,
                "query_text": "我想买个鼠标，别给我推荐无线的，只要有线，预算100块。",
            },
            "id": "call-wired-only-mouse",
            "type": "tool_call",
        }
    )
    mouse_data = mouse_msg.artifact["data"]
    assert mouse_data["action"] == "recommend"
    assert mouse_data["candidates"]
    for cand in mouse_data["candidates"]:
        indexed = presales_tool.recommender.get_indexed(cand["product_id"])
        assert indexed is not None
        assert "wired" in indexed.connection_types
        assert "wireless" not in indexed.connection_types


def test_p1_5_turn_cards_supersedes_earlier_calls_and_deduplicates_products(
    repository, presales_tool
):
    lc_rec = presales_tool.as_langchain_tool()
    lc_query = ProductQueryTool(repository).as_langchain_tool()

    # 1) 多步纠偏：第 1 步误查了罗技键盘，第 2 步改为排除罗技并命中 Insignia；页面卡片绝不残留罗技
    h1 = HumanMessage(content="我想买把无线键盘，200块以内，不要罗技的。", id="h-p15-1")
    ai1 = tool_call(
        "recommend_products",
        {"category": "键盘", "brand": "罗技", "connection": "无线"},
        "call-step-1",
    )
    t1 = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"category": "键盘", "brand": "罗技", "connection": "无线"},
            "id": "call-step-1",
            "type": "tool_call",
        }
    )
    assert any(c["brand"] == "Logitech" for c in t1.artifact["data"]["candidates"])

    ai2 = tool_call(
        "recommend_products",
        {
            "category": "键盘",
            "connection": "无线",
            "excluded_brands": ["罗技"],
            "max_budget_cny": 200,
        },
        "call-step-2",
    )
    t2 = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {
                "category": "键盘",
                "connection": "无线",
                "excluded_brands": ["罗技"],
                "max_budget_cny": 200,
            },
            "id": "call-step-2",
            "type": "tool_call",
        }
    )
    ai_final = AIMessage(content="为您推荐 Insignia NS-PNK6811 无线键盘，已按要求排除罗技。")

    cards1 = turn_cards([h1, ai1, t1, ai2, t2, ai_final], "h-p15-1")
    assert len(cards1) == 1
    assert [p["id"] for p in cards1[0]["products"]] == ["KB-P-0030"]
    assert all(p["brand"] != "Logitech" for p in cards1[0]["products"])

    # 2) 第 1 步 query_products 含罗技，第 2 步 recommend_products 排除罗技 -> 仅保留最后批次
    h2 = HumanMessage(content="给我推荐个无线键盘，不要罗技，200以内", id="h-p15-2")
    ai_q = tool_call("query_products", {"query": "罗技 键盘"}, "call-q-1")
    tq = lc_query.invoke(
        {
            "name": "query_products",
            "args": {"query": "罗技 键盘"},
            "id": "call-q-1",
            "type": "tool_call",
        }
    )
    cards2 = turn_cards([h2, ai_q, tq, ai2, t2, ai_final], "h-p15-2")
    assert len(cards2) == 1
    assert [p["id"] for p in cards2[0]["products"]] == ["KB-P-0030"]

    # 3) 若最新成功批次合法返回 0 候选（如排除后无货），也必须清空前序旧卡片，绝不泄漏罗技
    h3 = HumanMessage(content="不要罗技，看看还有没有", id="h-p15-3")
    ai_empty = tool_call("recommend_products", {"query_text": "想买台显示器"}, "call-empty-2")
    t_empty = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"query_text": "想买台显示器"},
            "id": "call-empty-2",
            "type": "tool_call",
        }
    )
    assert t_empty.artifact["ok"] is True and t_empty.artifact["data"]["candidates"] == []
    empty_cards = turn_cards(
        [h3, ai1, t1, ai_empty, t_empty, AIMessage(content="暂未收录")],
        "h-p15-3",
    )
    assert empty_cards == []

    # 4) 若后续调用失败（ok=False），保留前一次成功商品批次
    h4 = HumanMessage(content="推荐非罗技无线键盘", id="h-p15-4")
    ai_fail = tool_call("query_products", {"query": "不存在型号XYZ"}, "call-fail-2")
    t_fail = lc_query.invoke(
        {
            "name": "query_products",
            "args": {"query": "不存在型号XYZ"},
            "id": "call-fail-2",
            "type": "tool_call",
        }
    )
    assert t_fail.artifact["ok"] is False
    cards4 = turn_cards([h4, ai2, t2, ai_fail, t_fail, ai_final], "h-p15-4")
    assert len(cards4) == 1
    assert [p["id"] for p in cards4[0]["products"]] == ["KB-P-0030"]

    # 5) 同批次并行调用包含重复 product_id（MS-P-0002）时，跨卡片严格按 product_id 去重
    h5 = HumanMessage(content="看看罗技M185并对比M185和M535", id="h-p15-5")
    c_m185 = tool_call("query_products", {"query": "罗技 M185"}, "par-q")
    c_cmp = tool_call("recommend_products", {"compare_models": ["MS-P-0002", "MS-P-0067"]}, "par-r")
    ai_par = _batch(c_m185, c_cmp)
    t_m185 = lc_query.invoke(
        {
            "name": "query_products",
            "args": {"query": "罗技 M185"},
            "id": "par-q",
            "type": "tool_call",
        }
    )
    t_cmp = lc_rec.invoke(
        {
            "name": "recommend_products",
            "args": {"compare_models": ["MS-P-0002", "MS-P-0067"]},
            "id": "par-r",
            "type": "tool_call",
        }
    )
    cards5 = turn_cards([h5, ai_par, t_m185, t_cmp, AIMessage(content="对比完成")], "h-p15-5")
    emitted_ids = [p["id"] for card in cards5 for p in card["products"]]
    assert emitted_ids == ["MS-P-0002", "MS-P-0067"]
    assert len(emitted_ids) == len(set(emitted_ids))

    # 6) 无 AIMessage 直接传入同品类连续 ToolMessage 时，后发结果同样覆盖前序罗技候选
    h6 = HumanMessage(content="无线键盘不要罗技", id="h-p15-6")
    cards6 = turn_cards([h6, t1, t2], "h-p15-6")
    assert len(cards6) == 1
    assert [p["id"] for p in cards6[0]["products"]] == ["KB-P-0030"]

    # 7) 第 1 步查单成功、第 2 步推荐商品成功 -> 订单卡片与最新商品卡片同时保留
    h7 = HumanMessage(content="查单并推荐键盘", id="h-p15-7")
    ai_ord = tool_call("query_order", {"order_id": "DEMO-HP-O-0004"}, "ord-1")
    t_ord = ToolMessage(
        content="{}",
        artifact={
            "ok": True,
            "data": {
                "order_id": "DEMO-HP-O-0004",
                "order_status_label": "已签收",
                "items": [{"name": "测试耳机", "model": "HP-1", "quantity": 1}],
            },
        },
        tool_call_id="ord-1",
        name="query_order",
    )
    cards7 = turn_cards([h7, ai_ord, t_ord, ai2, t2, ai_final], "h-p15-7")
    assert [c["type"] for c in cards7] == ["order", "products"]
    assert cards7[0]["order_id"] == "DEMO-HP-O-0004"
    assert [p["id"] for p in cards7[1]["products"]] == ["KB-P-0030"]


def test_p1_5_web_chat_multi_call_turn_never_leaks_superseded_logitech_cards(tmp_path):
    settings = Settings(after_sales_db_path=tmp_path / "after_sales.sqlite3")
    model = ScriptedChatModel(
        responses=[
            tool_call(
                "recommend_products",
                {"category": "键盘", "brand": "罗技", "connection": "无线"},
                "web-step-1",
            ),
            tool_call(
                "recommend_products",
                {
                    "category": "键盘",
                    "connection": "无线",
                    "excluded_brands": ["罗技"],
                    "max_budget_cny": 200,
                    "query_text": "我想买把无线键盘，200块以内，不要罗技的。",
                },
                "web-step-2",
            ),
            AIMessage(
                content=(
                    "已按要求排除罗技，为您推荐 Insignia NS-PNK6811 无线键盘"
                    "（21.99 USD，2016年历史参考价，非当前售价）。"
                )
            ),
        ]
    )
    graph = create_order_agent(settings, model=model)
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    initialize(
        accounts,
        {"DEMO-U-004": {"order_count": 1, "example_order_ids": []}},
        tmp_path / "credentials.json",
        True,
    )
    accounts.reset("demo_demo-u-004", "test-password")
    app = create_web_app(settings, graph=graph, log_dir=tmp_path / "logs", accounts=accounts)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]
        assert (
            client.post(
                "/api/login",
                json={"username": "demo_demo-u-004", "password": "test-password"},
            ).status_code
            == 200
        )
        client.headers["X-CSRF-Token"] = client.get("/api/session").json()["csrf_token"]

        resp = client.post(
            "/api/chat",
            json={"message": "我想买把无线键盘，200块以内，不要罗技的。"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["cards"]) == 1
        assert [p["id"] for p in payload["cards"][0]["products"]] == ["KB-P-0030"]
        assert all(p["brand"] != "Logitech" for p in payload["cards"][0]["products"])
        session_msgs = client.get("/api/session").json()["messages"]
        assert session_msgs[-1]["cards"] == payload["cards"]


def test_p1_6_m185_historical_price_consistent_across_query_and_recommend_tools(
    tmp_path, repository, presales_tool
):
    query_tool = ProductQueryTool(repository)

    # 1) query_products 查“罗技 M185”及带“历史参考价”关键词均一致返回 14.99 USD 与 2016 声明
    for q in ("罗技 M185", "MS-P-0002", "罗技 M185 历史参考价"):
        res = query_tool.execute(ProductQuery(query=q))
        assert res.ok is True
        assert res.data["match_type"] == "detail"
        product = res.data["products"][0]
        assert product["id"] == "MS-P-0002"
        assert product["historical_price_usd"] == pytest.approx(14.99)
        assert product["historical_price_cny_approx"] == pytest.approx(round(14.99 * 7.2, 2))
        assert product["historical_price_display"] == "14.99 USD（2016年历史参考价，非当前售价）"
        assert product["current_price"] is None
        assert product["stock"] is None
        assert "historical_price" not in product
        assert "2016年历史参考价" in res.data["notice"]

    # 2) recommend_products 查同一口语问题也返回完全一致的 14.99 USD 与 2016 历史参考价展示
    rec_res = presales_tool.execute(
        PresalesRecommendQuery(query_text="帮我查查罗技 M185 的历史参考价。")
    )
    assert rec_res.ok is True
    assert rec_res.data["action"] == "recommend"
    m185 = rec_res.data["candidates"][0]
    assert m185["product_id"] == "MS-P-0002"
    assert m185["historical_price_usd"] == pytest.approx(14.99)
    assert m185["historical_price_display"] == "14.99 USD（2016年历史参考价，非当前售价）"

    # 3) DeepAgents 连续多轮无论选择 query_products 还是 recommend_products，均稳定暴露 14.99 USD
    graph, _, _ = _graph_for(
        tmp_path,
        [
            tool_call("query_products", {"query": "罗技 M185"}, "price-q-1"),
            AIMessage(
                content=(
                    "罗技 M185 的2016年历史参考价为 14.99 USD"
                    "（非当前售价，当前售价与库存未知）。"
                )
            ),
            tool_call(
                "recommend_products",
                {"query_text": "帮我查查罗技 M185 的历史参考价。"},
                "price-r-2",
            ),
            AIMessage(
                content=(
                    "罗技 M185 的2016年历史参考价为 14.99 USD"
                    "（非当前售价，当前售价与库存未知）。"
                )
            ),
        ],
    )
    s1 = _invoke(graph, "帮我查查罗技 M185 的历史参考价。", thread="t-m185-price")
    tm1 = next(m for m in s1["messages"] if isinstance(m, ToolMessage))
    assert tm1.artifact["data"]["products"][0]["historical_price_usd"] == pytest.approx(14.99)
    assert (
        tm1.artifact["data"]["products"][0]["historical_price_display"]
        == "14.99 USD（2016年历史参考价，非当前售价）"
    )

    s2 = _invoke(graph, "帮我再查查罗技 M185 的历史参考价。", thread="t-m185-price")
    tm2 = [m for m in s2["messages"] if isinstance(m, ToolMessage)][-1]
    assert tm2.artifact["data"]["candidates"][0]["historical_price_usd"] == pytest.approx(14.99)
    assert (
        tm2.artifact["data"]["candidates"][0]["historical_price_display"]
        == "14.99 USD（2016年历史参考价，非当前售价）"
    )
