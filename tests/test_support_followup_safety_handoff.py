"""多轮安全风险快速转人工与守卫回退离线回归测试。

纯移动自 test_support_latency_and_handoff.py，全部断言保持不变。
"""

from langchain_core.messages import AIMessage, HumanMessage

from orderagent.agents.agent_factory import create_order_agent
from orderagent.evaluation.runner import Collector
from orderagent.repositories.issue_repository import IssueRepository
from orderagent.schemas.order_schema import ToolContext
from orderagent.schemas.support_schema import SupportKnowledge
from orderagent.settings import Settings
from orderagent.support_symptoms import match_followup_safety_risk
from orderagent.tools.support_tools import SAFETY_HANDOFF_PREFIX
from tests.fake_chat_model import ScriptedChatModel, tool_call
from tests.test_support_tools import RecordingGateway


def test_followup_safety_risk_fast_handoff_skips_llm_and_rag(tmp_path):
    """同质量会话多轮明确陈述发烫等安全风险时免主模型与 RAG，走原记忆与质量工具转人工。"""

    class OneShotThenBoomRag:
        def __init__(self, first_result):
            self.first_result = first_result
            self.calls = 0

        def find(self, query):
            self.calls += 1
            if self.calls == 1:
                if isinstance(self.first_result, Exception):
                    raise self.first_result
                return self.first_result
            raise AssertionError("多轮安全风险快路径不应再次触发 RAG 检索")

    # 1) 耳机已给方案（advised）后，第二轮“刚刚充电的时候特别烫。”零主模型、零 RAG 检索。
    hp_advice = SupportKnowledge(
        id="RAG-HP-SAFE-1",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对，换设备测试。",
        customer_reply="请先确认电量，重新配对，换设备测试。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )
    mem1 = IssueRepository(tmp_path / "safe_f1_chat.sqlite3")
    gw1 = RecordingGateway()
    rag1 = OneShotThenBoomRag(hp_advice)
    model1 = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g1 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "safe_f1.sqlite3"),
        model=model1,
        issue_repository=mem1,
        handoff_gateway=gw1,
        support_repository=rag1,
        deterministic_quality_routing=True,
    )
    cfg1 = {"configurable": {"thread_id": "t-safe-f1"}}
    s1 = g1.invoke(
        {"messages": [HumanMessage(content="我的蓝牙耳机左耳没声音怎么办？", id="sf1-1")]},
        config=cfg1,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-safe-f1"),
    )
    assert s1["support_phase"] == "advised"
    assert rag1.calls == 1
    linked1 = mem1.linked("DEMO-U-004", "conv-safe-f1")
    assert linked1 is not None

    collector = Collector()
    cfg1_t2 = {"configurable": {"thread_id": "t-safe-f1"}, "callbacks": [collector]}
    ctx1_web = ToolContext(
        user_id="DEMO-U-004", conversation_id="conv-safe-f1", issue_id=linked1
    )
    s2 = g1.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf1-2")]},
        config=cfg1_t2,
        context=ctx1_web,
    )
    assert len(model1._requests) == 0
    assert rag1.calls == 1
    assert s2["support_phase"] == "transferred"
    assert s2["support_question_count"] == 2
    assert s2["support_error_code"] == ""
    assert s2["support_handoff"]["code"] is None
    assert len(gw1.requests) == 1
    assert gw1.requests[0].issue == "刚刚充电的时候特别烫。"
    reply2 = s2["messages"][-1].text
    assert reply2.startswith(SAFETY_HANDOFF_PREFIX)
    assert "不要拆机" in reply2 and "对接人工客服成功" in reply2
    executed = [
        e["data"]["tool"]
        for e in collector.events
        if e["name"] == "tool_execution_diagnostic"
        and e["data"].get("stage") == "tool_execution"
        and e["data"].get("executed") is True
    ]
    assert executed == ["record_issue_memory", "query_quality_support"]
    ai_names = [m.name for m in s2["messages"] if isinstance(m, AIMessage) and m.name]
    assert ai_names[-2:] == [
        "deterministic_quality_safety_memory",
        "deterministic_quality_safety_query",
    ]
    saved = mem1.get("DEMO-U-004", linked1)
    assert any(
        ev["kind"] == "supplement"
        and ev["source"] == "user_statement"
        and ev["payload"]["text"] == "刚刚充电的时候特别烫。"
        for ev in saved["events"]
    )

    # 2) 首轮 awaiting_information 曾带 RAG_NO_APPLICABLE_RULE 时，次轮发烫清空旧码直出提醒。
    no_rule = ValueError("RAG_NO_APPLICABLE_RULE")
    no_rule.rag_decision = "not_applicable"
    mem2 = IssueRepository(tmp_path / "safe_f2_chat.sqlite3")
    gw2 = RecordingGateway()
    rag2 = OneShotThenBoomRag(no_rule)
    model2 = ScriptedChatModel(responses=[AIMessage(content="不应调用主模型")])
    g2 = create_order_agent(
        Settings(after_sales_db_path=tmp_path / "safe_f2.sqlite3"),
        model=model2,
        issue_repository=mem2,
        handoff_gateway=gw2,
        support_repository=rag2,
        deterministic_quality_routing=True,
    )
    cfg2 = {"configurable": {"thread_id": "t-safe-f2"}}
    a1 = g2.invoke(
        {"messages": [HumanMessage(content="我的键盘背光不亮了，但是可以打字。", id="sf2-1")]},
        config=cfg2,
        context=ToolContext(user_id="DEMO-U-004", conversation_id="conv-safe-f2"),
    )
    assert a1["support_phase"] == "awaiting_information"
    assert a1["support_error_code"] == "RAG_NO_APPLICABLE_RULE"
    linked2 = mem2.linked("DEMO-U-004", "conv-safe-f2")
    a2 = g2.invoke(
        {"messages": [HumanMessage(content="现在充电盒异常发热，烫手。", id="sf2-2")]},
        config=cfg2,
        context=ToolContext(
            user_id="DEMO-U-004", conversation_id="conv-safe-f2", issue_id=linked2
        ),
    )
    assert len(model2._requests) == 0
    assert rag2.calls == 1
    assert a2["support_phase"] == "transferred"
    assert a2["support_error_code"] == ""
    assert a2["messages"][-1].text.startswith(SAFETY_HANDOFF_PREFIX)
    assert "暂时没有找到" not in a2["messages"][-1].text
    assert len(gw2.requests) == 1


def test_followup_safety_risk_guards_fallback_to_original_chain(tmp_path):
    """不确定、假设、否定、引用、敏感、换题、纠错、混合意图、多问题、冲突与开关关回原链。"""
    # 1) 单元级正反匹配边界。
    for ok_text in (
        "刚刚充电的时候特别烫。",
        "充电的时候很烫手，还有焦味。",
        "现在电池鼓包了，充电特别烫。",
        "刚才耳机充电冒烟了！",
        "刚进水了，充电口异常发热。",
    ):
        assert match_followup_safety_risk(ok_text, "headphones"), f"应命中：{ok_text}"

    blocked_samples = [
        "充电的时候好像有点烫",
        "不确定是不是充电发烫",
        "充电的时候特别烫正常吗？",
        "如果充电的时候很烫怎么办",
        "万一充电发烫会起火吗",
        "刚刚充电的时候不发烫。",
        "没有充电发烫，只是左耳没声音",
        "不算烫手，就是有点温热",
        "朋友说他耳机充电的时候特别烫。",
        "他说：“刚刚充电的时候特别烫。”",
        "网上评论说这款充电特别烫",
        "刚刚充电的时候特别烫，联系我 13812345678",
        "刚刚充电的时候特别烫，我的密码是 123456",
        "我的鼠标刚刚充电的时候特别烫。",
        "另外一个耳机刚刚充电很烫",
        "说错了，不是左耳没声音，是刚刚充电特别烫",
        "刚刚充电的时候特别烫，我要退货。",
        "刚刚充电的时候特别烫，顺便查一下订单",
        "刚刚充电的时候特别烫，请直接转人工客服",
        "上次充电的时候特别烫",
    ]
    for bad_text in blocked_samples:
        assert not match_followup_safety_risk(bad_text, "headphones"), f"应回原链：{bad_text}"

    # 2) 端到端回退验证：开关关、不确定/否定/混合、多问题、事实冲突、跨用户、待办退货。
    hp_advice = SupportKnowledge(
        id="RAG-HP-GUARD",
        category="headphones",
        question="蓝牙耳机左耳无声",
        answer="请先确认电量，重新配对。",
        customer_reply="请先确认电量，重新配对。",
        applicability="蓝牙耳机",
        source={"handling": "basic_troubleshooting"},
        data_origin="ragflow_retrieval",
    )

    class FixedAdviceRag:
        def find(self, query):
            return hp_advice

    def _setup_advised(name: str, *, routing: bool = True):
        mem = IssueRepository(tmp_path / f"{name}_chat.sqlite3")
        gw = RecordingGateway()
        q1_text = "我的蓝牙耳机左耳没声音怎么办？"
        model = ScriptedChatModel(
            responses=(
                [AIMessage(content=f"回退-{name}")]
                if routing
                else [
                    tool_call(
                        "query_quality_support",
                        {"category": "headphones", "issue": q1_text},
                        f"{name}-q1",
                    ),
                    AIMessage(content=f"回退-{name}"),
                ]
            )
        )
        graph = create_order_agent(
            Settings(after_sales_db_path=tmp_path / f"{name}.sqlite3"),
            model=model,
            issue_repository=mem,
            handoff_gateway=gw,
            support_repository=FixedAdviceRag(),
            deterministic_quality_routing=routing,
        )
        cfg = {"configurable": {"thread_id": f"t-{name}"}}
        conv = f"conv-{name}"
        graph.invoke(
            {"messages": [HumanMessage(content=q1_text, id=f"{name}-1")]},
            config=cfg,
            context=ToolContext(user_id="DEMO-U-004", conversation_id=conv),
        )
        return graph, mem, gw, model, cfg, conv

    # 2a) 开关关闭回原链。
    g_off, _, gw_off, m_off, cfg_off, conv_off = _setup_advised("sf_off", routing=False)
    r_off = g_off.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_off-2")]},
        config=cfg_off,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_off),
    )
    assert len(m_off._requests) == 2
    assert r_off["messages"][-1].text == "回退-sf_off"
    assert not gw_off.requests

    # 2b) 不确定/否定/引用/混合退货/换品类均回原链。
    for idx, sample in enumerate(
        (
            "充电的时候好像有点烫",
            "刚刚充电的时候不发烫。",
            "朋友说他耳机充电的时候特别烫。",
            "刚刚充电的时候特别烫，我要退货。",
            "我的鼠标刚刚充电的时候特别烫。",
        )
    ):
        g_b, mem_b, gw_b, m_b, cfg_b, conv_b = _setup_advised(f"sf_neg_{idx}")
        lid = mem_b.linked("DEMO-U-004", conv_b)
        rb = g_b.invoke(
            {"messages": [HumanMessage(content=sample, id=f"sf_neg_{idx}-2")]},
            config=cfg_b,
            context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_b, issue_id=lid),
        )
        assert len(m_b._requests) == 1, f"未回原链：{sample}"
        assert rb["messages"][-1].text == f"回退-sf_neg_{idx}"
        assert not gw_b.requests

    # 2c) 同一会话存在多个问题（has_multiple_issues）回原链。
    g_mul, mem_mul, gw_mul, m_mul, cfg_mul, conv_mul = _setup_advised("sf_multi")
    mem_mul.append(
        "DEMO-U-004",
        None,
        "statement",
        {"text": "我的键盘背光不亮"},
        "user_statement",
        "multi-extra",
        conv_mul,
        "m-extra",
    )
    r_mul = g_mul.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_multi-2")]},
        config=cfg_mul,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_mul),
    )
    assert len(m_mul._requests) == 1
    assert r_mul["messages"][-1].text == "回退-sf_multi"
    assert not gw_mul.requests

    # 2d) 关联问题已有事实冲突回原链。
    g_cf, mem_cf, gw_cf, m_cf, cfg_cf, conv_cf = _setup_advised("sf_cf")
    lid_cf = mem_cf.linked("DEMO-U-004", conv_cf)
    mem_cf.append(
        "DEMO-U-004",
        lid_cf,
        "supplement",
        {"text": "当前是蓝牙连接"},
        "user_statement",
        "cf-bt",
        conv_cf,
        "m-cf-bt",
    )
    mem_cf.append(
        "DEMO-U-004",
        lid_cf,
        "supplement",
        {"text": "我用的是有线连接"},
        "user_statement",
        "cf-wired",
        conv_cf,
        "m-cf-wired",
    )
    assert mem_cf.get("DEMO-U-004", lid_cf)["conflicts"]
    r_cf = g_cf.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_cf-2")]},
        config=cfg_cf,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_cf, issue_id=lid_cf),
    )
    assert len(m_cf._requests) == 1
    assert r_cf["messages"][-1].text == "回退-sf_cf"
    assert not gw_cf.requests

    # 2e) 跨用户或 issue_id 不一致回原链。
    g_cu, _, gw_cu, m_cu, cfg_cu, conv_cu = _setup_advised("sf_cu")
    r_cu = g_cu.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_cu-2")]},
        config=cfg_cu,
        context=ToolContext(user_id="DEMO-U-001", conversation_id=conv_cu),
    )
    assert len(m_cu._requests) == 1
    assert r_cu["messages"][-1].text == "回退-sf_cu"
    assert not gw_cu.requests

    g_mm, _, gw_mm, m_mm, cfg_mm, conv_mm = _setup_advised("sf_mm")
    r_mm = g_mm.invoke(
        {"messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_mm-2")]},
        config=cfg_mm,
        context=ToolContext(
            user_id="DEMO-U-004", conversation_id=conv_mm, issue_id="MISMATCH-ISSUE-ID"
        ),
    )
    assert len(m_mm._requests) == 1
    assert r_mm["messages"][-1].text == "回退-sf_mm"
    assert not gw_mm.requests

    # 2f) 存在待办退货（return_stage 非空）回原链。
    g_ret, mem_ret, gw_ret, m_ret, cfg_ret, conv_ret = _setup_advised("sf_ret")
    lid_ret = mem_ret.linked("DEMO-U-004", conv_ret)
    r_ret = g_ret.invoke(
        {
            "messages": [HumanMessage(content="刚刚充电的时候特别烫。", id="sf_ret-2")],
            "return_stage": "awaiting_information",
            "return_has_request": True,
        },
        config=cfg_ret,
        context=ToolContext(user_id="DEMO-U-004", conversation_id=conv_ret, issue_id=lid_ret),
    )
    assert len(m_ret._requests) == 1
    assert r_ret["messages"][-1].text == "回退-sf_ret"
    assert not gw_ret.requests
