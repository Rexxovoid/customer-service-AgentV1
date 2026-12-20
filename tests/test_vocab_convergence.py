"""规则词表单一来源收敛与合并前后等价性的离线单元测试（全部采用口语化用户提问）。"""

import pytest

from orderagent import support_symptoms as ss
from orderagent.tools import support_tools as st


def test_single_source_vocab_invariants():
    """验证各单一来源词表之间的包含关系与复用一致性。"""
    assert set(ss._THERMAL_SAFETY_TERMS) < set(ss.SAFETY_RISK_TERMS)
    assert len(ss.SAFETY_RISK_TERMS) == len(ss._THERMAL_SAFETY_TERMS) + len(
        ss._NON_THERMAL_SAFETY_TERMS
    )
    for term in ss._ALL_DONE_TERMS:
        assert ss.ALL_DONE_RE.search(term)
        assert ss.OUTCOME_REPORTED_RE.search(term)
    assert st._ALL_DONE_RE is ss.ALL_DONE_RE
    assert st._OUTCOME_REPORTED_RE is ss.OUTCOME_REPORTED_RE


@pytest.mark.parametrize(
    "utterance,expected_safety,expected_thermal",
    [
        ("刚刚充电的时候特别烫，还有一股焦味", True, True),
        ("我这耳机进水后充不了电了", True, False),
        ("我的耳机不发烫也没有异味，就是左耳没声音", False, False),
        ("充电盒并不发烫，就是指示灯老闪", False, False),
        ("电池好像有点鼓包了，充电口还发热", True, True),
    ],
)
def test_safety_and_thermal_shared_vocab_equivalence(utterance, expected_safety, expected_thermal):
    """安全风险与充电热异常复用同一热词词表，正反否定口语一致。"""
    assert ss.has_safety_risk_term(utterance) is expected_safety
    assert ss.has_charging_thermal_symptom(utterance) is expected_thermal


@pytest.mark.parametrize(
    "utterance,expected_pii",
    [
        ("QQ音乐放歌的时候耳机左耳没声音", False),
        ("微信语音对方一直听不到我说话", False),
        ("麻烦联系我 13812345678 说一下怎么修", True),
        ("加我微信 wx_demo12345 发视频给你看", True),
        ("我把 qq号 12345678 发你了", True),
    ],
)
def test_pii_shared_stems_preserve_non_pii_apps(utterance, expected_pii):
    """PII 标签词干收敛后，仍不误杀 QQ音乐、微信语音等常见口语场景。"""
    assert ss.contains_contact_or_pii(utterance) is expected_pii


def test_environment_os_and_brand_single_source_alignment():
    """操作系统与品牌词表收敛后，三个环境检测函数口径完全一致且避免英文子串误命中。"""
    # “苹果手机”在提取、已知系统与未提系统降级检测中保持一致
    ios_msg = "我用苹果手机连耳机一直没声音"
    assert "iOS" in ss.extract_explicit_environment(ios_msg)
    assert ss.has_known_system(ios_msg) is True
    assert ss.detect_assumed_unstated_os("请先去 Windows 声音设置看看", ios_msg) is None

    # “bios”不再被误判为 iOS
    bios_msg = "进 bios 后键盘灯不亮了"
    assert ss.extract_explicit_environment(bios_msg) == ""
    assert ss.has_known_system(bios_msg) is False
    assert ss.detect_assumed_unstated_os("请先去 Windows 驱动里检查", bios_msg) == "Windows"

    # 28 个品牌共用词表，“ROG”正常识别，“program”不再误判为 ROG
    assert ss.has_known_model("我的鼠标是华硕 ROG 的，光标老是飘") is True
    assert "ROG" in ss.extract_explicit_environment("我的鼠标是华硕 ROG 的，光标老是飘")
    assert ss.has_known_model("我的电脑打开 program 时鼠标有点卡顿") is False


@pytest.mark.parametrize(
    "utterance,expected_fast,expected_handoff,expected_followup_safe",
    [
        ("我的蓝牙耳机左耳没声音怎么办？", ("headphones", "蓝牙"), False, False),
        ("我的耳机坏了，不用排查，请直接帮我转人工客服。", None, True, False),
        ("请不要转人工，我的蓝牙耳机左耳没声音怎么办？", None, False, False),
        ("刚刚充电的时候特别烫。", None, False, True),
        ("如果充电很烫怎么办？", None, False, False),
        ("朋友说他的耳机刚刚充电特别烫。", None, False, False),
        ("我想退货，这副耳机不想要了。", None, False, False),
    ],
)
def test_exclusion_vocab_convergence_preserves_routing_guards(
    utterance, expected_fast, expected_handoff, expected_followup_safe
):
    """三大排除正则复用共享词块后，首轮快路由、主动人工与多轮安全守卫完全等价。"""
    assert ss.match_single_category_quality(utterance) == expected_fast
    assert ss.match_explicit_handoff_request(utterance) is expected_handoff
    assert ss.match_followup_safety_risk(utterance, "headphones") is expected_followup_safe


def test_support_tools_reuses_clarify_and_outcome_vocab():
    """验证 support_tools 复用单一来源的澄清前缀、双侧词与结果反馈正则。"""
    assert st.quality_question(["还需要确认：系统？"]) == "你用的设备是什么系统？"
    assert st.quality_question(["需核对的条件：有线 / 蓝牙"]) == "你用的是有线或蓝牙吗？"
    assert (
        st._field_already_answered("请问是单边还是两边没声音？", "两边都没声音", {}) is True
    )
    assert st._snapshot_matches_category({"title": "鼠标滚轮回滚", "events": []}, "mice") is True
    assert (
        st._snapshot_matches_category({"title": "鼠标滚轮回滚", "events": []}, "keyboards")
        is False
    )
    assert st._reported_last_advice_outcome("刚才那些步骤我都试过了，还是没声音", {}) is True
    assert st._reported_last_advice_outcome("我还没试过换设备", {}) is False
