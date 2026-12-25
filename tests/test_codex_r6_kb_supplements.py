"""Codex R6 RAGFlow 本地知识补充包与 .gitignore 回归测试。

仅校验本地待上传 Markdown 补充包格式、零 ID 冲突、安全/适用边界、零敏感凭据泄露
及 .gitignore 放行规则；不连接或修改任何远端 RAGFlow 服务。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENTS_DIR = REPO_ROOT / "data" / "ragflow_knowledge" / "supplements"
MS06_PATH = SUPPLEMENTS_DIR / "MS_06_蓝牙鼠标按键与通用故障补充.md"
SUPP_README_PATH = SUPPLEMENTS_DIR / "README.md"
MS02_PATH = REPO_ROOT / "data" / "ragflow_knowledge" / "archived" / "MS_02_故障条件问答.md"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"

ALLOWED_MS_URLS = frozenset(
    {
        "https://support.microsoft.com/en-us/windows/hardware/bluetooth/troubleshoot-bluetooth-not-connecting-in-windows",
        "https://support.microsoft.com/en-us/windows/hardware/input-devices/mouse-and-keyboard-problems-in-windows",
    }
)
REQUIRED_BOLD_FIELDS = (
    "**问题与同义问法：**",
    "**适用条件：**",
    "**缺信息时：**",
    "**资料中的基础答复：**",
    "**处理边界：**",
    "**来源：**",
    "**来源性质：**",
)
EXPECTED_CHUNK_IDS = (
    "RAG-MS-K-LEFT-003",
    "RAG-MS-K-BT-BTN-001",
    "RAG-MS-K-BT-WAKE-001",
)
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
_CHUNK_HEADING_RE = re.compile(r"^##\s+(RAG-MS-[A-Z0-9-]+)\s*·\s*(.+?)\s*$", re.M)
_URL_RE = re.compile(r"https?://[^\s；;，,。)>]+")
_IPV4_RE = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|ragflow-[A-Za-z0-9_-]{12,}|Bearer\s+[A-Za-z0-9._-]{16,}|"
    r"(?:DEEP_API_KEY|RAGFLOW_API_KEY|QIWEN_API_KEY|LANGFUSE_SECRET_KEY)\s*=\s*\S+)",
    re.I,
)


def _parse_frontmatter(text: str) -> dict:
    match = _FRONTMATTER_RE.match(text)
    assert match is not None, "缺少合法 YAML frontmatter"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict)
    return parsed


def _parse_chunks(text: str) -> list[tuple[str, str, str]]:
    matches = list(_CHUNK_HEADING_RE.finditer(text))
    chunks: list[tuple[str, str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunks.append((match.group(1), match.group(2), text[start:end].strip()))
    return chunks


def _extract_field_line(body: str, label: str) -> str:
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(label):
            return stripped[len(label) :].strip()
    raise AssertionError(f"缺少必填字段：{label}")


def test_r6_kb_supplement_files_exist_and_frontmatter_matches_ms02():
    """验证 MS_06 与上传指南 README 存在，且 YAML frontmatter 键与 MS_02 一致。"""
    assert MS06_PATH.is_file()
    assert SUPP_README_PATH.is_file()
    assert MS02_PATH.is_file()

    ms02_meta = _parse_frontmatter(MS02_PATH.read_text(encoding="utf-8"))
    ms06_meta = _parse_frontmatter(MS06_PATH.read_text(encoding="utf-8"))

    assert set(ms06_meta.keys()) == set(ms02_meta.keys())
    assert ms06_meta["category"] == "mice"
    assert ms06_meta["knowledge_type"] == "scoped_troubleshooting"
    assert ms06_meta["review_status"] == "project_review_required"
    assert isinstance(ms06_meta["title"], str) and ms06_meta["title"].strip()
    assert isinstance(ms06_meta["version"], str) and ms06_meta["version"].strip()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ms06_meta["updated_on"]))


def test_r6_kb_supplement_chunks_structure_ids_and_zero_overlap_with_ms02():
    """验证 MS_06 全部分块字段完整、ID 零冲突、处理边界与 MS_02 逐字一致。"""
    ms02_text = MS02_PATH.read_text(encoding="utf-8")
    ms06_text = MS06_PATH.read_text(encoding="utf-8")

    ms02_chunks = _parse_chunks(ms02_text)
    ms06_chunks = _parse_chunks(ms06_text)

    ms02_ids = {chunk_id for chunk_id, _, _ in ms02_chunks}
    ms06_ids = [chunk_id for chunk_id, _, _ in ms06_chunks]

    assert len(ms06_ids) == len(set(ms06_ids))
    assert tuple(ms06_ids) == EXPECTED_CHUNK_IDS
    assert ms02_ids.isdisjoint(ms06_ids)
    assert "RAG-MS-K-LEFT-001" in ms02_ids
    assert "RAG-MS-K-LEFT-002" in ms02_ids

    # 同步核验与 archived 目录下所有 MS_* 历史归档文件亦无 ID 冲突
    archived_ms_ids: set[str] = set()
    for path in (REPO_ROOT / "data" / "ragflow_knowledge" / "archived").glob("MS_*.md"):
        archived_ms_ids.update(
            match.group(1) for match in _CHUNK_HEADING_RE.finditer(path.read_text(encoding="utf-8"))
        )
    assert archived_ms_ids.isdisjoint(ms06_ids)

    canonical_boundary = _extract_field_line(ms02_chunks[-1][2], "**处理边界：**")

    for chunk_id, _title, body in ms06_chunks:
        for field in REQUIRED_BOLD_FIELDS:
            value = _extract_field_line(body, field)
            assert value, f"{chunk_id} 的 {field} 为空"

        applicability = _extract_field_line(body, "**适用条件：**")
        missing_info = _extract_field_line(body, "**缺信息时：**")
        answer = _extract_field_line(body, "**资料中的基础答复：**")
        boundary = _extract_field_line(body, "**处理边界：**")
        source = _extract_field_line(body, "**来源：**")
        source_nature = _extract_field_line(body, "**来源性质：**")

        # 适用范围与安全边界：限定 Windows 10/11 蓝牙、显式排除 USB 有线与接收器、严禁拆机
        assert "Windows 10/11" in applicability
        assert "蓝牙" in applicability
        assert "USB有线" in applicability and "接收器" in applicability
        assert "不适用于USB有线" in applicability
        assert "非Windows" in applicability
        assert "不拆机" in body or "不要拆机" in body
        assert "不要拆机" in answer or "不拆机" in answer
        assert "拔下" not in answer and "USB端口" not in answer

        # 缺信息澄清：先核对 Windows 与蓝牙，不强制索要品牌型号，防止 E53 误直接出步骤
        assert "Windows" in missing_info and "蓝牙" in missing_info
        assert "无需额外索要品牌型号" in missing_info
        assert "不用插东西" in missing_info
        assert "不能套用" in missing_info

        # 处理边界与 MS_02 逐字一致
        assert boundary == canonical_boundary

        # 来源仅允许 MS_02 已核验的 Microsoft 公开支持链接，不捏造本地 JSON 锚点
        urls = _URL_RE.findall(source)
        assert urls, f"{chunk_id} 缺少来源 URL"
        assert set(urls).issubset(ALLOWED_MS_URLS)
        assert "support_knowledge.json" not in source
        assert source_nature.startswith("source_grounded_summary")

    # 重点核验 3 条补充知识的口语问法与低风险步骤完整落位
    by_id = {cid: body for cid, _, body in ms06_chunks}

    left_q = _extract_field_line(by_id["RAG-MS-K-LEFT-003"], "**问题与同义问法：**")
    left_a = _extract_field_line(by_id["RAG-MS-K-LEFT-003"], "**资料中的基础答复：**")
    for phrase in ("蓝牙鼠标左键没反应", "左键失灵", "左键点不动", "left click not working"):
        assert phrase in left_q
    for step_hint in ("电量", "其他程序", "蓝牙和其他设备", "删除", "重新配对", "微动"):
        assert step_hint in left_a

    btn_q = _extract_field_line(by_id["RAG-MS-K-BT-BTN-001"], "**问题与同义问法：**")
    btn_a = _extract_field_line(by_id["RAG-MS-K-BT-BTN-001"], "**资料中的基础答复：**")
    for phrase in ("右键没反应", "中键没反应", "滚轮不响应", "scroll wheel not working"):
        assert phrase in btn_q
    for step_hint in ("电量", "其他程序", "蓝牙和其他设备", "删除", "重新配对"):
        assert step_hint in btn_a

    wake_q = _extract_field_line(by_id["RAG-MS-K-BT-WAKE-001"], "**问题与同义问法：**")
    wake_a = _extract_field_line(by_id["RAG-MS-K-BT-WAKE-001"], "**资料中的基础答复：**")
    for phrase in ("休眠后没反应", "唤醒不了", "after sleep or idle"):
        assert phrase in wake_q
    for step_hint in ("电量", "电源开关", "蓝牙开关", "删除", "重新配对"):
        assert step_hint in wake_a

    assert (
        "> 用于本项目RAG开发的整理材料；问句与情境为模拟，不是真实用户工单。"
        "事实摘要、法律规则和项目处理流程分别标明；不能把案例当作已执行操作或店铺承诺。"
    ) in ms06_text


def test_r6_kb_supplement_readme_and_zero_secrets_or_public_ips():
    """验证上传指南覆盖 3 步同步/Parse/正反对照验收，且全补充包零密钥与公网 IP。"""
    readme_text = SUPP_README_PATH.read_text(encoding="utf-8")
    ms06_text = MS06_PATH.read_text(encoding="utf-8")

    for required in (
        "评测基础知识库",
        "MS_06_蓝牙鼠标按键与通用故障补充.md",
        "Parse",
        "不要上传到知识库",
        "RAG-MS-K-LEFT-003",
        "RAG-MS-K-BT-BTN-001",
        "RAG-MS-K-BT-WAKE-001",
        "左键点不动，就那种不用插东西的鼠标，电脑win11。",
        "对，蓝牙配对的啊。",
        "E53",
        "E55",
    ):
        assert required in readme_text

    for path, content in ((MS06_PATH, ms06_text), (SUPP_README_PATH, readme_text)):
        assert not _SECRET_RE.search(content), f"{path.name} 命中敏感凭据模式"
        assert not _IPV4_RE.search(content), f"{path.name} 命中 IPv4 地址"


def test_r6_gitignore_allows_r6_report_and_ragflow_supplements():
    """验证 .gitignore 紧接 R5 放行 R6 报告，且补充包目录不被忽略、/docs/* 仍默认忽略。"""
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert "/docs/*" in lines
    r5_idx = lines.index("!/docs/CODEX_R5_QA_FIXES_REPORT.md")
    assert lines[r5_idx + 1] == "!/docs/CODEX_R6_QA_FIXES_REPORT.md"

    def _is_ignored(rel_path: str) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "-q", rel_path],
            cwd=REPO_ROOT,
            check=False,
        )
        return result.returncode == 0

    assert _is_ignored("docs/CODEX_R6_QA_FIXES_REPORT.md") is False
    assert (
        _is_ignored("data/ragflow_knowledge/supplements/MS_06_蓝牙鼠标按键与通用故障补充.md")
        is False
    )
    assert _is_ignored("data/ragflow_knowledge/supplements/README.md") is False
    assert _is_ignored("docs/untracked_internal_notes.md") is True
