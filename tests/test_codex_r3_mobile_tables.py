"""Codex R3 移动端窄屏（390×844）Markdown 对比表响应式卡片化与 .gitignore 回归测试。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from orderagent.accounts import AccountStore
from orderagent.settings import PROJECT_ROOT, Settings
from orderagent.web import create_web_app

STATIC_DIR = PROJECT_ROOT / "src" / "orderagent" / "static"
CHAT_JS_PATH = STATIC_DIR / "chat.js"
CHAT_CSS_PATH = STATIC_DIR / "chat.css"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"


def _strip_js_comments(source: str) -> str:
    """移除 JS 块注释与行注释（保留字符串字面量），用于检查禁用 DOM API。"""
    pattern = re.compile(
        r"""
        (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
        | (?P<block>/\*[\s\S]*?\*/)
        | (?P<line>//[^\n]*)
        """,
        re.VERBOSE,
    )
    return pattern.sub(lambda m: m.group("string") or "", source)


def _extract_media_block(css: str, query: str) -> str:
    """提取指定 @media (...) { ... } 规则块主体，支持嵌套大括号。"""
    marker = f"@media {query}"
    start = css.find(marker)
    assert start != -1, f"Missing media query block: {marker}"
    open_brace = css.find("{", start)
    assert open_brace != -1, f"Malformed media query block: {marker}"
    depth = 0
    for idx in range(open_brace, len(css)):
        ch = css[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[open_brace + 1 : idx]
    raise AssertionError(f"Unclosed media query block: {marker}")


def _run_node(script: str) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node executable not available in PATH")
    completed = subprocess.run(
        [node, "-e", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, (
        f"Node script failed (rc={completed.returncode}):\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    return json.loads(completed.stdout)


def test_chat_js_syntax_csp_and_responsive_table_contracts():
    chat_src = CHAT_JS_PATH.read_text(encoding="utf-8")
    chat_code = _strip_js_comments(chat_src)
    html_src = INDEX_HTML_PATH.read_text(encoding="utf-8")

    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function(",
    ):
        assert forbidden not in chat_code, f"chat.js must never use {forbidden}"

    assert 'td.setAttribute("data-label"' in chat_code
    assert '"md-table-responsive"' in chat_code
    assert "md-table-wrap-responsive" in chat_code
    assert 'style="' not in html_src

    node = shutil.which("node")
    if node:
        res = subprocess.run(
            [node, "--check", str(CHAT_JS_PATH)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"chat.js syntax error:\n{res.stderr}"


def test_chat_css_mobile_stacked_cards_and_desktop_scroll_fallback():
    css = CHAT_CSS_PATH.read_text(encoding="utf-8")

    # 桌面端与宽表（>5 列）继续保留 .md-table-wrap 横向滚动兜底
    table_wrap_match = re.search(r"\.md-table-wrap\s*\{([^}]+)\}", css)
    assert table_wrap_match is not None
    table_wrap_body = table_wrap_match.group(1)
    assert "overflow-x: auto" in table_wrap_body
    assert "max-width: 100%" in table_wrap_body

    # @media (max-width: 640px) 覆盖 390×844 移动端，且位于 620px 规则之后确保层叠优先
    idx_620 = css.find("@media (max-width: 620px)")
    idx_640 = css.find("@media (max-width: 640px)")
    assert idx_620 != -1 and idx_640 != -1
    assert idx_640 > idx_620, "@media (max-width: 640px) must come after @media (max-width: 620px)"

    mobile_block = _extract_media_block(css, "(max-width: 640px)")
    assert ".md-table-wrap.md-table-wrap-responsive" in mobile_block
    assert ".md-table-responsive" in mobile_block
    assert ".md-table-responsive thead" in mobile_block
    assert "clip: rect(0 0 0 0)" in mobile_block
    assert ".md-table-responsive tbody tr" in mobile_block
    assert "border: 1px solid var(--line)" in mobile_block
    assert "border-radius: 10px" in mobile_block
    assert "data-label" in mobile_block
    assert "content: attr(data-label)" in mobile_block
    assert "overflow-wrap: anywhere" in mobile_block
    assert "width: 100%" in mobile_block
    assert "min-width: 0" in mobile_block
    assert ".md-align-center" in mobile_block
    assert ".md-align-right" in mobile_block
    assert "text-align: left" in mobile_block


def test_static_assets_serve_r3_mobile_table_rules_with_strict_csp(tmp_path):
    settings = Settings(
        after_sales_db_path=tmp_path / "after_sales.sqlite3",
        evolution_interval_seconds=0,
    )
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    app = create_web_app(settings, log_dir=tmp_path / "logs", accounts=accounts)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        page = client.get("/")
        assert page.status_code == 200
        csp = page.headers["content-security-policy"]
        assert "style-src 'self'" in csp
        assert "unsafe-inline" not in csp

        js_res = client.get("/static/chat.js")
        assert js_res.status_code == 200
        assert "md-table-responsive" in js_res.text
        assert "data-label" in js_res.text

        css_res = client.get("/static/chat.css")
        assert css_res.status_code == 200
        assert "@media (max-width: 640px)" in css_res.text
        assert "attr(data-label)" in css_res.text
        assert "overflow-wrap: anywhere" in css_res.text


def test_gitignore_allows_codex_r3_qa_fixes_report_and_ignores_other_docs():
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert "/docs/*" in lines
    assert "!/docs/CODEX_R2_QA_FIXES_REPORT.md" in lines
    assert "!/docs/CODEX_R3_QA_FIXES_REPORT.md" in lines

    r2_idx = lines.index("!/docs/CODEX_R2_QA_FIXES_REPORT.md")
    r3_idx = lines.index("!/docs/CODEX_R3_QA_FIXES_REPORT.md")
    assert r3_idx == r2_idx + 1, (
        "!/docs/CODEX_R3_QA_FIXES_REPORT.md must be right below !/docs/CODEX_R2_QA_FIXES_REPORT.md"
    )

    git = shutil.which("git")
    if git:
        allowed_r3 = subprocess.run(
            [git, "check-ignore", "docs/CODEX_R3_QA_FIXES_REPORT.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert allowed_r3.returncode == 1

        for local_doc in (
            "docs/2026-12-24+local_r3_internal_log.md",
            "docs/rules.md",
        ):
            ignored_other = subprocess.run(
                [git, "check-ignore", local_doc],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            assert ignored_other.returncode == 0, f"{local_doc} must stay ignored"


def test_node_runtime_responsive_table_data_labels_bounds_and_xss():
    """在 Node vm 禁写 innerHTML 假 DOM 下实测对比表 data-label、响应式类与 XSS 安全。"""
    node_script = r"""
const fs = require("fs");
const vm = require("vm");

function createFakeDom() {
  class ClassList {
    constructor(el) { this.el = el; this.set = new Set(); }
    add(...names) { names.filter(Boolean).forEach(n => this.set.add(n)); this.el._syncClass(); }
    remove(...names) { names.forEach(n => this.set.delete(n)); this.el._syncClass(); }
    toggle(name, force) {
      if (force === undefined) {
        if (this.set.has(name)) this.set.delete(name); else this.set.add(name);
      } else if (force) this.set.add(name); else this.set.delete(name);
      this.el._syncClass();
    }
    contains(name) { return this.set.has(name); }
    toString() { return [...this.set].join(" "); }
  }

  class FakeNode {
    constructor(nodeType, tagName = "") {
      this.nodeType = nodeType;
      this.tagName = tagName;
      this.children = [];
      this.attrs = {};
      this.dataset = {};
      this.style = {};
      this.hidden = false;
      this.disabled = false;
      this.value = "";
      this.scrollTop = 0;
      this.scrollHeight = 100;
      this.isConnected = true;
      this._text = "";
      this.classList = new ClassList(this);
    }
    _syncClass() { this._className = this.classList.toString(); }
    get className() { return this._className || ""; }
    set className(val) {
      this._className = String(val || "");
      this.classList.set = new Set(this._className.split(/\s+/).filter(Boolean));
    }
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this.children.map(c => c.textContent).join("");
    }
    set textContent(val) {
      if (this.nodeType === 3) { this._text = String(val ?? ""); return; }
      this.children = [new FakeText(String(val ?? ""))];
    }
    get innerHTML() { throw new Error("FORBIDDEN_INNER_HTML_GET"); }
    set innerHTML(_) { throw new Error("FORBIDDEN_INNER_HTML_SET"); }
    get outerHTML() { throw new Error("FORBIDDEN_OUTER_HTML"); }
    set outerHTML(_) { throw new Error("FORBIDDEN_OUTER_HTML"); }
    insertAdjacentHTML() { throw new Error("FORBIDDEN_INSERT_ADJACENT_HTML"); }
    append(...nodes) {
      for (const n of nodes) {
        if (n === null || n === undefined) continue;
        if (typeof n === "string") this.children.push(new FakeText(n));
        else if (n.nodeType === 11) {
          this.children.push(...n.children);
          n.children = [];
        } else {
          this.children.push(n);
        }
      }
    }
    prepend(...nodes) { this.children.unshift(...nodes); }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    remove() {}
    after() {}
    setAttribute(k, v) { this.attrs[k] = String(v); }
    getAttribute(k) {
      return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
    }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener() {}
    dispatchEvent() {}
    focus() {}
    scrollIntoView() {}
    getClientRects() { return [{}]; }
    closest() { return null; }
    querySelector() { return new FakeNode(1, "SPAN"); }
    querySelectorAll() { return []; }
  }

  class FakeText extends FakeNode {
    constructor(text) { super(3, "#text"); this._text = String(text ?? ""); }
  }

  class FakeFragment extends FakeNode {
    constructor() { super(11, "#fragment"); }
  }

  const bySelector = new Map();
  const getEl = sel => {
    if (!bySelector.has(sel)) bySelector.set(sel, new FakeNode(1, "DIV"));
    return bySelector.get(sel);
  };

  const document = {
    documentElement: new FakeNode(1, "HTML"),
    body: new FakeNode(1, "BODY"),
    activeElement: null,
    createElement: tag => new FakeNode(1, String(tag).toUpperCase()),
    createElementNS: (_ns, tag) => new FakeNode(1, String(tag).toUpperCase()),
    createTextNode: text => new FakeText(text),
    createDocumentFragment: () => new FakeFragment(),
    querySelector: sel => getEl(sel),
    querySelectorAll: () => [],
    addEventListener: () => {},
  };

  return {document, bySelector};
}

function collectTags(node, acc = []) {
  if (node.nodeType === 1) acc.push(node.tagName);
  for (const child of node.children) collectTags(child, acc);
  return acc;
}

function hasInlineStyleAttr(node) {
  if (node.nodeType === 1 && Object.prototype.hasOwnProperty.call(node.attrs, "style")) {
    return true;
  }
  return node.children.some(hasInlineStyleAttr);
}

function inspectTable(wrap) {
  const table = wrap.children[0];
  const thead = table.children.find(c => c.tagName === "THEAD");
  const tbody = table.children.find(c => c.tagName === "TBODY");
  const headers = thead
    ? thead.children[0].children.map(th => th.textContent)
    : [];
  const rows = tbody
    ? tbody.children.map(tr =>
        tr.children.map(td => ({
          dataLabel: td.getAttribute("data-label"),
          className: td.className,
          text: td.textContent,
          tags: collectTags(td),
        })),
      )
    : [];
  return {
    wrapClass: wrap.className,
    tableClass: table.className,
    headers,
    rows,
    hasInlineStyle: hasInlineStyleAttr(wrap),
    allTags: collectTags(wrap),
  };
}

function renderOneTable(chat, md) {
  const host = chat.document.createElement("div");
  host.append(chat.context.renderSafeMarkdown(md));
  const wrap = host.children.find(
    c => c.tagName === "DIV" && c.classList.contains("md-table-wrap"),
  );
  return inspectTable(wrap);
}

function main() {
  const {document, bySelector} = createFakeDom();
  const windowObj = {
    setTimeout: () => 1,
    clearTimeout: () => {},
    setInterval: () => 1,
    clearInterval: () => {},
    requestAnimationFrame: fn => fn(),
    scrollTo: () => {},
    confirm: () => true,
    getComputedStyle: () => ({visibility: "visible"}),
    localStorage: {getItem: () => null, setItem: () => {}},
  };
  const context = vm.createContext({
    document,
    window: windowObj,
    navigator: {onLine: true},
    HTMLElement: function HTMLElement() {},
    Event: function Event(name) { this.type = name; },
    crypto: {randomUUID: () => "00000000-0000-0000-0000-000000000000"},
    fetch: () => Promise.resolve({
      ok: true,
      status: 200,
      headers: {get: () => null},
      json: async () => ({authenticated: false, csrf_token: "t", items: []}),
    }),
    console,
    Date,
    Map,
    Set,
    Array,
    Object,
    String,
    Number,
    Boolean,
    RegExp,
    Error,
    TypeError,
    Promise,
    JSON,
    Math,
  });
  const source = fs.readFileSync("src/orderagent/static/chat.js", "utf8");
  vm.runInContext(source, context, {filename: "src/orderagent/static/chat.js"});
  const chat = {context, document, bySelector};

  // 1) R3 QA #283 真实 3 列双型号对比表
  const compare3Col = renderOneTable(chat, [
    "| 对比项 | MS-P-0002 | MS-P-0067 |",
    "| --- | :---: | ---: |",
    "| 名称 | Logitech M185 Wireless Optical Mouse - Gray " +
      "| Logitech M535 Bluetooth Optical Mouse - Black |",
    "| 2016年历史参考价 | 14.99 USD（约107.93元） | 39.99 USD（约287.93元） |",
    "| 连接方式 | 无线 USB | 蓝牙 |",
  ].join("\n"));

  // 2) 5 列多维度对比表（含加粗/行内代码/转义竖线表头 + 不齐行补齐与合并）
  const compare5Col = renderOneTable(chat, [
    "| **型号** | 品牌 | `历史参考价` | 佩戴方式 | 连接 \\| 接口 |",
    "| --- | --- | ---: | --- | --- |",
    "| `PS202NC` | **Phiaton** | 89 USD | 入耳式 | 蓝牙 |",
    "| M185 | Logitech | 14.99 USD |",
    "| M535 | Logitech | 39.99 USD | 无线 | 蓝牙 | 备用说明 |",
  ].join("\n"));

  // 3) 2 列键值表 + 空表头单元格
  const compare2ColEmptyHead = renderOneTable(chat, [
    "|  | 参数值 |",
    "| --- | --- |",
    "| 品牌 | Logitech |",
  ].join("\n"));

  // 4) 宽表（6 列 > 5 列）回退到横向滚动，不加 md-table-responsive，但仍安全写入 data-label
  const wide6Col = renderOneTable(chat, [
    "| 型号 | 品牌 | 参考价 | 佩戴方式 | 连接方式 | 备注 |",
    "| --- | --- | --- | --- | --- | --- |",
    "| HP-1 | Sony | 99 USD | 头戴式 | 有线 | 示例 |",
  ].join("\n"));

  // 5) 单列表与仅表头无数据行表格：不加 md-table-responsive（避免隐藏 thead 后空表）
  const single1Col = renderOneTable(chat, [
    "| 单列说明 |",
    "| --- |",
    "| 仅有一列 |",
  ].join("\n"));

  const headerOnly = renderOneTable(chat, [
    "| 对比项 | MS-P-0002 |",
    "| --- | --- |",
  ].join("\n"));

  // 6) XSS 恶意载荷同时出现在表头与单元格中
  const xssTable = renderOneTable(chat, [
    '| <script>alert(1)</script> | " onmouseover="alert(2) | <img src=x onerror=alert(3)> |',
    "| --- | --- | --- |",
    '| <svg onload=alert(4)> | **<iframe src="javascript:alert(5)">** | `<script>x</script>` |',
  ].join("\n"));

  // 7) 端到端 addMessage: assistant 渲染响应式卡片表，user 保持纯文本
  const messagesBox = bySelector.get("#messages");
  messagesBox.replaceChildren();
  const mdMsg = [
    "| 对比项 | MS-P-0002 | MS-P-0067 |",
    "| --- | --- | --- |",
    "| 连接方式 | 无线 USB | 蓝牙 |",
  ].join("\n");
  context.addMessage("assistant", mdMsg);
  context.addMessage("user", mdMsg);
  const assistantBody = messagesBox.children[0].children[1].children[1];
  const assistantWrap = assistantBody.children.find(c => c.classList.contains("md-table-wrap"));
  const userBody = messagesBox.children[1].children[1].children[1];

  console.log(JSON.stringify({
    compare3Col,
    compare5Col,
    compare2ColEmptyHead,
    wide6Col,
    single1Col,
    headerOnly,
    xssTable,
    assistantTable: inspectTable(assistantWrap),
    userHasTableTag: collectTags(userBody).includes("TABLE"),
  }));
}

main();
"""
    res = _run_node(node_script)

    # 1) 3 列双型号对比表：挂 md-table-responsive + 全部 td 的 data-label 精确匹配 th
    c3 = res["compare3Col"]
    assert "md-table-wrap-responsive" in c3["wrapClass"].split()
    assert "md-table-responsive" in c3["tableClass"].split()
    assert c3["hasInlineStyle"] is False
    assert c3["headers"] == ["对比项", "MS-P-0002", "MS-P-0067"]
    assert len(c3["rows"]) == 3
    for row in c3["rows"]:
        assert [cell["dataLabel"] for cell in row] == c3["headers"]
    assert [cell["className"] for cell in c3["rows"][0]] == [
        "",
        "md-align-center",
        "md-align-right",
    ]

    # 2) 5 列多维度对比表：表头去掉 Markdown 标记后写入 data-label，缺列补齐/超列合并均对齐
    c5 = res["compare5Col"]
    assert "md-table-wrap-responsive" in c5["wrapClass"].split()
    assert "md-table-responsive" in c5["tableClass"].split()
    expected_h5 = ["型号", "品牌", "历史参考价", "佩戴方式", "连接 | 接口"]
    assert c5["headers"] == expected_h5
    assert len(c5["rows"]) == 3
    for row in c5["rows"]:
        assert [cell["dataLabel"] for cell in row] == expected_h5
    # 行内元素保留在 td 中，未破坏 <code> / <strong>
    assert "CODE" in c5["rows"][0][0]["tags"]
    assert "STRONG" in c5["rows"][0][1]["tags"]
    assert c5["rows"][1][3]["text"] == ""
    assert c5["rows"][2][4]["text"] == "蓝牙 | 备用说明"

    # 3) 2 列表 + 空表头
    c2 = res["compare2ColEmptyHead"]
    assert "md-table-responsive" in c2["tableClass"].split()
    assert [cell["dataLabel"] for cell in c2["rows"][0]] == ["", "参数值"]

    # 4) 6 列宽表：不加 md-table-responsive（走 .md-table-wrap 横向滚动），但 data-label 仍安全赋值
    w6 = res["wide6Col"]
    assert "md-table-wrap-responsive" not in w6["wrapClass"].split()
    assert "md-table-responsive" not in w6["tableClass"].split()
    assert [cell["dataLabel"] for cell in w6["rows"][0]] == [
        "型号",
        "品牌",
        "参考价",
        "佩戴方式",
        "连接方式",
        "备注",
    ]

    # 5) 1 列表 & 仅表头无数据行：不加 md-table-responsive
    assert "md-table-responsive" not in res["single1Col"]["tableClass"].split()
    assert res["single1Col"]["rows"][0][0]["dataLabel"] == "单列说明"
    assert "md-table-responsive" not in res["headerOnly"]["tableClass"].split()
    assert "md-table-wrap-responsive" not in res["headerOnly"]["wrapClass"].split()

    # 6) XSS 载荷：无任何危险标签泄露，data-label 保持字面纯文本，无内联 style
    xss = res["xssTable"]
    assert "md-table-responsive" in xss["tableClass"].split()
    assert xss["hasInlineStyle"] is False
    forbidden_tags = {"SCRIPT", "IMG", "SVG", "IFRAME", "STYLE", "A", "OBJECT", "EMBED"}
    assert not (set(xss["allTags"]) & forbidden_tags)
    assert [cell["dataLabel"] for cell in xss["rows"][0]] == [
        "<script>alert(1)</script>",
        '" onmouseover="alert(2)',
        "<img src=x onerror=alert(3)>",
    ]
    assert [cell["text"] for cell in xss["rows"][0]] == [
        "<svg onload=alert(4)>",
        '<iframe src="javascript:alert(5)">',
        "<script>x</script>",
    ]

    # 7) 端到端 addMessage：仅 assistant 渲染响应式表格
    assert "md-table-responsive" in res["assistantTable"]["tableClass"].split()
    assert [cell["dataLabel"] for cell in res["assistantTable"]["rows"][0]] == [
        "对比项",
        "MS-P-0002",
        "MS-P-0067",
    ]
    assert res["userHasTableTag"] is False
