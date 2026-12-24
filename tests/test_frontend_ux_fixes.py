"""P2 前端 UX（受限 Markdown 纯 DOM 安全渲染、中文网络错误提示）与 .gitignore 回归测试。"""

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
ADMIN_JS_PATH = STATIC_DIR / "admin.js"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"


def _strip_js_comments(source: str) -> str:
    """移除 JS 块注释与行注释（保留字符串字面量），便于检查禁用 DOM API。"""
    pattern = re.compile(
        r"""
        (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
        | (?P<block>/\*[\s\S]*?\*/)
        | (?P<line>//[^\n]*)
        """,
        re.VERBOSE,
    )
    return pattern.sub(lambda m: m.group("string") or "", source)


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


def test_static_js_forbids_inner_html_and_exposes_safe_helpers():
    chat_src = CHAT_JS_PATH.read_text(encoding="utf-8")
    admin_src = ADMIN_JS_PATH.read_text(encoding="utf-8")
    chat_code = _strip_js_comments(chat_src)
    admin_code = _strip_js_comments(admin_src)

    forbidden = (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function(",
    )
    for token in forbidden:
        assert token not in chat_code, f"chat.js must never use {token}"
        assert token not in admin_code, f"admin.js must never use {token}"

    for fn in (
        "function renderSafeMarkdown(",
        "function renderInlineMarkdown(",
        "function formatUserErrorMessage(",
    ):
        assert fn in chat_code
    assert "function formatUserErrorMessage(" in admin_code
    assert 'role === "assistant"' in chat_code
    assert "content.classList.add(\"md-content\")" in chat_code
    assert "content.append(renderSafeMarkdown(text))" in chat_code
    assert "content.textContent = text;" in chat_code
    assert "error.isNetworkError = true;" in chat_code
    assert "error.isNetworkError = true;" in admin_code


def test_chat_css_defines_responsive_markdown_and_table_scroll_rules():
    css = CHAT_CSS_PATH.read_text(encoding="utf-8")
    for selector in (
        ".message-text.md-content",
        ".md-content strong",
        ".md-content code",
        ".md-content ul, .md-content ol",
        ".md-table-wrap",
        ".md-table-wrap table",
        ".md-table-wrap th",
        ".md-table-wrap td",
    ):
        assert selector in css, f"chat.css missing style rule: {selector}"

    table_wrap_match = re.search(r"\.md-table-wrap\s*\{([^}]+)\}", css)
    assert table_wrap_match is not None
    table_wrap_body = table_wrap_match.group(1)
    assert "overflow-x: auto" in table_wrap_body
    assert "max-width: 100%" in table_wrap_body

    md_content_match = re.search(r"\.message-text\.md-content\s*\{([^}]+)\}", css)
    assert md_content_match is not None
    md_content_body = md_content_match.group(1)
    assert "white-space: normal" in md_content_body
    assert "max-width: 100%" in md_content_body
    assert "min-width: 0" in md_content_body


def test_static_assets_served_cleanly_with_strict_csp(tmp_path):
    settings = Settings(
        after_sales_db_path=tmp_path / "after_sales.sqlite3",
        evolution_interval_seconds=0,
    )
    accounts = AccountStore(tmp_path / "accounts.sqlite3")
    app = create_web_app(settings, log_dir=tmp_path / "logs", accounts=accounts)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "unsafe-inline" not in page.headers["content-security-policy"]

        js_res = client.get("/static/chat.js")
        assert js_res.status_code == 200
        assert "renderSafeMarkdown" in js_res.text
        assert "formatUserErrorMessage" in js_res.text

        css_res = client.get("/static/chat.css")
        assert css_res.status_code == 200
        assert ".md-table-wrap" in css_res.text


def test_gitignore_ignores_tmp_and_allows_qa_fixes_report():
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert ".tmp/" in lines
    assert "!/docs/PRESALES_SHOPPING_GUIDE.md" in lines
    assert "!/docs/BROWSER_QA_FIXES_REPORT.md" in lines
    presales_idx = lines.index("!/docs/PRESALES_SHOPPING_GUIDE.md")
    qa_report_idx = lines.index("!/docs/BROWSER_QA_FIXES_REPORT.md")
    assert qa_report_idx == presales_idx + 1

    git = shutil.which("git")
    if git:
        ignored_shot = subprocess.run(
            [git, "check-ignore", ".tmp/browser-qa/shot.png"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert ignored_shot.returncode == 0

        ignored_local_doc = subprocess.run(
            [git, "check-ignore", "docs/local_private_notes.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert ignored_local_doc.returncode == 0

        allowed_qa_report = subprocess.run(
            [git, "check-ignore", "docs/BROWSER_QA_FIXES_REPORT.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert allowed_qa_report.returncode == 1


def test_node_syntax_check_for_chat_and_admin_js():
    node = shutil.which("node")
    if not node:
        pytest.skip("node executable not available in PATH")
    for path in (CHAT_JS_PATH, ADMIN_JS_PATH):
        res = subprocess.run(
            [node, "--check", str(path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{path.name} syntax error:\n{res.stderr}"


def test_node_runtime_safe_markdown_rendering_xss_and_network_errors():
    """在 Node vm 中以禁写 innerHTML 的最小 DOM 真实运行 chat.js 与 admin.js 逻辑。"""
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

  return {document, bySelector, FakeNode};
}

function serialize(node) {
  if (node.nodeType === 3) return {t: "#text", v: node.textContent};
  const out = {t: node.tagName};
  if (node.className) out.c = node.className;
  if (node.start !== undefined) out.start = node.start;
  out.ch = node.children.map(serialize);
  return out;
}

function collectTags(node, acc = []) {
  if (node.nodeType === 1) acc.push(node.tagName);
  for (const child of node.children) collectTags(child, acc);
  return acc;
}

function loadScript(filePath, fetchImpl) {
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
    fetch: fetchImpl,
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
  const source = fs.readFileSync(filePath, "utf8");
  vm.runInContext(source, context, {filename: filePath});
  return {context, document, bySelector};
}

async function main() {
  let currentFetch = () => Promise.resolve({
    ok: true,
    status: 200,
    headers: {get: () => null},
    json: async () => ({authenticated: false, csrf_token: "t", items: []}),
  });
  const chat = loadScript("src/orderagent/static/chat.js", (...args) => currentFetch(...args));

  // 1) Markdown 块级 + 行内综合渲染（含无空行紧邻的对比表格、有序/无序列表、嵌套子项、小数不误判）
  const sampleMd = [
    "### 为您推荐以下有线鼠标",
    "**类型**：有线 USB 鼠标，型号 `M185`（注意 `**保留星号**` 与 **型号 `G102`**）。",
    "线长 1.5米，适合办公。",
    "- 第一项 **加粗**",
    "  - 嵌套子项 `USB`",
    "* 第二项",
    "• 第三项",
    "1）先检查 USB 接口",
    "2）重启电脑后再试",
    "以下是参数对比：",
    "| 型号 | 连接方式 | 历史参考价 |",
    "| --- | :---: | ---: |",
    "| **罗技 M100** | 有线 \\| USB | `US$9.99` |",
    "| 雷蛇 DeathAdder | 有线 USB | US$49.99 |",
    "> 价格均为历史参考价，非当前售价。",
    "---",
  ].join("\n");

  const mdHost = chat.document.createElement("div");
  mdHost.append(chat.context.renderSafeMarkdown(sampleMd));
  const mdTree = serialize(mdHost);
  const mdTags = collectTags(mdHost);

  // 2) XSS 恶意载荷测试（覆盖段落、粗体、行内代码、列表与表格单元格）
  const xssPayload = [
    '<script>alert(1)</script> <img src=x onerror=alert(1)>',
    '- **<svg onload=alert(1)>** 和 `<iframe src="javascript:alert(1)">`',
    '| 列1 | 列2 |',
    '| --- | --- |',
    '| <script>evil()</script> | [点我](javascript:alert(1)) |',
  ].join("\n");
  const xssHost = chat.document.createElement("div");
  xssHost.append(chat.context.renderSafeMarkdown(xssPayload));
  const xssTags = collectTags(xssHost);
  const xssText = xssHost.textContent;

  // 3) addMessage: user 纯文本 vs assistant 安全 Markdown
  const messagesBox = chat.bySelector.get("#messages");
  messagesBox.replaceChildren();
  chat.context.addMessage("user", "**不是粗体** <script>alert(1)</script>");
  chat.context.addMessage("assistant", "**类型**：有线鼠标");
  const userContent = messagesBox.children[0].children[1].children[1];
  const assistantContent = messagesBox.children[1].children[1].children[1];

  // 4) formatUserErrorMessage 覆盖所有常见浏览器网络异常与服务端中文透传
  const fmt = chat.context.formatUserErrorMessage;
  const errCases = {
    failedToFetch: fmt(new TypeError("Failed to fetch")),
    firefoxNetwork: fmt(new TypeError("NetworkError when attempting to fetch resource.")),
    safariLoadFailed: fmt(new TypeError("Load failed")),
    chromeDisconnected: fmt(new Error("net::ERR_INTERNET_DISCONNECTED")),
    abortError: fmt({name: "AbortError", message: "The user aborted a request."}),
    timeoutMsg: fmt(new Error("Request timed out")),
    server401: fmt(Object.assign(new Error("账号或密码错误 问题编号：req-42"), {status: 401})),
    server503: fmt(
      Object.assign(new Error("服务未配置 DEEP_API_KEY，暂不可发起对话。"), {status: 503}),
    ),
  };

  // 5) 模拟 fetch 抛 TypeError("Failed to fetch") 时 request() 与 connect() 的端到端表现
  currentFetch = () => Promise.reject(new TypeError("Failed to fetch"));
  let requestErr = null;
  try {
    await chat.context.request("/api/session");
  } catch (e) {
    requestErr = {message: e.message, isNetworkError: Boolean(e.isNetworkError)};
  }
  await chat.context.connect();
  const noticeEl = chat.bySelector.get("#notice");
  const noticeText = noticeEl.textContent;
  const noticeButtons = noticeEl.children
    .filter(c => c.tagName === "BUTTON")
    .map(b => b.textContent);

  // 6) admin.js 网络错误拦截同样映射为中文
  let adminFetch = () => Promise.resolve({
    ok: true,
    status: 200,
    headers: {get: () => null},
    json: async () => ({authenticated: false, csrf_token: "a"}),
  });
  const admin = loadScript("src/orderagent/static/admin.js", (...args) => adminFetch(...args));
  adminFetch = () => Promise.reject(new TypeError("Failed to fetch"));
  let adminRequestErr = null;
  try {
    await admin.context.request("/api/admin/session");
  } catch (e) {
    adminRequestErr = {message: e.message, isNetworkError: Boolean(e.isNetworkError)};
  }

  console.log(JSON.stringify({
    mdTree,
    mdTags,
    xssTags,
    xssText,
    userIsPlain:
      !userContent.classList.contains("md-content") &&
      !collectTags(userContent).includes("STRONG"),
    userText: userContent.textContent,
    assistantIsMd:
      assistantContent.classList.contains("md-content") &&
      collectTags(assistantContent).includes("STRONG"),
    errCases,
    requestErr,
    noticeText,
    noticeButtons,
    adminRequestErr,
  }));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
    res = _run_node(node_script)

    # 1) Markdown 结构验证
    md_tags = set(res["mdTags"])
    expected_tags = (
        "P",
        "STRONG",
        "CODE",
        "UL",
        "OL",
        "LI",
        "TABLE",
        "THEAD",
        "TBODY",
        "TR",
        "TH",
        "TD",
        "BLOCKQUOTE",
        "HR",
    )
    for expected_tag in expected_tags:
        assert expected_tag in md_tags, f"Missing expected rendered tag: {expected_tag}"

    top_children = res["mdTree"]["ch"]
    # 验证表格包裹在 .md-table-wrap 中，且含对齐类名与转义竖线还原
    table_wraps = [
        n
        for n in top_children
        if n.get("t") == "DIV" and "md-table-wrap" in n.get("c", "")
    ]
    assert len(table_wraps) == 1
    table = table_wraps[0]["ch"][0]
    assert table["t"] == "TABLE"
    thead_ths = table["ch"][0]["ch"][0]["ch"]
    assert [th.get("c", "") for th in thead_ths] == ["", "md-align-center", "md-align-right"]
    tbody_rows = table["ch"][1]["ch"]
    assert len(tbody_rows) == 2
    first_row_cell_1_text = "".join(c.get("v", "") for c in tbody_rows[0]["ch"][1]["ch"])
    assert first_row_cell_1_text == "有线 | USB"

    # 验证小数 "1.5米" 未被误判为有序列表
    paragraphs = [
        n
        for n in top_children
        if n.get("t") == "P" and "md-heading" not in n.get("c", "")
    ]
    assert any("1.5米" in json.dumps(p, ensure_ascii=False) for p in paragraphs)

    # 验证反引号内的 **保留星号** 保持在 CODE 内且未变成 STRONG
    assert any(
        '"t": "CODE"' in json.dumps(p, ensure_ascii=False)
        and "**保留星号**" in json.dumps(p, ensure_ascii=False)
        for p in paragraphs
    )

    # 验证 1）2） 渲染为 OL，且含 2 个 LI
    ols = [n for n in top_children if n.get("t") == "OL"]
    assert len(ols) == 1 and len(ols[0]["ch"]) == 2

    # 验证无序列表支持嵌套子列表
    uls = [n for n in top_children if n.get("t") == "UL"]
    assert len(uls) == 1 and len(uls[0]["ch"]) == 3
    assert any(child.get("t") == "UL" for child in uls[0]["ch"][0]["ch"])

    # 2) XSS 绝对安全验证
    xss_tags = set(res["xssTags"])
    for forbidden_tag in ("SCRIPT", "IMG", "SVG", "IFRAME", "A", "STYLE", "OBJECT", "EMBED"):
        assert forbidden_tag not in xss_tags, f"XSS tag leaked into DOM: {forbidden_tag}"
    for literal in (
        "<script>alert(1)</script>",
        "<img src=x onerror=alert(1)>",
        "<svg onload=alert(1)>",
        "<script>evil()</script>",
    ):
        assert literal in res["xssText"]

    # 3) user 保持纯文本，assistant 渲染 Markdown
    assert res["userIsPlain"] is True
    assert res["userText"] == "**不是粗体** <script>alert(1)</script>"
    assert res["assistantIsMd"] is True

    # 4) 网络错误中文映射 + 服务端中文透传
    err_cases = res["errCases"]
    for key in ("failedToFetch", "firefoxNetwork", "safariLoadFailed", "chromeDisconnected"):
        msg = err_cases[key]
        assert "网络" in msg and "重新连接" in msg
        assert "Failed to fetch" not in msg
        assert "NetworkError" not in msg
        assert "Load failed" not in msg
        assert "ERR_INTERNET_DISCONNECTED" not in msg

    for key in ("abortError", "timeoutMsg"):
        msg = err_cases[key]
        assert "超时" in msg
        assert "aborted" not in msg.lower()
        assert "timed out" not in msg.lower()

    assert err_cases["server401"] == "账号或密码错误 问题编号：req-42"
    assert err_cases["server503"] == "服务未配置 DEEP_API_KEY，暂不可发起对话。"

    # 5) request() / connect() 端到端网络失败提示与“重新连接”按钮保留
    assert res["requestErr"]["isNetworkError"] is True
    assert "网络" in res["requestErr"]["message"]
    assert "Failed to fetch" not in res["requestErr"]["message"]
    assert "网络" in res["noticeText"]
    assert "Failed to fetch" not in res["noticeText"]
    assert "重新连接" in res["noticeButtons"]

    # 6) admin.js 网络错误同样转中文
    assert res["adminRequestErr"]["isNetworkError"] is True
    assert "网络" in res["adminRequestErr"]["message"]
    assert "Failed to fetch" not in res["adminRequestErr"]["message"]
