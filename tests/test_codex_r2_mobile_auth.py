"""Codex R2 P1-6（移动端刷新后立即点击客服重复弹登录框）与 .gitignore 回归测试。"""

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


def test_chat_js_syntax_csp_and_hydration_contracts():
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

    assert "let sessionReadyPromise = null;" in chat_code
    assert "async function ensureSessionHydrated()" in chat_code
    assert "let openChatHydrationPromise = null;" in chat_code
    assert 'id="float-service"' in html_src
    assert 'id="login-panel" hidden' in html_src
    assert 'id="chat-drawer" aria-label="店铺客服" aria-hidden="true"' in html_src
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


def test_static_page_serves_mobile_auth_hydration_fix_with_strict_csp(tmp_path):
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
        assert "ensureSessionHydrated" in js_res.text
        assert "sessionReadyPromise" in js_res.text


def test_gitignore_allows_codex_r2_qa_fixes_report_and_ignores_other_docs():
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert "/docs/*" in lines
    assert "!/docs/BROWSER_QA_FIXES_REPORT.md" in lines
    assert "!/docs/CODEX_R2_QA_FIXES_REPORT.md" in lines

    r1_idx = lines.index("!/docs/BROWSER_QA_FIXES_REPORT.md")
    r2_idx = lines.index("!/docs/CODEX_R2_QA_FIXES_REPORT.md")
    assert r2_idx == r1_idx + 1, (
        "!/docs/CODEX_R2_QA_FIXES_REPORT.md must be right below !/docs/BROWSER_QA_FIXES_REPORT.md"
    )

    git = shutil.which("git")
    if git:
        allowed_r2 = subprocess.run(
            [git, "check-ignore", "docs/CODEX_R2_QA_FIXES_REPORT.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert allowed_r2.returncode == 1

        ignored_other = subprocess.run(
            [git, "check-ignore", "docs/2026-12-24+local_internal_log.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert ignored_other.returncode == 0


def test_node_runtime_mobile_refresh_auth_race_scenarios():
    """在 Node vm 中模拟慢速 /api/session 与移动端刷新后立即点击/双击等完整竞态场景。"""
    node_script = r"""
const fs = require("fs");
const vm = require("vm");

function createDeferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return {promise, resolve, reject};
}

function makeResponse(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {get: () => null},
    json: async () => payload,
  };
}

function createHarness(fetchImpl, {localStorageData = {}} = {}) {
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

  class FakeHTMLElement {}

  class FakeNode extends FakeHTMLElement {
    constructor(nodeType, tagName = "", id = "") {
      super();
      this.nodeType = nodeType;
      this.tagName = tagName;
      this.id = id;
      this.children = [];
      this.attrs = {};
      this.dataset = {};
      this.style = {};
      this._hidden = false;
      this.disabled = false;
      this.value = "";
      this.scrollTop = 0;
      this.scrollHeight = 100;
      this.isConnected = true;
      this._text = "";
      this.listeners = new Map();
      this.classList = new ClassList(this);
      this.hiddenTransitions = [];
      this.focusCount = 0;
    }
    get hidden() { return this._hidden; }
    set hidden(val) {
      const next = Boolean(val);
      if (next !== this._hidden) {
        this.hiddenTransitions.push(next);
        this._hidden = next;
      }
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
    getAttribute(k) { return this.attrs[k] ?? null; }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    dispatchEvent(event) {
      const fns = this.listeners.get(event.type) || [];
      return fns.map(fn => fn(event));
    }
    click() {
      return this.dispatchEvent({
        type: "click",
        target: this,
        preventDefault() {},
        stopPropagation() {},
      });
    }
    focus() { this.focusCount += 1; }
    scrollIntoView() {}
    getClientRects() { return this._hidden ? [] : [{}]; }
    closest(sel) {
      if (sel === "[hidden]" && this._hidden) return this;
      return null;
    }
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
    if (!bySelector.has(sel)) {
      const id = sel.startsWith("#") ? sel.slice(1) : "";
      bySelector.set(sel, new FakeNode(1, "DIV", id));
    }
    return bySelector.get(sel);
  };

  // 初始化与 index.html 一致的默认显隐与 aria 状态
  getEl("#login-panel")._hidden = true;
  getEl("#product-modal")._hidden = true;
  getEl("#user-menu")._hidden = true;
  getEl("#user-dropdown")._hidden = true;
  getEl("#drawer-backdrop")._hidden = true;
  getEl("#history-panel")._hidden = true;
  getEl("#context-bar")._hidden = true;
  getEl("#service-banner")._hidden = true;
  getEl("#notice")._hidden = true;
  getEl("#toast")._hidden = true;
  getEl("#history-toggle").disabled = true;
  getEl("#chat-drawer").setAttribute("aria-hidden", "true");

  const timers = new Map();
  let nextTimerId = 1;
  const storage = {...localStorageData};
  const document = {
    documentElement: new FakeNode(1, "HTML"),
    body: new FakeNode(1, "BODY"),
    activeElement: getEl("#float-service"),
    createElement: tag => new FakeNode(1, String(tag).toUpperCase()),
    createElementNS: (_ns, tag) => new FakeNode(1, String(tag).toUpperCase()),
    createTextNode: text => new FakeText(text),
    createDocumentFragment: () => new FakeFragment(),
    querySelector: sel => getEl(sel),
    querySelectorAll: () => [],
    addEventListener: () => {},
  };

  const windowObj = {
    setTimeout: (fn, _ms) => {
      const id = nextTimerId++;
      timers.set(id, fn);
      return id;
    },
    clearTimeout: id => { timers.delete(id); },
    setInterval: () => 1,
    clearInterval: () => {},
    requestAnimationFrame: fn => fn(),
    scrollTo: () => {},
    confirm: () => true,
    getComputedStyle: () => ({visibility: "visible"}),
    localStorage: {
      getItem: k => (Object.prototype.hasOwnProperty.call(storage, k) ? storage[k] : null),
      setItem: (k, v) => { storage[k] = String(v); },
    },
  };

  const context = vm.createContext({
    document,
    window: windowObj,
    navigator: {onLine: true},
    HTMLElement: FakeHTMLElement,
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

  const source = fs.readFileSync("src/orderagent/static/chat.js", "utf8");
  vm.runInContext(source, context, {filename: "src/orderagent/static/chat.js"});

  const flushTimers = () => {
    const callbacks = [...timers.values()];
    timers.clear();
    callbacks.forEach(fn => fn());
  };

  return {context, document, bySelector, getEl, timers, flushTimers};
}

function makeAuthSession(overrides = {}) {
  return {
    authenticated: true,
    username: "demo_demo-u-001",
    user_id: "DEMO-U-001",
    csrf_token: "csrf-auth-1",
    conversation: {id: "conv-1", title: "新咨询", status: "agent_consulting", channel: "agent"},
    writable: true,
    messages: [
      {id: "m1", seq: 1, role: "user", text: "你好", created_at: 1700000000},
      {id: "m2", seq: 2, role: "assistant", text: "你好，有什么可以帮您？", created_at: 1700000001},
    ],
    ...overrides,
  };
}

async function flushMicrotasks(turns = 12) {
  for (let i = 0; i < turns; i++) await Promise.resolve();
}

function makeAnonSession(csrfToken = "csrf-anon") {
  return {authenticated: false, csrf_token: csrfToken, messages: []};
}

function emptyHistoryResponse() {
  return Promise.resolve(makeResponse({items: [], has_more: false}));
}

function countLoginOpens(harness) {
  return harness.getEl("#login-panel").hiddenTransitions.filter(v => v === false).length;
}

async function main() {
  // 场景 1: 页面刷新时 /api/session pending（已登录 Cookie）+ 立即点击悬浮客服 #float-service
  const s1Session = createDeferred();
  const s1Calls = [];
  const h1 = createHarness((url) => {
    s1Calls.push(url);
    if (url === "/api/session") return s1Session.promise;
    if (url.startsWith("/api/conversations")) {
      return Promise.resolve(makeResponse({
        items: [
          {id: "conv-1", title: "历史咨询", status: "agent_consulting", updated_at: 1700000001},
        ],
        has_more: false,
      }));
    }
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  }, {localStorageData: {"geekmart.conversationStores": JSON.stringify({"conv-1": "Logitech"})}});

  // 刷新后 /api/session 未返回时立即点击悬浮客服
  const clickResults1 = h1.getEl("#float-service").click();
  await flushMicrotasks();
  const s1DuringPending = {
    loginPanelHidden: h1.getEl("#login-panel").hidden,
    drawerOpen: h1.document.body.classList.contains("chat-open"),
    sessionCalls: s1Calls.filter(u => u === "/api/session").length,
  };

  // /api/session 返回已登录状态
  s1Session.resolve(makeResponse(makeAuthSession()));
  await Promise.all(clickResults1);
  await flushMicrotasks();

  const scenario1 = {
    duringPending: s1DuringPending,
    loginOpenCount: h1.getEl("#login-panel").hiddenTransitions.filter(v => v === false).length,
    loginPanelHidden: h1.getEl("#login-panel").hidden,
    avatarText: h1.getEl("#avatar").textContent,
    userMenuHidden: h1.getEl("#user-menu").hidden,
    drawerOpen: h1.document.body.classList.contains("chat-open"),
    drawerAriaHidden: h1.getEl("#chat-drawer").getAttribute("aria-hidden"),
    storeName: h1.getEl("#chat-store-name").textContent,
    sessionCalls: s1Calls.filter(u => u === "/api/session").length,
    inputDisabled: h1.getEl("#message-input").disabled,
  };

  // 场景 2: /api/session pending 期间快速连续双击/三击 #float-service（已登录与未登录两种分支）
  const s2AuthSession = createDeferred();
  const s2AuthCalls = [];
  const h2a = createHarness((url) => {
    s2AuthCalls.push(url);
    if (url === "/api/session") return s2AuthSession.promise;
    if (url.startsWith("/api/conversations")) return emptyHistoryResponse();
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  const p2a1 = h2a.getEl("#float-service").click();
  const p2a2 = h2a.getEl("#float-service").click();
  const p2a3 = h2a.getEl("#open-service").click();
  s2AuthSession.resolve(makeResponse(makeAuthSession()));
  await Promise.all([...p2a1, ...p2a2, ...p2a3]);
  await flushMicrotasks();

  const s2AnonSession = createDeferred();
  const s2AnonCalls = [];
  const h2b = createHarness((url) => {
    s2AnonCalls.push(url);
    if (url === "/api/session") return s2AnonSession.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  const p2b1 = h2b.getEl("#float-service").click();
  const p2b2 = h2b.getEl("#float-service").click();
  s2AnonSession.resolve(makeResponse(makeAnonSession("csrf-anon-1")));
  await Promise.all([...p2b1, ...p2b2]);
  await flushMicrotasks();

  const scenario2 = {
    authSessionCalls: s2AuthCalls.filter(u => u === "/api/session").length,
    authLoginOpenCount: countLoginOpens(h2a),
    authDrawerOpen: h2a.document.body.classList.contains("chat-open"),
    anonSessionCalls: s2AnonCalls.filter(u => u === "/api/session").length,
    anonLoginOpenCount: countLoginOpens(h2b),
    anonLoginPanelHidden: h2b.getEl("#login-panel").hidden,
    anonDrawerOpen: h2b.document.body.classList.contains("chat-open"),
  };

  // 场景 3: 真正未登录用户点击客服 -> 仅弹一次登录框 -> 提交登录后关闭登录框并打开抽屉
  let s3LoggedIn = false;
  let s3ResetCalls = 0;
  const h3 = createHarness((url) => {
    if (url === "/api/session") {
      if (!s3LoggedIn) return Promise.resolve(makeResponse(makeAnonSession("csrf-anon-3")));
      return Promise.resolve(makeResponse(makeAuthSession({messages: []})));
    }
    if (url === "/api/login") {
      s3LoggedIn = true;
      return Promise.resolve(makeResponse({ok: true}));
    }
    if (url === "/api/reset") {
      s3ResetCalls += 1;
      return Promise.resolve(makeResponse({ok: true}));
    }
    if (url.startsWith("/api/conversations")) return emptyHistoryResponse();
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  await flushMicrotasks();
  await Promise.all(h3.getEl("#hero-service").click());
  const s3BeforeLogin = {
    loginPanelHidden: h3.getEl("#login-panel").hidden,
    loginOpenCount: countLoginOpens(h3),
    drawerOpen: h3.document.body.classList.contains("chat-open"),
  };
  h3.getEl("#username").value = "demo_demo-u-001";
  h3.getEl("#password").value = "secret";
  await Promise.all(h3.getEl("#login-form").dispatchEvent({type: "submit", preventDefault() {}}));
  await flushMicrotasks();
  const scenario3 = {
    beforeLogin: s3BeforeLogin,
    afterLoginPanelHidden: h3.getEl("#login-panel").hidden,
    afterDrawerOpen: h3.document.body.classList.contains("chat-open"),
    afterDrawerAriaHidden: h3.getEl("#chat-drawer").getAttribute("aria-hidden"),
    resetCalls: s3ResetCalls,
  };

  // 场景 4: 登录框已打开（含 pendingChat）时水合返回已登录 -> 自动关弹窗并打开抽屉
  const s4Session = createDeferred();
  const h4 = createHarness((url) => {
    if (url === "/api/session") return s4Session.promise;
    if (url.startsWith("/api/conversations")) return emptyHistoryResponse();
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  vm.runInContext(
    'pendingChat = {brand: "", product: null, keep: true}; openLogin("请登录");',
    h4.context,
  );
  const s4BeforeResolve = {
    loginPanelHidden: h4.getEl("#login-panel").hidden,
    drawerOpen: h4.document.body.classList.contains("chat-open"),
  };
  s4Session.resolve(makeResponse(makeAuthSession()));
  await flushMicrotasks(20);
  h4.flushTimers();
  const scenario4 = {
    beforeResolve: s4BeforeResolve,
    afterLoginPanelHidden: h4.getEl("#login-panel").hidden,
    afterDrawerOpen: h4.document.body.classList.contains("chat-open"),
    afterDrawerAriaHidden: h4.getEl("#chat-drawer").getAttribute("aria-hidden"),
    usernameFocusCount: h4.getEl("#username").focusCount,
  };

  // 场景 5: /api/session pending 期间立即点击非 keep 触发器（#hero-service / 头部 #login-trigger）
  const s5Session = createDeferred();
  const s5History = createDeferred();
  const h5 = createHarness((url) => {
    if (url === "/api/session") return s5Session.promise;
    if (url.startsWith("/api/conversations")) return s5History.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  const p5Hero = h5.getEl("#hero-service").click();
  const p5LoginBtn = h5.getEl("#login-trigger").click();
  s5Session.resolve(makeResponse(makeAuthSession({messages: []})));
  await flushMicrotasks();
  s5History.resolve(makeResponse({items: [], has_more: false}));
  await Promise.all([...p5Hero, ...p5LoginBtn]);
  await flushMicrotasks();
  const scenario5 = {
    loginOpenCount: countLoginOpens(h5),
    loginPanelHidden: h5.getEl("#login-panel").hidden,
    drawerOpen: h5.document.body.classList.contains("chat-open"),
    toastText: h5.getEl("#toast").textContent,
    inputDisabled: h5.getEl("#message-input").disabled,
  };

  // 场景 6: 初始断网失败不误弹登录框，打开抽屉展示中文重连提示；恢复后正常水合
  let s6Offline = true;
  const h6 = createHarness((url) => {
    if (url === "/api/session") {
      if (s6Offline) return Promise.reject(new TypeError("Failed to fetch"));
      return Promise.resolve(makeResponse(makeAuthSession()));
    }
    if (url.startsWith("/api/conversations")) return emptyHistoryResponse();
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  await flushMicrotasks();
  await Promise.all(h6.getEl("#float-service").click());
  await flushMicrotasks();
  const s6WhileOffline = {
    loginOpenCount: countLoginOpens(h6),
    drawerOpen: h6.document.body.classList.contains("chat-open"),
    noticeText: h6.getEl("#notice").textContent,
  };
  s6Offline = false;
  await Promise.all(h6.getEl("#float-service").click());
  await flushMicrotasks();
  const scenario6 = {
    whileOffline: s6WhileOffline,
    afterOnlineLoginOpenCount: countLoginOpens(h6),
    afterOnlineDrawerOpen: h6.document.body.classList.contains("chat-open"),
    afterOnlineAvatar: h6.getEl("#avatar").textContent,
    afterOnlineInputDisabled: h6.getEl("#message-input").disabled,
  };

  console.log(JSON.stringify({scenario1, scenario2, scenario3, scenario4, scenario5, scenario6}));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
    res = _run_node(node_script)

    # 1) 已登录刷新 + 立即点击移动端悬浮客服 -> 0 登录弹窗，直接进入已恢复的客服抽屉
    s1 = res["scenario1"]
    assert s1["duringPending"]["loginPanelHidden"] is True
    assert s1["duringPending"]["sessionCalls"] == 1
    assert s1["loginOpenCount"] == 0
    assert s1["loginPanelHidden"] is True
    assert s1["avatarText"] == "D"
    assert s1["userMenuHidden"] is False
    assert s1["drawerOpen"] is True
    assert s1["drawerAriaHidden"] == "false"
    assert s1["storeName"] == "Logitech 官方店"
    assert s1["sessionCalls"] == 1
    assert s1["inputDisabled"] is False

    # 2) pending 期间快速双击/三击 -> 仅 1 次 /api/session，0 重复弹窗
    s2 = res["scenario2"]
    assert s2["authSessionCalls"] == 1
    assert s2["authLoginOpenCount"] == 0
    assert s2["authDrawerOpen"] is True
    assert s2["anonSessionCalls"] == 1
    assert s2["anonLoginOpenCount"] == 1
    assert s2["anonLoginPanelHidden"] is False
    assert s2["anonDrawerOpen"] is False

    # 3) 真正未登录用户 -> 正常弹一次登录框，登录后顺利进入客服抽屉
    s3 = res["scenario3"]
    assert s3["beforeLogin"]["loginPanelHidden"] is False
    assert s3["beforeLogin"]["loginOpenCount"] == 1
    assert s3["beforeLogin"]["drawerOpen"] is False
    assert s3["afterLoginPanelHidden"] is True
    assert s3["afterDrawerOpen"] is True
    assert s3["afterDrawerAriaHidden"] == "false"
    assert s3["resetCalls"] == 0

    # 4) 登录框已打开时若水合返回已登录 -> 自动关闭登录框、取消焦点定时器并履行 pendingChat
    s4 = res["scenario4"]
    assert s4["beforeResolve"]["loginPanelHidden"] is False
    assert s4["beforeResolve"]["drawerOpen"] is False
    assert s4["afterLoginPanelHidden"] is True
    assert s4["afterDrawerOpen"] is True
    assert s4["afterDrawerAriaHidden"] == "false"
    assert s4["usernameFocusCount"] == 0

    # 5) pending 期间立即点击非 keep 入口与登录按钮 -> 0 弹窗、无“上一条消息还在处理”误报
    s5 = res["scenario5"]
    assert s5["loginOpenCount"] == 0
    assert s5["loginPanelHidden"] is True
    assert s5["drawerOpen"] is True
    assert "上一条消息还在处理" not in s5["toastText"]
    assert s5["inputDisabled"] is False

    # 6) 初始断网时不误弹登录框，打开抽屉显示中文重连提示；恢复后正常水合
    s6 = res["scenario6"]
    assert s6["whileOffline"]["loginOpenCount"] == 0
    assert s6["whileOffline"]["drawerOpen"] is True
    assert "网络" in s6["whileOffline"]["noticeText"]
    assert s6["afterOnlineLoginOpenCount"] == 0
    assert s6["afterOnlineDrawerOpen"] is True
    assert s6["afterOnlineAvatar"] == "D"
    assert s6["afterOnlineInputDisabled"] is False
