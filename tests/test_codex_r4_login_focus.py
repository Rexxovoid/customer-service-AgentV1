"""Codex R4 P1（登录框打开后焦点回跳至账号框）与 .gitignore 回归测试。"""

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
    """移除 JS 块注释与行注释（保留字符串字面量），用于检查禁用 DOM API 与旧定时器。"""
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


def test_chat_js_syntax_csp_and_login_focus_contracts():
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

    # 确认已移除原本 50ms 延迟抢焦点的定时器，并具备弹窗内焦点防护与交互取消逻辑
    assert "}, 50);" not in chat_code, "旧的 50ms 登录框延迟聚焦定时器必须移除"
    assert "function isInsideLoginModal(" in chat_code
    assert "function cancelLoginFocus(" in chat_code
    assert "function markLoginModalInteracted(" in chat_code
    assert "function canAutoFocusLoginUsername(" in chat_code
    assert 'id="login-panel" hidden' in html_src
    assert 'id="username"' in html_src
    assert 'id="password"' in html_src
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


def test_static_assets_serve_r4_login_focus_fix_with_strict_csp(tmp_path):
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
        assert "canAutoFocusLoginUsername" in js_res.text
        assert "isInsideLoginModal" in js_res.text
        assert "markLoginModalInteracted" in js_res.text


def test_gitignore_allows_codex_r4_qa_fixes_report_and_ignores_other_docs():
    lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert "/docs/*" in lines
    assert "!/docs/CODEX_R3_QA_FIXES_REPORT.md" in lines
    assert "!/docs/CODEX_R4_QA_FIXES_REPORT.md" in lines

    r3_idx = lines.index("!/docs/CODEX_R3_QA_FIXES_REPORT.md")
    r4_idx = lines.index("!/docs/CODEX_R4_QA_FIXES_REPORT.md")
    assert r4_idx == r3_idx + 1, (
        "!/docs/CODEX_R4_QA_FIXES_REPORT.md must be right below !/docs/CODEX_R3_QA_FIXES_REPORT.md"
    )

    git = shutil.which("git")
    if git:
        allowed_r4 = subprocess.run(
            [git, "check-ignore", "docs/CODEX_R4_QA_FIXES_REPORT.md"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert allowed_r4.returncode == 1

        for local_doc in (
            "docs/2026-12-24+local_r4_internal_log.md",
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


def test_node_runtime_login_modal_focus_race_and_reopen_scenarios():
    """在 Node vm 可控时钟 DOM 环境中实测快速登录、正常打开与快关快开场景，防止密码漏进账号框。"""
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

function makeAnonSession(csrfToken = "csrf-anon") {
  return {authenticated: false, csrf_token: csrfToken, messages: []};
}

async function flushMicrotasks(turns = 16) {
  for (let i = 0; i < turns; i++) await Promise.resolve();
}

function createHarness(fetchImpl) {
  let now = 0;
  let nextTimerId = 1;
  const timers = new Map();
  const docListeners = new Map();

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

  const document = {
    documentElement: null,
    body: null,
    activeElement: null,
    createElement: tag => new FakeNode(1, String(tag).toUpperCase()),
    createElementNS: (_ns, tag) => new FakeNode(1, String(tag).toUpperCase()),
    createTextNode: text => new FakeText(text),
    createDocumentFragment: () => new FakeFragment(),
    querySelector: sel => getEl(sel),
    querySelectorAll: sel => getAll(sel),
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent(event) {
      const fns = docListeners.get(event.type) || [];
      return fns.map(fn => fn(event));
    },
  };

  class FakeNode extends FakeHTMLElement {
    constructor(nodeType, tagName = "", id = "") {
      super();
      this.nodeType = nodeType;
      this.tagName = tagName;
      this.id = id;
      this.parentNode = null;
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
      this.focusCount = 0;
      this.focusHistory = [];
    }
    get hidden() { return this._hidden; }
    set hidden(val) {
      const next = Boolean(val);
      this._hidden = next;
      if (next && document.activeElement && this.contains(document.activeElement)) {
        document.activeElement = document.body;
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
        if (typeof n === "string") {
          const t = new FakeText(n);
          t.parentNode = this;
          this.children.push(t);
        } else if (n.nodeType === 11) {
          for (const ch of n.children) {
            ch.parentNode = this;
            this.children.push(ch);
          }
          n.children = [];
        } else {
          n.parentNode = this;
          this.children.push(n);
        }
      }
    }
    prepend(...nodes) {
      for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        if (n && typeof n === "object") n.parentNode = this;
        this.children.unshift(n);
      }
    }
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
      const evt = {
        bubbles: false,
        target: this,
        preventDefault() {},
        stopPropagation() {},
        ...event,
      };
      const results = [];
      let cur = this;
      while (cur) {
        const fns = cur.listeners.get(evt.type) || [];
        for (const fn of fns) results.push(fn(evt));
        if (!evt.bubbles) break;
        cur = cur.parentNode;
      }
      return results;
    }
    click() {
      return this.dispatchEvent({type: "click", bubbles: true});
    }
    focus() {
      if (this.disabled || this.closest("[hidden]")) return;
      document.activeElement = this;
      this.focusCount += 1;
      this.focusHistory.push(now);
      this.dispatchEvent({type: "focus", bubbles: false});
      this.dispatchEvent({type: "focusin", bubbles: true});
    }
    blur() {
      if (document.activeElement === this) {
        document.activeElement = document.body;
      }
    }
    contains(node) {
      let cur = node;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentNode;
      }
      return false;
    }
    matchesSelector(sel) {
      if (sel === "[hidden]") return Boolean(this._hidden);
      if (sel.startsWith("#")) return this.id === sel.slice(1);
      if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
      return false;
    }
    closest(sel) {
      let cur = this;
      while (cur) {
        if (cur.matchesSelector(sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    scrollIntoView() {}
    getClientRects() { return this.closest("[hidden]") ? [] : [{}]; }
    querySelector() { return new FakeNode(1, "SPAN"); }
    querySelectorAll() { return []; }
  }

  class FakeText extends FakeNode {
    constructor(text) { super(3, "#text"); this._text = String(text ?? ""); }
  }

  class FakeFragment extends FakeNode {
    constructor() { super(11, "#fragment"); }
  }

  document.documentElement = new FakeNode(1, "HTML");
  document.body = new FakeNode(1, "BODY");

  const bySelector = new Map();
  const getEl = sel => {
    if (!bySelector.has(sel)) {
      const id = sel.startsWith("#") ? sel.slice(1) : "";
      const tag = (sel === "#username" || sel === "#password") ? "INPUT"
        : sel === "#login-form" ? "FORM"
        : sel === "#login-button" || sel === "#login-trigger" || sel === "#hero-service" ? "BUTTON"
        : "DIV";
      bySelector.set(sel, new FakeNode(1, tag, id));
    }
    return bySelector.get(sel);
  };

  // 建立与 index.html 一致的登录弹窗 DOM 树，支持真实冒泡与 contains/closest
  const loginPanel = getEl("#login-panel");
  loginPanel.className = "modal";
  loginPanel._hidden = true;
  const loginBackdrop = new FakeNode(1, "DIV");
  loginBackdrop.className = "modal-backdrop";
  const loginForm = getEl("#login-form");
  loginForm.className = "modal-card login-card";
  const loginClose = new FakeNode(1, "BUTTON");
  loginClose.className = "modal-close";
  const usernameEl = getEl("#username");
  const passwordEl = getEl("#password");
  const loginButton = getEl("#login-button");
  loginForm.append(loginClose, usernameEl, passwordEl, loginButton);
  loginPanel.append(loginBackdrop, loginForm);
  document.body.append(loginPanel);

  const loginTrigger = getEl("#login-trigger");
  const heroService = getEl("#hero-service");
  document.body.append(loginTrigger, heroService);
  document.activeElement = loginTrigger;

  // 其余隐藏元素的默认初始状态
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

  const getAll = sel => {
    if (sel === ".modal [data-close]") return [loginBackdrop, loginClose];
    return [];
  };

  const windowObj = {
    setTimeout: (fn, ms = 0) => {
      const id = nextTimerId++;
      const delay = Math.max(0, Number(ms) || 0);
      timers.set(id, {fn, runAt: now + delay, delay});
      return id;
    },
    clearTimeout: id => { timers.delete(id); },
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

  const advanceTimersByTime = ms => {
    const targetTime = now + ms;
    while (true) {
      let nextEntry = null;
      for (const [id, entry] of timers.entries()) {
        if (entry.runAt <= targetTime) {
          const isEarlier =
            !nextEntry ||
            entry.runAt < nextEntry.entry.runAt ||
            (entry.runAt === nextEntry.entry.runAt && id < nextEntry.id);
          if (isEarlier) {
            nextEntry = {id, entry};
          }
        }
      }
      if (!nextEntry) break;
      timers.delete(nextEntry.id);
      now = nextEntry.entry.runAt;
      nextEntry.entry.fn();
    }
    now = targetTime;
  };

  const typeIntoActive = text => {
    const active = document.activeElement;
    if (!active || active.tagName !== "INPUT") return;
    for (const ch of text) {
      active.dispatchEvent({type: "keydown", key: ch, bubbles: true});
      active.value += ch;
      active.dispatchEvent({type: "input", bubbles: true});
    }
  };

  const fillInput = (node, text) => {
    node.focus();
    node.value = text;
    node.dispatchEvent({type: "input", bubbles: true});
  };

  return {
    context,
    document,
    getEl,
    loginClose,
    loginBackdrop,
    timers,
    advanceTimersByTime,
    typeIntoActive,
    fillInput,
  };
}

function makeAnonFetch() {
  return url => {
    if (url === "/api/session") return Promise.resolve(makeResponse(makeAnonSession()));
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  };
}

async function main() {
  // 场景 1（#case-focus-17）：点登录后立即填 demo、切密码框，50/110/150ms 后键入 TEST
  const h1 = createHarness(makeAnonFetch());
  await flushMicrotasks();
  await Promise.all(h1.getEl("#login-trigger").click());
  const s1AfterOpen = {
    activeId: h1.document.activeElement.id,
    pendingTimers: h1.timers.size,
    usernameFocusCount: h1.getEl("#username").focusCount,
  };
  h1.fillInput(h1.getEl("#username"), "demo");
  h1.getEl("#password").focus();
  h1.advanceTimersByTime(50);
  const s1At50ms = h1.document.activeElement.id;
  h1.advanceTimersByTime(60); // 累计 110ms
  h1.typeIntoActive("TEST");
  const s1At110ms = h1.document.activeElement.id;
  h1.advanceTimersByTime(40); // 累计 150ms
  const scenario1 = {
    afterOpen: s1AfterOpen,
    at50msActiveId: s1At50ms,
    at110msActiveId: s1At110ms,
    at150msActiveId: h1.document.activeElement.id,
    usernameValue: h1.getEl("#username").value,
    passwordValue: h1.getEl("#password").value,
    usernameFocusCountAfterTyping: h1.getEl("#username").focusCount,
  };

  // 场景 2（会话水合在途分支）：立即填 demo + 切密码框，交互即取消延时且不回跳
  const s2Pending = createDeferred();
  const h2 = createHarness(url => {
    if (url === "/api/session") return s2Pending.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  h2.context.openLogin("先登录再看订单进度");
  const s2TimersRightAfterOpen = h2.timers.size;
  h2.fillInput(h2.getEl("#username"), "demo");
  const s2TimersAfterFill = h2.timers.size;
  h2.getEl("#password").focus();
  h2.advanceTimersByTime(50);
  h2.advanceTimersByTime(60);
  h2.typeIntoActive("TEST");
  h2.advanceTimersByTime(40);
  const scenario2 = {
    timersRightAfterOpen: s2TimersRightAfterOpen,
    timersAfterFill: s2TimersAfterFill,
    activeId: h2.document.activeElement.id,
    usernameValue: h2.getEl("#username").value,
    passwordValue: h2.getEl("#password").value,
    passwordFocusCount: h2.getEl("#password").focusCount,
  };

  // 场景 3（无冒泡事件时的兜底守卫）：即便外部直接改 activeElement 到密码框，定时器触发也不得抢焦点
  const s3Pending = createDeferred();
  const h3 = createHarness(url => {
    if (url === "/api/session") return s3Pending.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  h3.context.openLogin("请登录");
  h3.document.activeElement = h3.getEl("#password");
  h3.advanceTimersByTime(150);
  h3.typeIntoActive("TEST");
  const scenario3 = {
    activeId: h3.document.activeElement.id,
    usernameValue: h3.getEl("#username").value,
    passwordValue: h3.getEl("#password").value,
    usernameFocusCount: h3.getEl("#username").focusCount,
  };

  // 场景 4（正常打开无用户操作）：账号框稳定获得初始焦点（含正常水合后与在途延时两种路径）
  const h4a = createHarness(makeAnonFetch());
  await flushMicrotasks();
  await Promise.all(h4a.getEl("#hero-service").click());
  h4a.advanceTimersByTime(150);
  const s4Pending = createDeferred();
  const h4b = createHarness(url => {
    if (url === "/api/session") return s4Pending.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  h4b.context.openLogin("请登录");
  const s4bBeforeTimer = h4b.getEl("#username").focusCount;
  h4b.advanceTimersByTime(150);
  const scenario4 = {
    hydratedActiveId: h4a.document.activeElement.id,
    hydratedUsernameFocusCount: h4a.getEl("#username").focusCount,
    pendingBeforeTimerFocusCount: s4bBeforeTimer,
    pendingAfterTimerActiveId: h4b.document.activeElement.id,
    pendingAfterTimerFocusCount: h4b.getEl("#username").focusCount,
  };

  // 场景 5（快速关闭再重开）：旧定时器不会在重开后抢走密码框焦点，且 Esc 关闭会归还焦点
  const s5Pending = createDeferred();
  const h5 = createHarness(url => {
    if (url === "/api/session") return s5Pending.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  h5.context.openLogin("第一次打开");
  h5.loginClose.click();
  const s5AfterCloseTimers = h5.timers.size;
  const s5AfterCloseActiveId = h5.document.activeElement.id;
  h5.context.openLogin("马上重开");
  h5.getEl("#username").value = "demo";
  h5.getEl("#password").focus();
  h5.advanceTimersByTime(50);
  h5.advanceTimersByTime(60);
  h5.typeIntoActive("TEST");
  h5.advanceTimersByTime(40);
  const s5DuringReopen = {
    activeId: h5.document.activeElement.id,
    usernameValue: h5.getEl("#username").value,
    passwordValue: h5.getEl("#password").value,
    usernameFocusCount: h5.getEl("#username").focusCount,
  };
  h5.document.dispatchEvent({type: "keydown", key: "Escape"});
  const scenario5 = {
    afterCloseTimers: s5AfterCloseTimers,
    afterCloseActiveId: s5AfterCloseActiveId,
    duringReopen: s5DuringReopen,
    afterEscHidden: h5.getEl("#login-panel").hidden,
    afterEscActiveId: h5.document.activeElement.id,
  };

  // 场景 6（水合完成后快速开关重开）：再次打开依然聚焦账号框，切密码框后 150ms 内绝不回跳
  const h6 = createHarness(makeAnonFetch());
  await flushMicrotasks();
  await Promise.all(h6.getEl("#login-trigger").click());
  h6.document.dispatchEvent({type: "keydown", key: "Escape"});
  await Promise.all(h6.getEl("#login-trigger").click());
  const s6ReopenInitialActiveId = h6.document.activeElement.id;
  h6.fillInput(h6.getEl("#username"), "demo");
  h6.getEl("#password").focus();
  h6.advanceTimersByTime(110);
  h6.typeIntoActive("TEST");
  h6.advanceTimersByTime(40);
  const scenario6 = {
    reopenInitialActiveId: s6ReopenInitialActiveId,
    activeId: h6.document.activeElement.id,
    usernameValue: h6.getEl("#username").value,
    passwordValue: h6.getEl("#password").value,
  };

  // 场景 7（pointerdown / keydown 交互取消在途定时器）
  const s7Pending = createDeferred();
  const h7 = createHarness(url => {
    if (url === "/api/session") return s7Pending.promise;
    if (url === "/api/catalog") return Promise.resolve(makeResponse({items: []}));
    return Promise.resolve(makeResponse({}));
  });
  h7.context.openLogin("请登录");
  h7.getEl("#password").dispatchEvent({type: "pointerdown", bubbles: true});
  const s7TimersAfterPointerdown = h7.timers.size;
  h7.advanceTimersByTime(150);
  const scenario7 = {
    timersAfterPointerdown: s7TimersAfterPointerdown,
    usernameFocusCount: h7.getEl("#username").focusCount,
  };

  console.log(JSON.stringify({
    scenario1,
    scenario2,
    scenario3,
    scenario4,
    scenario5,
    scenario6,
    scenario7,
  }));
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
    res = _run_node(node_script)

    # 1) 快速登录完整序列（#case-focus-17）：同步聚焦账号框，切到密码框后 50/110/150ms 均不回跳
    s1 = res["scenario1"]
    assert s1["afterOpen"]["activeId"] == "username"
    assert s1["afterOpen"]["pendingTimers"] == 0
    assert s1["afterOpen"]["usernameFocusCount"] == 1
    assert s1["at50msActiveId"] == "password"
    assert s1["at110msActiveId"] == "password"
    assert s1["at150msActiveId"] == "password"
    assert s1["usernameValue"] == "demo"
    assert s1["passwordValue"] == "TEST"
    # fillInput 时聚焦一次 + 打开时同步聚焦一次，后续不得再回跳
    assert s1["usernameFocusCountAfterTyping"] == 2

    # 2) 水合在途打开 + 立即填账号切密码 -> 交互即取消延时，0 密码泄露
    s2 = res["scenario2"]
    assert s2["timersRightAfterOpen"] == 1
    assert s2["timersAfterFill"] == 0
    assert s2["activeId"] == "password"
    assert s2["usernameValue"] == "demo"
    assert s2["passwordValue"] == "TEST"
    assert s2["passwordFocusCount"] == 1

    # 3) 无事件直接切焦点到密码框 -> 兜底守卫阻止抢焦点
    s3 = res["scenario3"]
    assert s3["activeId"] == "password"
    assert s3["usernameValue"] == ""
    assert s3["passwordValue"] == "TEST"
    assert s3["usernameFocusCount"] == 0

    # 4) 正常打开无用户交互 -> 账号框正常获得初始焦点
    s4 = res["scenario4"]
    assert s4["hydratedActiveId"] == "username"
    assert s4["hydratedUsernameFocusCount"] == 1
    assert s4["pendingBeforeTimerFocusCount"] == 0
    assert s4["pendingAfterTimerActiveId"] == "username"
    assert s4["pendingAfterTimerFocusCount"] == 1

    # 5) 快关快开 -> 旧定时器已取消，不抢密码框焦点；Esc 关闭归还焦点到登录按钮
    s5 = res["scenario5"]
    assert s5["afterCloseTimers"] == 0
    assert s5["afterCloseActiveId"] == "login-trigger"
    assert s5["duringReopen"]["activeId"] == "password"
    assert s5["duringReopen"]["usernameValue"] == "demo"
    assert s5["duringReopen"]["passwordValue"] == "TEST"
    assert s5["duringReopen"]["usernameFocusCount"] == 0
    assert s5["afterEscHidden"] is True
    assert s5["afterEscActiveId"] == "login-trigger"

    # 6) 水合完成后快关快开 -> 初始聚焦账号框，切密码框后 150ms 内不回跳
    s6 = res["scenario6"]
    assert s6["reopenInitialActiveId"] == "username"
    assert s6["activeId"] == "password"
    assert s6["usernameValue"] == "demo"
    assert s6["passwordValue"] == "TEST"

    # 7) pointerdown 交互即刻取消在途定时器
    s7 = res["scenario7"]
    assert s7["timersAfterPointerdown"] == 0
    assert s7["usernameFocusCount"] == 0
