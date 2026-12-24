"use strict";

/*
 * 极物 GEEKMART 前端：商城浏览 + 店铺客服抽屉。
 * - 商品目录来自只读 GET /api/catalog（历史参考价，非当前售价）。
 * - 店铺按品牌在前端分组；所有店铺客服都调用同一个 /api/chat（同一个 OrderAgent），
 *   请求体仍只有 message/message_id/conversation_id，不向 Agent 传店铺身份。
 * - 会话与店铺的对应关系仅存浏览器 localStorage，用于显示，不影响服务端权限。
 * - 所有用户、商品、系统字段只经 textContent 写入；客服回复仅经纯 DOM 节点
 *   （createElement/createTextNode）渲染受限 Markdown，禁止 innerHTML 与 HTML 注入。
 */

const $ = selector => document.querySelector(selector);
const input = $("#message-input");
const sendButton = $("#send-button");
const newChat = $("#new-chat");
const messages = $("#messages");
const welcome = $("#welcome");
const notice = $("#notice");
const scrollArea = $("#scroll-area");
const historyList = $("#history-list");
const grid = $("#product-grid");

const MAX_LENGTH = 4000;
const PAGE_SIZE = 24;
const STORE_KEY = "geekmart.conversationStores";
const PLATFORM = "";
const statuses = {agent_consulting: "智能咨询", human_active: "模拟人工处理中", waiting_human: "等待人工", transfer_failed: "交接失败", closed: "已结束"};
const roleLabels = {user: "你", simulated_agent: "模拟人工客服", system: "系统通知"};
const categoryNames = {headphones: "耳机", mice: "鼠标", keyboards: "键盘"};
const searchAliases = {"罗技": "logitech", "雷蛇": "razer", "海盗船": "corsair", "索尼": "sony", "微软": "microsoft", "森海塞尔": "sennheiser", "铁三角": "audio-technica", "三星": "samsung", "联想": "lenovo", "惠普": "hp", "耳机": "耳机", "鼠标": "鼠标", "键盘": "键盘"};

let csrf = "";
let busy = true;
let authenticated = false;
let sessionHydrated = false;
let sessionReadyPromise = null;
let connectSeq = 0;
let conversation = null;
let writable = false;
let historyOffset = 0;
let historySeq = 0;
let storedMessages = [];
let waitTimer = null;
let pendingChat = null;
let openChatHydrationPromise = null;
let pendingOpenChatIntent = null;
let loginTriggerWaitPromise = null;
let loginFocusTimer = null;
let loginModalOpenSeq = 0;
let loginModalInteracted = false;
let lastFocusBeforeModal = null;
let lastFocusBeforeDrawer = null;
let drawerFocusTimer = null;
const modalFocusStack = new Map();
let activeStore = PLATFORM;
let contextProduct = null;
let catalog = [];
let stores = new Map();
let filter = {category: "", brand: "", query: "", sort: "default"};
let visibleCount = PAGE_SIZE;
let showAllStores = false;

// ---------- 通用 ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function icon(name, className = "ic") {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

function setIcon(svg, name) {
  svg.querySelector("use").setAttribute("href", `#i-${name}`);
}

function palette(brand) {
  let hash = 0;
  for (const ch of String(brand || "")) hash = (hash * 31 + ch.codePointAt(0)) >>> 0;
  return `pal-${brand ? hash % 8 : 7}`;
}

function storeName(brand) {
  return brand ? `${brand} 官方店` : "极物官方客服";
}

function storeInitial(brand) {
  const clean = String(brand || "").replace(/[™®]/g, "").trim();
  return clean ? clean.slice(0, 1).toUpperCase() : "极";
}

function storeLogo(node, brand) {
  node.className = node.className.replace(/\bpal-\d\b/g, "").trim();
  node.classList.add(palette(brand));
  node.textContent = storeInitial(brand);
}

function formatPrice(product) {
  if (typeof product.historical_price !== "number") return "暂无参考价";
  const symbol = product.currency === "USD" ? "US$" : `${product.currency || ""} `;
  return `${symbol}${product.historical_price.toFixed(2)}`;
}

function formatTime(seconds) {
  if (!seconds) return "";
  const date = new Date(seconds * 1000);
  const pad = n => String(n).padStart(2, "0");
  const time = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  return date.toDateString() === new Date().toDateString() ? time : `${date.getMonth() + 1}-${date.getDate()} ${time}`;
}

function toast(text) {
  const node = $("#toast");
  node.textContent = text;
  node.hidden = false;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { node.hidden = true; }, 2600);
}

function readStoreMap() {
  try { return JSON.parse(window.localStorage.getItem(STORE_KEY) || "{}") || {}; }
  catch { return {}; }
}

function storeOf(id) {
  const value = readStoreMap()[id];
  return typeof value === "string" ? value : PLATFORM;
}

function bindStore(id, brand) {
  if (!id) return;
  const map = readStoreMap();
  map[id] = brand || PLATFORM;
  const keys = Object.keys(map);
  if (keys.length > 300) keys.slice(0, keys.length - 300).forEach(k => delete map[k]);
  try { window.localStorage.setItem(STORE_KEY, JSON.stringify(map)); } catch { /* 仅影响显示 */ }
}

const NETWORK_ERROR_MESSAGE = "网络连接异常，暂时无法连接客服服务，请检查网络后点击“重新连接”。";
const TIMEOUT_ERROR_MESSAGE = "网络请求超时，请检查网络后点击“重新连接”，或稍后再试。";

function isAbortOrTimeoutError(err) {
  if (!err) return false;
  const name = typeof err === "object" && typeof err.name === "string" ? err.name : "";
  const causeName = typeof err === "object" && typeof err.causeName === "string" ? err.causeName : "";
  const raw = typeof err === "string" ? err : (typeof err.message === "string" ? err.message : "");
  return (
    name === "AbortError" ||
    name === "TimeoutError" ||
    causeName === "AbortError" ||
    causeName === "TimeoutError" ||
    /\b(aborted|abort|timed?\s*out|timeout)\b/i.test(raw)
  );
}

function isNetworkFetchError(err) {
  if (!err) return false;
  if (typeof err === "object" && err.isNetworkError) return true;
  if (typeof err === "object" && typeof err.status === "number") return false;
  const name = typeof err === "object" && typeof err.name === "string" ? err.name : "";
  const raw = typeof err === "string" ? err : (typeof err.message === "string" ? err.message : "");
  if (
    /(failed to fetch|networkerror|network error|network request failed|load failed|fetch failed|err_internet_disconnected|err_network|err_connection|err_name_not_resolved|err_failed|the internet connection appears to be offline|cancelled)/i.test(raw)
  ) {
    return true;
  }
  if (name === "TypeError" && (!raw || !/[\u4e00-\u9fff]/.test(raw))) {
    return true;
  }
  if (typeof navigator !== "undefined" && navigator && navigator.onLine === false && (!raw || !/[\u4e00-\u9fff]/.test(raw))) {
    return true;
  }
  return false;
}

function formatUserErrorMessage(err, fallback = "请求未完成，请稍后再试。") {
  if (!err) return fallback;
  if (typeof err === "object" && typeof err.status === "number") {
    const serverMsg = typeof err.message === "string" ? err.message.trim() : "";
    return serverMsg || fallback;
  }
  if (isAbortOrTimeoutError(err)) return TIMEOUT_ERROR_MESSAGE;
  if (isNetworkFetchError(err)) return NETWORK_ERROR_MESSAGE;
  const raw = typeof err === "string" ? err.trim() : (typeof err.message === "string" ? err.message.trim() : "");
  return raw || fallback;
}

// ---------- 受限 Markdown 安全渲染（纯 DOM，严禁 innerHTML） ----------
const MD_HEADING_RE = /^\s*(#{1,4})\s+(.+?)\s*#*$/;
const MD_HR_RE = /^\s*([-*_])(?:\s*\1){2,}\s*$/;
const MD_FENCE_RE = /^\s*```/;
const MD_UL_RE = /^(\s*)[-*•]\s+(.*)$/;
const MD_OL_RE = /^(\s*)(\d{1,3})(?:\.\s+|）\s*|\)\s+)(.+)$/;
const MD_QUOTE_RE = /^\s*>\s?(.*)$/;
const MD_RESPONSIVE_TABLE_MIN_COLS = 2;
const MD_RESPONSIVE_TABLE_MAX_COLS = 5;

function findClosingBold(text, fromIndex) {
  let inCode = false;
  for (let i = fromIndex; i < text.length - 1; i++) {
    const ch = text[i];
    if (ch === "`") {
      inCode = !inCode;
      continue;
    }
    if (!inCode && ch === "*" && text[i + 1] === "*") {
      return i;
    }
  }
  return -1;
}

function renderInlineMarkdown(rawText, options = {}) {
  const allowBold = options.allowBold !== false;
  const text = String(rawText ?? "");
  const frag = document.createDocumentFragment();
  let plain = "";
  const flushPlain = () => {
    if (plain) {
      frag.append(document.createTextNode(plain));
      plain = "";
    }
  };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "`") {
      const end = text.indexOf("`", i + 1);
      if (end > i + 1) {
        flushPlain();
        const code = document.createElement("code");
        code.append(document.createTextNode(text.slice(i + 1, end)));
        frag.append(code);
        i = end + 1;
        continue;
      }
    }
    if (allowBold && ch === "*" && text[i + 1] === "*") {
      const end = findClosingBold(text, i + 2);
      if (end > i + 2) {
        const inner = text.slice(i + 2, end);
        if (inner.trim().length > 0) {
          flushPlain();
          const strong = document.createElement("strong");
          strong.append(renderInlineMarkdown(inner, {allowBold: false}));
          frag.append(strong);
          i = end + 2;
          continue;
        }
      }
    }
    plain += ch;
    i += 1;
  }
  flushPlain();
  return frag;
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (!trimmed.includes("|")) return null;
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) {
    let slashes = 0;
    for (let j = trimmed.length - 2; j >= 0 && trimmed[j] === "\\"; j--) slashes += 1;
    if (slashes % 2 === 0) trimmed = trimmed.slice(0, -1);
  }
  const cells = [];
  let current = "";
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      current += "|";
      i += 1;
      continue;
    }
    if (trimmed[i] === "|") {
      cells.push(current.trim());
      current = "";
      continue;
    }
    current += trimmed[i];
  }
  cells.push(current.trim());
  return cells;
}

function parseTableSeparator(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|") || !/^[\s|:-]+$/.test(trimmed)) return null;
  const cells = splitTableRow(trimmed);
  if (!cells || !cells.length) return null;
  if (cells.length === 1 && !(trimmed.startsWith("|") && trimmed.endsWith("|"))) return null;
  const alignments = [];
  for (const cell of cells) {
    if (!/^:?-{1,}:?$/.test(cell)) return null;
    if (cell.startsWith(":") && cell.endsWith(":") && cell.length >= 3) alignments.push("center");
    else if (cell.endsWith(":")) alignments.push("right");
    else alignments.push("");
  }
  return alignments;
}

function isTableStart(lines, index) {
  if (index + 1 >= lines.length) return false;
  const headerCells = splitTableRow(lines[index]);
  const alignments = parseTableSeparator(lines[index + 1]);
  if (!headerCells || !alignments) return false;
  if (headerCells.length < 2 && !(lines[index].trim().startsWith("|") && lines[index].trim().endsWith("|"))) {
    return false;
  }
  return headerCells.length === alignments.length;
}

function matchListLine(line) {
  if (MD_HR_RE.test(line)) return null;
  const ul = MD_UL_RE.exec(line);
  if (ul) {
    return {type: "ul", indent: ul[1].replace(/\t/g, "  ").length, text: ul[2], start: 1};
  }
  const ol = MD_OL_RE.exec(line);
  if (ol) {
    return {type: "ol", indent: ol[1].replace(/\t/g, "  ").length, text: ol[3], start: Number(ol[2]) || 1};
  }
  return null;
}

function parseListBlock(lines, startIndex) {
  const first = matchListLine(lines[startIndex]);
  const root = document.createElement(first.type);
  if (first.type === "ol" && first.start > 1) root.start = first.start;
  const stack = [{list: root, type: first.type, indent: first.indent, lastLi: null}];
  let i = startIndex;
  while (i < lines.length) {
    const item = matchListLine(lines[i]);
    if (!item) break;
    if (item.indent <= stack[0].indent && item.type !== stack[0].type) break;
    while (stack.length > 1 && item.indent < stack[stack.length - 1].indent) {
      stack.pop();
    }
    let top = stack[stack.length - 1];
    if (item.indent >= top.indent + 2 && top.lastLi) {
      const nested = document.createElement(item.type);
      if (item.type === "ol" && item.start > 1) nested.start = item.start;
      top.lastLi.append(nested);
      top = {list: nested, type: item.type, indent: item.indent, lastLi: null};
      stack.push(top);
    } else if (item.type !== top.type) {
      if (stack.length > 1) {
        stack.pop();
        const parent = stack[stack.length - 1];
        const sibling = document.createElement(item.type);
        if (item.type === "ol" && item.start > 1) sibling.start = item.start;
        parent.lastLi.append(sibling);
        top = {list: sibling, type: item.type, indent: item.indent, lastLi: null};
        stack.push(top);
      } else {
        break;
      }
    }
    const li = document.createElement("li");
    li.append(renderInlineMarkdown(item.text));
    top.list.append(li);
    top.lastLi = li;
    i += 1;
  }
  return {node: root, nextIndex: i};
}

function isBlockBoundary(lines, i) {
  const line = lines[i];
  if (!line.trim()) return true;
  if (MD_FENCE_RE.test(line)) return true;
  if (isTableStart(lines, i)) return true;
  if (MD_HEADING_RE.test(line)) return true;
  if (MD_HR_RE.test(line)) return true;
  if (MD_QUOTE_RE.test(line)) return true;
  if (matchListLine(line)) return true;
  return false;
}

function renderSafeMarkdown(rawText) {
  const frag = document.createDocumentFragment();
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n");
  if (!normalized.trim()) {
    if (normalized) frag.append(document.createTextNode(normalized));
    return frag;
  }
  const lines = normalized.split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i += 1;
      continue;
    }
    if (MD_FENCE_RE.test(line)) {
      i += 1;
      const codeLines = [];
      while (i < lines.length && !MD_FENCE_RE.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && MD_FENCE_RE.test(lines[i])) i += 1;
      const pre = el("pre", "md-pre");
      const code = document.createElement("code");
      code.append(document.createTextNode(codeLines.join("\n")));
      pre.append(code);
      frag.append(pre);
      continue;
    }
    if (isTableStart(lines, i)) {
      const headerCells = splitTableRow(lines[i]);
      const alignments = parseTableSeparator(lines[i + 1]);
      const colCount = headerCells.length;
      i += 2;
      const bodyRows = [];
      while (i < lines.length) {
        const rowLine = lines[i];
        if (!rowLine.trim() || !rowLine.includes("|")) break;
        if (
          MD_FENCE_RE.test(rowLine) ||
          MD_HEADING_RE.test(rowLine) ||
          MD_HR_RE.test(rowLine) ||
          MD_QUOTE_RE.test(rowLine) ||
          (!rowLine.trim().startsWith("|") && matchListLine(rowLine))
        ) {
          break;
        }
        const cells = splitTableRow(rowLine);
        if (!cells) break;
        const normalizedRow = cells.slice(0, colCount);
        while (normalizedRow.length < colCount) normalizedRow.push("");
        if (cells.length > colCount) {
          normalizedRow[colCount - 1] = [normalizedRow[colCount - 1], ...cells.slice(colCount)].filter(Boolean).join(" | ");
        }
        bodyRows.push(normalizedRow);
        i += 1;
      }
      const responsiveTable =
        colCount >= MD_RESPONSIVE_TABLE_MIN_COLS &&
        colCount <= MD_RESPONSIVE_TABLE_MAX_COLS &&
        bodyRows.length > 0;
      const wrap = el("div", responsiveTable ? "md-table-wrap md-table-wrap-responsive" : "md-table-wrap");
      const table = document.createElement("table");
      if (responsiveTable) table.className = "md-table-responsive";
      const thead = document.createElement("thead");
      const headTr = document.createElement("tr");
      const headerLabels = [];
      headerCells.forEach((cell, idx) => {
        const th = document.createElement("th");
        if (alignments[idx]) th.className = `md-align-${alignments[idx]}`;
        th.append(renderInlineMarkdown(cell));
        headerLabels.push(th.textContent.trim());
        headTr.append(th);
      });
      thead.append(headTr);
      table.append(thead);
      if (bodyRows.length) {
        const tbody = document.createElement("tbody");
        bodyRows.forEach(row => {
          const tr = document.createElement("tr");
          row.forEach((cell, idx) => {
            const td = document.createElement("td");
            if (alignments[idx]) td.className = `md-align-${alignments[idx]}`;
            td.setAttribute("data-label", headerLabels[idx] || "");
            td.append(renderInlineMarkdown(cell));
            tr.append(td);
          });
          tbody.append(tr);
        });
        table.append(tbody);
      }
      wrap.append(table);
      frag.append(wrap);
      continue;
    }
    const heading = MD_HEADING_RE.exec(line);
    if (heading) {
      const p = el("p", `md-heading md-h${heading[1].length}`);
      p.append(renderInlineMarkdown(heading[2]));
      frag.append(p);
      i += 1;
      continue;
    }
    if (MD_HR_RE.test(line)) {
      frag.append(el("hr", "md-hr"));
      i += 1;
      continue;
    }
    if (MD_QUOTE_RE.test(line)) {
      const quoteLines = [];
      while (i < lines.length && MD_QUOTE_RE.test(lines[i])) {
        quoteLines.push(MD_QUOTE_RE.exec(lines[i])[1]);
        i += 1;
      }
      const quote = el("blockquote", "md-quote");
      quoteLines.forEach((qLine, idx) => {
        if (idx > 0) quote.append(document.createElement("br"));
        quote.append(renderInlineMarkdown(qLine));
      });
      frag.append(quote);
      continue;
    }
    if (matchListLine(line)) {
      const parsed = parseListBlock(lines, i);
      frag.append(parsed.node);
      i = parsed.nextIndex;
      continue;
    }
    const paraLines = [];
    while (i < lines.length && !isBlockBoundary(lines, i)) {
      paraLines.push(lines[i]);
      i += 1;
    }
    if (!paraLines.length) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const p = document.createElement("p");
    paraLines.forEach((pLine, idx) => {
      if (idx > 0) p.append(document.createElement("br"));
      p.append(renderInlineMarkdown(pLine));
    });
    frag.append(p);
  }
  return frag;
}

async function request(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      credentials: "same-origin",
      headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf},
      ...(body === undefined ? {} : {body: JSON.stringify(body)}),
    });
  } catch (cause) {
    const error = new Error(formatUserErrorMessage(cause));
    error.isNetworkError = true;
    if (cause && typeof cause.name === "string") error.causeName = cause.name;
    error.cause = cause;
    throw error;
  }
  let data = {};
  try { data = await response.json(); } catch { /* 非JSON错误 */ }
  if (!response.ok) {
    const id = data.request_id || response.headers.get("X-Request-ID");
    const message = typeof data.detail === "string" ? data.detail : "请求未完成，请稍后再试。";
    const error = new Error(`${message}${id ? ` 问题编号：${id}` : ""}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

// ---------- 商城 ----------
function matchesQuery(product, query) {
  if (!query) return true;
  let text = query.toLowerCase();
  Object.entries(searchAliases).forEach(([alias, value]) => { text = text.split(alias).join(` ${value} `); });
  const haystack = `${product.name} ${product.brand} ${product.model} ${product.category_name} ${product.id}`.toLowerCase();
  return text.split(/\s+/).filter(Boolean).every(term => haystack.includes(term));
}

function filteredProducts() {
  const list = catalog.filter(p =>
    (!filter.category || p.category === filter.category) &&
    (!filter.brand || p.brand === filter.brand) &&
    matchesQuery(p, filter.query));
  const price = p => (typeof p.historical_price === "number" ? p.historical_price : null);
  if (filter.sort === "price-asc") list.sort((a, b) => (price(a) ?? Infinity) - (price(b) ?? Infinity));
  if (filter.sort === "price-desc") list.sort((a, b) => (price(b) ?? -Infinity) - (price(a) ?? -Infinity));
  return list;
}

function productPoints(product) {
  return [...new Set(Object.values(product.specs || {}).flat().filter(Boolean))].slice(0, 3);
}

function productTile(product) {
  const card = el("article", "product");
  const open = el("button", "product-open");
  open.type = "button";
  open.setAttribute("aria-label", `${product.brand} ${product.name}`);
  const visual = el("div", `product-visual ${palette(product.brand)}`);
  visual.append(icon(product.category, "art"), el("span", "product-tag", product.category_name));
  const body = el("div", "product-body");
  const brand = el("span", "product-brand");
  brand.append(icon("store", "ic tiny"), document.createTextNode(storeName(product.brand)));
  const points = el("div", "product-points");
  productPoints(product).forEach(point => points.append(el("span", "", point)));
  body.append(brand, el("div", "product-name", product.name), points);
  open.append(visual, body);
  open.addEventListener("click", () => openProduct(product));
  const foot = el("div", "product-foot");
  const price = el("div", "price", formatPrice(product));
  price.append(el("span", "price-note", "历史参考价"));
  const ask = el("button", "product-ask");
  ask.type = "button";
  ask.title = "咨询店铺客服";
  ask.append(icon("chat"), el("span", "", "问客服"));
  ask.addEventListener("click", () => openChat({brand: product.brand, product}));
  foot.append(price, ask);
  card.append(open, foot);
  return card;
}

function renderCatalog() {
  const list = filteredProducts();
  grid.replaceChildren(...list.slice(0, visibleCount).map(productTile));
  $("#grid-empty").hidden = list.length > 0;
  $("#load-more").hidden = list.length <= visibleCount;
  const parts = [];
  if (filter.brand) parts.push(storeName(filter.brand));
  if (filter.category) parts.push(categoryNames[filter.category]);
  if (filter.query) parts.push(`“${filter.query}”`);
  $("#catalog-title").textContent = filter.query ? "搜索结果" : filter.brand ? "店铺商品" : filter.category ? `${categoryNames[filter.category]}精选` : "为你推荐";
  $("#catalog-meta").textContent = `${parts.length ? `${parts.join(" · ")} · ` : ""}共 ${list.length} 款 · 价格为历史参考价，非当前售价`;
  document.querySelectorAll("[data-category]").forEach(button => {
    if (button.classList.contains("nav-link") || button.classList.contains("chip")) {
      button.classList.toggle("active", button.dataset.category === filter.category);
    }
  });
  const store = filter.brand ? stores.get(filter.brand) : null;
  $("#store-banner").hidden = !store;
  $("#hero").hidden = Boolean(store || filter.query);
  if (store) {
    storeLogo($("#store-banner-logo"), store.brand);
    $("#store-banner-name").textContent = storeName(store.brand);
    $("#store-banner-meta").textContent = `${store.count} 款商品 · ${[...store.categories].map(c => categoryNames[c]).join(" / ")} · 智能客服在线`;
  }
}

function setFilter(patch, scroll = true) {
  filter = {...filter, ...patch};
  visibleCount = PAGE_SIZE;
  renderCatalog();
  if (scroll) window.requestAnimationFrame(() => $(filter.brand ? "#store-banner" : "#catalog").scrollIntoView({behavior: "smooth", block: "start"}));
}

function renderStores() {
  const list = [...stores.values()].sort((a, b) => b.count - a.count);
  const shown = showAllStores ? list : list.slice(0, 12);
  const cards = shown.map(store => {
    const card = el("article", "store-card");
    const top = el("div", "store-top");
    const logo = el("span", "store-logo");
    storeLogo(logo, store.brand);
    const name = el("div");
    name.append(el("strong", "", storeName(store.brand)), el("small", "", `${store.count} 款商品 · 智能客服在线`));
    top.append(logo, name);
    const cats = el("div", "store-cats");
    [...store.categories].forEach(c => cats.append(el("span", "", categoryNames[c])));
    const actions = el("div", "store-actions");
    const visit = el("button", "", "进店");
    visit.type = "button";
    visit.prepend(icon("store"));
    visit.addEventListener("click", () => { $("#search-input").value = ""; setFilter({brand: store.brand, category: "", query: ""}); });
    const contact = el("button", "store-contact", "联系客服");
    contact.type = "button";
    contact.prepend(icon("chat"));
    contact.addEventListener("click", () => openChat({brand: store.brand}));
    actions.append(visit, contact);
    card.append(top, cats, actions);
    return card;
  });
  document.querySelectorAll(".store-more").forEach(node => node.remove());
  $("#store-grid").replaceChildren(...cards);
  if (list.length > 12) {
    const more = el("button", "btn ghost", showAllStores ? "收起店铺" : `查看全部 ${list.length} 家店铺`);
    more.type = "button";
    more.addEventListener("click", () => { showAllStores = !showAllStores; renderStores(); });
    const holder = el("div", "store-more");
    holder.append(more);
    $("#store-grid").after(holder);
  }
}

async function loadCatalog() {
  const empty = $("#grid-empty");
  empty.hidden = true;
  empty.textContent = "没有找到匹配的商品，换个关键词试试，或者直接问问客服。";
  grid.replaceChildren(...Array.from({length: 8}, () => el("div", "skeleton")));
  try {
    const data = await request("/api/catalog");
    // 默认推荐按品类轮转，避免首页全部是同一品类。
    const buckets = {};
    data.items.forEach(item => { (buckets[item.category] ||= []).push(item); });
    const counts = Object.fromEntries(Object.entries(buckets).map(([k, v]) => [k, v.length]));
    const queues = Object.values(buckets).map(list => [...list]);
    catalog = [];
    while (queues.some(q => q.length)) queues.forEach(q => { if (q.length) catalog.push(q.shift()); });
    stores = new Map();
    catalog.forEach(p => {
      const store = stores.get(p.brand) || {brand: p.brand, count: 0, categories: new Set()};
      store.count += 1;
      store.categories.add(p.category);
      stores.set(p.brand, store);
    });
    $("#stat-products").textContent = catalog.length;
    $("#stat-stores").textContent = stores.size;
    $("#hero-brand-count").textContent = stores.size;
    ["mice", "keyboards"].forEach(c => { $(`#count-${c}`).textContent = `${counts[c] || 0} 款在架 →`; });
    renderCatalog();
    renderStores();
  } catch (error) {
    grid.replaceChildren();
    $("#load-more").hidden = true;
    const message = isAbortOrTimeoutError(error)
      ? "网络请求超时，暂时无法加载商品目录，请稍后重试。"
      : isNetworkFetchError(error)
        ? "网络连接异常，暂时无法加载商品目录，请检查网络后重试。"
        : formatUserErrorMessage(error, "商品目录加载失败，请稍后重试。");
    $("#catalog-meta").textContent = message;
    empty.textContent = message;
    const retry = el("button", "btn ghost", "重新加载商品");
    retry.type = "button";
    retry.addEventListener("click", () => loadCatalog());
    empty.append(retry);
    empty.hidden = false;
  }
}

function isFocusableVisible(node) {
  return Boolean(
    node &&
    node.isConnected &&
    !node.disabled &&
    !node.closest("[hidden]") &&
    node.getClientRects().length > 0 &&
    window.getComputedStyle(node).visibility !== "hidden"
  );
}

function openModal(id) {
  if ($(id).hidden && document.activeElement instanceof HTMLElement) {
    lastFocusBeforeModal = document.activeElement;
    modalFocusStack.set(id, document.activeElement);
  }
  $(id).hidden = false;
  document.documentElement.classList.toggle("lock", true);
  document.body.classList.toggle("lock", true);
}

function closeModal(id) {
  if (id === "#login-panel") {
    loginModalOpenSeq += 1;
    loginModalInteracted = false;
    cancelLoginFocus();
  }
  const wasOpen = !$(id).hidden;
  $(id).hidden = true;
  const locked = !$("#product-modal").hidden || !$("#login-panel").hidden || document.body.classList.contains("chat-open");
  document.documentElement.classList.toggle("lock", locked);
  document.body.classList.toggle("lock", locked);
  const target = modalFocusStack.get(id) || lastFocusBeforeModal;
  modalFocusStack.delete(id);
  if (wasOpen && target === lastFocusBeforeModal) lastFocusBeforeModal = null;
  if (wasOpen && isFocusableVisible(target)) {
    target.focus();
  } else if (
    wasOpen &&
    id === "#login-panel" &&
    isInsideLoginModal(document.activeElement) &&
    typeof document.activeElement.blur === "function"
  ) {
    document.activeElement.blur();
  }
}

let detailProduct = null;
function openProduct(product) {
  detailProduct = product;
  const visual = $("#detail-visual");
  visual.className = `detail-visual ${palette(product.brand)}`;
  setIcon($("#detail-art"), product.category);
  storeLogo($("#detail-store-logo"), product.brand);
  $("#detail-store-name").textContent = storeName(product.brand);
  $("#detail-name").textContent = product.name;
  $("#detail-model").textContent = `型号 ${product.model} · 商品编号 ${product.id} · ${product.category_name}`;
  $("#detail-price").textContent = formatPrice(product);
  const specs = $("#detail-specs");
  specs.replaceChildren();
  Object.entries(product.specs || {}).forEach(([name, values]) => {
    const row = el("dl", "spec");
    const dd = el("dd");
    values.forEach(v => dd.append(el("span", "", v)));
    row.append(el("dt", "", name), dd);
    specs.append(row);
  });
  if (!specs.children.length) specs.append(el("p", "detail-model", "暂无已归类参数，可以直接问客服。"));
  $("#detail-desc").textContent = product.description || "";
  openModal("#product-modal");
  const detailClose = $("#product-modal .modal-close");
  if (detailClose) detailClose.focus();
}

// ---------- 登录状态 ----------
function renderAuth(session) {
  authenticated = Boolean(session.authenticated);
  $("#login-trigger").hidden = authenticated;
  $("#user-menu").hidden = !authenticated;
  $("#history-toggle").disabled = !authenticated;
  $("#profile-name").textContent = authenticated ? session.username : "用户";
  $("#avatar").textContent = authenticated ? (session.username || "U").replace(/^demo_/, "").slice(0, 1).toUpperCase() : "U";
  if (authenticated && !$("#login-panel").hidden) {
    closeModal("#login-panel");
  }
}

function isInsideLoginModal(node) {
  if (!node) return false;
  const panel = $("#login-panel");
  const form = $("#login-form");
  const username = $("#username");
  const password = $("#password");
  const submit = $("#login-button");
  if (node === panel || node === form || node === username || node === password || node === submit) {
    return true;
  }
  if (panel && typeof panel.contains === "function" && panel.contains(node)) {
    return true;
  }
  if (typeof node.closest === "function" && node.closest("#login-panel")) {
    return true;
  }
  return false;
}

function cancelLoginFocus() {
  if (loginFocusTimer !== null) {
    window.clearTimeout(loginFocusTimer);
    loginFocusTimer = null;
  }
}

function markLoginModalInteracted() {
  if ($("#login-panel").hidden) return;
  loginModalInteracted = true;
  cancelLoginFocus();
}

function canAutoFocusLoginUsername(openSeq, initialUsername, initialPassword) {
  if (authenticated) return false;
  const panel = $("#login-panel");
  const username = $("#username");
  const password = $("#password");
  if (!panel || panel.hidden || !username || username.disabled) return false;
  if (openSeq !== loginModalOpenSeq || loginModalInteracted) return false;
  if (isInsideLoginModal(document.activeElement)) return false;
  if (initialUsername !== undefined && username.value !== initialUsername) return false;
  if (initialPassword !== undefined && password && password.value !== initialPassword) return false;
  return true;
}

function openLogin(reason) {
  if (authenticated) return;
  $("#login-reason").textContent = reason || "登录后即可联系店铺客服、查询你的订单。";
  $("#login-error").textContent = "";
  const wasHidden = $("#login-panel").hidden;
  openModal("#login-panel");
  if (!wasHidden) return;

  cancelLoginFocus();
  loginModalOpenSeq += 1;
  loginModalInteracted = false;
  const openSeq = loginModalOpenSeq;
  const username = $("#username");
  const password = $("#password");
  const initialUsername = username ? username.value : "";
  const initialPassword = password ? password.value : "";

  // 会话水合已完成时同步聚焦账号框，彻底消除延迟定时器抢回密码框焦点的竞态；
  // 若会话水合仍在途，仅做 0ms 防护延时，避免已登录水合随即关闭弹窗时触发多余聚焦，
  // 且只要用户交互、焦点已进入弹窗、输入已变化或弹窗关闭即刻取消。
  if (sessionHydrated && !sessionReadyPromise) {
    if (canAutoFocusLoginUsername(openSeq, initialUsername, initialPassword)) {
      username.focus();
    }
    return;
  }

  loginFocusTimer = window.setTimeout(() => {
    loginFocusTimer = null;
    if (canAutoFocusLoginUsername(openSeq, initialUsername, initialPassword)) {
      username.focus();
    }
  }, 0);
}

async function ensureSessionHydrated() {
  while (sessionReadyPromise) {
    await sessionReadyPromise;
  }
  if (sessionHydrated) return true;
  await connect({fulfillPendingChat: false});
  return sessionHydrated;
}

// ---------- 客服抽屉 ----------
function setBusy(value) {
  busy = value;
  input.disabled = value || !writable;
  sendButton.disabled = value || !writable || !input.value.trim() || input.value.length > MAX_LENGTH;
  newChat.disabled = value || !authenticated;
  $("#end-service").disabled = value;
  $("#context-send").disabled = value || !writable;
  document.querySelectorAll(".suggestion, .candidate").forEach(button => { button.disabled = value || !writable; });
  messages.setAttribute("aria-busy", String(value));
}

function showNotice(text, reconnect = false) {
  notice.textContent = text;
  notice.hidden = !text;
  if (reconnect) {
    const button = el("button", "", "重新连接");
    button.type = "button";
    button.addEventListener("click", () => connect());
    notice.append(button);
  }
}

function setDrawer(open) {
  window.clearTimeout(drawerFocusTimer);
  drawerFocusTimer = null;
  const wasOpen = document.body.classList.contains("chat-open");
  if (open && !wasOpen && document.activeElement instanceof HTMLElement) {
    lastFocusBeforeDrawer = document.activeElement;
  }
  document.body.classList.toggle("chat-open", open);
  const locked = open || !$("#product-modal").hidden || !$("#login-panel").hidden;
  document.documentElement.classList.toggle("lock", locked);
  document.body.classList.toggle("lock", locked);
  $("#drawer-backdrop").hidden = !open;
  $("#chat-drawer").setAttribute("aria-hidden", String(!open));
  if (!open) {
    setHistoryPanel(false);
    if (wasOpen && isFocusableVisible(lastFocusBeforeDrawer)) lastFocusBeforeDrawer.focus();
    if (wasOpen) lastFocusBeforeDrawer = null;
  }
  if (open) {
    drawerFocusTimer = window.setTimeout(() => {
      drawerFocusTimer = null;
      if (!document.body.classList.contains("chat-open")) return;
      const target = !input.disabled ? input : $("#chat-close");
      if (target) target.focus();
    }, 320);
  }
}

function setHistoryPanel(open) {
  $("#history-panel").hidden = !open;
  $("#history-toggle").classList.toggle("active", open);
}

function renderStoreHeader() {
  storeLogo($("#chat-store-logo"), activeStore);
  storeLogo($("#welcome-logo"), activeStore);
  $("#chat-store-name").textContent = storeName(activeStore);
  $("#welcome-title").textContent = `你好，我是${storeName(activeStore)}的智能客服`;
  const bar = $("#context-bar");
  bar.hidden = !contextProduct;
  if (contextProduct) {
    const art = $("#context-art");
    art.className = `context-art ${palette(contextProduct.brand)}`;
    setIcon(art.querySelector("svg"), contextProduct.category);
    $("#context-name").textContent = contextProduct.name;
  }
}

function fillPrompt(text) {
  if (busy || !writable) return;
  input.value = text;
  input.dispatchEvent(new Event("input"));
  input.focus();
}

/*
 * 打开店铺客服：若首屏会话状态仍在恢复则先等待恢复完成（并合并并发点击），
 * 未登录先登录；同店铺且当前会话可写则继续，
 * 否则调用既有 /api/reset 开新咨询（历史与人工服务保留）。
 */
async function openChat({brand = PLATFORM, product = null, keep = false} = {}) {
  const intent = {brand, product, keep};
  if (openChatHydrationPromise || !sessionHydrated || (!authenticated && sessionReadyPromise)) {
    pendingOpenChatIntent = intent;
    if (!openChatHydrationPromise) {
      openChatHydrationPromise = (async () => {
        let hydrated = false;
        let nextIntent = null;
        try {
          hydrated = await ensureSessionHydrated();
          nextIntent = pendingOpenChatIntent;
        } finally {
          pendingOpenChatIntent = null;
          openChatHydrationPromise = null;
        }
        if (!nextIntent) return;
        await proceedOpenChat(nextIntent, hydrated);
      })();
    }
    return openChatHydrationPromise;
  }
  return proceedOpenChat(intent, sessionHydrated);
}

async function proceedOpenChat({brand = PLATFORM, product = null, keep = false} = {}, hydrated = sessionHydrated) {
  if (!authenticated) {
    if (!hydrated) {
      closeModal("#product-modal");
      setDrawer(true);
      return;
    }
    pendingChat = {brand, product, keep};
    openLogin(brand ? `登录后即可联系 ${storeName(brand)} 的客服。` : "登录后即可联系客服、查询你的订单。");
    return;
  }
  pendingChat = null;
  closeModal("#product-modal");
  setDrawer(true);
  if (keep) return;
  if (busy) { toast("上一条消息还在处理，请稍候"); return; }
  const sameStore = conversation && storeOf(conversation.id) === brand;
  const empty = conversation && storedMessages.length === 0;
  if (conversation && writable && (empty || sameStore)) {
    activeStore = brand;
    contextProduct = product;
    bindStore(conversation.id, brand);
    renderStoreHeader();
    markActiveHistory();
    return;
  }
  setBusy(true);
  let connected = true;
  try {
    await request("/api/reset", {});
    activeStore = brand;
    contextProduct = product;
    connected = await connect({newStore: brand, fulfillPendingChat: false});
  } catch (error) {
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect({fulfillPendingChat: false});
      if (connected) showNotice(message);
    } else {
      showNotice(message, true);
    }
  } finally {
    if (connected) setBusy(!authenticated);
  }
}

function orderCard(card) {
  const box = el("section", "info-card order-card");
  box.setAttribute("aria-label", `订单 ${card.order_id}`);
  const head = el("div", "card-head");
  const title = el("div", "card-title");
  title.append(el("small", "", "订单"), el("strong", "", card.order_id));
  head.append(title, el("span", "pill", card.order_status_label || "状态未知"));
  const rows = el("dl", "card-rows");
  [["发货", card.shipping_status], ["物流", card.logistics_status], ["运单号", card.tracking_number || "暂无"], ["售后", card.after_sales_progress]]
    .filter(([, value]) => value)
    .forEach(([key, value]) => rows.append(el("dt", "", key), el("dd", "", value)));
  const foot = el("p", "card-foot", `${card.synthetic ? "模拟订单 · " : ""}快照时间 ${card.snapshot_at ? new Date(card.snapshot_at).toLocaleString("zh-CN", {hour12: false}) : "未知"}，非平台实时数据`);
  box.append(head, rows);
  if (Array.isArray(card.items) && card.items.length > 0) {
    const items = el("ul", "card-items");
    card.items.forEach(item => {
      const li = el("li");
      li.append(el("span", "", item.name || item.model), el("small", "", `${item.model || ""} × ${item.quantity || 1}`));
      items.append(li);
    });
    box.append(items);
  }
  box.append(foot);
  return box;
}

function productCard(card) {
  const box = el("section", "info-card product-card");
  const head = el("div", "card-head");
  const title = el("div", "card-title");
  const count = card.total_matches > (card.products || []).length ? `共 ${card.total_matches} 款，展示前 ${card.products.length} 款` : `${(card.products || []).length} 款`;
  title.append(el("small", "", card.needs_clarification ? "找到多款商品，请确认型号" : "商品资料"), el("strong", "", count));
  head.append(title);
  const list = el("div", "candidate-list");
  (card.products || []).forEach(product => {
    const button = el("button", "candidate");
    button.type = "button";
    button.title = "点击填入输入框，确认后再发送";
    button.append(el("strong", "", product.name || product.model), el("small", "", [product.brand, product.model, product.category_name].filter(Boolean).join(" · ")));
    button.disabled = busy || !writable;
    button.addEventListener("click", () => fillPrompt(`我想了解 ${product.brand || ""} ${product.model || product.name} 的参数`.replace(/\s+/g, " ")));
    list.append(button);
  });
  box.append(head, list, el("p", "card-foot", card.notice || "历史目录资料，当前售价和库存未知。"));
  return box;
}

function addMessage(role, text, options = {}) {
  welcome.hidden = true;
  const article = el("article", `message ${role}`);
  const avatarText = role === "user" ? ($("#avatar").textContent || "U") : role === "system" ? "i" : role === "simulated_agent" ? "人" : storeInitial(activeStore);
  const avatar = el("div", "message-avatar", avatarText);
  avatar.setAttribute("aria-hidden", "true");
  const body = el("div", "message-body");
  const label = el("div", "message-label");
  label.append(el("span", "", roleLabels[role] || `${storeName(activeStore)} · 智能客服`));
  if (options.time) label.append(el("time", "", formatTime(options.time)));
  if (options.status === "unknown") label.append(el("span", "msg-flag warn", "结果待核查，不自动重试"));
  if (options.status === "processing") label.append(el("span", "msg-flag", "处理中"));
  const content = el("div", "message-text");
  if (options.loading) {
    content.classList.add("loading");
    content.setAttribute("aria-label", "客服正在输入");
    const dots = el("span", "loading-dots");
    for (let i = 0; i < 3; i++) dots.append(el("span"));
    content.append(dots, el("span", "wait-text", "客服正在查询…"));
  } else if (role === "assistant") {
    content.classList.add("md-content");
    content.append(renderSafeMarkdown(text));
  } else {
    content.textContent = text;
  }
  body.append(label, content);
  (options.cards || []).forEach(card => {
    if (card.type === "order") body.append(orderCard(card));
    if (card.type === "products") body.append(productCard(card));
  });
  article.append(avatar, body);
  messages.append(article);
  scrollArea.scrollTop = scrollArea.scrollHeight;
  return article;
}

async function performConnect({newStore} = {}) {
  const seq = ++connectSeq;
  setBusy(true);
  showNotice("");
  try {
    const session = await request("/api/session");
    if (seq !== connectSeq) return true;
    csrf = session.csrf_token;
    renderAuth(session);
    messages.replaceChildren();
    if (!authenticated) {
      sessionHydrated = true;
      historySeq += 1;
      conversation = null;
      writable = false;
      storedMessages = [];
      activeStore = PLATFORM;
      contextProduct = null;
      historyList.replaceChildren();
      $("#history-more").hidden = true;
      $("#messages-more").hidden = true;
      $("#service-banner").hidden = true;
      $("#conversation-status").hidden = true;
      $("#conversation-label").textContent = "智能客服在线";
      input.placeholder = "说说你的问题，或者告诉我订单号…";
      setHistoryPanel(false);
      renderStoreHeader();
      welcome.hidden = false;
      return true;
    }
    // 先关联新会话，再渲染历史列表。空字符串表示平台客服。
    if (newStore !== undefined && !session.messages.length) {
      bindStore(session.conversation.id, newStore);
    }
    renderConversation(session);
    await loadHistory(true);
    if (seq !== connectSeq) return true;
    sessionHydrated = true;
    setBusy(false);
    return true;
  } catch (error) {
    if (seq !== connectSeq) return false;
    const message = formatUserErrorMessage(error, NETWORK_ERROR_MESSAGE);
    showNotice(message, true);
    const drawerOpen = document.body.classList.contains("chat-open");
    toast(drawerOpen ? message : "暂时无法连接客服服务，打开客服窗口可重新连接。");
    return false;
  }
}

function connect({newStore, fulfillPendingChat = true} = {}) {
  let hydration;
  hydration = performConnect({newStore}).finally(() => {
    if (sessionReadyPromise === hydration) sessionReadyPromise = null;
  });
  sessionReadyPromise = hydration;
  return hydration.then(async connected => {
    if (connected && fulfillPendingChat && authenticated && pendingChat && !openChatHydrationPromise) {
      const next = pendingChat;
      pendingChat = null;
      await openChat(next);
    }
    return connected;
  });
}

function renderConversation(snapshot) {
  conversation = snapshot.conversation;
  writable = snapshot.writable;
  storedMessages = snapshot.messages;
  const boundStore = readStoreMap()[conversation.id];
  if (storedMessages.length || typeof boundStore === "string") activeStore = storeOf(conversation.id);
  renderStoreHeader();
  renderMessages();
  const human = conversation.channel === "human" && conversation.status !== "closed";
  $("#conversation-label").textContent = human ? "模拟人工客服接待中" : conversation.title === "新咨询" ? "智能客服在线" : conversation.title;
  const badge = $("#conversation-status");
  badge.className = `status-badge status-${conversation.status}`;
  badge.textContent = `${statuses[conversation.status] || conversation.status}${writable ? "" : " · 仅供查看"}`;
  badge.hidden = conversation.status === "agent_consulting" && writable;
  $("#service-banner").hidden = !human;
  $("#service-text").textContent = `模拟人工客服${conversation.agent_id ? `（工号 ${conversation.agent_id}）` : ""}正在为你服务，消息将发送给人工`;
  $("#end-service").hidden = !human;
  input.placeholder = human ? "回复模拟人工客服…" : writable ? "说说你的问题，或者告诉我订单号…" : "此会话仅供查看，点右上角 + 开始新咨询";
  showNotice(writable ? "" : "此会话仅供查看。需要继续咨询时，请点击右上角 + 开始新咨询。");
  markActiveHistory();
}

function renderMessages() {
  messages.replaceChildren();
  welcome.hidden = storedMessages.length > 0;
  storedMessages.forEach(message => {
    addMessage(message.role, message.text, {time: message.created_at, status: message.status, cards: message.cards});
  });
  $("#messages-more").hidden = storedMessages.length < 100;
}

function markActiveHistory() {
  historyList.querySelectorAll(".history-item").forEach(button => {
    const active = Boolean(conversation) && button.dataset.id === conversation.id;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  });
}

async function loadHistory(reset = false) {
  const seq = ++historySeq;
  if (reset) {
    historyOffset = 0;
    historyList.replaceChildren(el("p", "history-empty", "正在加载历史咨询…"));
    $("#history-more").hidden = true;
  }
  let data;
  try {
    data = await request(`/api/conversations?offset=${historyOffset}&limit=20`);
  } catch (error) {
    if (reset && seq === historySeq) historyList.replaceChildren();
    throw error;
  }
  if (seq !== historySeq) return;
  if (reset) {
    historyOffset = 0;
    historyList.replaceChildren();
  }
  data.items.forEach(item => {
    const brand = storeOf(item.id);
    const button = el("button", "history-item");
    button.type = "button";
    button.dataset.id = item.id;
    const logo = el("span", "store-logo");
    logo.setAttribute("aria-hidden", "true");
    storeLogo(logo, brand);
    const text = el("span", "history-text");
    text.append(el("span", "history-store", storeName(brand)), el("span", "history-title", item.title));
    const meta = el("span", "history-meta");
    meta.append(el("span", `status-badge status-${item.status}`, statuses[item.status] || item.status), el("time", "", formatTime(item.updated_at)));
    button.append(logo, text, meta);
    button.addEventListener("click", async () => {
      if (busy) { toast("当前有操作正在处理中，请稍候。"); return; }
      setBusy(true);
      let connected = true;
      try {
        const snapshot = await request(`/api/conversations/${item.id}/select`, {});
        activeStore = storeOf(item.id);
        contextProduct = null;
        renderConversation(snapshot);
        input.value = "";
        input.dispatchEvent(new Event("input"));
        setHistoryPanel(false);
      } catch (error) {
        const message = formatUserErrorMessage(error);
        if (error.status === 401) {
          connected = await connect();
          if (connected) showNotice(message);
        } else {
          showNotice(message, isNetworkFetchError(error));
        }
      } finally {
        if (connected) setBusy(!authenticated);
      }
    });
    historyList.append(button);
  });
  if (!historyList.children.length) historyList.append(el("p", "history-empty", "暂无历史会话"));
  historyOffset += data.items.length;
  $("#history-more").hidden = !data.has_more;
  markActiveHistory();
}

function startWaitTimer(pending) {
  const started = Date.now();
  const label = pending.querySelector(".wait-text");
  waitTimer = window.setInterval(() => {
    const seconds = Math.round((Date.now() - started) / 1000);
    if (label) label.textContent = seconds < 15 ? "客服正在查询… " + seconds + " 秒" : `仍在处理，已等待 ${seconds} 秒，请勿重复发送`;
  }, 1000);
}

function stopWaitTimer() {
  if (waitTimer) window.clearInterval(waitTimer);
  waitTimer = null;
}

// ---------- 事件绑定：商城 ----------
document.querySelectorAll("[data-category]").forEach(button => {
  button.addEventListener("click", () => setFilter({category: button.dataset.category, brand: filter.brand && button.classList.contains("chip") ? filter.brand : ""}));
});
document.querySelectorAll("[data-jump]").forEach(button => {
  button.addEventListener("click", () => $(`#${button.dataset.jump}`).scrollIntoView({behavior: "smooth"}));
});
$("#logo").addEventListener("click", event => {
  event.preventDefault();
  $("#search-input").value = "";
  setFilter({category: "", brand: "", query: "", sort: "default"}, false);
  $("#sort-select").value = "default";
  window.scrollTo({top: 0, behavior: "smooth"});
});
$("#search-form").addEventListener("submit", event => {
  event.preventDefault();
  setFilter({query: $("#search-input").value.trim(), brand: ""});
});
$("#search-input").addEventListener("input", event => {
  if (!event.target.value.trim() && filter.query) setFilter({query: ""}, false);
});
$("#sort-select").addEventListener("change", event => setFilter({sort: event.target.value}, false));
$("#load-more").addEventListener("click", () => { visibleCount += PAGE_SIZE; renderCatalog(); });
$("#store-banner-contact").addEventListener("click", () => openChat({brand: filter.brand}));
$("#store-banner-leave").addEventListener("click", () => setFilter({brand: ""}));
$("#detail-contact").addEventListener("click", () => detailProduct && openChat({brand: detailProduct.brand, product: detailProduct}));
$("#detail-visit").addEventListener("click", () => { if (!detailProduct) return; closeModal("#product-modal"); $("#search-input").value = ""; setFilter({brand: detailProduct.brand, category: "", query: ""}); });
$("#detail-store").addEventListener("click", () => $("#detail-visit").click());
document.querySelectorAll(".modal [data-close]").forEach(node => {
  node.addEventListener("click", () => {
    const modal = node.closest(".modal");
    if (modal.id === "login-panel") pendingChat = null;
    closeModal(`#${modal.id}`);
  });
});

// ---------- 事件绑定：账号 ----------
$("#login-trigger").addEventListener("click", async () => {
  if (loginTriggerWaitPromise) return;
  if (!sessionHydrated || sessionReadyPromise) {
    loginTriggerWaitPromise = ensureSessionHydrated().finally(() => {
      loginTriggerWaitPromise = null;
    });
    await loginTriggerWaitPromise;
  }
  if (authenticated || !$("#login-panel").hidden) return;
  openLogin();
});
$("#user-chip").addEventListener("click", event => {
  event.stopPropagation();
  const dropdown = $("#user-dropdown");
  dropdown.hidden = !dropdown.hidden;
  $("#user-chip").setAttribute("aria-expanded", String(!dropdown.hidden));
});
document.addEventListener("click", event => {
  if (!event.target.closest("#user-menu")) { $("#user-dropdown").hidden = true; $("#user-chip").setAttribute("aria-expanded", "false"); }
});
["focusin", "input", "pointerdown", "keydown"].forEach(type => {
  $("#login-panel").addEventListener(type, markLoginModalInteracted);
});
["#username", "#password"].forEach(selector => {
  const field = $(selector);
  if (!field) return;
  ["focus", "input", "pointerdown", "keydown"].forEach(type => {
    field.addEventListener(type, markLoginModalInteracted);
  });
});
$("#login-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = $("#login-button");
  button.disabled = true;
  button.textContent = "登录中…";
  $("#login-error").textContent = "";
  try {
    await request("/api/login", {username: $("#username").value, password: $("#password").value});
    $("#password").value = "";
    await connect({fulfillPendingChat: false});
    closeModal("#login-panel");
    toast(`欢迎回来，${$("#profile-name").textContent}`);
    if (pendingChat) {
      const next = pendingChat;
      pendingChat = null;
      await openChat(next);
    }
  } catch (error) {
    $("#login-error").textContent = formatUserErrorMessage(error);
    if (error.status === 401 || error.status === 403) await connect({fulfillPendingChat: false});
  } finally {
    button.disabled = false;
    button.textContent = "登录";
  }
});
$("#forget-memory").addEventListener("click", async () => {
  $("#user-dropdown").hidden = true;
  $("#user-chip").setAttribute("aria-expanded", "false");
  if (busy) { toast("当前有操作正在处理中，请稍候。"); return; }
  if (!window.confirm("永久删除本账号的售后问题、事件和记住的订单，并退出本账号的所有登录。聊天记录、业务台账和已审核经验仍保留。确定清除？")) return;
  setBusy(true);
  let connected = true;
  try {
    await request("/api/memory/forget", {confirm: "forget_my_memory"});
    authenticated = false;
    pendingChat = null;
    pendingOpenChatIntent = null;
    activeStore = PLATFORM;
    contextProduct = null;
    setDrawer(false);
    connected = await connect({fulfillPendingChat: false});
    if (connected) toast("长期记忆已清除，请重新登录。");
  } catch (error) {
    if (error.status === 401) connected = await connect({fulfillPendingChat: false});
    toast(formatUserErrorMessage(error));
  } finally {
    if (connected) setBusy(!authenticated);
  }
});
$("#logout").addEventListener("click", async () => {
  $("#user-dropdown").hidden = true;
  $("#user-chip").setAttribute("aria-expanded", "false");
  if (busy) { toast("当前有操作正在处理中，请稍候。"); return; }
  if (!window.confirm("退出登录？当前聊天不会在下次登录时自动恢复。")) return;
  setBusy(true);
  let connected = true;
  try {
    await request("/api/logout", {});
    authenticated = false;
    pendingChat = null;
    pendingOpenChatIntent = null;
    activeStore = PLATFORM;
    contextProduct = null;
    setDrawer(false);
    connected = await connect({fulfillPendingChat: false});
    if (connected) toast("已退出登录");
  } catch (error) {
    if (error.status === 401) connected = await connect({fulfillPendingChat: false});
    toast(formatUserErrorMessage(error));
  } finally {
    if (connected) setBusy(!authenticated);
  }
});
$("#my-orders").addEventListener("click", () => { $("#user-dropdown").hidden = true; $("#user-chip").setAttribute("aria-expanded", "false"); openChat({brand: PLATFORM}); });
$("#hero-service").addEventListener("click", () => openChat({brand: PLATFORM}));

// ---------- 事件绑定：客服 ----------
["#open-service", "#float-service"].forEach(id => $(id).addEventListener("click", () => openChat({brand: activeStore, keep: true})));
$("#chat-close").addEventListener("click", () => setDrawer(false));
$("#drawer-backdrop").addEventListener("click", () => setDrawer(false));
$("#history-toggle").addEventListener("click", async () => {
  if (!authenticated) return;
  const open = $("#history-panel").hidden;
  setHistoryPanel(open);
  if (open && !busy) {
    try { await loadHistory(true); } catch (error) {
      const message = formatUserErrorMessage(error);
      if (error.status === 401) {
        const connected = await connect();
        if (connected) showNotice(message);
      } else {
        showNotice(message, isNetworkFetchError(error));
      }
    }
  }
});
$("#history-more").addEventListener("click", async () => {
  if (busy) return;
  setBusy(true);
  let connected = true;
  try { await loadHistory(); } catch (error) {
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect();
      if (connected) showNotice(message);
    } else {
      showNotice(message, isNetworkFetchError(error));
    }
  } finally {
    if (connected) setBusy(!authenticated);
  }
});
$("#messages-more").addEventListener("click", async () => {
  if (busy || !conversation || !storedMessages.length) return;
  setBusy(true);
  let connected = true;
  try {
    const data = await request(`/api/conversations/${conversation.id}?before=${storedMessages[0].seq}`);
    const ids = new Set(storedMessages.map(m => m.id));
    storedMessages = [...data.messages.filter(m => !ids.has(m.id)), ...storedMessages];
    renderMessages();
    scrollArea.scrollTop = 0;
    $("#messages-more").hidden = data.messages.length < 100;
  } catch (error) {
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect();
      if (connected) showNotice(message);
    } else {
      showNotice(message, isNetworkFetchError(error));
    }
  } finally {
    if (connected) setBusy(!authenticated);
  }
});
$("#end-service").addEventListener("click", async () => {
  if (busy || !conversation || !window.confirm("结束本次模拟人工服务？历史仍可查看，未完成退货不会被取消。")) return;
  setBusy(true);
  let connected = true;
  try {
    renderConversation(await request(`/api/conversations/${conversation.id}/close`, {}));
    try {
      await loadHistory(true);
    } catch (historyError) {
      const message = formatUserErrorMessage(historyError);
      if (historyError.status === 401) {
        connected = await connect();
        if (connected) showNotice(message);
      } else {
        toast(message);
      }
    }
  } catch (error) {
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect();
      if (connected) showNotice(message);
    } else {
      showNotice(message, isNetworkFetchError(error));
    }
  } finally {
    if (connected) setBusy(!authenticated);
  }
});
newChat.addEventListener("click", async () => {
  if (busy || !csrf || !authenticated) return;
  if (storedMessages.length && !window.confirm(`在${storeName(activeStore)}开启新咨询？历史记录及未结束人工服务仍会保留。`)) return;
  setBusy(true);
  let connected = true;
  try {
    await request("/api/reset", {});
    connected = await connect({newStore: activeStore});
    if (connected) {
      input.value = "";
      input.dispatchEvent(new Event("input"));
      setHistoryPanel(false);
    }
  } catch (error) {
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect();
      if (connected) showNotice(message);
    } else {
      showNotice(message, true);
    }
  } finally {
    if (connected) setBusy(!authenticated);
    if (connected && authenticated) input.focus();
  }
});
$("#context-send").addEventListener("click", () => {
  if (!contextProduct) return;
  fillPrompt(`我想咨询一下 ${contextProduct.brand} ${contextProduct.model}（${contextProduct.id}）这款${contextProduct.category_name}`);
});
$("#context-dismiss").addEventListener("click", () => { contextProduct = null; renderStoreHeader(); });

$("#chat-form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = input.value.trim();
  if (busy || !writable || !text || text.length > MAX_LENGTH || !csrf) return;
  setBusy(true);
  showNotice("");
  if (!storedMessages.length) bindStore(conversation.id, activeStore);
  const row = addMessage("user", text, {time: Date.now() / 1000});
  input.value = "";
  input.dispatchEvent(new Event("input"));
  const pending = addMessage(conversation && conversation.channel === "human" ? "simulated_agent" : "assistant", "", {loading: true});
  startWaitTimer(pending);
  let connected = true;
  try {
    const result = await request("/api/chat", {message: text, message_id: crypto.randomUUID(), conversation_id: conversation.id});
    stopWaitTimer();
    pending.remove();
    connected = await connect();
    if (connected && result.memory_status === "write_failed") showNotice("本次回复已完成，但部分历史记录暂未保存。请勿重复提交已执行的操作。");
  } catch (error) {
    stopWaitTimer();
    pending.remove();
    const message = formatUserErrorMessage(error);
    if (error.status === 401) {
      connected = await connect();
      if (connected) showNotice(message);
      return;
    }
    if (error.status === 409 || error.status === 422 || error.status === 503) {
      row.remove();
      if (!storedMessages.length) welcome.hidden = false;
      if (!input.value) {
        input.value = text;
        input.dispatchEvent(new Event("input"));
      }
      showNotice(message);
      return;
    }
    const separator = /[。！？!?.]$/.test(message) ? "" : " ";
    showNotice(`${message}${separator}如连接中断，处理可能仍在继续；请先查询进度，不要重复提交确认。`, true);
  } finally {
    if (connected) setBusy(!authenticated);
    if (connected && authenticated) input.focus();
  }
});
input.addEventListener("input", () => {
  const length = input.value.length;
  const counter = $("#char-count");
  counter.hidden = length < MAX_LENGTH * 0.8;
  counter.textContent = `${length}/${MAX_LENGTH}`;
  counter.classList.toggle("over", length > MAX_LENGTH);
  sendButton.disabled = busy || !writable || !input.value.trim() || length > MAX_LENGTH;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 150)}px`;
});
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("#chat-form").requestSubmit();
  }
});
document.querySelectorAll(".suggestion").forEach(button => {
  button.addEventListener("click", () => fillPrompt(button.dataset.prompt));
});
document.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  if (!$("#user-dropdown").hidden) {
    $("#user-dropdown").hidden = true;
    $("#user-chip").setAttribute("aria-expanded", "false");
    $("#user-chip").focus();
  }
  else if (!$("#login-panel").hidden) { pendingChat = null; closeModal("#login-panel"); }
  else if (!$("#product-modal").hidden) closeModal("#product-modal");
  else if (!$("#history-panel").hidden) setHistoryPanel(false);
  else { pendingOpenChatIntent = null; setDrawer(false); }
});

renderStoreHeader();
connect();
loadCatalog();
