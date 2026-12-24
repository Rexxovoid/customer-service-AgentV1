"use strict";

/*
 * OrderAgent · 独立经验演化调试台前端（/admin）。
 * 与购物商城前端完全分离；仅允许 role === "admin" 访问，
 * 所有服务端返回文本只经 textContent / value 渲染，禁止 HTML 注入。
 */

const $ = selector => document.querySelector(selector);
const categoryNames = {headphones: "耳机", mice: "鼠标", keyboards: "键盘"};
const statusLabels = {draft: "待审核", published: "已发布", rejected: "已驳回", rolled_back: "已回滚"};
const filterLabels = {"": "全部", ...statusLabels};
const kindLabels = {new_solution: "高频盲区新增", optimize_existing: "已有方案优化"};
const answerSourceLabels = {
  ragflow_chunk: {cls: "", label: "云端原文"},
  evolved_new_solution: {cls: "published", label: "已发布独立经验"},
  evolved_target_optimization: {cls: "published", label: "原文优化经验"},
  local_static: {cls: "", label: "本地静态知识"},
  clarification: {cls: "draft", label: "补问澄清"},
  handoff: {cls: "rolled_back", label: "已转人工"},
  none: {cls: "", label: "未命中 / 其他"},
};
const skipReasonLabels = {
  target_chunk_missing: "目标原文未命中本次检索",
  duplicate_remote_evidence: "与云端原文重复（已去重）",
  target_risk_warning_authority: "保留目标原文安全警告",
  target_incompatible_environment: "目标原文环境不兼容",
  safety_risk_in_query: "用户描述含安全风险词",
  id_conflict: "与云端分块同 ID",
  already_attempted: "该排查步骤已提供过",
  incompatible_context: "命中排除环境",
  missing_required_context: "缺少必要环境条件",
  exact_static_title: "保留已有精确静态标题",
  selector_chose_original: "规则选择器优先采用原文",
  stale_or_rolled_back: "复核时经验已变更或回滚",
};
const clarificationReasonLabels = {
  low_risk_no_applicable_rule_missing_context: "低风险补问关键条件",
  low_risk_post_advice_tried_no_applicable_rule: "已试方案仍无适用规则（询问是否转人工）",
};
const missingSlotLabels = {
  side: "故障侧",
  connection: "连接方式",
  system: "系统/设备",
  model: "型号",
  other: "其他条件",
};
const runTriggerLabels = {
  synthetic: "合成测试",
  web_admin: "后台触发",
  auto: "自动检测",
  forget: "遗忘重算",
  manual: "CLI手动",
};
const SANDBOX_EMPTY_HINT = "在左侧输入用户口语化售后问题，点击「立即测试命中」查看本地检索器会选中的方案、来源与权重。";
const holdoutStates = {
  gained: {cls: "gained", label: "新增命中", change: "未命中 → 命中"},
  lost: {cls: "lost", label: "失去命中", change: "命中 → 未命中"},
  kept: {cls: "kept", label: "持续命中", change: "命中 → 命中"},
  missed: {cls: "missed", label: "仍未命中", change: "未命中 → 未命中"},
};

let csrf = "";
let overview = null;
let proposalFilter = "";
let overviewSeq = 0;
let refreshInFlight = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function pct(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function formatTime(seconds) {
  if (!seconds) return "—";
  const date = new Date(seconds * 1000);
  const pad = n => String(n).padStart(2, "0");
  const t = `${pad(date.getHours())}:${pad(date.getMinutes())}`;
  return date.toDateString() === new Date().toDateString() ? t : `${date.getMonth() + 1}-${date.getDate()} ${t}`;
}

function formatIsoTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  const pad = n => String(n).padStart(2, "0");
  const t = `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  return date.toDateString() === new Date().toDateString() ? t : `${date.getMonth() + 1}-${date.getDate()} ${t}`;
}

function formatStageSec(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(3)}s` : "暂无";
}

function bar(ratio, warn = false) {
  const wrap = el("div", `kpi-bar${warn ? " warn" : ""}`);
  const fill = el("i");
  fill.style.width = `${Math.min(100, Math.max(0, Math.round((Number(ratio) || 0) * 100)))}%`;
  wrap.append(fill);
  return wrap;
}

function holdoutRowState(before, after) {
  if (!before && after) return holdoutStates.gained;
  if (before && !after) return holdoutStates.lost;
  if (before && after) return holdoutStates.kept;
  return holdoutStates.missed;
}

function renderHoldoutPreview(box, holdout) {
  const rows = Array.isArray(holdout?.rows) ? holdout.rows.filter(r => r && typeof r === "object") : [];
  if (!rows.length) {
    box.hidden = true;
    box.replaceChildren();
    return;
  }
  const counts = {gained: 0, lost: 0, kept: 0, missed: 0};
  const items = rows.map(row => {
    const state = holdoutRowState(row.before === true, row.after === true);
    counts[state.cls] += 1;
    const li = el("li", `holdout-row ${state.cls}`);
    li.dataset.state = state.cls;
    li.append(
      el("span", `holdout-tag ${state.cls}`, state.label),
      el("span", "holdout-text", row.text ?? ""),
      el("span", "holdout-change mono", state.change),
    );
    return li;
  });

  const beforeHits = typeof holdout.before_hits === "number" && Number.isFinite(holdout.before_hits)
    ? holdout.before_hits
    : counts.kept + counts.lost;
  const afterHits = typeof holdout.after_hits === "number" && Number.isFinite(holdout.after_hits)
    ? holdout.after_hits
    : counts.gained + counts.kept;
  const total = rows.length;
  const delta = afterHits - beforeHits;
  const deltaText = delta > 0 ? `+${delta}` : String(delta);
  const countLabel = total >= Math.max(beforeHits, afterHits) ? `共 ${total} 条` : `展示 ${total} 条`;

  const head = el("div", "holdout-head");
  const titleGroup = el("div", "holdout-title-group");
  titleGroup.append(
    el("strong", "holdout-title", "留出问法逐条对比"),
    el(
      "span",
      `holdout-summary mono${delta > 0 ? " up" : delta < 0 ? " down" : ""}`,
      `本条经验命中 ${beforeHits} → ${afterHits}（${countLabel}，${deltaText}）`,
    ),
  );
  const countBox = el("div", "holdout-counts");
  ["gained", "lost", "kept", "missed"].forEach(key => {
    const s = holdoutStates[key];
    const n = counts[key];
    countBox.append(el("span", `holdout-tag ${s.cls}${n === 0 ? " zero" : ""}`, `${s.label} ${n}`));
  });
  head.append(titleGroup, countBox);

  const note = el(
    "p",
    "sandbox-hint holdout-note",
    "本地模拟说明：仅在本地检索中模拟是否命中本条经验，不能代表真实解决率或线上实际采用效果。",
  );
  const list = el("ul", "holdout-rows");
  list.append(...items);

  box.replaceChildren(head, note, list);
  box.hidden = false;
}

function toast(text) {
  const node = $("#toast");
  node.textContent = text;
  node.hidden = false;
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => { node.hidden = true; }, 2800);
}

const NETWORK_ERROR_MESSAGE = "网络连接异常，暂时无法连接本地管理服务，请检查网络或服务状态后重试。";
const TIMEOUT_ERROR_MESSAGE = "网络请求超时，请检查网络或服务状态后重试。";

function formatUserErrorMessage(err, fallback = "请求失败，请稍后重试。") {
  if (!err) return fallback;
  if (typeof err === "object" && typeof err.status === "number") {
    const serverMsg = typeof err.message === "string" ? err.message.trim() : "";
    return serverMsg || fallback;
  }
  const name = typeof err === "object" && typeof err.name === "string" ? err.name : "";
  const raw = typeof err === "string" ? err.trim() : (typeof err.message === "string" ? err.message.trim() : "");
  if (name === "AbortError" || name === "TimeoutError" || /\b(aborted|abort|timed?\s*out|timeout)\b/i.test(raw)) {
    return TIMEOUT_ERROR_MESSAGE;
  }
  if (
    (typeof err === "object" && err.isNetworkError) ||
    /(failed to fetch|networkerror|network error|network request failed|load failed|fetch failed|err_internet_disconnected|err_network|err_connection|err_name_not_resolved|err_failed|the internet connection appears to be offline|cancelled)/i.test(raw) ||
    (name === "TypeError" && (!raw || !/[\u4e00-\u9fff]/.test(raw)))
  ) {
    return NETWORK_ERROR_MESSAGE;
  }
  return raw || fallback;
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
    error.cause = cause;
    throw error;
  }
  let data = {};
  try { data = await response.json(); } catch { /* 非JSON响应 */ }
  if (!response.ok) {
    const id = data.request_id || response.headers.get("X-Request-ID");
    const msg = typeof data.detail === "string" ? data.detail : "请求失败，请稍后重试。";
    const error = new Error(`${msg}${id ? ` 问题编号：${id}` : ""}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function setExportModalOpen(open) {
  const modal = $("#export-modal");
  const wasOpen = !modal.hidden;
  modal.hidden = !open;
  const overflow = open ? "hidden" : "";
  document.documentElement.style.overflow = overflow;
  document.body.style.overflow = overflow;
  if (open) {
    $("#export-copy")?.focus();
  } else if (wasOpen && !$("#console").hidden) {
    $("#evo-export")?.focus();
  }
}

function updateProposalFilterCounts() {
  const all = overview?.proposals || [];
  const counts = {"": all.length, draft: 0, published: 0, rolled_back: 0, rejected: 0};
  all.forEach(p => {
    if (Object.prototype.hasOwnProperty.call(counts, p.status)) counts[p.status] += 1;
  });
  document.querySelectorAll("#proposal-filters .pfilter").forEach(btn => {
    const key = btn.dataset.status ?? "";
    const base = filterLabels[key] || btn.textContent;
    btn.textContent = overview ? `${base} (${counts[key] ?? 0})` : base;
  });
}

async function connect() {
  try {
    const session = await request("/api/admin/session");
    csrf = session.csrf_token;
    const isAdmin = Boolean(session.authenticated && session.role === "admin");
    $("#console").hidden = !isAdmin;
    $("#auth-screen").hidden = isAdmin;
    if (!isAdmin) {
      overviewSeq += 1;
      overview = null;
      setExportModalOpen(false);
      updateProposalFilterCounts();
      $("#proposal-list").replaceChildren();
      $("#sandbox-result").replaceChildren();
      $("#admin-password").focus();
      return;
    }
    $("#admin-login-error").textContent = "";
    $("#admin-user-pill").textContent = session.username;
    if (!$("#sandbox-result").children.length) {
      $("#sandbox-result").replaceChildren(el("div", "empty", SANDBOX_EMPTY_HINT));
    }
    await refreshOverview();
  } catch (error) {
    $("#admin-login-error").textContent = error.message || "无法连接本地服务";
  }
}

async function refreshOverview() {
  const seq = ++overviewSeq;
  const refreshBtn = $("#evo-refresh");
  refreshInFlight += 1;
  if (refreshBtn) refreshBtn.disabled = true;
  try {
    const nextOverview = await request("/api/admin/evolution/overview");
    if (seq !== overviewSeq) return;
    overview = nextOverview;
    renderOverview();
  } catch (error) {
    if (seq !== overviewSeq) return;
    if (error.status === 401 || error.status === 403) await connect();
    else toast(error.message || "加载演化数据失败");
  } finally {
    refreshInFlight = Math.max(0, refreshInFlight - 1);
    if (refreshBtn) refreshBtn.disabled = refreshInFlight > 0;
  }
}

function renderOverview() {
  if (!overview) return;
  const m = overview.metrics;
  const schedule = m.auto_interval ? "每 " + m.auto_interval + " 秒检查变化" : "自动分析已关闭";
  $("#evo-policy").textContent = [schedule, "最少 " + m.min_users + " 位独立用户", "记忆保留 " + m.retention_days + " 天", "待核对冲突 " + m.conflicted_issues + " 起", m.remote_rerank ? "RAGFlow 质量重排已启用" : "远程重排未开启"].join(" · ");
  const simulation = overview.rehearsal;
  $("#rehearsal").hidden = !simulation;
  if (simulation) {
    const s = simulation.summary || {};
    const groups = Array.isArray(s.groups) ? s.groups : [];
    $("#rehearsal-summary").textContent = "最近合成测试 · " + simulation.scanned_issues +
      " 条生成样本 · 留出问法命中 " + (s.holdout_hits ?? 0) + "/" + (s.holdout_count ?? 0) +
      " · " + (s.passed ?? 0) + " 条通过对比 · 展开查看各组结果";
    $("#rehearsal-results").replaceChildren(...groups.map(g => el("span", "",
      categoryNames[g.category] + " · " + g.label + " " + g.matched + "/" + g.total +
      (g.existing ? "（已有同主题）" : g.passed ? "（通过）" : "（待核对）"))));
  }
  const cards = [
    {label: "保留期内问题", value: String(m.scanned_issues), sub: `共 ${m.scanned_events} 条问题事件`, cls: ""},
    {label: "当前确认解决率", value: pct(m.overall_resolution_rate), sub: `已解决 ${m.resolved_issues} 起`, cls: "ok", ratio: m.overall_resolution_rate},
    {label: "转人工率", value: pct(m.overall_handoff_rate), sub: `转人工 ${m.handoff_issues} · 无效反馈 ${m.feedback_events}`, cls: m.overall_handoff_rate >= 0.4 ? "warn" : "", ratio: m.overall_handoff_rate, warn: true},
    {label: "已调优权重方案", value: `${m.tuned_weights}/${m.tracked_knowledge}`, sub: "Tier 1 自动排序调优", cls: "info"},
    {label: "本地已发布经验", value: String(m.published), sub: `回滚 ${m.rolled_back} · 驳回 ${m.rejected}`, cls: "ok"},
    {label: "待审核草案", value: String(m.draft), sub: m.last_run_at ? `最近分析 ${formatTime(m.last_run_at)}` : "尚未运行分析", cls: m.draft > 0 ? "warn" : ""},
  ];
  $("#admin-kpis").replaceChildren(...cards.map(c => {
    const node = el("article", `kpi-card ${c.cls}`);
    node.append(el("small", "", c.label), el("strong", "", c.value));
    if (typeof c.ratio === "number") node.append(bar(c.ratio, c.warn));
    node.append(el("span", "kpi-sub", c.sub));
    return node;
  }));

  $("#tab-count-proposals").textContent = overview.proposals.length;
  $("#tab-count-clusters").textContent = overview.frequent_clusters.length;
  $("#tab-count-weights").textContent = overview.knowledge_stats.length;
  $("#tab-count-decisions").textContent = (overview.recent_decisions || []).length;
  $("#tab-count-runs").textContent = overview.runs.length;
  renderProposals();
  renderClusters();
  renderWeights();
  renderDecisions();
  renderRuns();
}

function renderProposals() {
  updateProposalFilterCounts();
  const container = $("#proposal-list");
  const allProposals = overview?.proposals || [];
  const list = allProposals.filter(p => !proposalFilter || p.status === proposalFilter);
  if (!list.length) {
    let emptyMsg = "暂无经验草案。可点击上方「运行演化分析」扫描高频售后问题，或运行合成测试生成样例。";
    if (proposalFilter) {
      const label = statusLabels[proposalFilter] || proposalFilter;
      emptyMsg = allProposals.length
        ? `当前「${label}」筛选下暂无经验草案（共 ${allProposals.length} 条其他状态草案，可切换上方筛选标签查看）。`
        : `当前「${label}」筛选下暂无经验草案。`;
    }
    container.replaceChildren(el("div", "empty", emptyMsg));
    return;
  }
  container.replaceChildren(...list.map(p => {
    const card = el("article", "proposal-card");
    const head = el("div", "proposal-head");
    const meta = el("div", "proposal-meta");
    meta.append(
      el("span", "mono", p.id),
      el("span", `dev-tag ${p.status}`, statusLabels[p.status] || p.status),
      el("span", "dev-tag", kindLabels[p.kind] || p.kind),
      el("span", "dev-tag", categoryNames[p.category] || p.category),
      el("span", "mono", `v${p.version} · ${p.sample_count} 案例`),
    );
    if (p.metrics.synthetic) meta.append(el("span", "dev-tag", "合成测试 · 非买家样本"));
    if (p.status === "draft" && p.manual_edit) meta.append(el("span", "dev-tag", "保留人工编辑"));
    if (p.target_knowledge_id) meta.append(el("span", "dev-tag", `目标 ${p.target_knowledge_id}`));
    head.append(meta, el("span", "mono", formatTime(p.updated_at)));

    const title = el("h3", "proposal-title", p.question);
    const evBox = el("div", "proposal-evidence");
    (p.evidence_summary || []).forEach(sample => evBox.append(el("span", "", (p.metrics.synthetic ? "合成样本：" : "脱敏样本：") + sample)));

    (p.metrics.holdout || []).forEach(sample => evBox.append(el("span", "", "留出验证：" + sample)));
    (p.metrics.samples || []).forEach(sample => evBox.append(el("span", "", "回放样本：" + sample)));
    if (p.required_context?.length) evBox.append(el("span", "", "必要条件：" + p.required_context.map(g => g.join(" / ")).join("；")));
    if (p.incompatible_context?.length) evBox.append(el("span", "", "排除环境：" + p.incompatible_context.join("、")));
    const missingInfoNode = Array.isArray(p.missing_information) && p.missing_information.length > 0
      ? el("p", "sandbox-hint", `补问条件：${p.missing_information.join("；")}`)
      : null;
    const editor = el("div", "proposal-editor");
    const mkField = (labelText, tag, value, full = false) => {
      const lbl = el("label", full ? "full" : "");
      lbl.append(document.createTextNode(labelText));
      const ctrl = document.createElement(tag);
      ctrl.value = value || "";
      lbl.append(ctrl);
      return {lbl, ctrl};
    };
    const fQuestion = mkField("问题标题", "input", p.question);
    const fApplicability = mkField("适用条件", "input", p.applicability);
    const fAnswer = mkField("标准排查方案（知识依据）", "textarea", p.answer, true);
    const fReply = mkField("客服回复话术（用户可见）", "textarea", p.customer_reply, true);
    const feedback = el("span", "sandbox-hint");
    function replyHint() {
      const reply = fReply.ctrl.value.trim();
      const n = Array.from(reply).length;
      const questions = (reply.match(/[？?]/g) || []).length;
      feedback.textContent = n + " 字 · " + questions + " 个问题" +
        (n > 90 ? " · 尽量保留一两步，勿删前提和警告" : "") +
        (questions > 1 ? " · 先问最关键的一件事" : "");
    }
    fReply.lbl.append(feedback);
    fReply.ctrl.addEventListener("input", replyHint);
    replyHint();
    const fAliases = mkField("口语别名（逗号分隔）", "input", (p.aliases || []).join("，"));
    const fNote = mkField("审核备注", "input", p.review_note || "");
    editor.append(fQuestion.lbl, fApplicability.lbl, fAnswer.lbl, fReply.lbl, fAliases.lbl, fNote.lbl);

    const readEdits = () => ({
      question: fQuestion.ctrl.value.trim(),
      applicability: fApplicability.ctrl.value.trim(),
      answer: fAnswer.ctrl.value.trim(),
      customer_reply: fReply.ctrl.value.trim(),
      aliases: fAliases.ctrl.value.split(/[,，、]/).map(s => s.trim()).filter(Boolean),
      review_note: fNote.ctrl.value.trim(),
    });

    const report = el("p", "sandbox-hint");
    report.setAttribute("aria-live", "polite");
    const holdoutBox = el("section", "holdout-preview");
    holdoutBox.hidden = true;
    holdoutBox.setAttribute("aria-label", "留出问法对比");
    holdoutBox.setAttribute("aria-live", "polite");
    let previewTicket = 0;

    function clearHoldoutPreview() {
      holdoutBox.hidden = true;
      holdoutBox.replaceChildren();
    }
    function invalidatePreview(message) {
      previewTicket += 1;
      clearHoldoutPreview();
      report.textContent = message;
    }
    function showComparison(c, label) {
      const reasons = Array.isArray(c.reasons) ? c.reasons : [];
      report.textContent = label + (c.passed ? "通过" : "未通过") +
        " · 检索覆盖 " + (c.before_hits ?? 0) + " → " + (c.after_hits ?? 0) + "（共 " + (c.positive_count ?? 0) + " 条）" +
        " · 新方案命中 " + (c.candidate_hits ?? 0) + "/" + (c.positive_count ?? 0) +
        (c.holdout_count ? " · 留出命中 " + (c.holdout_hits ?? 0) + "/" + c.holdout_count : "") +
        " · 对照 " + (c.control_count ?? 0) + " · 回退 " + (c.regressions ?? 0) +
        (reasons.length ? " · " + reasons.join("；") : "");
    }
    if (typeof p.comparison?.passed === "boolean") {
      showComparison(p.comparison, p.status === "rolled_back" ? "上次发布对比（当前已回滚）" : "上次发布对比");
    }
    [fQuestion.ctrl, fApplicability.ctrl, fAnswer.ctrl, fReply.ctrl, fAliases.ctrl].forEach(ctrl => {
      ctrl.addEventListener("input", () => { invalidatePreview("内容已调整，请重新对比。"); });
    });
    let reviewInFlight = false;
    const cardActionBtns = [];
    const submitReview = async (action, label) => {
      if (reviewInFlight) return;
      reviewInFlight = true;
      cardActionBtns.forEach(b => { b.disabled = true; });
      const ticket = ++previewTicket;
      if (action === "preview") {
        clearHoldoutPreview();
        report.textContent = "正在对比当前编辑…";
      }
      try {
        const edits = action === "rollback" || action === "reject"
          ? {review_note: fNote.ctrl.value.trim()}
          : readEdits();
        const res = await request(`/api/admin/evolution/proposals/${encodeURIComponent(p.id)}/review`, {action, ...edits});
        if (action === "preview") {
          if (ticket !== previewTicket || !card.isConnected) return;
          const comparable = x => JSON.stringify({...x, review_note: ""});
          if (comparable(edits) !== comparable(readEdits())) {
            invalidatePreview("内容已调整，请重新对比。");
            return;
          }
          if (res.proposal?.comparison) showComparison(res.proposal.comparison, "当前编辑对比");
          else report.textContent = "";
          renderHoldoutPreview(holdoutBox, res.holdout_preview);
          return;
        }
        overviewSeq += 1;
        overview = res.overview;
        renderOverview();
        toast(`${p.id} 已${label}`);
      } catch (error) {
        const msg = error.message || (action === "preview" ? "对比失败，请检查内容或稍后重试。" : "操作失败");
        if (action === "preview") {
          if (ticket === previewTicket && card.isConnected) {
            clearHoldoutPreview();
            report.textContent = msg;
          }
        } else if (card.isConnected) {
          report.textContent = msg;
        }
        toast(msg);
        if (error.status === 401 || error.status === 403) await connect();
      } finally {
        reviewInFlight = false;
        if (card.isConnected) {
          cardActionBtns.forEach(b => { b.disabled = false; });
        }
      }
    };

    const actions = el("div", "proposal-actions");
    const info = el("span", "mono", (p.metrics.synthetic ? "模拟用户 " : "独立用户 ") + (p.metrics.user_count || 0) + " 人 · " +
      (p.metrics.expires_at ? "最早证据到期 " + formatTime(p.metrics.expires_at) : "样本不足或待重新分析"));
    const btns = el("div", "proposal-btns");
    const suggestion = overview.rehearsal?.summary?.groups?.find?.(g => g.proposal_id === p.id)?.suggestion;
    if (suggestion) {
      const use = el("button", "btn small", "试填精简建议");
      use.type = "button";
      use.addEventListener("click", () => {
        fAnswer.ctrl.value = suggestion.answer;
        fReply.ctrl.value = suggestion.customer_reply;
        fAliases.ctrl.value = [...new Set([...readEdits().aliases, ...suggestion.aliases])].join("，");
        replyHint();
        invalidatePreview("已填入合成测试建议，尚未保存。请检查适用条件、警告和别名，再做发布前对比。刷新可放弃。");
      });
      btns.append(use);
    }
    const preview = el("button", "btn small", "发布前对比");
    preview.type = "button";
    preview.addEventListener("click", () => submitReview("preview"));
    cardActionBtns.push(preview);
    btns.append(preview);
    if (p.status !== "published") {
      const pub = el("button", "btn success small", p.metrics.synthetic ? "审核并发布到客服" : "批准发布");
      pub.type = "button";
      pub.addEventListener("click", () => {
        if (!window.confirm(`确认发布经验 ${p.id}？发布后将立即参与后续售后质量咨询匹配。`)) return;
        submitReview("publish", "发布，后续质量咨询可匹配");
      });
      cardActionBtns.push(pub);
      btns.append(pub);
    }
    const save = el("button", "btn small", p.status === "published" ? "保存并更新线上话术" : "保存修改");
    save.type = "button";
    save.addEventListener("click", () => submitReview("update", "保存"));
    cardActionBtns.push(save);
    btns.append(save);
    if (p.status === "published") {
      const rb = el("button", "btn warn small", "一键回滚");
      rb.type = "button";
      rb.addEventListener("click", () => {
        if (!window.confirm(`确认回滚经验 ${p.id}？回滚后将撤下该本地经验，不再参与后续咨询匹配。`)) return;
        submitReview("rollback", "回滚下线");
      });
      cardActionBtns.push(rb);
      btns.append(rb);
    }
    if (p.status === "draft" || p.status === "rolled_back") {
      const rej = el("button", "btn danger small", "驳回");
      rej.type = "button";
      rej.addEventListener("click", () => {
        if (!window.confirm(`确认驳回${p.status === "rolled_back" ? "已回滚的" : ""}草案 ${p.id}？驳回后该草案状态将变更为已驳回，不会发布到客服。`)) return;
        submitReview("reject", "驳回");
      });
      cardActionBtns.push(rej);
      btns.append(rej);
    }
    actions.append(info, btns);
    card.append(head, title, evBox);
    if (missingInfoNode) card.append(missingInfoNode);
    card.append(editor, report, holdoutBox, actions);
    return card;
  }));
}

function renderClusters() {
  const tbody = $("#cluster-tbody");
  const rows = overview?.frequent_clusters || [];
  if (!rows.length) {
    const tr = el("tr");
    const td = el("td", "", "暂无售后问题聚类数据（用户在商城咨询质量问题后将自动沉淀）。");
    td.colSpan = 7;
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  tbody.replaceChildren(...rows.map(c => {
    const tr = el("tr");
    const resTd = el("td");
    const resBox = el("div", "rate-cell");
    resBox.append(el("span", "mono", pct(c.resolution_rate)), bar(c.resolution_rate));
    resTd.append(resBox);
    const hoTd = el("td");
    const hoBox = el("div", "rate-cell");
    hoBox.append(el("span", "mono", pct(c.handoff_rate)), bar(c.handoff_rate, true));
    hoTd.append(hoBox);
    const stateTd = el("td");
    stateTd.append(el("span", `dev-tag ${c.blind_spot ? "blind" : "healthy"}`, c.blind_spot ? "盲区/低效" : "正常"));
    tr.append(
      el("td", "", c.category_name),
      el("td", "", c.label),
      el("td", "mono", c.issue_count + " / " + c.user_count),
      resTd,
      hoTd,
      stateTd,
      el("td", "", (c.samples || []).join("；") || "—"),
    );
    return tr;
  }));
}

function renderWeights() {
  const tbody = $("#weight-tbody");
  const rows = overview?.knowledge_stats || [];
  if (!rows.length) {
    const tr = el("tr");
    const td = el("td", "", "暂无方案权重记录，请先点击「运行演化分析」。");
    td.colSpan = 11;
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  tbody.replaceChildren(...rows.map(s => {
    const tr = el("tr");
    const w = Number(s.weight);
    const wCls = w > 1.02 ? "up" : w < 0.98 ? "down" : "";
    const wTd = el("td");
    wTd.append(el("span", `weight-badge ${wCls}`, w.toFixed(3)));
    if (s.manual_override) wTd.append(document.createTextNode(" "), el("span", "dev-tag", "锁定"));
    const opTd = el("td");
    const resetBtn = el("button", "btn small", "重置 1.0");
    resetBtn.type = "button";
    resetBtn.addEventListener("click", async () => {
      if (resetBtn.disabled) return;
      if (!window.confirm(`确认将方案 ${s.knowledge_id} 的排序权重重置为 1.000？这会解除手动锁定并恢复默认排序权重。`)) return;
      resetBtn.disabled = true;
      try {
        const res = await request(`/api/admin/evolution/weights/${encodeURIComponent(s.knowledge_id)}/reset`, {weight: 1.0, lock: false});
        overviewSeq += 1;
        overview = res.overview;
        renderOverview();
        toast(`${s.knowledge_id} 权重已重置为 1.000`);
      } catch (error) {
        toast(error.message || "重置失败");
        if (error.status === 401 || error.status === 403) await connect();
      } finally {
        if (resetBtn.isConnected) resetBtn.disabled = false;
      }
    });
    opTd.append(resetBtn);
    tr.append(
      el("td", "mono", s.knowledge_id),
      el("td", "", categoryNames[s.category] || s.category || "—"),
      el("td", "", s.title),
      el("td", "mono", String(s.advice_count)),
      el("td", "mono", String(s.outcome_count ?? "—")),
      el("td", "mono", String(s.resolved_count)),
      el("td", "mono", String(s.feedback_count)),
      el("td", "mono", String(s.reopen_count)),
      el("td", "mono", String(s.handoff_count)),
      wTd,
      opTd,
    );
    return tr;
  }));
}

function renderDecisions() {
  const tbody = $("#decision-tbody");
  const list = overview?.recent_decisions || [];
  if (!list.length) {
    const tr = el("tr");
    const td = el("td", "", "本进程尚无售后决策记录（包含质量排查与退货规则检索摘要）。");
    td.colSpan = 6;
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  tbody.replaceChildren(...list.map(d => {
    const tr = el("tr");
    const isReturnScope = d.decision_scope === "return_policy";
    const scopeLabel = isReturnScope ? "退货规则" : "质量排查";
    const src = answerSourceLabels[d.answer_source] || {cls: "", label: d.answer_source || "未知"};
    const srcTd = el("td");
    const tagWrap = el("div", "decision-tags");
    tagWrap.append(
      el("span", `dev-tag ${isReturnScope ? "scope-return" : "scope-quality"}`, scopeLabel),
      el("span", `dev-tag ${src.cls}`, src.label),
    );
    srcTd.append(tagWrap);

    const idParts = [];
    if (d.knowledge_id) idParts.push(d.knowledge_id);
    if (d.candidate_experience_id && d.candidate_experience_id !== d.knowledge_id) {
      idParts.push(`候选 ${d.candidate_experience_id}`);
    }
    if (d.target_knowledge_id) idParts.push(`目标 ${d.target_knowledge_id}`);

    const statusParts = [];
    if (d.clarification_reason) {
      const reasonLabel = clarificationReasonLabels[d.clarification_reason] || d.clarification_reason;
      const slotLabel = d.missing_slot ? (missingSlotLabels[d.missing_slot] || d.missing_slot) : "";
      statusParts.push(`${reasonLabel}${slotLabel ? ` (${slotLabel})` : ""}`);
    }
    if (d.skip_reason) statusParts.push(`跳过：${skipReasonLabels[d.skip_reason] || d.skip_reason}`);
    if (d.rerank_order_changed === true) statusParts.push("重排改序");
    else if (d.rerank_order_changed === false) statusParts.push("重排未改序");
    if (d.error_code) statusParts.push(`错误码：${d.error_code}`);

    const t = d.timings || {};
    const bindLabel = d.binding_cached === true ? "绑定(复用)" : "绑定";
    const toolLabel = isReturnScope ? "退货工具" : "质量工具";
    const toolSec = isReturnScope ? (t.return_tool_seconds ?? t.tool_seconds) : t.tool_seconds;
    const timingItems = [
      `${bindLabel} ${formatStageSec(t.binding_seconds)}`,
      `检索 ${formatStageSec(t.retrieval_seconds)}`,
      `选规 ${formatStageSec(t.selection_seconds)}`,
      `RAG合计 ${formatStageSec(t.rag_total_seconds)}`,
      `${toolLabel} ${formatStageSec(toolSec)}`,
      `整轮 ${formatStageSec(t.turn_seconds)}`,
    ];
    const timingTd = el("td");
    const timingWrap = el("div", "timing-badges");
    timingWrap.append(...timingItems.map(item => el("span", "timing-badge", item)));
    timingTd.append(timingWrap);

    tr.append(
      el("td", "mono", formatIsoTime(d.created_at)),
      el("td", "mono", d.request_id || "—"),
      srcTd,
      el("td", "mono", idParts.length ? idParts.join(" · ") : "—"),
      el("td", "", statusParts.length ? statusParts.join("；") : "—"),
      timingTd,
    );
    return tr;
  }));
}

function renderRuns() {
  const tbody = $("#run-tbody");
  const rows = overview?.runs || [];
  if (!rows.length) {
    const tr = el("tr");
    const td = el("td", "", "尚未运行演化分析。");
    td.colSpan = 10;
    tr.append(td);
    tbody.replaceChildren(tr);
    return;
  }
  tbody.replaceChildren(...rows.map(r => {
    const tr = el("tr");
    const counts = r.summary?.refinement;
    const label = counts ? "润色成功 " + counts.succeeded + "/" + counts.attempted : "已启用润色";
    let modeText = r.use_llm
      ? `${label} · 语义归类 ${r.summary?.semantic?.matched || 0}`
      : "离线统计";
    if (r.trigger === "synthetic" && typeof r.summary?.holdout_hits === "number") {
      const total = r.summary.holdout_count;
      modeText += typeof total === "number"
        ? ` · 留出命中 ${r.summary.holdout_hits}/${total}`
        : ` · 留出命中 ${r.summary.holdout_hits}`;
    }
    tr.append(
      el("td", "mono", r.id),
      el("td", "mono", formatTime(r.created_at)),
      el("td", "", runTriggerLabels[r.trigger] || r.trigger || "—"),
      el("td", "", modeText),
      el("td", "mono", String(r.min_frequency)),
      el("td", "mono", String(r.scanned_issues)),
      el("td", "mono", String(r.scanned_events)),
      el("td", "mono", String(r.weights_updated)),
      el("td", "mono", String(r.proposals_created)),
      el("td", "mono", String(r.proposals_updated)),
    );
    return tr;
  }));
}

// ---------- 事件绑定 ----------
$("#admin-login-form").addEventListener("submit", async event => {
  event.preventDefault();
  const btn = $("#admin-login-btn");
  btn.disabled = true;
  btn.textContent = "登录中…";
  $("#admin-login-error").textContent = "";
  try {
    await request("/api/admin/login", {
      username: $("#admin-username").value.trim(),
      password: $("#admin-password").value,
    });
    $("#admin-password").value = "";
    await connect();
  } catch (error) {
    $("#admin-login-error").textContent = error.message;
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    btn.disabled = false;
    btn.textContent = "进入经验演化调试台";
  }
});

async function doLogout() {
  const btn = $("#admin-logout");
  if (btn && btn.disabled) return;
  if (btn) btn.disabled = true;
  try {
    await request("/api/admin/logout", {});
    overviewSeq += 1;
    overview = null;
    await connect();
    toast("已退出登录");
  } catch (error) {
    toast(error.message || "退出失败");
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    if (btn) btn.disabled = false;
  }
}

$("#admin-logout").addEventListener("click", doLogout);
$("#evo-refresh").addEventListener("click", refreshOverview);

$("#evo-rehearse").addEventListener("click", async event => {
  const btn = event.currentTarget;
  if (btn.disabled) return;
  btn.disabled = true;
  btn.textContent = "正在回放…";
  try {
    const res = await request("/api/admin/evolution/rehearse", {});
    overviewSeq += 1;
    overview = res.overview;
    renderOverview();
    $("#rehearsal").open = true;
    toast("回放完成，新增 " + res.run.proposals_created + " 条，刷新 " + res.run.proposals_updated + " 条，未自动发布");
  } catch (error) {
    toast(error.message || "合成测试失败");
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    btn.disabled = false;
    btn.textContent = "运行 160 条合成测试";
  }
});

$("#evo-run").addEventListener("click", async () => {
  const btn = $("#evo-run");
  if (btn.disabled) return;
  btn.disabled = true;
  btn.textContent = "分析中…";
  try {
    const minFreqInput = $("#evo-min-freq");
    const rawMinFreq = minFreqInput.value.trim();
    const parsedMinFreq = rawMinFreq === "" ? NaN : Math.trunc(Number(rawMinFreq));
    const minFreq = Number.isFinite(parsedMinFreq) ? Math.max(1, Math.min(100, parsedMinFreq)) : 2;
    minFreqInput.value = String(minFreq);
    const useLlm = $("#evo-use-llm").checked;
    const res = await request("/api/admin/evolution/run", {min_frequency: minFreq, use_llm: useLlm});
    overviewSeq += 1;
    overview = res.overview;
    renderOverview();
    const r = res.run;
    toast(`分析完成：调优权重 ${r.weights_updated} 项，新增草案 ${r.proposals_created} 条${res.llm_fallback ? "（未完成的模型步骤已使用离线结果）" : ""}`);
  } catch (error) {
    toast(error.message || "演化分析失败");
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    btn.disabled = false;
    btn.textContent = "运行演化分析";
  }
});

$("#evo-export").addEventListener("click", async event => {
  const btn = event.currentTarget;
  if (btn.disabled) return;
  btn.disabled = true;
  try {
    const res = await request("/api/admin/evolution/export-ragflow", {});
    const preview = res.preview || "";
    const truncatedHint = preview.length >= 4000 ? "（仅预览前 4000 字，完整内容见导出文件）" : "";
    $("#export-meta").textContent = `已导出 ${res.count} 条已发布经验 → ${res.markdown_path}${truncatedHint}`;
    $("#export-preview").textContent = preview;
    setExportModalOpen(true);
  } catch (error) {
    toast(error.message || "导出失败");
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    btn.disabled = false;
  }
});

$("#export-copy").addEventListener("click", async () => {
  const previewEl = $("#export-preview");
  const text = previewEl?.textContent || previewEl?.value || "";
  if (!text) {
    toast("暂无可复制的预览内容");
    return;
  }
  try {
    if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
    await navigator.clipboard.writeText(text);
    toast("已复制预览内容");
  } catch {
    toast("复制失败，请手动选中预览内容复制");
  }
});

["#export-close", "#export-backdrop"].forEach(id => {
  $(id).addEventListener("click", () => { setExportModalOpen(false); });
});

$("#sandbox-form").addEventListener("submit", async event => {
  event.preventDefault();
  const issueInput = $("#sim-issue");
  const issue = issueInput.value.trim();
  const box = $("#sandbox-result");
  if (!issue) {
    issueInput.focus();
    const msg = "请输入要测试的用户口语提问或症状（不能为空或纯空格）。";
    box.replaceChildren(el("div", "empty", msg));
    toast(msg);
    return;
  }
  const btn = $("#sim-submit");
  if (btn.disabled) return;
  btn.disabled = true;
  btn.textContent = "测试中…";
  try {
    const res = await request("/api/admin/evolution/simulate", {
      category: $("#sim-category").value,
      issue,
      environment: $("#sim-env").value.trim(),
    });
    const skipHint = res.skip_reason
      ? `未套用已发布经验：${skipReasonLabels[res.skip_reason] || res.skip_reason}${res.skipped_target_knowledge_id ? `（目标 ${res.skipped_target_knowledge_id}）` : ""}`
      : "";
    if (!res.matched) {
      const nodes = [el("div", "empty", "本地知识和已发布经验均未命中。远程检索结果可能不同。")];
      if (skipHint) nodes.push(el("p", "sandbox-hint", skipHint));
      box.replaceChildren(...nodes);
      return;
    }
    const r = res.result;
    const card = el("div", "sim-card");
    const head = el("div", "sim-head");
    const srcLabel = r.selection_source === "evolved_target_optimization"
      ? `原文优化经验（目标 ${r.target_knowledge_id || "未知"}）`
      : r.selection_source === "evolved_new_solution" || r.data_origin === "evolved_experience"
        ? "已发布独立经验"
        : `本地静态知识 (${r.data_origin})`;
    head.append(
      el("span", "mono", r.id),
      el("span", `dev-tag ${r.data_origin === "evolved_experience" ? "published" : ""}`, srcLabel),
      el("span", "dev-tag", `handling: ${r.handling}`),
      el("span", "weight-badge", `weight ${Number(r.weight).toFixed(3)}`),
    );
    card.append(head);
    if (skipHint) card.append(el("p", "sandbox-hint", skipHint));
    card.append(
      el("h3", "proposal-title", r.question),
      el("div", "sim-label", "适用条件"),
      el("div", "sim-block", r.applicability),
      el("div", "sim-label", "标准排查方案（知识依据）"),
      el("div", "sim-block", r.answer),
    );
    if (r.customer_reply) {
      card.append(el("div", "sim-label", "客服回复话术"), el("div", "sim-block", r.customer_reply));
    }
    if (r.missing_information && r.missing_information.length) {
      card.append(el("div", "sim-label", "待补充信息"), el("div", "sim-block", r.missing_information.join("\n")));
    }
    box.replaceChildren(card);
  } catch (error) {
    const msg = error.message || "沙盒测试失败";
    box.replaceChildren(el("div", "empty", msg));
    toast(msg);
    if (error.status === 401 || error.status === 403) await connect();
  } finally {
    btn.disabled = false;
    btn.textContent = "立即测试命中";
  }
});

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    document.querySelectorAll(".tab").forEach(t => {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    ["proposals", "clusters", "weights", "sandbox", "decisions", "runs"].forEach(name => {
      $(`#panel-${name}`).hidden = name !== target;
    });
  });
});

document.querySelectorAll("#proposal-filters .pfilter").forEach(btn => {
  btn.addEventListener("click", () => {
    proposalFilter = btn.dataset.status;
    document.querySelectorAll("#proposal-filters .pfilter").forEach(b => b.classList.toggle("active", b === btn));
    renderProposals();
  });
});

document.addEventListener("keydown", event => {
  if (event.key === "Escape") setExportModalOpen(false);
});

connect();
