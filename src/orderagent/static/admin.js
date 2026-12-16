"use strict";

/*
 * OrderAgent · 独立经验演化调试台前端（/admin）。
 * 与购物商城前端完全分离；仅允许 role === "admin" 访问，
 * 所有服务端返回文本只经 textContent / value 渲染，禁止 HTML 注入。
 */

const $ = selector => document.querySelector(selector);
const categoryNames = {headphones: "耳机", mice: "鼠标", keyboards: "键盘"};
const statusLabels = {draft: "待审核", published: "已发布", rejected: "已驳回", rolled_back: "已回滚"};
const kindLabels = {new_solution: "高频盲区新增", optimize_existing: "已有方案优化"};
const holdoutStates = {
  gained: {cls: "gained", label: "新增命中", change: "未命中 → 命中"},
  lost: {cls: "lost", label: "失去命中", change: "命中 → 未命中"},
  kept: {cls: "kept", label: "持续命中", change: "命中 → 命中"},
  missed: {cls: "missed", label: "仍未命中", change: "未命中 → 未命中"},
};

let csrf = "";
let overview = null;
let proposalFilter = "";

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

async function request(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    credentials: "same-origin",
    headers: {"Content-Type": "application/json", "X-CSRF-Token": csrf},
    ...(body === undefined ? {} : {body: JSON.stringify(body)}),
  });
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

async function connect() {
  try {
    const session = await request("/api/admin/session");
    csrf = session.csrf_token;
    const isAdmin = Boolean(session.authenticated && session.role === "admin");
    $("#console").hidden = !isAdmin;
    $("#auth-screen").hidden = isAdmin;
    if (!isAdmin) {
      overview = null;
      $("#admin-password").focus();
      return;
    }
    $("#admin-user-pill").textContent = session.username;
    await refreshOverview();
  } catch (error) {
    $("#admin-login-error").textContent = error.message || "无法连接本地服务";
  }
}

async function refreshOverview() {
  try {
    overview = await request("/api/admin/evolution/overview");
    renderOverview();
  } catch (error) {
    if (error.status === 401 || error.status === 403) await connect();
    else toast(error.message || "加载演化数据失败");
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
    const s = simulation.summary;
    $("#rehearsal-summary").textContent = "最近合成测试 · " + simulation.scanned_issues +
      " 条生成样本 · 留出问法命中 " + s.holdout_hits + "/" + s.holdout_count +
      " · " + s.passed + " 条通过对比 · 展开查看各组结果";
    $("#rehearsal-results").replaceChildren(...s.groups.map(g => el("span", "",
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
  $("#tab-count-runs").textContent = overview.runs.length;
  renderProposals();
  renderClusters();
  renderWeights();
  renderRuns();
}

function renderProposals() {
  const container = $("#proposal-list");
  const list = (overview?.proposals || []).filter(p => !proposalFilter || p.status === proposalFilter);
  if (!list.length) {
    container.replaceChildren(el("div", "empty", "当前筛选条件下暂无经验草案。可点击上方「运行演化分析」扫描高频售后问题。"));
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
        " · 检索覆盖 " + c.before_hits + " → " + c.after_hits + "（共 " + c.positive_count + " 条）" +
        " · 新方案命中 " + c.candidate_hits + "/" + c.positive_count +
        (c.holdout_count ? " · 留出命中 " + c.holdout_hits + "/" + c.holdout_count : "") +
        " · 对照 " + c.control_count + " · 回退 " + c.regressions +
        (reasons.length ? " · " + reasons.join("；") : "");
    }
    if (p.comparison?.positive_count) showComparison(p.comparison, "上次发布对比");
    editor.addEventListener("input", () => { invalidatePreview("内容已调整，请重新对比。"); });
    const submitReview = async (action, label) => {
      const ticket = ++previewTicket;
      if (action === "preview") {
        clearHoldoutPreview();
        report.textContent = "正在对比当前编辑…";
      }
      try {
        const edits = action === "rollback" || action === "reject" ? {} : readEdits();
        const res = await request(`/api/admin/evolution/proposals/${encodeURIComponent(p.id)}/review`, {action, ...edits});
        if (action === "preview") {
          if (ticket !== previewTicket || !card.isConnected) return;
          if (JSON.stringify(edits) !== JSON.stringify(readEdits())) {
            invalidatePreview("内容已调整，请重新对比。");
            return;
          }
          if (res.proposal?.comparison) showComparison(res.proposal.comparison, "当前编辑对比");
          else report.textContent = "";
          renderHoldoutPreview(holdoutBox, res.holdout_preview);
          return;
        }
        overview = res.overview;
        renderOverview();
        toast(`${p.id} 已${label}`);
      } catch (error) {
        if (action === "preview") {
          if (ticket !== previewTicket || !card.isConnected) return;
          clearHoldoutPreview();
          report.textContent = "对比失败，请检查内容或稍后重试。";
        }
        toast(error.message || "操作失败");
      }
    };

    const actions = el("div", "proposal-actions");
    const info = el("span", "mono", (p.metrics.synthetic ? "模拟用户 " : "独立用户 ") + (p.metrics.user_count || 0) + " 人 · " +
      (p.metrics.expires_at ? "最早证据到期 " + formatTime(p.metrics.expires_at) : "样本不足或待重新分析"));
    const btns = el("div", "proposal-btns");
    const suggestion = overview.rehearsal?.summary.groups.find(g => g.proposal_id === p.id)?.suggestion;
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
    btns.append(preview);
    if (p.status !== "published") {
      const pub = el("button", "btn success small", p.metrics.synthetic ? "审核并发布到客服" : "批准发布");
      pub.type = "button";
      pub.addEventListener("click", () => submitReview("publish", "发布，后续质量咨询可匹配"));
      btns.append(pub);
    }
    const save = el("button", "btn small", p.status === "published" ? "保存并更新线上话术" : "保存修改");
    save.type = "button";
    save.addEventListener("click", () => submitReview("update", "保存"));
    btns.append(save);
    if (p.status === "published") {
      const rb = el("button", "btn warn small", "一键回滚");
      rb.type = "button";
      rb.addEventListener("click", () => submitReview("rollback", "回滚下线"));
      btns.append(rb);
    }
    if (p.status === "draft") {
      const rej = el("button", "btn danger small", "驳回");
      rej.type = "button";
      rej.addEventListener("click", () => submitReview("reject", "驳回"));
      btns.append(rej);
    }
    actions.append(info, btns);
    card.append(head, title, evBox, editor, report, holdoutBox, actions);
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
      try {
        const res = await request(`/api/admin/evolution/weights/${encodeURIComponent(s.knowledge_id)}/reset`, {weight: 1.0, lock: false});
        overview = res.overview;
        renderOverview();
        toast(`${s.knowledge_id} 权重已重置为 1.000`);
      } catch (error) { toast(error.message || "重置失败"); }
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
    tr.append(
      el("td", "mono", r.id),
      el("td", "mono", formatTime(r.created_at)),
      el("td", "", r.trigger === "synthetic" ? "合成测试" : r.trigger),
      el("td", "", r.use_llm ? label + " · 语义归类 " + (r.summary.semantic?.matched || 0) : "离线统计"),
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
  try {
    await request("/api/admin/logout", {});
    overview = null;
    await connect();
    toast("已退出登录");
  } catch (error) { toast(error.message || "退出失败"); }
}

$("#admin-logout").addEventListener("click", doLogout);
$("#evo-refresh").addEventListener("click", refreshOverview);

$("#evo-rehearse").addEventListener("click", async event => {
  const btn = event.currentTarget;
  btn.disabled = true;
  btn.textContent = "正在回放…";
  try {
    const res = await request("/api/admin/evolution/rehearse", {});
    overview = res.overview;
    renderOverview();
    $("#rehearsal").open = true;
    toast("回放完成，新增 " + res.run.proposals_created + " 条，刷新 " + res.run.proposals_updated + " 条，未自动发布");
  } catch (error) {
    toast(error.message || "合成测试失败");
  } finally {
    btn.disabled = false;
    btn.textContent = "运行 160 条合成测试";
  }
});

$("#evo-run").addEventListener("click", async () => {
  const btn = $("#evo-run");
  btn.disabled = true;
  btn.textContent = "分析中…";
  try {
    const minFreq = Math.max(1, Math.min(100, Number($("#evo-min-freq").value) || 2));
    const useLlm = $("#evo-use-llm").checked;
    const res = await request("/api/admin/evolution/run", {min_frequency: minFreq, use_llm: useLlm});
    overview = res.overview;
    renderOverview();
    const r = res.run;
    toast(`分析完成：调优权重 ${r.weights_updated} 项，新增草案 ${r.proposals_created} 条${res.llm_fallback ? "（未完成的模型步骤已使用离线结果）" : ""}`);
  } catch (error) {
    toast(error.message || "演化分析失败");
  } finally {
    btn.disabled = false;
    btn.textContent = "运行演化分析";
  }
});

$("#evo-export").addEventListener("click", async () => {
  try {
    const res = await request("/api/admin/evolution/export-ragflow", {});
    $("#export-meta").textContent = `已导出 ${res.count} 条已发布经验 → ${res.markdown_path}`;
    $("#export-preview").textContent = res.preview;
    $("#export-modal").hidden = false;
  } catch (error) { toast(error.message || "导出失败"); }
});

["#export-close", "#export-backdrop"].forEach(id => {
  $(id).addEventListener("click", () => { $("#export-modal").hidden = true; });
});

$("#sandbox-form").addEventListener("submit", async event => {
  event.preventDefault();
  const btn = $("#sim-submit");
  btn.disabled = true;
  btn.textContent = "测试中…";
  try {
    const res = await request("/api/admin/evolution/simulate", {
      category: $("#sim-category").value,
      issue: $("#sim-issue").value.trim(),
      environment: $("#sim-env").value.trim(),
    });
    const box = $("#sandbox-result");
    if (!res.matched) {
      box.replaceChildren(el("div", "empty", "本地知识和已发布经验均未命中。远程检索结果可能不同。"));
      return;
    }
    const r = res.result;
    const card = el("div", "sim-card");
    const head = el("div", "sim-head");
    head.append(
      el("span", "mono", r.id),
      el("span", `dev-tag ${r.data_origin === "evolved_experience" ? "published" : ""}`, r.data_origin === "evolved_experience" ? "已发布进化经验" : `静态知识 (${r.data_origin})`),
      el("span", "dev-tag", `handling: ${r.handling}`),
      el("span", "weight-badge", `weight ${Number(r.weight).toFixed(3)}`),
    );
    card.append(
      head,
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
    toast(error.message || "沙盒测试失败");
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
    ["proposals", "clusters", "weights", "sandbox", "runs"].forEach(name => {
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
  if (event.key === "Escape") $("#export-modal").hidden = true;
});

connect();
