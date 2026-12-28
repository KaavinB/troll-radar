"use strict";

(() => {
  const POLL_MS = 15000;
  const SEARCH_DELAY_MS = 300;
  const LIMIT = 50;
  const SORTS = ["views_at_risk", "risk", "recent"];

  const state = {
    sort: "views_at_risk",
    flagged: true,
    q: "",
    paused: false,
    openRev: null,
    items: [],
    cutoff: 0.381,
    lastPredictionAt: null,
    timer: null,
    queueSeq: 0,
    errors: { queue: null, scoreboard: null },
  };

  const $ = (id) => document.getElementById(id);
  const ui = {
    freshness: $("freshness"),
    pause: $("pause"),
    refresh: $("refresh"),
    error: $("error"),
    controls: $("controls"),
    search: $("search"),
    sort: $("sort"),
    count: $("result-count"),
    ledger: $("ledger"),
    body: $("ledger-body"),
    empty: $("empty"),
    rowTemplate: $("row-template"),
    liveCounts: $("live-counts"),
    liveMetrics: $("live-metrics"),
    backtest: $("backtest"),
  };

  const numberFormat = new Intl.NumberFormat("en-US");
  const timeFormat = new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "UTC",
  });

  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "className") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

  function percent(value, digits = 0) {
    return isNumber(value) ? `${(value * 100).toFixed(digits)}%` : "–";
  }

  function decimal(value, digits = 3) {
    return isNumber(value) ? value.toFixed(digits) : "–";
  }

  function count(value) {
    return isNumber(value) ? numberFormat.format(Math.round(value)) : "–";
  }

  function duration(seconds) {
    if (!isNumber(seconds)) return "–";
    if (seconds < 60) return `${Math.round(seconds)} s`;
    if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
    const hours = seconds / 3600;
    return `${hours < 10 ? hours.toFixed(1) : Math.round(hours)} h`;
  }

  function lag(ms) {
    if (!isNumber(ms)) return "–";
    return ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : duration(ms / 1000);
  }

  function utc(epochSeconds) {
    return isNumber(epochSeconds) ? `${timeFormat.format(new Date(epochSeconds * 1000))} UTC` : "–";
  }

  function riskLevel(risk) {
    if (!isNumber(risk)) return "";
    if (risk >= state.cutoff) return "high";
    if (risk >= state.cutoff / 2) return "moderate";
    return "";
  }

  const STATUS = {
    pending: { text: "Awaiting 48h", className: "badge-pending" },
    stood_48h: { text: "Stood 48h", className: "badge-stood" },
    undone: { text: "Undone", className: "badge-undone" },
    undone_cluebot: { text: "Undone by ClueBot NG", className: "badge-undone" },
    undo_reversed: { text: "Undo reversed", className: "badge-reversed" },
  };

  function outcomeSentence(item) {
    const up = duration(item.seconds_up);
    switch (item.status) {
      case "stood_48h":
        return "Not undone within 48 hours.";
      case "undone":
        return `Undone by another editor after ${up}.`;
      case "undone_cluebot":
        return `Undone by ClueBot NG after ${up}.`;
      case "undo_reversed":
        return `Undone after ${up}, then an experienced editor put it back.`;
      default:
        return `Awaiting the 48-hour check, due ${utc(item.edit_at + 48 * 3600)}.`;
    }
  }

  async function fetchJSON(url) {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }

  function showErrors() {
    const failed = Object.entries(state.errors).filter(([, error]) => error);
    if (!failed.length) {
      ui.error.hidden = true;
      ui.error.textContent = "";
      return;
    }
    const parts = failed.map(([what, error]) => `${what} (${error.message})`).join(" and ");
    const retry = state.paused ? "Updates are paused." : `Retrying every ${POLL_MS / 1000} s.`;
    ui.error.textContent = `Could not load the ${parts}. Showing the last data received. ${retry}`;
    ui.error.hidden = false;
  }

  function renderFreshness() {
    let text;
    if (!isNumber(state.lastPredictionAt)) {
      text = "No edits scored yet";
    } else {
      const age = Math.max(Date.now() / 1000 - state.lastPredictionAt, 0);
      text = `Newest score ${duration(age)} ago`;
    }
    ui.freshness.textContent = state.paused ? `${text} · updates paused` : text;
  }

  function queueUrl() {
    const params = new URLSearchParams({
      sort: state.sort,
      flagged: String(state.flagged),
      limit: String(LIMIT),
    });
    if (state.q) params.set("q", state.q);
    return `/api/queue?${params}`;
  }

  function syncAddress() {
    const params = new URLSearchParams();
    if (state.sort !== "views_at_risk") params.set("sort", state.sort);
    if (!state.flagged) params.set("flagged", "false");
    if (state.q) params.set("q", state.q);
    const query = params.toString();
    history.replaceState(null, "", query ? `?${query}` : location.pathname);
  }

  function readAddress() {
    const params = new URLSearchParams(location.search);
    if (SORTS.includes(params.get("sort"))) state.sort = params.get("sort");
    state.flagged = params.get("flagged") !== "false";
    state.q = (params.get("q") || "").trim().slice(0, 200);
    ui.sort.value = state.sort;
    ui.search.value = state.q;
    $(state.flagged ? "flagged-only" : "flagged-all").checked = true;
  }

  async function loadQueue() {
    const seq = ++state.queueSeq;
    try {
      const data = await fetchJSON(queueUrl());
      if (seq !== state.queueSeq) return;
      state.items = data.items;
      state.errors.queue = null;
      renderQueue();
    } catch (error) {
      if (seq !== state.queueSeq) return;
      state.errors.queue = error;
    }
    showErrors();
  }

  function emptyMessage() {
    if (state.q) {
      return [
        `No scored edit matches “${state.q}”.`,
        state.flagged
          ? "Search matches part of an article title, or an exact revision id. Try All scored to include edits below the flag cut-off."
          : "Search matches part of an article title, or an exact revision id.",
      ];
    }
    if (state.flagged) {
      return [
        "No flagged edits yet.",
        `Edits at or above ${percent(state.cutoff, 1)} undo risk appear here within seconds of being saved.`,
      ];
    }
    return ["No edits have been scored yet.", "New-user edits appear here within seconds of being saved."];
  }

  function renderQueue() {
    const focusedRev = document.activeElement?.closest?.(".row")?.dataset.rev ?? null;
    ui.body.replaceChildren();

    for (const item of state.items) {
      const row = ui.rowTemplate.content.firstElementChild.cloneNode(true);
      row.dataset.rev = String(item.rev_id);
      const toggle = row.querySelector(".row-toggle");
      toggle.setAttribute("aria-controls", `detail-${item.rev_id}`);
      row.querySelector(".title").textContent = item.display_title;
      const diff = row.querySelector(".diff-link");
      diff.href = item.diff_url;
      diff.querySelector(".diff-text").textContent = `Diff ${item.rev_id}`;

      const risk = row.querySelector(".risk");
      risk.textContent = percent(item.risk);
      const level = riskLevel(item.risk);
      if (level) risk.classList.add(level);

      const views = row.querySelector(".cell-views");
      views.textContent = isNumber(item.daily_views) ? count(item.daily_views) : "–";
      if (!isNumber(item.daily_views)) views.title = "No pageview data for this article";

      row.querySelector(".cell-reason").textContent = item.reason;
      const status = STATUS[item.status] || STATUS.pending;
      const badge = row.querySelector(".badge");
      badge.textContent = status.text;
      badge.classList.add(status.className);
      row.querySelector(".cell-lag").textContent = lag(item.latency_ms);
      ui.body.append(row);
    }

    const shown = state.items.length;
    ui.ledger.hidden = shown === 0;
    ui.empty.hidden = shown !== 0;
    if (shown === 0) {
      const [title, hint] = emptyMessage();
      ui.empty.replaceChildren(el("strong", { text: title }), hint);
      ui.count.textContent = "";
    } else {
      const capped = shown >= LIMIT ? ` (the first ${LIMIT})` : "";
      ui.count.textContent = `${count(shown)} ${shown === 1 ? "edit" : "edits"} shown${capped}.`;
    }

    if (state.openRev !== null && state.items.some((item) => item.rev_id === state.openRev)) {
      openDetail(state.openRev, { refetch: false });
    } else {
      state.openRev = null;
    }
    if (focusedRev !== null) {
      ui.body.querySelector(`.row[data-rev="${focusedRev}"] .row-toggle`)?.focus();
    }
  }

  function factorList(factors) {
    const top = (factors || []).filter((factor) => isNumber(factor.share)).slice(0, 3);
    if (!top.length) return el("p", { className: "detail-caption", text: "No factor breakdown was stored." });
    const largest = Math.max(...top.map((factor) => Math.abs(factor.share)));
    const list = el("div", { className: "factors" });
    for (const factor of top) {
      const width = largest > 0 ? (Math.abs(factor.share) / largest) * 50 : 0;
      const direction = factor.share >= 0 ? "up" : "down";
      const sign = factor.share >= 0 ? "+" : "−";
      list.append(
        el(
          "div",
          { className: "factor" },
          el("span", { text: factor.label }),
          el(
            "span",
            { className: "factor-track", "aria-hidden": "true" },
            el("span", { className: `factor-bar ${direction}`, style: `width:${width}%` }),
          ),
          el("span", {
            className: "factor-value",
            text: `${sign}${Math.abs(factor.share).toFixed(2)}`,
            "aria-label": `${factor.share >= 0 ? "raised" : "lowered"} the score by ${Math.abs(factor.share).toFixed(2)}`,
          }),
        ),
      );
    }
    return list;
  }

  function compareRow(label, value, fraction, valueText, rival = false) {
    const width = isNumber(fraction) ? Math.min(Math.max(fraction, 0), 1) * 100 : 0;
    return el(
      "div",
      { className: "compare-row" },
      el("span", { className: "compare-label", text: label }),
      el(
        "span",
        { className: "bar-track", "aria-hidden": "true" },
        el("span", { className: rival ? "bar rival" : "bar", style: `width:${width}%` }),
      ),
      el("span", { className: "bar-value", text: valueText ?? decimal(value) }),
    );
  }

  function detailFacts(item) {
    const rows = [
      ["Saved", utc(item.edit_at)],
      ["Scored after", lag(item.latency_ms)],
      ["Daily views", isNumber(item.daily_views) ? count(item.daily_views) : "No pageview data"],
      ["Views at risk", isNumber(item.expected_views_at_risk) ? count(item.expected_views_at_risk) : "–"],
      ["Outcome", outcomeSentence(item)],
      ["Model", item.model_version],
    ];
    const list = el("dl", { className: "detail-facts" });
    for (const [term, value] of rows) list.append(el("dt", { text: term }), el("dd", { text: value }));
    return list;
  }

  function buildDetail(item) {
    const rival = isNumber(item.rival_risk)
      ? compareRow("Wikipedia's AI", item.rival_risk, item.rival_risk, percent(item.rival_risk), true)
      : el("p", {
          className: "detail-caption",
          text: "Wikipedia's AI has not scored this edit. It is asked about a sample of edits.",
        });
    return el(
      "div",
      {
        className: "detail",
        id: `detail-${item.rev_id}`,
        role: "region",
        "aria-label": `Details for ${item.display_title}`,
      },
      el("p", { className: "detail-reason", text: item.reason }),
      el(
        "div",
        {},
        el("h4", { text: "What moved the score most" }),
        factorList(item.top_factors),
        el("p", {
          className: "detail-caption",
          text: "TreeSHAP shares in log-odds. Red bars raised the undo risk; green bars lowered it.",
        }),
      ),
      el(
        "div",
        {},
        el("h4", { text: "Undo risk, side by side" }),
        el("div", { className: "compare" }, compareRow("This model", item.risk, item.risk, percent(item.risk)), rival),
        detailFacts(item),
        el(
          "p",
          { className: "detail-caption" },
          el("a", { href: item.article_url, target: "_blank", rel: "noopener noreferrer" }, "Open article", el("span", { "aria-hidden": "true", text: " ↗" })),
        ),
      ),
    );
  }

  function closeDetail({ restoreFocus = false } = {}) {
    if (state.openRev === null) return;
    const rev = state.openRev;
    state.openRev = null;
    ui.body.querySelector(".detail-row")?.remove();
    const row = ui.body.querySelector(`.row[data-rev="${rev}"]`);
    if (!row) return;
    row.classList.remove("is-open");
    const toggle = row.querySelector(".row-toggle");
    toggle.setAttribute("aria-expanded", "false");
    if (restoreFocus) toggle.focus();
  }

  async function openDetail(rev, { refetch = true } = {}) {
    if (state.openRev !== null && state.openRev !== rev) closeDetail();
    const row = ui.body.querySelector(`.row[data-rev="${rev}"]`);
    const item = state.items.find((candidate) => candidate.rev_id === rev);
    if (!row || !item) return;
    state.openRev = rev;
    ui.body.querySelector(".detail-row")?.remove();
    row.classList.add("is-open");
    row.querySelector(".row-toggle").setAttribute("aria-expanded", "true");
    const cell = el("td", { colspan: 6 }, buildDetail(item));
    const detailRow = el("tr", { className: "detail-row" }, cell);
    row.after(detailRow);
    if (!refetch) return;
    try {
      const fresh = await fetchJSON(`/api/edits/${rev}`);
      if (state.openRev !== rev || !detailRow.isConnected) return;
      Object.assign(item, fresh);
      cell.replaceChildren(buildDetail(item));
    } catch (error) {
      if (state.openRev !== rev || !detailRow.isConnected) return;
      cell.querySelector(".detail")?.append(
        el("p", { className: "detail-caption", text: `Could not load the latest outcome (${error.message}).` }),
      );
    }
  }

  function toggleDetail(rev) {
    if (state.openRev === rev) closeDetail({ restoreFocus: true });
    else openDetail(rev);
  }

  function renderCounts(live) {
    const items = [
      ["Scored edits", live.predictions],
      ["Flagged", live.flagged],
      ["Awaiting 48h check", live.awaiting_48h],
      ["Graded", live.settled],
    ];
    ui.liveCounts.replaceChildren(
      ...items.map(([term, value]) => el("div", {}, el("dt", { text: term }), el("dd", { text: count(value) }))),
    );
  }

  function metricTable(rows) {
    const body = el("tbody");
    for (const [label, value] of rows) {
      body.append(el("tr", {}, el("th", { scope: "row", text: label }), el("td", { text: value })));
    }
    return el("table", { className: "metric-table" }, body);
  }

  function renderLive(live) {
    renderCounts(live);
    const parts = [];
    const speed = [];
    if (isNumber(live.median_latency_ms)) speed.push(`Median time from save to score: ${lag(live.median_latency_ms)}.`);
    speed.push(`Wikipedia's AI has scored ${count(live.rival_scored)} of these edits.`);
    parts.push(el("p", { className: "panel-kicker", text: speed.join(" ") }));

    if (live.pr_auc === null) {
      const text =
        live.settled === 0
          ? "No edit has reached its 48-hour check yet. Accuracy appears here once graded edits include both undone and stood edits."
          : `${count(live.settled)} ${live.settled === 1 ? "edit has" : "edits have"} been graded so far, all ${live.junk > 0 ? "undone" : "stood"}. Accuracy needs both kinds.`;
      parts.push(el("p", { className: "waiting", text }));
    } else {
      parts.push(
        metricTable([
          ["Ranking score (PR-AUC)", decimal(live.pr_auc)],
          [`Flags that were right, at ${percent(live.flag_cutoff, 1)} cut-off`, percent(live.precision_at_cutoff, 1)],
          ["Undone edits caught", percent(live.recall_at_cutoff, 1)],
          ["False alarms", count(live.false_alarms_at_cutoff)],
          [
            "Typical minutes a flagged edit stayed up before undo",
            isNumber(live.median_minutes_saved) ? live.median_minutes_saved.toFixed(1) : "–",
          ],
          ["Undone by ClueBot NG", count(live.cluebot_junk)],
        ]),
      );
    }

    if (live.rival_pr_auc !== null) {
      parts.push(
        el(
          "div",
          { className: "comparison" },
          el("h4", { text: `Against Wikipedia's AI on ${count(live.paired_with_rival)} graded edits both scored` }),
          compareRow("This model", live.ours_paired_pr_auc, live.ours_paired_pr_auc),
          compareRow("Wikipedia's AI", live.rival_pr_auc, live.rival_pr_auc, null, true),
          el("p", {
            className: "note",
            text: `At half the undone edits caught: ${count(live.false_alarms_at_50_recall_ours)} false alarms vs ${count(live.false_alarms_at_50_recall_rival)}.`,
          }),
        ),
      );
    } else if (live.pr_auc !== null) {
      parts.push(
        el("p", {
          className: "panel-kicker",
          text: `The comparison with Wikipedia's AI appears once its ${count(live.paired_with_rival)} graded edits include both outcomes.`,
        }),
      );
    }
    ui.liveMetrics.replaceChildren(...parts);
  }

  function comparison(title, pair, scale, format, note) {
    if (!pair || !isNumber(pair.ours) || !isNumber(pair.rival)) return null;
    return el(
      "div",
      { className: "comparison" },
      el("h4", { text: title }),
      compareRow("This model", pair.ours, pair.ours / scale, format(pair.ours)),
      compareRow("Wikipedia's AI", pair.rival, pair.rival / scale, format(pair.rival), true),
      note ? el("p", { className: "note", text: note }) : null,
    );
  }

  function renderBacktest(board) {
    if (!board || !board.pr_auc) {
      ui.backtest.replaceChildren(
        el("p", { className: "waiting", text: "The backtest results are not available on this server." }),
      );
      return;
    }
    const parts = [];
    const weeks = (board.weeks || []).filter(Boolean);
    const ahead = weeks.filter((week) => week.ours > week.rival).length;
    const prNotes = [];
    if (isNumber(board.edits_compared)) prNotes.push(`${count(board.edits_compared)} random October edits.`);
    if (isNumber(board.junk_share)) prNotes.push(`Random guessing scores about ${decimal(board.junk_share, 2)}.`);
    if (board.lead_interval) {
      prNotes.push(`Lead ${decimal(board.lead)}, 95% interval ${decimal(board.lead_interval[0])} to ${decimal(board.lead_interval[1])}.`);
    }
    if (weeks.length) prNotes.push(`Ahead in ${ahead} of ${weeks.length} test weeks.`);

    parts.push(
      comparison("Ranking score (PR-AUC, 0 to 1)", board.pr_auc, 1, (v) => decimal(v), prNotes.join(" ")),
      comparison("Flags that were right, catching half the undone edits", board.precision_at_50_recall, 1, (v) => percent(v, 1)),
    );
    const alarms = board.false_alarms_at_50_recall;
    if (alarms) {
      parts.push(
        comparison("False alarms, catching half the undone edits", alarms, Math.max(alarms.ours, alarms.rival), count, "Fewer is better."),
      );
    }
    if (isNumber(board.label_agreement)) {
      const checked = isNumber(board.label_edits_checked) ? ` on ${count(board.label_edits_checked)} random edits` : "";
      parts.push(
        el(
          "div",
          { className: "comparison" },
          el("h4", { text: "Live labels agree with the edit history" }),
          compareRow("Agreement", board.label_agreement, board.label_agreement, percent(board.label_agreement, 1)),
          el("p", {
            className: "note",
            text: `How often the live stream's "undone within 48h" label matched the one rebuilt from page history${checked}.`,
          }),
        ),
      );
    }
    parts.push(
      el(
        "ul",
        { className: "legend", "aria-hidden": "true" },
        el("li", {}, el("span", { className: "swatch" }), "This model"),
        el("li", {}, el("span", { className: "swatch rival" }), "Wikipedia's AI"),
      ),
    );

    const limits = el("div", { className: "limits" }, el("p", { text: "These are results on past data, not the live run." }));
    if (isNumber(board.put_back_share)) {
      limits.append(
        el("p", {
          text: `"Undone" includes honest mistakes, and an experienced editor later put back ${percent(board.put_back_share, 1)} of the undone edits.`,
        }),
      );
    }
    if (isNumber(board.cluebot_precision) && isNumber(board.ours_precision_at_cluebot_flags)) {
      limits.append(
        el("p", {
          text: `ClueBot NG is more careful on its own ground: ${percent(board.cluebot_precision, 1)} of its undos were right, against ${percent(board.ours_precision_at_cluebot_flags, 1)} of ours at the same number of flags. It handled ${percent(board.cluebot_share_of_junk, 1)} of all undone edits.`,
        }),
      );
    }
    if (board.measured_at) limits.append(el("p", { text: `Measured ${board.measured_at}.` }));
    parts.push(limits);
    ui.backtest.replaceChildren(...parts.filter(Boolean));
  }

  async function loadScoreboard() {
    try {
      const data = await fetchJSON("/api/scoreboard");
      state.errors.scoreboard = null;
      if (isNumber(data.live.flag_cutoff) && data.live.flag_cutoff !== state.cutoff) {
        state.cutoff = data.live.flag_cutoff;
        if (state.items.length) renderQueue();
      }
      state.lastPredictionAt = data.live.last_prediction_at;
      renderLive(data.live);
      renderBacktest(data.backtest);
    } catch (error) {
      state.errors.scoreboard = error;
    }
    renderFreshness();
    showErrors();
  }

  function refreshAll() {
    return Promise.all([loadScoreboard(), loadQueue()]);
  }

  function schedule() {
    clearInterval(state.timer);
    state.timer = null;
    if (state.paused) return;
    state.timer = setInterval(() => {
      if (!document.hidden) refreshAll();
    }, POLL_MS);
  }

  function setPaused(paused) {
    state.paused = paused;
    ui.pause.setAttribute("aria-pressed", String(paused));
    ui.pause.textContent = paused ? "Resume updates" : "Pause updates";
    schedule();
    renderFreshness();
    showErrors();
  }

  let searchTimer = null;
  function onControlsChanged({ debounce = false } = {}) {
    clearTimeout(searchTimer);
    const apply = () => {
      state.q = ui.search.value.trim();
      state.sort = ui.sort.value;
      state.flagged = $("flagged-only").checked;
      state.openRev = null;
      syncAddress();
      loadQueue();
    };
    if (debounce) searchTimer = setTimeout(apply, SEARCH_DELAY_MS);
    else apply();
  }

  ui.controls.addEventListener("submit", (event) => {
    event.preventDefault();
    onControlsChanged();
  });
  ui.search.addEventListener("input", () => onControlsChanged({ debounce: true }));
  ui.sort.addEventListener("change", () => onControlsChanged());
  for (const radio of ui.controls.querySelectorAll('input[name="flagged"]')) {
    radio.addEventListener("change", () => onControlsChanged());
  }

  ui.body.addEventListener("click", (event) => {
    if (event.target.closest("a, .detail-row")) return;
    const row = event.target.closest(".row");
    if (row) toggleDetail(Number(row.dataset.rev));
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.openRev !== null) closeDetail({ restoreFocus: true });
  });

  ui.pause.addEventListener("click", () => setPaused(!state.paused));
  ui.refresh.addEventListener("click", () => refreshAll());
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !state.paused) refreshAll();
  });
  setInterval(renderFreshness, 5000);

  readAddress();
  refreshAll();
  schedule();
})();
