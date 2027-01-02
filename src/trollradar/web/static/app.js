"use strict";

(() => {
  const POLL_MS = 15000;
  const TICK_MS = 5000;
  const SEARCH_DELAY_MS = 300;
  const LIMIT = 50;
  const HIGHLIGHT_MS = 2600;
  const CHECK_SECONDS = 48 * 3600;
  const GUIDE_KEY = "radar.guide";

  const DIFF_TIMEOUT_MS = 12000;
  const DIFF_STEP_DELAY_MS = 200;
  const DIFF_CACHE_SIZE = 50;
  const DIFF_MAX_CHANGES = 24;
  const DIFF_KEEP_AROUND = 70;
  const DIFF_KEEP_CHANGED = 500;
  const DIFF_KEEP_CONTEXT = 140;

  const VIEWS = {
    flagged: () => `Edits our model gives at least a ${percent(state.cutoff, 1)} chance of being undone.`,
    undone: () => "Edits another editor has already undone. The score is the one given when the edit was saved, and it never changes.",
    disagreements: () =>
      `Edits where one model flagged the edit and the other did not: ours at ≥ ${percent(state.cutoff, 1)}, Wikipedia's AI at ≥ ${percent(state.rivalCalibratedCutoff, 1)} calibrated (each catches 50% of undone edits).`,
    all: () => "Every edit the model has scored, flagged or not.",
  };
  const SORTS = ["recent", "risk", "views_at_risk", "disagreement"];
  const DEFAULT_SORTS = {
    flagged: "recent",
    undone: "recent",
    disagreements: "disagreement",
    all: "recent",
  };

  const EXPLANATIONS = {
    views: "Undo risk multiplied by how many times the article is read on a typical day. A 50% risk on a page read 2,000 times a day is 1,000 views at risk.",
    check: "An edit counts as undone if another editor reverses it within 48 hours. Early undos show in the queue right away, but accuracy waits until the full 48 hours have passed so it stays fair.",
    prauc: "A score from 0 to 1 for how well a model puts edits that get undone above edits that stay. Random guessing scores about the share of edits that are undone.",
    get scales() {
      return `Both bars are on the same scale: estimated chance of being undone within 48 hours. Wikipedia's AI raw scores run high on new-user edits (median near 70%), so we calibrate them to real undo probabilities with Platt scaling fitted on 11,934 October 2026 edits (without changing its ranking). Each bar's tick marks its 50%-recall flag cutoff: ${percent(state.cutoff, 1)} for our model and ${percent(state.rivalCalibratedCutoff, 1)} (${percent(state.rivalCutoff, 1)} raw) for Wikipedia's AI. Ours sits higher because our model is sharper.`;
    },
    shap: "TreeSHAP splits the model's score into one share per signal. The three signals that moved this edit's score the most are shown, and a longer bar moved it more.",
  };

  const STATUS_CLASS = {
    pending: "badge-pending",
    stood_48h: "badge-stood",
    undone: "badge-undone",
    undone_cluebot: "badge-undone",
    undo_reversed: "badge-reversed",
  };

  // Each tab keeps its own sensible default sort (newest first for live feeds, biggest split for disagreements).
  const state = {
    view: "flagged",
    sorts: { ...DEFAULT_SORTS },
    q: "",
    paused: false,
    items: [],
    shownUrl: null,
    pending: null,
    openRev: null,
    inspector: null,
    autoOpened: false,
    dismissed: false,
    cutoff: 0.381,
    rivalCutoff: 0.844,
    rivalCalibratedCutoff: 0.283,
    lastPredictionAt: null,
    timer: null,
    queueSeq: 0,
    backtestText: null,
    errors: { queue: null, scoreboard: null },
  };

  const $ = (id) => document.getElementById(id);
  const ui = {
    freshness: $("freshness"),
    pause: $("pause"),
    refresh: $("refresh"),
    error: $("error"),
    guide: $("guide"),
    scored: $("pulse-scored"),
    flagged: $("pulse-flagged"),
    flaggedNote: $("pulse-flagged-note"),
    undone: $("pulse-undone"),
    speed: $("pulse-speed"),
    activity: $("activity"),
    queue: $("queue"),
    tabs: [...$("tabs").querySelectorAll(".tab")],
    panel: $("queue-panel"),
    controls: $("controls"),
    search: $("search"),
    sort: $("sort"),
    viewNote: $("view-note"),
    count: $("result-count"),
    updates: $("updates"),
    status: $("queue-status"),
    workspace: $("workspace"),
    ledger: $("ledger"),
    thArticle: $("th-article"),
    thRisk: $("th-risk"),
    thViews: $("th-views"),
    body: $("ledger-body"),
    empty: $("empty"),
    side: $("inspector-side"),
    placeholder: $("inspector-placeholder"),
    rowTemplate: $("row-template"),
    liveCounts: $("live-counts"),
    liveMetrics: $("live-metrics"),
    backtest: $("backtest"),
    explainer: $("explainer"),
  };

  const wideLayout = matchMedia("(min-width: 1080px)");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

  const numberFormat = new Intl.NumberFormat("en-US");
  const dateTimeFormat = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" });
  const dueFormat = new Intl.DateTimeFormat("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
  });
  const clockFormat = new Intl.DateTimeFormat("en-GB", { timeStyle: "short", timeZone: "UTC" });

  function fill(node, props, children) {
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "text") node.textContent = value;
      else node.setAttribute(key === "className" ? "class" : key, value === true ? "" : String(value));
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  const el = (tag, props, ...children) => fill(document.createElement(tag), props, children);
  const svg = (tag, props, ...children) =>
    fill(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children);

  function setText(node, text) {
    if (node.textContent !== text) node.textContent = text;
  }

  function outsideLink(href, text, className) {
    return el(
      "a",
      { href, className, target: "_blank", rel: "noopener noreferrer" },
      text,
      el("span", { "aria-hidden": "true", text: " ↗" }),
      el("span", { className: "visually-hidden", text: " (opens in a new tab)" }),
    );
  }

  const isNumber = (value) => typeof value === "number" && Number.isFinite(value);
  const clamp = (value, low, high) => Math.min(Math.max(value, low), high);
  const now = () => Date.now() / 1000;

  function percent(value, digits = 0) {
    return isNumber(value) ? `${(value * 100).toFixed(digits)}%` : "–";
  }

  function decimal(value, digits = 3) {
    return isNumber(value) ? value.toFixed(digits) : "–";
  }

  function count(value) {
    return isNumber(value) ? numberFormat.format(Math.round(value)) : "–";
  }

  function compactCount(value) {
    if (!isNumber(value)) return "–";
    if (value < 999.5) return String(Math.round(value));
    const [scaled, unit] = value < 999_500 ? [value / 1000, "k"] : [value / 1_000_000, "M"];
    return `${scaled < 99.95 ? scaled.toFixed(1).replace(/\.0$/, "") : Math.round(scaled)}${unit}`;
  }

  function duration(seconds) {
    if (!isNumber(seconds)) return "–";
    const whole = Math.max(Math.floor(seconds), 0);
    if (whole < 60) return `${whole}s`;
    if (whole < 3600) return `${Math.floor(whole / 60)}m`;
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    if (hours < 10 && minutes) return `${hours}h ${minutes}m`;
    return hours < 48 ? `${hours}h` : `${Math.floor(hours / 24)}d`;
  }

  function ago(epochSeconds) {
    const age = now() - epochSeconds;
    return age < 5 ? "just now" : `${duration(age)} ago`;
  }

  function lag(ms) {
    if (!isNumber(ms)) return "–";
    return ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : duration(ms / 1000);
  }

  function utc(epochSeconds) {
    return isNumber(epochSeconds) ? `${dateTimeFormat.format(new Date(epochSeconds * 1000))} UTC` : "–";
  }

  const dueTime = (epochSeconds) => `${dueFormat.format(new Date(epochSeconds * 1000))} UTC`;
  const clock = (epochSeconds) => clockFormat.format(new Date(epochSeconds * 1000));

  function riskLevel(risk) {
    if (!isNumber(risk)) return "";
    if (risk >= state.cutoff) return "high";
    return risk >= state.cutoff / 2 ? "moderate" : "";
  }

  // Which model flagged the edit alone. Null when both agree or Wikipedia's AI gave no score.
  function onlyFlaggedBy(item) {
    if (item.rival_flagged === null || item.flagged === item.rival_flagged) return null;
    return item.flagged ? "ours" : "rival";
  }

  const cutoffTitle = (cutoff) => `Flag cutoff at ${percent(cutoff, 1)}`;
  const rivalCutoffTitle = () => `${cutoffTitle(state.rivalCalibratedCutoff)} (${percent(state.rivalCutoff, 1)} raw Lift Wing)`;
  const rivalDisplay = (item) => (isNumber(item.rival_calibrated_risk) ? item.rival_calibrated_risk : item.rival_risk);

  function rivalScoreTitle(item) {
    if (!isNumber(item.rival_risk)) return "Wikipedia's AI has not returned a score for this edit";
    return `Calibrated from ${percent(item.rival_risk)} raw Lift Wing score (flags at ${percent(state.rivalCalibratedCutoff, 1)} calibrated / ${percent(state.rivalCutoff, 1)} raw)`;
  }

  function statusText(item) {
    const up = isNumber(item.seconds_up) ? duration(item.seconds_up) : null;
    switch (item.status) {
      case "stood_48h":
        return "Stood 48h";
      case "undone":
        return up ? `Undone in ${up}` : "Undone";
      case "undone_cluebot":
        return up ? `ClueBot · ${up}` : "ClueBot";
      case "undo_reversed":
        return "Undo reversed";
      default:
        return "Waiting 48h";
    }
  }

  function outcomeText(item) {
    const later = isNumber(item.seconds_up) ? ` ${duration(item.seconds_up)} later` : "";
    switch (item.status) {
      case "stood_48h":
        return "Still standing after 48 hours";
      case "undone":
        return `Undone${later}`;
      case "undone_cluebot":
        return `Undone by ClueBot NG${later}`;
      case "undo_reversed":
        return `Undone${later}, then put back by an experienced editor`;
      default: {
        const due = item.edit_at + CHECK_SECONDS;
        return due > now() ? `48h check due ${dueTime(due)}` : "48h check running now";
      }
    }
  }

  // Scores start with "Likely to be undone:" and the like, which the risk column already says.
  function shortReason(reason) {
    const detail = reason.replace(/^(Likely to be undone|Moderate undo risk|Lower undo risk): /, "");
    return detail.charAt(0).toUpperCase() + detail.slice(1);
  }

  async function fetchJSON(url) {
    const response = await fetch(url, { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }

  function showErrors() {
    const failed = Object.entries(state.errors).filter(([, error]) => error);
    ui.error.hidden = failed.length === 0;
    if (!failed.length) {
      ui.error.textContent = "";
      return;
    }
    const parts = failed.map(([what, error]) => `${what} (${error.message})`).join(" and ");
    const retry = state.paused ? "Updates are paused." : `Trying again every ${POLL_MS / 1000} seconds.`;
    setText(ui.error, `Could not load the ${parts}. ${retry}`);
  }

  function renderFreshness() {
    const text = isNumber(state.lastPredictionAt)
      ? `Newest score ${ago(state.lastPredictionAt)}`
      : "No edits scored yet";
    setText(ui.freshness, state.paused ? `${text} · updates paused` : text);
  }

  const currentSort = () => state.sorts[state.view];

  function queueUrl() {
    const params = new URLSearchParams({ view: state.view, sort: currentSort(), limit: String(LIMIT) });
    if (state.q) params.set("q", state.q);
    return `/api/queue?${params}`;
  }

  function syncAddress() {
    const params = new URLSearchParams();
    const usualSort = DEFAULT_SORTS[state.view];
    if (state.view !== "flagged") params.set("view", state.view);
    if (currentSort() !== usualSort) params.set("sort", currentSort());
    if (state.q) params.set("q", state.q);
    const query = params.toString();
    history.replaceState(null, "", query ? `?${query}` : location.pathname);
  }

  function readAddress() {
    const params = new URLSearchParams(location.search);
    if (Object.hasOwn(VIEWS, params.get("view") ?? "")) state.view = params.get("view");
    else if (params.get("flagged") === "false") state.view = "all";
    if (SORTS.includes(params.get("sort"))) state.sorts[state.view] = params.get("sort");
    state.q = (params.get("q") || "").trim().slice(0, 200);
    ui.search.value = state.q;
    renderControls();
  }

  function renderSortHeaders() {
    const sort = currentSort();
    const configs = [
      [
        ui.thArticle,
        sort === "recent",
        sort === "recent" ? "Article · newest" : "Article",
        sort === "recent" ? "Sorted by most recent" : "Sort by most recent",
      ],
      [
        ui.thRisk,
        sort === "risk" || sort === "disagreement",
        sort === "disagreement" ? "Model split" : "Undo risk",
        sort === "risk"
          ? state.view === "disagreements"
            ? "Sort by biggest model split"
            : "Sorted by highest undo risk"
          : "Sort by highest undo risk",
      ],
      [
        ui.thViews,
        sort === "views_at_risk",
        sort === "views_at_risk" ? "Views at risk" : "Daily views",
        sort === "views_at_risk"
          ? "Sorted by views at risk (risk × daily views)"
          : "Sort by views at risk (risk × daily views)",
      ],
    ];
    for (const [th, active, label, tip] of configs) {
      if (active) th.setAttribute("aria-sort", "descending");
      else th.removeAttribute("aria-sort");
      const btn = th.querySelector(".col-sort");
      btn.title = tip;
      setText(btn.querySelector(".col-label"), label);
      setText(btn.querySelector(".sort-arrow"), active ? "↓" : "");
    }
  }

  function renderControls() {
    for (const tab of ui.tabs) {
      const selected = tab.dataset.view === state.view;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected) ui.panel.setAttribute("aria-labelledby", tab.id);
    }
    ui.sort.value = currentSort();
    renderSortHeaders();
    setText(ui.viewNote, VIEWS[state.view]());
  }

  // Browsers can refuse storage, as some private windows do. The guide then starts open on every visit.
  function restoreGuide() {
    try {
      ui.guide.open = localStorage.getItem(GUIDE_KEY) !== "closed";
    } catch {}
  }

  function rememberGuide(open) {
    try {
      localStorage.setItem(GUIDE_KEY, open ? "open" : "closed");
    } catch {}
  }

  const rowFor = (rev) => ui.body.querySelector(`.row[data-rev="${rev}"]`);
  const itemFor = (rev) => state.items.find((item) => item.rev_id === rev);

  function createRow(item) {
    const row = ui.rowTemplate.content.firstElementChild.cloneNode(true);
    row.dataset.rev = String(item.rev_id);
    row.querySelector(".title").textContent = item.display_title;
    row.querySelector(".diff-link").href = item.diff_url;
    const age = row.querySelector(".age");
    age.dataset.at = String(item.edit_at);
    age.dateTime = new Date(item.edit_at * 1000).toISOString();
    age.title = `Saved ${utc(item.edit_at)}`;
    row.querySelector(".cell-reason").textContent = shortReason(item.reason);
    patchRow(row, item);
    return row;
  }

  function patchBar(bar, score, cutoff, title = cutoffTitle(cutoff)) {
    const track = bar.parentElement;
    bar.style.width = `${isNumber(score) ? score * 100 : 0}%`;
    track.title = title;
    track.querySelector(".bar-cutoff").style.left = `${cutoff * 100}%`;
  }

  function patchRow(row, item) {
    const sort = currentSort();
    setText(row.querySelector(".age"), ago(item.edit_at));
    const risk = row.querySelector(".risk-value");
    setText(risk, percent(item.risk));
    risk.className = `risk-value ${riskLevel(item.risk)}`;
    const rival = row.querySelector(".rival-risk");
    setText(rival, `Wiki AI ${percent(rivalDisplay(item))}`);
    rival.title = rivalScoreTitle(item);
    rival.classList.toggle("is-flagged", item.rival_flagged === true);
    patchBar(row.querySelector(".bar:not(.rival)"), item.risk, state.cutoff);
    patchBar(row.querySelector(".bar.rival"), rivalDisplay(item), state.rivalCalibratedCutoff, rivalCutoffTitle());

    const pill = row.querySelector(".split-pill");
    const flaggedBy = state.view === "disagreements" || sort === "disagreement" ? onlyFlaggedBy(item) : null;
    pill.hidden = flaggedBy === null;
    if (flaggedBy) {
      setText(pill, flaggedBy === "ours" ? "Only ours flagged" : "Only Wiki AI flagged");
      pill.className = `split-pill split-${flaggedBy}`;
    }

    const viewsCell = row.querySelector(".cell-views");
    const viewsMain = viewsCell.querySelector(".views-main");
    const viewsSub = viewsCell.querySelector(".views-sub");
    const byAtRisk = sort === "views_at_risk";
    viewsCell.classList.toggle("is-at-risk", byAtRisk);
    if (byAtRisk) {
      setText(viewsMain, compactCount(item.expected_views_at_risk));
      viewsSub.hidden = !isNumber(item.daily_views);
      if (isNumber(item.daily_views)) setText(viewsSub, `${compactCount(item.daily_views)}/day`);
      viewsCell.title = isNumber(item.expected_views_at_risk)
        ? `${count(item.expected_views_at_risk)} views at risk (${count(item.daily_views)} daily views × ${percent(item.risk)})`
        : "No pageview data for this article";
    } else {
      setText(viewsMain, compactCount(item.daily_views));
      viewsSub.hidden = true;
      viewsCell.title = isNumber(item.daily_views)
        ? `${count(item.daily_views)} views a day${isNumber(item.expected_views_at_risk) ? ` (${count(item.expected_views_at_risk)} at risk)` : ""}`
        : "No pageview data for this article";
    }

    const badge = row.querySelector(".badge");
    setText(badge, statusText(item));
    badge.className = `badge ${STATUS_CLASS[item.status] || STATUS_CLASS.pending}`;
    badge.title = outcomeText(item);
  }

  function emptyMessage() {
    if (state.errors.queue) return ["The queue could not be loaded.", "It appears here once the server answers."];
    if (state.q) {
      const hint = "Search matches part of an article title, or an exact revision id.";
      return [
        `Nothing here matches “${state.q}”.`,
        state.view === "all" ? hint : `${hint} The All scored tab searches every edit.`,
      ];
    }
    return {
      flagged: ["No flagged edits yet.", "Edits above the cutoff appear here within seconds of being saved."],
      undone: ["No scored edit has been undone yet.", "Edits show up here as soon as another editor undoes them. There is no 48-hour wait."],
      disagreements: [
        "No disagreements between the two models yet.",
        `An edit appears here when one model crosses its 50%-recall cutoff (${percent(state.cutoff, 1)} for ours, ${percent(state.rivalCalibratedCutoff, 1)} calibrated for Wikipedia's AI) and the other does not.`,
      ],
      all: ["No edits have been scored yet.", "Edits by new users appear here within seconds of being saved."],
    }[state.view];
  }

  function renderQueueStatus() {
    const shown = state.items.length;
    ui.ledger.hidden = shown === 0;
    ui.empty.hidden = shown !== 0;
    if (shown === 0) {
      const [title, hint] = emptyMessage();
      ui.empty.replaceChildren(el("strong", { text: title }), hint);
      setText(ui.count, "");
    } else {
      const prefix = currentSort() === "recent" ? "Latest" : "Top";
      setText(ui.count, shown >= LIMIT ? `${prefix} ${LIMIT} edits` : `${count(shown)} ${shown === 1 ? "edit" : "edits"}`);
    }

    const known = new Set(state.items.map((item) => item.rev_id));
    const arrived = (state.pending || []).filter((item) => !known.has(item.rev_id)).length;
    const waiting = Math.max(arrived, 1);
    ui.updates.hidden = state.pending === null;
    ui.count.hidden = state.pending !== null;
    ui.status.classList.toggle("has-updates", state.pending !== null);
    if (state.pending) setText(ui.updates, `${count(waiting)} new ${waiting === 1 ? "update" : "updates"} · Show`);
  }

  function applyQueue(items, { highlight }) {
    const focusedRev = document.activeElement?.closest?.(".row")?.dataset.rev;
    const rows = new Map([...ui.body.querySelectorAll(".row")].map((row) => [Number(row.dataset.rev), row]));
    const arrived = [];
    state.items = items;
    state.pending = null;
    ui.body.querySelector(".detail-row")?.remove();

    let cursor = ui.body.firstElementChild;
    for (const item of items) {
      let row = rows.get(item.rev_id);
      if (row) {
        rows.delete(item.rev_id);
        patchRow(row, item);
      } else {
        row = createRow(item);
        arrived.push(row);
      }
      if (row === cursor) cursor = cursor.nextElementSibling;
      else ui.body.insertBefore(row, cursor);
    }
    for (const row of rows.values()) row.remove();

    if (highlight) {
      for (const row of arrived) {
        row.classList.add("is-new");
        setTimeout(() => row.classList.remove("is-new"), HIGHLIGHT_MS);
      }
    }
    if (state.openRev !== null && !itemFor(state.openRev)) closeEdit();
    renderQueueStatus();
    placeInspector();
    if (state.inspector) renderNav(state.inspector.nav);
    if (focusedRev && !document.activeElement?.closest?.(".row")) {
      rowFor(focusedRev)?.querySelector(".row-toggle").focus({ preventScroll: true });
    }
    return arrived;
  }

  function patchQueue(items) {
    for (const fresh of items) {
      const item = itemFor(fresh.rev_id);
      if (item) patchRow(rowFor(item.rev_id), Object.assign(item, fresh));
    }
  }

  const sameOrder = (items) =>
    items.length === state.items.length && items.every((item, index) => item.rev_id === state.items[index].rev_id);

  const readerIsBusy = () => (state.openRev !== null && !state.autoOpened) || window.scrollY > ui.queue.offsetTop;

  async function loadQueue({ force = false } = {}) {
    const url = queueUrl();
    const seq = ++state.queueSeq;
    const sameView = url === state.shownUrl;
    ui.ledger.classList.toggle("is-stale", !sameView);
    try {
      const { items } = await fetchJSON(url);
      if (seq !== state.queueSeq) return;
      state.errors.queue = null;
      state.shownUrl = url;
      if (!sameView) {
        if (state.autoOpened) closeEdit();
        applyQueue(items, { highlight: false });
      } else if (sameOrder(items)) {
        state.pending = null;
        patchQueue(items);
        renderQueueStatus();
      } else if (readerIsBusy() && !force) {
        state.pending = items;
        patchQueue(items);
        renderQueueStatus();
      } else {
        applyQueue(items, { highlight: true });
      }
      autoOpenTopEdit();
    } catch (error) {
      if (seq !== state.queueSeq) return;
      state.errors.queue = error;
      if (!sameView) {
        state.shownUrl = null;
        applyQueue([], { highlight: false });
      }
    }
    ui.ledger.classList.remove("is-stale");
    showErrors();
  }

  function showPending() {
    const [firstNew = ui.body.firstElementChild] = applyQueue(state.pending, { highlight: true });
    autoOpenTopEdit();
    firstNew.querySelector(".row-toggle").focus({ preventScroll: true });
    firstNew.scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
  }

  function compareRow(label, fraction, valueText, rival = false, cutoff = null, title = cutoffTitle(cutoff)) {
    const width = isNumber(fraction) ? clamp(fraction, 0, 1) * 100 : 0;
    const marked = isNumber(cutoff);
    return el(
      "div",
      { className: "compare-row" },
      el("span", { className: "compare-label", text: label }),
      el(
        "span",
        { className: "bar-track", "aria-hidden": "true", title: marked ? title : null },
        el("span", { className: rival ? "bar rival" : "bar", style: `width:${width}%` }),
        marked && el("span", { className: "bar-cutoff", "aria-hidden": "true", style: `left:${cutoff * 100}%` }),
      ),
      el("span", { className: "bar-value", text: valueText }),
    );
  }

  function verdictText(item) {
    const ours = percent(state.cutoff, 1);
    const rival = percent(state.rivalCalibratedCutoff, 1);
    switch (onlyFlaggedBy(item)) {
      case "ours":
        return `Only our model flagged this edit (ours ≥ ${ours}, Wikipedia's AI < ${rival}).`;
      case "rival":
        return `Only Wikipedia's AI flagged this edit (Wikipedia's AI ≥ ${rival}, ours < ${ours}).`;
      default:
        return item.flagged
          ? `Both models flagged this edit (ours ≥ ${ours}, Wikipedia's AI ≥ ${rival}).`
          : `Neither model flagged this edit (ours < ${ours}, Wikipedia's AI < ${rival}).`;
    }
  }

  function modelComparison(item) {
    const ours = compareRow("Our model", item.risk, percent(item.risk), false, state.cutoff);
    if (!isNumber(item.rival_risk)) {
      return [ours, el("p", { className: "caption", text: "Wikipedia's AI has not returned a score for this edit." })];
    }
    const score = rivalDisplay(item);
    const rows = [
      ours,
      compareRow("Wikipedia's AI", score, percent(score), true, state.rivalCalibratedCutoff, rivalCutoffTitle()),
      el("p", { className: "verdict", text: verdictText(item) }),
    ];
    if (isNumber(item.rival_calibrated_risk)) {
      rows.push(
        el("p", {
          className: "caption",
          text: `Wikipedia's AI score is calibrated to the same undo-probability scale (raw Lift Wing score: ${percent(item.rival_risk)}).`,
        }),
      );
    }
    return rows;
  }

  function factorList(factors) {
    const top = (factors || []).filter((factor) => isNumber(factor.share)).slice(0, 3);
    if (!top.length) return el("p", { className: "caption", text: "No breakdown was stored for this edit." });
    const largest = Math.max(...top.map((factor) => Math.abs(factor.share)));
    return el(
      "ul",
      { className: "factors" },
      ...top.map((factor) => {
        const direction = factor.share >= 0 ? "up" : "down";
        const width = largest > 0 ? (Math.abs(factor.share) / largest) * 50 : 0;
        return el(
          "li",
          { className: "factor" },
          el("span", {}, factor.label, el("span", { className: "visually-hidden", text: ` pushed the risk ${direction}` })),
          el(
            "span",
            { className: "factor-track", "aria-hidden": "true" },
            el("span", { className: `factor-bar ${direction}`, style: `width:${width}%` }),
          ),
        );
      }),
    );
  }

  function explainButton(topic, label) {
    return el("button", {
      type: "button",
      className: "explain",
      "data-explain": topic,
      "aria-label": label,
      "aria-expanded": "false",
      text: "?",
    });
  }

  function buildNav() {
    const arrow = (text) => el("span", { "aria-hidden": "true", text });
    const button = { type: "button", className: "button button-small" };
    const nav = {
      previous: el("button", { ...button, "aria-label": "Previous edit", title: "Previous edit (K)" }, arrow("← "), "Previous"),
      position: el("span", { className: "inspector-position" }),
      next: el("button", { ...button, "aria-label": "Next edit", title: "Next edit (J)" }, "Next", arrow(" →")),
      close: el("button", { type: "button", className: "close", "aria-label": "Close this edit" }, "×"),
    };
    nav.previous.addEventListener("click", () => stepRow(-1, { focusTarget: "previous" }));
    nav.next.addEventListener("click", () => stepRow(1, { focusTarget: "next" }));
    nav.close.addEventListener("click", dismissEdit);
    nav.node = el(
      "div",
      { className: "inspector-nav" },
      el("div", { className: "inspector-steps" }, nav.previous, nav.position, nav.next),
      nav.close,
    );
    return nav;
  }

  function renderNav(nav) {
    const focused = document.activeElement;
    const index = state.items.findIndex((item) => item.rev_id === state.openRev);
    setText(nav.position, `${index + 1} of ${state.items.length}`);
    nav.previous.disabled = index <= 0;
    nav.next.disabled = index >= state.items.length - 1;
    if (focused === nav.previous || focused === nav.next) focusNav(nav, focused);
  }

  // A disabled button cannot hold focus, so it goes to the other step button, or to close.
  function focusNav(nav, preferred) {
    const target = [preferred, nav.previous, nav.next, nav.close].find((button) => !button.disabled);
    target.focus({ preventScroll: true });
  }

  function buildInspector(item) {
    const parts = {
      nav: buildNav(),
      timeline: el("p", { className: "timeline" }),
      comparison: el("div", { className: "compare" }),
      problem: el("p", { className: "caption", role: "status", hidden: true }),
      diff: el("div", { className: "diff" }),
    };

    const reach = isNumber(item.daily_views)
      ? `Read about ${count(item.daily_views)} times a day, which puts about ${count(item.expected_views_at_risk)} views at risk.`
      : "There is no pageview data for this article.";

    parts.node = el(
      "article",
      { className: "inspector", id: "inspector", "aria-labelledby": "inspector-title" },
      parts.nav.node,
      el(
        "header",
        { className: "inspector-head" },
        el("h3", { id: "inspector-title", text: item.display_title }),
        el(
          "p",
          { className: "inspector-links" },
          outsideLink(item.article_url, "Open article"),
          outsideLink(item.diff_url, "View on Wikipedia"),
          el("span", { className: "revision", text: `Revision ${item.rev_id}` }),
        ),
      ),
      parts.timeline,
      parts.problem,
      el(
        "section",
        {},
        el("h4", {}, "Our model vs. Wikipedia's AI ", explainButton("scales", "Why are the two flag cutoffs different?")),
        parts.comparison,
        el("p", { className: "caption", text: reach }),
      ),
      el(
        "section",
        {},
        el("h4", {}, "What pushed the risk up or down ", explainButton("shap", "What is TreeSHAP?")),
        el("p", { className: "reason", text: item.reason }),
        factorList(item.top_factors),
        el("p", { className: "caption", text: "Red bars pushed undo risk up; green bars pulled it down." }),
      ),
      el("section", {}, el("h4", { text: "What the edit changed" }), parts.diff),
    );
    renderNav(parts.nav);
    updateInspector(parts, item);
    return parts;
  }

  function updateInspector(parts, item) {
    renderTimeline(parts, item);
    parts.comparison.replaceChildren(...modelComparison(item));
  }

  function renderTimeline(parts, item) {
    setText(parts.timeline, `Saved ${ago(item.edit_at)} · Scored in ${lag(item.latency_ms)} · ${outcomeText(item)}`);
    parts.timeline.title = `Saved ${utc(item.edit_at)}`;
  }

  function placeInspector() {
    const wide = wideLayout.matches;
    ui.side.hidden = !wide || state.items.length === 0;
    ui.workspace.classList.toggle("has-side", !ui.side.hidden);
    ui.placeholder.hidden = state.inspector !== null;
    ui.body.querySelector(".detail-row")?.remove();
    if (!state.inspector) return;
    if (wide) {
      if (state.inspector.node.parentNode !== ui.side) ui.side.append(state.inspector.node);
    } else {
      rowFor(state.openRev).after(
        el("tr", { className: "detail-row" }, el("td", { colspan: 5 }, state.inspector.node)),
      );
    }
  }

  function markRow(rev, open) {
    const row = rowFor(rev);
    if (!row) return;
    const toggle = row.querySelector(".row-toggle");
    row.classList.toggle("is-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    if (open) toggle.setAttribute("aria-controls", "inspector");
    else toggle.removeAttribute("aria-controls");
  }

  function clearInspector() {
    stopDiff();
    if (state.openRev !== null) markRow(state.openRev, false);
    state.inspector?.node.remove();
    state.inspector = null;
    state.openRev = null;
    state.autoOpened = false;
    if (explaining && !explaining.isConnected) closeExplainer();
  }

  function closeEdit() {
    clearInspector();
    placeInspector();
  }

  function dismissEdit() {
    if (state.openRev === null) return;
    const row = rowFor(state.openRev);
    closeEdit();
    state.dismissed = true;
    row?.querySelector(".row-toggle").focus();
  }

  // focusTarget is "none", "row", or the nav button to focus: "previous" or "next".
  function openEdit(rev, { auto = false, focusTarget = "none", diffDelay = 0 } = {}) {
    const row = rowFor(rev);
    const item = itemFor(rev);
    if (!row || !item) return;
    const fromNav = focusTarget === "previous" || focusTarget === "next";
    // Closing a drawer above this row would pull the row, or the inline nav button, away from the pointer.
    const held = () => (fromNav && !wideLayout.matches ? state.inspector.nav.node : row);
    const top = held().getBoundingClientRect().top;
    clearInspector();
    state.openRev = rev;
    state.autoOpened = auto;
    state.dismissed = false;
    state.inspector = buildInspector(item);
    markRow(rev, true);
    placeInspector();
    ui.side.scrollTop = 0;
    if (!auto) window.scrollBy({ top: held().getBoundingClientRect().top - top, behavior: "instant" });
    if (fromNav) focusNav(state.inspector.nav, state.inspector.nav[focusTarget]);
    else if (focusTarget === "row") row.querySelector(".row-toggle").focus({ preventScroll: true });
    if (focusTarget !== "none") row.scrollIntoView({ block: "nearest" });
    loadDiff(item, state.inspector.diff, diffDelay);
    if (!auto && diffDelay === 0) refreshOpenEdit();
  }

  // Only the wide layout has room beside the table. Inline, an unasked-for edit would push the rows down.
  function autoOpenTopEdit() {
    if (!wideLayout.matches || state.dismissed || state.openRev !== null || !state.items.length) return;
    openEdit(state.items[0].rev_id, { auto: true });
  }

  async function refreshOpenEdit() {
    const open = state.inspector;
    const item = itemFor(state.openRev);
    if (!open || !item) return;
    try {
      const fresh = await fetchJSON(`/api/edits/${item.rev_id}`);
      if (state.inspector !== open) return;
      Object.assign(item, fresh);
      patchRow(rowFor(item.rev_id), item);
      updateInspector(open, item);
      open.problem.hidden = true;
    } catch (error) {
      if (state.inspector !== open) return;
      open.problem.textContent = `Could not check for a newer outcome (${error.message}).`;
      open.problem.hidden = false;
    }
  }

  const diffs = new Map();
  let diffRequest = null;

  function cachedDiff(rev) {
    const diff = diffs.get(rev);
    if (diff) {
      diffs.delete(rev);
      diffs.set(rev, diff);
    }
    return diff;
  }

  function rememberDiff(rev, diff) {
    diffs.set(rev, diff);
    if (diffs.size > DIFF_CACHE_SIZE) diffs.delete(diffs.keys().next().value);
  }

  function stopDiff() {
    const request = diffRequest;
    diffRequest = null;
    request?.abort();
  }

  async function loadDiff(item, holder, delay) {
    stopDiff();
    const cached = cachedDiff(item.rev_id);
    if (cached) {
      renderDiff(holder, item, cached);
      return;
    }
    holder.setAttribute("aria-busy", "true");
    holder.replaceChildren(el("p", { className: "diff-note", text: "Loading the diff from Wikipedia…" }));

    const request = new AbortController();
    diffRequest = request;
    let timer = null;
    try {
      if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
      if (diffRequest !== request) return;
      timer = setTimeout(() => request.abort(), DIFF_TIMEOUT_MS);
      const diff = await fetchDiff(item.rev_id, request.signal);
      if (diff) rememberDiff(item.rev_id, diff);
      if (diffRequest !== request) return;
      if (diff) renderDiff(holder, item, diff);
      else renderDiffProblem(holder, item, "Wikipedia has no diff to show for this revision. It may have been deleted or hidden.");
    } catch {
      if (diffRequest !== request) return;
      renderDiffProblem(holder, item, "The diff could not be loaded from Wikipedia just now.", {
        retry: () => loadDiff(item, holder, 0),
      });
    } finally {
      clearTimeout(timer);
      if (diffRequest === request) diffRequest = null;
    }
  }

  // Returns null when Wikipedia answers but the revision is gone. Other failures throw.
  async function fetchDiff(rev, signal) {
    const response = await fetch(
      `https://en.wikipedia.org/w/api.php?action=compare&fromrev=${rev}&torelative=prev&prop=diff&format=json&formatversion=2&origin=*`,
      { signal },
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const answer = await response.json();
    if (typeof answer.compare?.body === "string") return readDiff(answer.compare.body);
    if (["nosuchrevid", "missingcontent"].includes(answer.error?.code) || !answer.error) return null;
    throw new Error(answer.error.code);
  }

  // The parsed page is never shown. Only its text is read, and the visible lines are built from it.
  function readDiff(body) {
    const page = new DOMParser().parseFromString(`<table>${body}</table>`, "text/html");
    const lines = [];
    for (const row of page.querySelectorAll("tr")) {
      const place = row.querySelector(".diff-lineno");
      const removed = row.querySelector(".diff-deletedline");
      const added = row.querySelector(".diff-addedline");
      const context = row.querySelector(".diff-context");
      if (place) lines.push({ kind: "place", pieces: [{ text: place.textContent.trim().replace(/:$/, "") }] });
      if (removed) lines.push({ kind: "removed", pieces: readPieces(removed) });
      if (added) lines.push({ kind: "added", pieces: readPieces(added) });
      if (context && context.textContent.trim()) lines.push({ kind: "context", pieces: readPieces(context) });
    }
    return shortenDiff(lines);
  }

  function readPieces(cell) {
    const pieces = [];
    for (const node of (cell.querySelector("div") || cell).childNodes) {
      if (node.textContent) pieces.push({ text: node.textContent, changed: ["INS", "DEL"].includes(node.nodeName) });
    }
    return pieces;
  }

  const isChange = (line) => line.kind === "added" || line.kind === "removed";

  // Cuts at a space when there is one. Otherwise a slice can halve an emoji, so that half is dropped.
  const firstPart = (text, size) => text.slice(0, size).replace(/(\S)\s+\S*$|[\uD800-\uDBFF]$/, "$1");
  const lastPart = (text, size) => text.slice(-size).replace(/^\S*\s+(\S)|^[\uDC00-\uDFFF]/, "$1");

  function shortenDiff(lines) {
    const total = lines.filter(isChange).length;
    const diff = { lines: [], total, shown: Math.min(total, DIFF_MAX_CHANGES), cut: total > DIFF_MAX_CHANGES };
    let changes = 0;
    for (const line of lines) {
      if (isChange(line) && ++changes > DIFF_MAX_CHANGES) break;
      const pieces = shortenPieces(line);
      if (pieces.some((piece) => piece.cut)) diff.cut = true;
      diff.lines.push({ kind: line.kind, pieces });
    }
    while (diff.lines.length && !isChange(diff.lines.at(-1)) && total > DIFF_MAX_CHANGES) diff.lines.pop();
    return diff;
  }

  // One line of wikitext is often a whole paragraph, so keep only the words around each change.
  function shortenPieces({ kind, pieces }) {
    const marked = pieces.some((piece) => piece.changed);
    return pieces.map((piece, index) => {
      const { text, changed } = piece;
      if (changed || !marked) {
        const room = kind === "context" ? DIFF_KEEP_CONTEXT : DIFF_KEEP_CHANGED;
        return text.length > room ? { text: `${firstPart(text, room)}…`, changed, cut: true } : piece;
      }
      const before = index === 0 ? "" : firstPart(text, DIFF_KEEP_AROUND);
      const after = index === pieces.length - 1 ? "" : lastPart(text, DIFF_KEEP_AROUND);
      return text.length > before.length + after.length + 20 ? { text: `${before}${before && " "}…${after && " "}${after}`, changed, cut: true } : piece;
    });
  }

  const DIFF_MARKS = { added: ["+", "Added: ", "ins"], removed: ["−", "Removed: ", "del"], context: ["", "", "span"] };

  function diffLine({ kind, pieces }) {
    if (kind === "place") return el("p", { className: "diff-place", text: pieces[0].text });
    const [mark, spoken, tag] = DIFF_MARKS[kind];
    const blank = !pieces.some((piece) => piece.text.trim());
    return el(
      "p",
      { className: `diff-line ${kind}` },
      el("span", { className: "diff-mark", "aria-hidden": "true", text: mark }),
      el(
        "span",
        { className: "diff-text" },
        el("span", { className: "visually-hidden", text: spoken }),
        blank ? el("span", { className: "diff-blank", text: "blank line" }) : null,
        ...pieces.map(({ text, changed }) => el(changed ? tag : "span", { text })),
      ),
    );
  }

  function renderDiff(holder, item, diff) {
    holder.removeAttribute("aria-busy");
    if (!diff.total) {
      renderDiffProblem(holder, item, "Wikipedia shows no change to the article's text for this edit.");
      return;
    }
    const hidden = diff.total - diff.shown;
    holder.replaceChildren(el("div", { className: "diff-lines" }, ...diff.lines.map(diffLine)));
    if (!diff.cut) return;
    holder.append(
      el(
        "p",
        { className: "diff-note" },
        hidden > 0 ? `First ${diff.shown} of ${count(diff.total)} changed lines. ` : "Long lines are shortened. ",
        outsideLink(item.diff_url, "Full diff on Wikipedia"),
      ),
    );
  }

  function renderDiffProblem(holder, item, text, { retry = null } = {}) {
    holder.removeAttribute("aria-busy");
    const note = el("p", { className: "diff-note" }, `${text} `, outsideLink(item.diff_url, "Open diff on Wikipedia"));
    holder.replaceChildren(note);
    if (!retry) return;
    const button = el("button", { type: "button", className: "button button-small", text: "Try again" });
    button.addEventListener("click", retry);
    holder.append(button);
  }

  // Shows a mark's numbers on hover, tap or focus. Tab reaches the chart once; Left and Right move
  // between marks.
  function readable(marks, { show, hide }) {
    const select = (index) => {
      marks.forEach((mark, other) => mark.setAttribute("tabindex", other === index ? "0" : "-1"));
      marks[index].focus();
    };
    marks.forEach((mark, index) => {
      mark.setAttribute("tabindex", index === 0 ? "0" : "-1");
      mark.addEventListener("pointerenter", () => show(index));
      mark.addEventListener("pointerleave", () => {
        const focused = marks.indexOf(document.activeElement);
        if (focused === -1) hide();
        else show(focused);
      });
      mark.addEventListener("focus", () => show(index));
      mark.addEventListener("blur", hide);
      mark.addEventListener("keydown", (event) => {
        const target = {
          ArrowLeft: index - 1,
          ArrowRight: index + 1,
          Home: 0,
          End: marks.length - 1,
        }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        select(clamp(target, 0, marks.length - 1));
      });
    });
  }

  function createActivityChart(holder) {
    const slot = 22;
    const height = 48;
    const buckets = 12;
    const tip = el("div", { className: "tooltip", hidden: true });
    const marks = Array.from({ length: buckets }, (_, index) =>
      svg(
        "g",
        { className: "mark", role: "img" },
        svg("rect", { className: "hit", x: index * slot, y: 0, width: slot, height }),
        svg("rect", { className: "fill-scored", x: index * slot + 3, width: slot - 6 }),
        svg("rect", { className: "fill-flagged", x: index * slot + 3, width: slot - 6 }),
      ),
    );
    let activity = [];
    let active = null;

    const show = (index) => {
      active = index;
      const bucket = activity[index];
      if (!bucket) return;
      tip.replaceChildren(
        el("strong", { text: `${count(bucket.total)} scored, ${count(bucket.flagged)} flagged` }),
        el("span", { text: `${count(bucket.undone)} undone so far` }),
        el("span", { text: `${clock(bucket.start)} to ${clock(bucket.start + 300)} UTC` }),
      );
      tip.style.setProperty("--at", `${((index + 0.5) / buckets) * 100}%`);
      tip.hidden = false;
      marks.forEach((mark, other) => mark.classList.toggle("is-active", other === index));
    };
    const hide = () => {
      active = null;
      tip.hidden = true;
      marks.forEach((mark) => mark.classList.remove("is-active"));
    };
    readable(marks, { show, hide });
    holder.replaceChildren(
      svg(
        "svg",
        { viewBox: `0 0 ${slot * buckets} ${height + 1}`, role: "group", "aria-label": "Edits scored and flagged in each five minutes of the last hour" },
        ...marks,
        svg("line", { className: "axis", x1: 0, x2: slot * buckets, y1: height + 0.5, y2: height + 0.5 }),
      ),
      el("div", { className: "activity-axis", "aria-hidden": "true" }, el("span", { text: "60 min ago" }), el("span", { text: "now" })),
      tip,
    );

    return (fresh) => {
      activity = fresh;
      const most = Math.max(1, ...fresh.map((bucket) => bucket.total));
      const tall = (value) => (value > 0 ? Math.max((value / most) * (height - 2), 2) : 0);
      fresh.forEach((bucket, index) => {
        const mark = marks[index];
        const [, scored, flagged] = mark.children;
        const flaggedHeight = tall(bucket.flagged);
        const gap = flaggedHeight && bucket.total > bucket.flagged ? 1.5 : 0;
        const scoredHeight = Math.max(tall(bucket.total) - flaggedHeight - gap, 0);
        flagged.setAttribute("height", flaggedHeight);
        flagged.setAttribute("y", height - flaggedHeight);
        scored.setAttribute("height", scoredHeight);
        scored.setAttribute("y", height - flaggedHeight - gap - scoredHeight);
        mark.setAttribute(
          "aria-label",
          `${clock(bucket.start)} to ${clock(bucket.start + 300)} UTC: ${count(bucket.total)} scored, ${count(bucket.flagged)} flagged, ${count(bucket.undone)} undone so far`,
        );
      });
      if (active !== null) show(active);
    };
  }

  // Charts are drawn at their real pixel width, so their text stays the same size on a phone.
  function chartBlock({ title, legend, idle, draw }) {
    const readout = el("p", { className: "readout is-idle", text: idle });
    const plot = el("div", { className: "plot" });
    let drawnWidth = 0;
    new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      if (width === 0 || width === drawnWidth) return;
      drawnWidth = width;
      const { node, marks, texts } = draw(width);
      const read = (active) => {
        readout.textContent = texts[active] ?? idle;
        readout.classList.toggle("is-idle", active === null);
        marks.forEach((mark, index) => mark.classList.toggle("is-active", index === active));
      };
      readable(marks, { show: read, hide: () => read(null) });
      plot.replaceChildren(node);
    }).observe(plot);
    return el("div", { className: "comparison" }, el("h4", { text: title }), legend, plot, readout);
  }

  function chartLegend(...entries) {
    return el(
      "p",
      { className: "legend" },
      ...entries.map(([className, text]) =>
        el("span", { className: "legend-item" }, el("span", { className: `swatch ${className}` }), text),
      ),
    );
  }

  function axisLines(ticks, format, { left, right, y }) {
    return ticks.flatMap((tick) => [
      svg("line", { className: tick === 0 ? "axis" : "grid", x1: left, x2: right, y1: y(tick), y2: y(tick) }),
      svg("text", { className: "tick", x: left - 8, y: y(tick) + 4, "text-anchor": "end", text: format(tick) }),
    ]);
  }

  function columnPath(x, base, width, top) {
    const round = Math.min(3, base - top);
    return `M${x},${base}V${top + round}q0,${-round} ${round},${-round}h${width - 2 * round}q${round},0 ${round},${round}V${base}Z`;
  }

  function weeksChart(weeks) {
    const draw = (width) => {
      const height = 190;
      const left = 32;
      const right = width - 4;
      const top = 10;
      const base = height - 24;
      const step = 0.2;
      const steps = Math.ceil(Math.max(...weeks.flatMap(({ pair }) => [pair.ours, pair.rival])) / step);
      const y = (value) => base - (value / (steps * step)) * (base - top);
      const slot = (right - left) / weeks.length;
      const bar = Math.min(24, slot * 0.3);
      const marks = weeks.map(({ week, pair }, index) => {
        const middle = left + slot * (index + 0.5);
        return svg(
          "g",
          {
            className: "mark",
            role: "img",
            "aria-label": `Week ${week}: our model ${decimal(pair.ours)}, Wikipedia's AI ${decimal(pair.rival)}`,
          },
          svg("rect", { className: "hit", x: left + slot * index, y: top, width: slot, height: height - top }),
          svg("path", { className: "fill-ours", d: columnPath(middle - bar - 1, base, bar, y(pair.ours)) }),
          svg("path", { className: "fill-rival", d: columnPath(middle + 1, base, bar, y(pair.rival)) }),
          svg("text", { className: "tick", x: middle, y: height - 6, "text-anchor": "middle", text: `Week ${week}` }),
        );
      });
      const ticks = Array.from({ length: steps + 1 }, (_, index) => index * step);
      return {
        node: svg(
          "svg",
          { width, height, viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "PR-AUC of both models in each test week" },
          ...axisLines(ticks, (tick) => tick.toFixed(1), { left, right, y }),
          ...marks,
        ),
        marks,
        texts: weeks.map(
          ({ week, pair }) =>
            `Week ${week}: our model ${decimal(pair.ours)}, Wikipedia's AI ${decimal(pair.rival)}, a lead of ${decimal(pair.ours - pair.rival)}`,
        ),
      };
    };
    return chartBlock({
      title: "Ranking score (PR-AUC), week by week",
      legend: chartLegend(["", "Our model"], ["rival", "Wikipedia's AI"]),
      idle: "Hover or tap a week to see its exact scores.",
      draw,
    });
  }

  function calibrationChart(bands) {
    const texts = bands.map(
      (band) => `Predicted ${percent(band.predicted)} → ${percent(band.actual)} actually undone (${count(band.edits)} edits)`,
    );
    const draw = (width) => {
      const height = clamp(Math.round(width * 0.62), 210, 280);
      const left = 42;
      const right = width - 10;
      const top = 10;
      const base = height - 40;
      const x = (value) => left + value * (right - left);
      const y = (value) => base - value * (base - top);
      const ticks = [0, 0.25, 0.5, 0.75, 1];
      const edges = [0, ...bands.slice(1).map((band, index) => (band.predicted + bands[index].predicted) / 2), 1];
      const marks = bands.map((band, index) =>
        svg(
          "g",
          { className: "mark", role: "img", "aria-label": texts[index] },
          svg("rect", {
            className: "hit",
            x: x(edges[index]),
            y: top,
            width: x(edges[index + 1]) - x(edges[index]),
            height: base - top,
          }),
          svg("circle", { className: "dot", cx: x(band.predicted), cy: y(band.actual), r: 4.5 }),
        ),
      );
      return {
        node: svg(
          "svg",
          { width, height, viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Predicted risk against the share of edits actually undone" },
          ...axisLines(ticks, (tick) => percent(tick), { left, right, y }),
          ...ticks.map((tick) =>
            svg("text", { className: "tick", x: x(tick), y: base + 17, "text-anchor": tick === 1 ? "end" : "middle", text: percent(tick) }),
          ),
          svg("text", { className: "tick", x: (left + right) / 2, y: height - 5, "text-anchor": "middle", text: "Predicted risk" }),
          svg("line", { className: "perfect", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }),
          svg("polyline", { className: "curve", points: bands.map((band) => `${x(band.predicted)},${y(band.actual)}`).join(" ") }),
          ...marks,
        ),
        marks,
        texts,
      };
    };
    return chartBlock({
      title: "Predicted risk vs. share actually undone",
      legend: chartLegend(["line", "Our model"], ["dashed", "A perfect match"]),
      idle: "Hover or tap a dot to see its exact numbers.",
      draw,
    });
  }

  function renderPulse(live) {
    setText(ui.scored, count(live.predictions));
    setText(ui.flagged, count(live.flagged));
    setText(ui.flaggedNote, live.predictions ? `${percent(live.flagged / live.predictions)} of scored edits` : "of scored edits");
    setText(ui.undone, count(live.undone_total));
    setText(ui.speed, lag(live.median_latency_ms));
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
    return el(
      "table",
      { className: "metric-table" },
      el("tbody", {}, ...rows.map(([label, value]) => el("tr", {}, el("th", { scope: "row", text: label }), el("td", { text: value })))),
    );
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
          [`Flags that were right, at ${percent(live.flag_cutoff, 1)} cutoff`, percent(live.precision_at_cutoff, 1)],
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
          el("h4", { text: `Ranking score on ${count(live.paired_with_rival)} graded edits both models scored` }),
          compareRow("Our model", live.ours_paired_pr_auc, decimal(live.ours_paired_pr_auc)),
          compareRow("Wikipedia's AI", live.rival_pr_auc, decimal(live.rival_pr_auc), true),
          el("p", {
            className: "caption",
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
      compareRow("Our model", pair.ours / scale, format(pair.ours)),
      compareRow("Wikipedia's AI", pair.rival / scale, format(pair.rival), true),
      note ? el("p", { className: "caption", text: note }) : null,
    );
  }

  function backtestNumbers(board, weeks) {
    const notes = [];
    if (isNumber(board.edits_compared)) notes.push(`${count(board.edits_compared)} random October edits.`);
    if (isNumber(board.junk_share)) notes.push(`Random guessing scores about ${decimal(board.junk_share, 2)}.`);
    if (board.lead_interval) {
      notes.push(`Lead ${decimal(board.lead)}, 95% interval ${decimal(board.lead_interval[0])} to ${decimal(board.lead_interval[1])}.`);
    }
    if (weeks.length) {
      const ahead = weeks.filter(({ pair }) => pair.ours > pair.rival).length;
      notes.push(`Ahead in ${ahead} of ${weeks.length} test weeks.`);
    }
    const alarms = board.false_alarms_at_50_recall;
    const checked = isNumber(board.label_edits_checked) ? ` on ${count(board.label_edits_checked)} random edits` : "";
    return [
      comparison("Ranking score (PR-AUC, 0 to 1)", board.pr_auc, 1, (value) => decimal(value), notes.join(" ")),
      comparison("Flags that were right, catching half the undone edits", board.precision_at_50_recall, 1, (value) => percent(value, 1)),
      alarms && comparison("False alarms, catching half the undone edits", alarms, Math.max(alarms.ours, alarms.rival), count, "Fewer is better."),
      isNumber(board.label_agreement) &&
        el(
          "div",
          { className: "comparison" },
          el("h4", { text: "Live labels agree with the edit history" }),
          compareRow("Agreement", board.label_agreement, percent(board.label_agreement, 1)),
          el("p", {
            className: "caption",
            text: `How often the live stream's "undone within 48h" label matched the one rebuilt from page history${checked}.`,
          }),
        ),
    ].filter(Boolean);
  }

  function backtestLimits(board) {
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
    return limits;
  }

  function renderBacktest(board) {
    const text = JSON.stringify(board);
    if (text === state.backtestText) return;
    state.backtestText = text;
    if (!board || !board.pr_auc) {
      ui.backtest.replaceChildren(
        el("p", { className: "waiting", text: "The backtest results are not available on this server." }),
      );
      return;
    }
    const weeks = (board.weeks || []).map((pair, index) => ({ week: index + 1, pair })).filter(({ pair }) => pair);
    const bands = board.calibration || [];
    ui.backtest.replaceChildren(
      el(
        "div",
        { className: "backtest-columns" },
        el("div", {}, ...backtestNumbers(board, weeks)),
        el("div", {}, weeks.length ? weeksChart(weeks) : null, bands.length ? calibrationChart(bands) : null),
      ),
      backtestLimits(board),
    );
  }

  const updateActivity = createActivityChart(ui.activity);

  function applyCutoffs(cutoff, rivalCutoff, rivalCalibratedCutoff) {
    const nextCutoff = isNumber(cutoff) ? cutoff : state.cutoff;
    const nextRival = isNumber(rivalCutoff) ? rivalCutoff : state.rivalCutoff;
    const nextCalibrated = isNumber(rivalCalibratedCutoff) ? rivalCalibratedCutoff : state.rivalCalibratedCutoff;
    if (nextCutoff === state.cutoff && nextRival === state.rivalCutoff && nextCalibrated === state.rivalCalibratedCutoff) return;
    state.cutoff = nextCutoff;
    state.rivalCutoff = nextRival;
    state.rivalCalibratedCutoff = nextCalibrated;
    renderControls();
    patchQueue(state.items);
    const openItem = itemFor(state.openRev);
    if (state.inspector && openItem) updateInspector(state.inspector, openItem);
    if (state.shownUrl !== null) renderQueueStatus();
  }

  async function loadScoreboard() {
    try {
      const { live, backtest } = await fetchJSON("/api/scoreboard");
      state.errors.scoreboard = null;
      applyCutoffs(live.flag_cutoff, live.rival_flag_cutoff, live.rival_calibrated_cutoff);
      state.lastPredictionAt = live.last_prediction_at;
      renderPulse(live);
      updateActivity(live.activity);
      renderLive(live);
      renderBacktest(backtest);
    } catch (error) {
      state.errors.scoreboard = error;
    }
    renderFreshness();
    showErrors();
  }

  function refreshAll({ force = false } = {}) {
    loadScoreboard();
    loadQueue({ force });
    refreshOpenEdit();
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
    if (!paused) refreshAll();
    schedule();
    renderFreshness();
    showErrors();
  }

  function tick() {
    renderFreshness();
    for (const age of ui.body.querySelectorAll(".age")) setText(age, ago(Number(age.dataset.at)));
    if (state.inspector) renderTimeline(state.inspector, itemFor(state.openRev));
  }

  function changeQueue() {
    state.dismissed = false;
    renderControls();
    syncAddress();
    loadQueue();
  }

  function selectView(view) {
    if (view === state.view) return;
    state.view = view;
    changeQueue();
  }

  let searchTimer = null;
  function applySearch({ submitted = false } = {}) {
    clearTimeout(searchTimer);
    const q = ui.search.value.trim();
    if (q === state.q && !submitted) return;
    state.q = q;
    changeQueue();
  }

  function ledgerInView() {
    const { top, bottom } = ui.ledger.getBoundingClientRect();
    return !ui.ledger.hidden && bottom > 0 && top < window.innerHeight;
  }

  function stepRow(delta, options) {
    const rows = [...ui.body.querySelectorAll(".row")];
    if (!rows.length) return false;
    const current = rows.indexOf(rowFor(state.openRev) || document.activeElement?.closest?.(".row"));
    const firstVisible = rows.findIndex((row) => row.getBoundingClientRect().top >= 0);
    const next = current === -1 ? Math.max(firstVisible, 0) : current + delta;
    if (next < 0 || next >= rows.length) return false;
    openEdit(Number(rows[next].dataset.rev), options);
    return true;
  }

  // On wide screens the open edit sits beside the table. Tab still visits it right after its row,
  // the same order as the inline layout.
  function bridgeTab(event) {
    if (!state.inspector || !wideLayout.matches) return;
    const row = rowFor(state.openRev);
    const inside = [...state.inspector.node.querySelectorAll("a[href], button:not(:disabled)")];
    const rowLink = row.querySelector(".diff-link");
    const nextToggle = row.nextElementSibling?.querySelector(".row-toggle");
    let target = null;
    if (event.shiftKey) {
      if (event.target === inside[0]) target = rowLink;
      else if (event.target === nextToggle) target = inside.at(-1);
    } else if (event.target === rowLink) {
      target = inside[0];
    } else if (event.target === inside.at(-1)) {
      target = nextToggle;
    }
    if (!target) return;
    event.preventDefault();
    target.focus();
  }

  let explaining = null;

  function placeExplainer() {
    if (!explaining) return;
    const anchor = explaining.getBoundingClientRect();
    if (anchor.bottom < 0 || anchor.top > window.innerHeight) {
      closeExplainer();
      return;
    }
    const { offsetWidth: width, offsetHeight: height } = ui.explainer;
    const room = document.documentElement.clientWidth;
    const below = anchor.bottom + 8;
    const fits = below + height <= window.innerHeight - 8;
    ui.explainer.style.left = `${clamp(anchor.left + anchor.width / 2 - width / 2, 12, room - width - 12)}px`;
    ui.explainer.style.top = `${fits ? below : anchor.top - height - 8}px`;
  }

  function openExplainer(button) {
    closeExplainer();
    explaining = button;
    button.setAttribute("aria-expanded", "true");
    button.setAttribute("aria-describedby", "explainer");
    ui.explainer.textContent = EXPLANATIONS[button.dataset.explain];
    ui.explainer.hidden = false;
    placeExplainer();
  }

  function closeExplainer() {
    if (!explaining) return;
    explaining.setAttribute("aria-expanded", "false");
    explaining.removeAttribute("aria-describedby");
    explaining = null;
    ui.explainer.hidden = true;
  }

  document.addEventListener("click", (event) => {
    const button = event.target.closest(".explain");
    if (button && button !== explaining) openExplainer(button);
    else if (button || !event.target.closest(".explainer")) closeExplainer();
  });
  document.addEventListener("focusin", (event) => {
    if (explaining && event.target !== explaining) closeExplainer();
  });
  window.addEventListener("scroll", placeExplainer, { capture: true, passive: true });
  window.addEventListener("resize", placeExplainer);

  document.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Escape") {
      if (explaining) {
        const button = explaining;
        closeExplainer();
        button.focus();
      } else if (!(event.target === ui.search && ui.search.value)) {
        dismissEdit();
      }
      return;
    }
    if (event.key === "Tab") {
      bridgeTab(event);
      return;
    }
    const delta = { j: 1, J: 1, ArrowDown: 1, k: -1, K: -1, ArrowUp: -1 }[event.key];
    if (!delta || event.target.closest?.("input, select, textarea")) return;
    const isArrow = event.key.startsWith("Arrow");
    if (isArrow && (event.target.closest?.(".inspector") || !ledgerInView())) return;
    if (stepRow(delta, { focusTarget: "row", diffDelay: DIFF_STEP_DELAY_MS })) event.preventDefault();
  });

  for (const [index, tab] of ui.tabs.entries()) {
    tab.addEventListener("click", () => selectView(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      const target = {
        ArrowLeft: index - 1,
        ArrowRight: index + 1,
        Home: 0,
        End: ui.tabs.length - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      const next = ui.tabs.at(target % ui.tabs.length);
      selectView(next.dataset.view);
      next.focus();
    });
  }

  ui.controls.addEventListener("submit", (event) => {
    event.preventDefault();
    applySearch({ submitted: true });
  });
  ui.search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(applySearch, SEARCH_DELAY_MS);
  });
  ui.sort.addEventListener("change", () => {
    state.sorts[state.view] = ui.sort.value;
    changeQueue();
  });
  for (const btn of ui.ledger.querySelectorAll(".col-sort")) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.sort === "risk" && state.view === "disagreements" && currentSort() === "risk"
        ? "disagreement"
        : btn.dataset.sort;
      if (next === currentSort()) return;
      state.sorts[state.view] = next;
      changeQueue();
    });
  }

  ui.body.addEventListener("click", (event) => {
    if (event.target.closest("a, .detail-row")) return;
    const row = event.target.closest(".row");
    if (!row) return;
    const rev = Number(row.dataset.rev);
    if (state.openRev === rev) dismissEdit();
    else openEdit(rev);
  });
  restoreGuide();
  ui.guide.addEventListener("toggle", () => rememberGuide(ui.guide.open));
  wideLayout.addEventListener("change", () => {
    placeInspector();
    autoOpenTopEdit();
  });
  ui.updates.addEventListener("click", showPending);
  ui.pause.addEventListener("click", () => setPaused(!state.paused));
  ui.refresh.addEventListener("click", () => refreshAll({ force: true }));
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !state.paused) refreshAll();
  });
  setInterval(tick, TICK_MS);

  readAddress();
  refreshAll();
  schedule();
})();
