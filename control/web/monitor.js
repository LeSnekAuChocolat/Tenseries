/* SPDX-License-Identifier: MPL-2.0 */ "use strict";
// tenseries monitor: status, GPUs, deployments, settings editor and the request log.
// Every piece of server text goes through textContent (el() / text()); nothing from the server is parsed as HTML.

const $ = id => document.getElementById(id);
const KEY_STORE = "pe.monitor.key", THEME_STORE = "pe.theme";
let apiKey = sessionStorage.getItem(KEY_STORE) || "";
let authed = false, rejected = false, noticeKind = "";
let status = null, records = [], selected = null, detail = null, detailStamp = "", pane = "input";
let catalog = null;                                   // cached catalog for option tags in the Deployments list
let settings = null, savedDeps = [], draft = null, savedCanon = "", saveResult = null;
const pending = new Set();                            // deployment ids with a start/stop/restart in progress
const stamps = {};
const depRows = new Map();

document.documentElement.dataset.theme = localStorage.getItem(THEME_STORE)
  || (window.matchMedia && matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");

// ---------- small helpers ----------
const isNum = v => typeof v === "number" && Number.isFinite(v);
const secs = n => isNum(n) ? `${n < 100 ? n.toFixed(2) : n.toFixed(1)} s` : "—";
const rate = n => isNum(n) ? n.toFixed(1) : "—";
const gb = mb => isNum(mb) ? (mb / 1024).toFixed(1) : "—";
const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
const clone = v => JSON.parse(JSON.stringify(v ?? null));
const active = r => !["completed", "error", "disconnected"].includes(r.state);
function dur(s) {
  if (!isNum(s) || s < 0) return "—";
  s = Math.floor(s);
  const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  if (d) return `${d} d ${h} h`;
  if (h) return `${h} h ${String(m).padStart(2, "0")} m`;
  if (m) return `${m} m ${String(x).padStart(2, "0")} s`;
  return `${x} s`;
}
function show(v) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "boolean") return v ? "on" : "off";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
function errText(e) {
  if (!e) return "";
  if (typeof e === "string") return e;
  return e.message || JSON.stringify(e);
}
function stable(v) {
  if (Array.isArray(v)) return v.map(stable);
  if (v && typeof v === "object") { const o = {}; for (const k of Object.keys(v).sort()) o[k] = stable(v[k]); return o; }
  return v;
}
function text(id, value) { const n = typeof id === "string" ? $(id) : id; const s = String(value); if (n.textContent !== s) n.textContent = s; }
// el("div", {class: "x", text: "y", onclick: f, "aria-label": "z"}, child, "text child", [more])
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const k of kids.flat(Infinity)) if (k !== null && k !== undefined && k !== false) n.append(k instanceof Node ? k : String(k));
  if (props) for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on") || k === "value" || k === "checked" || k === "disabled" || k === "selected") n[k] = v;
    else n.setAttribute(k, v === true ? "" : String(v));
  }
  return n;
}
// replaceChildren() would print null as "null": drop empty entries first.
const fill = (host, ...kids) => host.replaceChildren(...kids.flat(Infinity).filter(k => k !== null && k !== undefined && k !== false));
const tag = (cls, label, title) => el("span", {class: `tag ${cls || ""}`, text: label, title});
// Re-render a container without losing keyboard focus: controls carry data-k keys.
function keepFocus(container, fn) {
  const a = document.activeElement;
  const k = a && container.contains(a) ? a.dataset.k : null;
  fn();
  if (k) { const n = container.querySelector(`[data-k="${CSS.escape(k)}"]`); if (n && !n.disabled) n.focus({preventScroll: true}); }
}

// Average decode speed of the run: all tokens decoded over all decode time (predicted_n over predicted_ms) from
// finished requests' engine timings. Token-weighted, so a short request does not outweigh a long one.
function averageDecodeSpeed(rows) {
  let tokens = 0, ms = 0;
  for (const r of rows) {
    const t = r.timings;
    if (!t) continue;
    const n = t.predicted_n, d = t.predicted_ms;
    if (isNum(n) && isNum(d) && n >= 2 && d > 0) { tokens += n; ms += d; }
  }
  return ms > 0 ? tokens / (ms / 1000) : null;
}
function decodeRate(t) {
  if (!t) return null;
  if (isNum(t.predicted_n) && isNum(t.predicted_ms) && t.predicted_ms > 0) return t.predicted_n / (t.predicted_ms / 1000);
  return isNum(t.predicted_per_second) ? t.predicted_per_second : null;
}
function prefillRate(t) {
  if (!t) return null;
  if (isNum(t.prompt_n) && isNum(t.prompt_ms) && t.prompt_ms > 0) return t.prompt_n / (t.prompt_ms / 1000);
  return isNum(t.prompt_per_second) ? t.prompt_per_second : null;
}

// ---------- API ----------
class HttpError extends Error { constructor(message, code, body) { super(message); this.code = code; this.body = body; } }
async function api(path, body) {
  const key = apiKey;
  const headers = {};
  if (key) headers.Authorization = `Bearer ${key}`;
  const init = {cache: "no-store", headers};
  if (body !== undefined) { headers["Content-Type"] = "application/json"; init.method = "POST"; init.body = JSON.stringify(body); }
  let res;
  try { res = await fetch(path, init); } catch (e) { throw new HttpError(`Cannot reach the engine (${e.message}).`, 0, null); }
  const raw = await res.text();
  let value = null;
  try { value = raw ? JSON.parse(raw) : null; } catch (_) { value = null; }
  if (res.status === 401) {
    if (key === apiKey) unauthorized();
    throw new HttpError("The API key was rejected.", 401, value);
  }
  if (!res.ok) {
    const e = value && value.error;
    const msg = (e && (e.message || (typeof e === "string" ? e : ""))) || (value && Array.isArray(value.errors) && value.errors.join("; "));
    throw new HttpError(msg || `HTTP ${res.status}`, res.status, value);
  }
  return value ?? {};
}
function notice(message, kind = "error") {
  noticeKind = message ? kind : "";
  $("error").hidden = !message;
  $("error").className = `notice${kind === "ok" ? " ok" : ""}`;
  text("error", message || "");
}
let flashTimer = 0;
function flash(message, ok) {
  notice(message, ok ? "ok" : "action");
  clearTimeout(flashTimer);
  const kind = noticeKind;
  flashTimer = setTimeout(() => { if (noticeKind === kind && $("error").textContent === message) notice(""); }, ok ? 5000 : 15000);
}

// ---------- auth ----------
function unauthorized() {
  authed = false; rejected = true;
  $("app").hidden = true; $("gate").hidden = false;
  records = []; status = null; selected = null; detail = null; detailStamp = "";
  $("selection").hidden = true; $("no-selection").hidden = false;
  for (const k of Object.keys(stamps)) delete stamps[k];
  notice(apiKey ? "The API key was rejected. Enter the engine's key to continue." : "This engine needs an API key.");
}
function showGateOnly(message) {
  $("app").hidden = true; $("gate").hidden = false;
  if (message) notice(message, "info");
}
$("auth").onsubmit = async event => {
  event.preventDefault();
  apiKey = $("api-key").value.trim();
  if (!apiKey) return;
  sessionStorage.setItem(KEY_STORE, apiKey);
  $("api-key").value = "";
  rejected = false;
  notice("Connecting…", "info");
  await refresh();
};
$("key").onclick = () => {
  const gate = $("gate");
  if (!authed) { gate.hidden = false; $("api-key").focus(); return; }
  gate.hidden = !gate.hidden;
  if (!gate.hidden) $("api-key").focus();
};
$("theme").onclick = () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  localStorage.setItem(THEME_STORE, theme);
};

// ---------- polling ----------
async function refresh() {
  if (!apiKey || rejected) return;
  const key = apiKey;
  try {
    const [st, hist] = await Promise.all([api("/v1/status"), api("/api/requests")]);
    if (key !== apiKey) return;
    status = st || {}; records = Array.isArray(hist.requests) ? hist.requests : [];
    if (!authed) {
      authed = true;
      $("app").hidden = false; $("gate").hidden = true;
      if (noticeKind) notice("");
      loadCatalog();
    }
    if (noticeKind === "error" || noticeKind === "info") notice("");
    renderCards(); renderNotes(); renderLive(); renderGpus(); renderDeployments(); renderIdle(); updateUptimes(); renderRequests();
    if (selected) await refreshDetail();
    text("version", status.version ? `Engine ${status.version} · up ${dur(status.uptime_s)}` : "");
    text("updated", `Live · updated ${new Date().toLocaleTimeString()}`);
  } catch (e) {
    if (e.code === 401) return;
    notice(e.message);
    text("updated", "Disconnected · retrying");
    if (!authed) $("gate").hidden = false;
  }
}
async function poll() {
  if (!document.hidden) await refresh();
  setTimeout(poll, 2000);
}
function loadCatalog() {
  api("/api/settings").then(s => {
    if (!catalog) { catalog = s.catalog || null; for (const r of depRows.values()) r.stamp = ""; renderDeployments(); }
  }).catch(() => {});
}

// ---------- status cards ----------
function renderCards() {
  const deps = status.deployments || [];
  const ready = deps.filter(d => d.state === "ready").length;
  text("c-ready", `${ready} / ${deps.length}`);
  const counts = {};
  for (const d of deps) if (d.state !== "ready") counts[d.state] = (counts[d.state] || 0) + 1;
  const rest = Object.entries(counts).map(([s, n]) => `${n} ${s}`).join(" · ");
  text("c-ready-sub", !deps.length ? "None configured" : rest || "All ready");
  const inflight = Math.max(status.activity?.in_flight ?? 0, records.filter(active).length);
  text("c-flight", inflight);
  let busy = 0, slots = 0;
  for (const d of deps) { if (isNum(d.slots_busy)) busy += d.slots_busy; if (isNum(d.slots)) slots += d.slots; }
  text("c-flight-sub", slots ? `${busy} of ${slots} slots busy` : "No slots ready");
  const last = records.find(r => !active(r));
  text("c-wall", last ? secs(last.wallclock_s) : "—");
  text("c-speed", rate(averageDecodeSpeed(records.filter(r => !active(r)))));
  const h = status.host || {};
  text("c-ram", isNum(h.mem_available_gb) ? `${h.mem_available_gb.toFixed(1)} GB` : "—");
  text("c-ram-sub", isNum(h.mem_total_gb) ? `of ${h.mem_total_gb.toFixed(1)} GB` : "—");
}

// ---------- live speed and prompts ----------
const count = n => isNum(n) ? Math.round(n).toLocaleString() : "—";
function liveJob(j) {
  const total = j.prompt_tokens, done = j.prompt_done, cached = Math.min(j.prompt_cached || 0, done), left = total - done;
  if (j.state === "generating") {
    const tps = j.generate_s > 0.5 ? (j.generated - 1) / j.generate_s : null;
    return el("div", {class: "job"},
      el("div", {class: "row"}, el("span", null, tag("ok", "writing"), ` Agent slot ${j.id + 1}`), el("span", {text: `${count(j.generated)} tokens written${tps !== null ? ` · ${rate(tps)} tok/s` : ""}`})),
      el("div", {class: "small", text: `Prompt: ${count(total)} tokens, ${count(cached)} of them from cache, read in ${secs(j.prompt_s)}`}));
  }
  const pct = total > 0 ? Math.floor(100 * done / total) : 0, tps = done > cached && j.prompt_s > 0 ? (done - cached) / j.prompt_s : null;
  return el("div", {class: "job"},
    el("div", {class: "row"}, el("span", null, tag("warn", "reading prompt"), ` Agent slot ${j.id + 1}`), el("span", {text: `${count(done)} of ${count(total)} tokens · ${pct}%`})),
    el("div", {class: "bar", role: "progressbar", "aria-label": `Prompt of agent slot ${j.id + 1}`, "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": pct},
      el("div", {class: "cached", style: `width:${100 * cached / (total || 1)}%`}), el("div", {style: `width:${100 * (done - cached) / (total || 1)}%`})),
    el("div", {class: "small", text: `${count(left)} tokens still to read · ${count(cached)} came from cache${tps ? ` · ${rate(tps)} tok/s · about ${dur(Math.ceil(left / tps))} left` : ""}`}));
}
function liveSpeed(label, s) {
  return el("div", {class: `speed${s && s.active ? "" : " idle"}`}, el("div", {class: "label", text: label}),
    el("b", null, s ? rate(s.tps) : "—", el("small", {text: " tok/s"})), el("div", {class: "small", text: s ? (s.active ? "now" : "idle, last value") : "nothing measured yet"}));
}
function renderLive() {
  const deps = (status.deployments || []).filter(d => d.state === "ready");
  const st = JSON.stringify(deps.map(d => [d.id, d.model_name, d.speed, d.active, d.queued, d.queued_prompts, d.slots]));
  if (stamps.live === st) return;
  stamps.live = st;
  if (!deps.length) { $("live").replaceChildren(el("div", {class: "panel-body small", text: "No engine is ready."})); return; }
  $("live").replaceChildren(...deps.map(d => {
    const head = el("div", null, el("strong", {text: d.model_name || d.model}), el("div", {class: "small", text: `${d.id} · ${d.slots_busy ?? 0} of ${d.slots ?? "?"} slots busy`}));
    if (!Array.isArray(d.active)) return el("div", {class: "live"}, head, el("p", {class: "small", text: "Live numbers appear after the next restart of the service."}));
    const speed = d.speed || {}, wait = d.queued_prompts || [];
    return el("div", {class: "live"},
      el("div", {class: "live-top"}, head, el("div", {class: "speeds"}, liveSpeed("Prefill speed", speed.prefill), liveSpeed("Decode speed", speed.decode))),
      d.active.map(liveJob),
      wait.length ? el("div", {class: "job"}, tag("warn", "waiting"), ` ${d.queued} in the queue: ${wait.map(count).join(", ")} tokens`) : null,
      !d.active.length && !wait.length ? el("p", {class: "small", text: "No agent is working right now."}) : null);
  }));
}

// ---------- GPUs ----------
function renderGpus() {
  const gpus = status.gpus || [];
  const s = JSON.stringify(gpus);
  if (stamps.gpus === s) return;
  stamps.gpus = s;
  const host = $("gpus");
  if (!gpus.length) { host.replaceChildren(el("div", {class: "card small"}, "No GPUs detected.")); return; }
  host.replaceChildren(...gpus.map(g => {
    const pct = isNum(g.mem_used_mb) && isNum(g.mem_total_mb) && g.mem_total_mb > 0 ? Math.round(100 * g.mem_used_mb / g.mem_total_mb) : null;
    const bar = el("div", {class: `bar${pct !== null && pct >= 90 ? " hot" : ""}`, role: "progressbar", "aria-label": `GPU ${g.index} VRAM used`,
      "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": pct ?? 0}, el("div", {style: `width:${pct ?? 0}%`}));
    const power = isNum(g.power_w) ? `${Math.round(g.power_w)}${isNum(g.power_limit_w) ? ` / ${Math.round(g.power_limit_w)}` : ""} W` : "—";
    return el("div", {class: "gpu"},
      el("div", {class: "gpu-head"}, el("span", {class: "gpu-name", text: g.name || "GPU"}), tag("info", `GPU ${g.index}`)),
      el("div", {class: "small", text: `Compute capability ${g.cc ?? "?"}`}),
      bar,
      el("div", {class: "small", text: `VRAM ${gb(g.mem_used_mb)} / ${gb(g.mem_total_mb)} GB${pct !== null ? ` (${pct}%)` : ""}`}),
      g.foreign ? el("div", {class: "small foreign", text: g.foreign.charAt(0).toUpperCase() + g.foreign.slice(1)}) : null,
      el("div", {class: "kv"},
        el("div", null, el("span", {text: "Utilization"}), el("b", {text: isNum(g.util) ? `${g.util}%` : "—"})),
        el("div", null, el("span", {text: "Temperature"}), el("b", {text: isNum(g.temp) ? `${g.temp} °C` : "—"})),
        el("div", null, el("span", {text: "Power"}), el("b", {text: power}))),
      el("div", {style: "margin-top:10px"}, g.assigned_to ? tag("ok", `Used by ${g.assigned_to}`) : tag("", "Unassigned")));
  }));
}

// ---------- deployments ----------
function depRow(id) {
  const body = el("div");
  const pre = el("pre", {tabindex: 0, "aria-label": `Log of ${id}`});
  const summary = el("summary", {text: "Log"});
  const details = el("details", null, summary, pre);
  const root = el("div", {class: "dep"}, body, details);
  return {root, body, pre, summary, details, stamp: "", log: null};
}
function renderDeployments() {
  if (!status) return;
  const deps = status.deployments || [];
  const host = $("deployments");
  if (!deps.length) {
    if (stamps.depsEmpty !== true) {
      host.replaceChildren(el("div", {class: "empty"}, el("strong", {text: "No deployments configured"}), "Open the settings editor below to add one."));
      depRows.clear(); stamps.depsEmpty = true;
    }
    return;
  }
  if (stamps.depsEmpty !== false) { host.replaceChildren(); stamps.depsEmpty = false; }
  const seen = new Set();
  for (const d of deps) {
    seen.add(d.id);
    let row = depRows.get(d.id);
    if (!row) { row = depRow(d.id); depRows.set(d.id, row); }
    const {log_tail, ...rest} = d;
    const st = JSON.stringify([rest, pending.has(d.id)]);
    if (row.stamp !== st) { row.stamp = st; keepFocus(row.body, () => fillDep(row, d)); }
    const log = (log_tail || []).join("\n");
    if (row.log !== log) {
      const pre = row.pre, first = row.log === null, atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;
      row.log = log;
      pre.textContent = log || "No log output yet.";
      text(row.summary, `Log (last ${(log_tail || []).length} lines)`);
      if (atBottom || first) pre.scrollTop = pre.scrollHeight;
    }
  }
  for (const [id, row] of depRows) if (!seen.has(id)) { row.root.remove(); depRows.delete(id); }
  const want = deps.map(d => depRows.get(d.id).root);
  if (host.children.length !== want.length || want.some((n, i) => host.children[i] !== n)) host.append(...want);
}
function fillDep(row, d) {
  const busy = pending.has(d.id), s = d.state;
  const btn = (action, enabled) => el("button", {type: "button", "data-k": `${d.id}:${action}`, class: action === "stop" ? "danger" : "",
    disabled: busy || !enabled, "aria-label": `${cap(action)} ${d.id}`, onclick: () => depAction(d.id, action)}, cap(action));
  const gpuText = (d.gpus || []).length ? d.gpus.map(i => {
    const g = (status.gpus || []).find(x => x.index === i);
    return g ? `${i} (${g.name})` : String(i);
  }).join(", ") : "—";
  const running = ["starting", "ready", "stopping"].includes(s);
  const fact = (label, value, attrs) => el("div", null, el("span", {text: label}), el("b", Object.assign({text: value}, attrs || {})));
  fill(row.body, 
    el("div", {class: "dep-head"},
      el("div", null,
        el("div", {class: "dep-title"}, el("strong", {text: d.id}), tag(s, s), busy ? tag("warn", "working…") : null),
        el("div", {class: "small", text: `${d.model_name || d.model || "?"} · backend ${d.backend || "?"}${d.port ? ` · port ${d.port}` : ""}${d.pid ? ` · pid ${d.pid}` : ""}`})),
      el("div", {class: "controls"},
        btn("start", s === "stopped" || s === "error" || s === "waiting"),
        btn("stop", s !== "stopped"),
        btn("restart", s === "ready" || s === "starting" || s === "error"))),
    el("div", {class: "dep-facts"},
      fact("GPUs", gpuText),
      fact("Slots busy", isNum(d.slots) ? `${d.slots_busy ?? 0} / ${d.slots}` : "—"),
      fact("KV pool free", isNum(d.kv_pool) ? `${isNum(d.kv_free) ? d.kv_free.toLocaleString() : "?"} / ${d.kv_pool.toLocaleString()}` : "—"),
      fact("Uptime", running && isNum(d.started_at) ? dur(Date.now() / 1000 - d.started_at) : "—", running && isNum(d.started_at) ? {"data-started": d.started_at} : null),
      fact("Ready after", secs(d.ready_s)),
      fact("Model", d.model || "—")),
    s === "ready" ? memoryView(d) : null,
    ramView(d, running),
    optionTags(d),
    d.last_error ? el("div", {class: "dep-error", role: "note", text: `Last error: ${errText(d.last_error)}`}) : null);
}
// what lies in video memory and what in RAM: model layers, context memory in total and per agent slot, and what was moved lately
function memoryView(d) {
  const m = d.memory;
  if (!m) return null;
  const inV = m.layers - m.layers_ram, slots = m.slots || [], sum = k => slots.reduce((a, s) => a + s[k], 0);
  const v = sum("vram_tokens"), r = sum("ram_tokens"), rec = m.recent || {}, moved = (rec.in || 0) + (rec.out || 0), gib = b => (b / 1e9).toFixed(b < 1e10 ? 1 : 0);
  const names = {idle: "idle", prompt: "reading", generating: "writing"};
  const slot = s => {
    const all = s.vram_tokens + s.ram_tokens, p = all ? Math.round(100 * s.vram_tokens / all) : 0;
    const where = !all ? "empty" : !s.ram_tokens ? "all in VRAM" : !s.vram_tokens ? "all in RAM" : `${p}% in VRAM, ${100 - p}% in RAM`;
    return el("div", {class: "mem-slot"},
      el("span", {text: `Agent slot ${s.id + 1} · ${names[s.state] || s.state}`}),
      el("div", {class: "mem-bar", role: "img", "aria-label": `Slot ${s.id + 1}: ${where}`}, el("div", {class: "v", style: `width:${p}%`}), el("div", {class: "r", style: `width:${all ? 100 - p : 0}%`})),
      el("span", {text: `${count(s.tokens)} tokens · ${where}`}));
  };
  return el("div", {class: "mem"},
    el("div", null, tag(m.layers_ram ? "warn" : "ok", `${inV} of ${m.layers} layers in VRAM`),
      el("span", {class: "small", text: m.layers_ram ? ` ${m.layers_ram} in RAM: every token reads them over PCIe, so it is slower` : " fully loaded"})),
    m.ngram ? el("div", null, tag(m.ngram.ready ? "ok" : "warn", `N-gram table ${m.ngram.ready ? "100" : Math.min(99, Math.floor(100 * m.ngram.in_ram_bytes / m.ngram.bytes))}% in RAM`),
      el("span", {class: "small", text: m.ngram.ready ? ` ${gib(m.ngram.bytes)} GB, read for every token` : m.ngram.fits ? " still loading from disk: writing is slower until it is done" : ` not enough free RAM for all ${gib(m.ngram.bytes)} GB: writing is slower`})) : null,
    el("div", {class: "small", text: `Context memory in use: ${count(v)} of ${count(m.kv_vram_tokens)} tokens in VRAM, ${count(r)} in RAM${m.kv_ram_limit_tokens ? ` (up to ${count(m.kv_ram_limit_tokens)})` : ""}`}),
    slots.map(slot),
    m.swapped_in_bytes + m.swapped_out_bytes > 0 ? el("div", {class: "small", text: `Moved since start: ${gib(m.swapped_out_bytes)} GB to RAM, ${gib(m.swapped_in_bytes)} GB back${moved ? ` · last ${rec.seconds} s: ${gib(moved)} GB` : ""}`}) : null);
}
// notes from the control program (e.g. a changed default); closed ones are remembered in this browser
function renderNotes() {
  const host = $("notes"); if (!host) return;
  let shut = []; try { shut = JSON.parse(localStorage.getItem("pe-notes-closed") || "[]"); } catch (e) { shut = []; }
  const list = (status.notices || []).filter(n => n && typeof n.id === "string" && !shut.includes(n.id));
  if (JSON.stringify(list.map(n => n.id)) === host.dataset.ids) return;
  host.dataset.ids = JSON.stringify(list.map(n => n.id));
  fill(host, list.map(n => el("div", {class: "note", role: "note"}, el("span", {text: n.text}),
    el("button", {type: "button", class: "link", "aria-label": "Close this note", onclick: () => {
      try { localStorage.setItem("pe-notes-closed", JSON.stringify([...shut, n.id])); } catch (e) { /* private mode: closes until reload */ }
      host.dataset.ids = ""; status.notices = (status.notices || []).filter(x => x.id !== n.id); renderNotes(); }}, "Close"))));
}
// models whose files are on the drive but that no deployment uses
function renderIdle() {
  const host = $("idle"); if (!host) return;
  const list = (status.installed_idle || []).filter(m => m && typeof m.id === "string");
  const s = JSON.stringify(list);
  if (host.dataset.s === s) return;
  host.dataset.s = s;
  if (!list.length) { fill(host, []); return; }
  fill(host, [el("div", {class: "small idle"},
    el("b", {text: "Also installed, not running: "}), el("span", {text: list.map(m => m.name || m.id).join(", ")}),
    el("div", {text: "To run one, open the settings editor below, choose it as the model of a deployment and save. It replaces the model on that card."}))]);
}
// RAM: the check at start (worst case, what stays free, K/V in RAM on/off) and a calm line while context really lies in RAM
function ramView(d, running) {
  const r = d.ram, m = d.memory, gb = x => (+x).toFixed(x < 10 ? 1 : 0);
  if (d.ram_wait) return el("div", {class: "mem"}, tag("warn", "waiting for RAM"), el("span", {class: "small", text: ` ${d.ram_wait}`}));
  if (!running || !r) return null;
  const inRam = m && (m.slots || []).reduce((a, x) => a + (x.ram_tokens || 0), 0);
  return el("div", {class: "mem"},
    el("div", {class: "small", text: `RAM check at start: worst case ${gb(r.worst_gb)} GB, ${gb(Math.max(0, r.left_gb))} GB stay free (${r.verdict})` +
      (r.kv_text ? ` · context in RAM: ${r.kv_text}` : "") + (r.video_text ? ` · video frames: ${r.video_text}` : "")}),
    inRam ? el("div", null, tag("ok", "context in RAM"),
      el("span", {class: "small", text: ` ${count(inRam)} tokens${m.kv_ram_bytes ? ` (${gb(m.kv_ram_bytes / 1e9)} GB reserved` + (r.kv_gb ? ` of ${gb(r.kv_gb)} GB)` : ")") : ""}: a bit slower, no loss`})) : null);
}
// settings: worst case of every deployment in the draft, live while values change (before saving)
let ramTimer = null, ramSeq = 0;
function scheduleRamCheck() {
  clearTimeout(ramTimer);
  ramTimer = setTimeout(async () => {
    const seq = ++ramSeq;
    try {
      const res = await api("/api/ramplan", {deployments: draft.map(cleanDep)});
      if (seq !== ramSeq || !draft) return;
      draft.forEach((d, i) => {
        const box = $(`ed-${i}-ram`), p = (res.plans || []).find(x => x.id === d.id);
        if (!box) return;
        if (!p) { box.replaceChildren(); return; }
        const cls = p.verdict === "refused" ? "bad" : p.verdict === "tight" ? "warn" : "ok";
        box.replaceChildren(tag(cls, p.verdict === "refused" ? "would not start" : p.verdict), el("span", {class: "small", text: ` ${p.message}` +
          (p.kv_text ? ` · context in RAM: ${p.kv_text}` : "") + (p.video_text ? ` · video frames: ${p.video_text}` : "") + ((p.notes || []).length ? ` · ${p.notes.join("; ")}` : "")}));
      });
    } catch (e) { /* the check is advice only; the start checks again */ }
  }, 300);
}
function updateUptimes() {
  const now = Date.now() / 1000;
  for (const n of document.querySelectorAll("[data-started]")) text(n, dur(now - Number(n.dataset.started)));
}
function optionTags(d) {
  const opts = d.options || {};
  const b = findBackend(d.backend);
  const defs = (b && b.options) || [];
  const tags = [];
  for (const [env, v] of Object.entries(opts)) {
    const o = defs.find(x => x.env === env);
    if (o && same(o, v, o.default)) continue;
    tags.push(tag(o && o.experimental ? "exp" : "info", `${o ? o.label || env : env} = ${show(o ? norm(o, v) : v)}`, o ? `${env}${o.description ? ` — ${o.description}` : ""}` : env));
  }
  return tags.length ? el("div", {class: "tags", "aria-label": "Non-default options"}, tags) : null;
}
function ask(title, message, extra, okLabel) {
  const d = $("confirm");
  if (typeof d.showModal !== "function") return Promise.resolve(window.confirm(`${title}\n\n${message}${extra ? `\n${extra}` : ""}`));
  return new Promise(resolve => {
    text("confirm-title", title); text("confirm-text", message); text("confirm-extra", extra || "");
    text("confirm-ok", okLabel || "Confirm");
    d.returnValue = "";
    d.addEventListener("close", () => resolve(d.returnValue === "ok"), {once: true});
    d.showModal();
    d.querySelector("button[value=cancel]").focus();
  });
}
async function depAction(id, action) {
  const d = (status && status.deployments || []).find(x => x.id === id);
  const busy = d && isNum(d.slots_busy) ? d.slots_busy : 0;
  const what = {start: "Start", stop: "Stop", restart: "Restart"}[action];
  const ok = await ask(`${what} deployment ${id}?`,
    `Requests in flight on ${id} are cut${action === "start" ? " if any are still running" : ""}.` +
    (action === "stop" ? " The deployment stays stopped until you start it again." : action === "restart" ? " Saved settings take effect after the restart." : " The model loads onto its cards; this can take a while."),
    busy ? `${busy} slot${busy === 1 ? " is" : "s are"} busy on ${id} right now.` : `No busy slots on ${id} right now.`, what);
  if (!ok) return false;
  pending.add(id); renderDeployments();
  try {
    await api(`/api/deployments/${encodeURIComponent(id)}/${action}`, {});
    flash(`${what} requested for ${id}.`, true);
    return true;
  } catch (e) {
    if (e.code !== 401) flash(`${what} ${id} failed: ${e.message}`);
    return false;
  } finally {
    pending.delete(id);
    await refresh();
  }
}

// ---------- catalog helpers ----------
const listOf = x => Array.isArray(x) ? x : x && typeof x === "object"
  ? Object.entries(x).map(([id, v]) => Object.assign({id}, v && typeof v === "object" ? v : {name: String(v)})) : [];
const cat = () => (settings && settings.catalog) || catalog || {};
const allModels = () => listOf(cat().models);
const allBackends = () => listOf(cat().backends);
const findBackend = id => allBackends().find(b => b.id === id);
const findModel = id => allModels().find(m => m.id === id);
const nameOf = x => x ? x.name || x.label || x.id : "";
const serves = (b, model) => !Array.isArray(b.models) || b.models.includes(model);
const ccList = b => b && b.cc !== undefined && b.cc !== null ? [].concat(b.cc).map(String) : null;
const ccOk = (b, g) => { const l = ccList(b); return !l || l.includes(String(g.cc)); };
const detectedGpus = () => (settings && settings.gpus) || (status && status.gpus) || [];
const PARAMS = {
  pool_tokens: {label: "Context memory (tokens)", type: "number", hint: "Memory for conversations, shared by all requests."},
  slots: {label: "Requests at the same time", type: "number", hint: "Requests served at the same time."},
  ctx_per_slot: {label: "Context per slot (tokens)", type: "number", hint: "Maximum context of one request."},
  vision: {label: "Image input", type: "bool", hint: "Load the image encoder."},
};
function paramsOf(b) {
  if (!b || b.params === undefined || b.params === null) return [{name: "pool_tokens"}, {name: "slots"}];
  if (Array.isArray(b.params)) return b.params.map(p => typeof p === "string" ? {name: p} : p);
  return Object.entries(b.params).map(([name, v]) => Object.assign({name}, v && typeof v === "object" ? v : {default: v}));
}
const choicesOf = o => (o.choices || o.values || []).map(c => c && typeof c === "object" ? {value: c.value, label: c.label || String(c.value)} : {value: c, label: String(c)});
function norm(o, v) {
  if (v === undefined || v === null || v === "") return null;
  if (o.type === "bool") return v === true || v === 1 || v === "1" || v === "true" || v === "on" || v === "yes";
  if (o.type === "number") { const n = Number(v); return Number.isFinite(n) ? n : null; }
  return String(v);
}
// "Enter a number from 0.05 to 0.9 (default 0.2)." and what an empty field means
function rangeText(o) {
  const unit = o.unit ? ` ${o.unit}` : "", has = isNum(o.min) && isNum(o.max);
  const def = o.default !== undefined && o.default !== null && o.default !== "" ? ` Default: ${isNum(Number(o.default)) ? Number(o.default).toLocaleString() : o.default}.` : "";
  return `${has ? `Enter a number from ${o.min.toLocaleString()} to ${o.max.toLocaleString()}${unit}.` : `Enter a number${unit ? ` (${o.unit})` : ""}.`}${o.empty ? ` Empty: ${o.empty}.` : ""}${def}`;
}
const same = (o, a, b) => norm(o, a) === norm(o, b);
const optValue = (d, o) => d.options && Object.prototype.hasOwnProperty.call(d.options, o.env) ? d.options[o.env] : o.default;

// ---------- settings editor ----------
const NUM_KEYS = ["pool_tokens", "slots", "ctx_per_slot"];
function cleanDep(d) {
  const out = clone(d);
  out.gpus = [...new Set((d.gpus || []).map(Number))].sort((a, b) => a - b);
  out.enabled = d.enabled !== false;
  for (const k of NUM_KEYS) if (out[k] === null || out[k] === "" || out[k] === undefined || (typeof out[k] === "number" && !Number.isFinite(out[k]))) delete out[k];
  const b = findBackend(d.backend), opts = {};
  for (const [env, v] of Object.entries(d.options || {})) {
    const o = b && (b.options || []).find(x => x.env === env);
    const nv = o ? norm(o, v) : v;
    if (nv !== null) opts[env] = nv;
  }
  out.options = opts;
  return out;
}
function canon(deps) {
  return JSON.stringify(stable((deps || []).map(d => {
    const c = cleanDep(d);
    const b = findBackend(c.backend);
    for (const [env, v] of Object.entries(c.options)) {
      const o = b && (b.options || []).find(x => x.env === env);
      if (o && same(o, v, o.default)) delete c.options[env];
    }
    if (!c.vision) delete c.vision;
    return c;
  })));
}
function isDirty() { return draft !== null && canon(draft) !== savedCanon; }
function updateDirty() {
  const dirty = isDirty();
  $("dirty").hidden = !dirty;
  $("save").disabled = !dirty;
  $("discard").disabled = !dirty;
  text("save-state", dirty ? "Changes are not saved yet." : "The editor matches the saved configuration.");
}
function adoptSettings(s) {
  settings = s || {};
  catalog = settings.catalog || catalog;
  savedDeps = clone((settings.config && settings.config.deployments) || []);
  draft = clone(savedDeps);
  savedCanon = canon(savedDeps);
}
async function openEditor() {
  $("settings-load").disabled = true;
  try {
    adoptSettings(await api("/api/settings"));
    saveResult = null;
    $("settings").hidden = false; $("settings-closed").hidden = true;
    $("settings-load").hidden = true; $("settings-reload").hidden = false;
    renderRecs(); renderEditor(); renderSaveResult();
  } catch (e) {
    if (e.code !== 401) flash(`Could not load settings: ${e.message}`);
  } finally { $("settings-load").disabled = false; }
}
$("settings-load").onclick = openEditor;
$("settings-reload").onclick = async () => {
  if (isDirty() && !await ask("Reload settings?", "Your unsaved changes in the editor are discarded.", "", "Reload")) return;
  await openEditor();
};
$("discard").onclick = async () => {
  if (!await ask("Discard changes?", "The editor goes back to the saved configuration.", "", "Discard")) return;
  draft = clone(savedDeps); renderEditor();
};
$("add-dep").onclick = () => {
  const d = newDep();
  draft.push(d); renderEditor();
  const n = $(`ed-${draft.length - 1}-id`); if (n) { n.focus(); n.select(); }
};
$("save").onclick = save;

function newDep() {
  let n = draft.length + 1;
  while (draft.some(d => d.id === `dep-${n}`)) n++;
  const m = allModels()[0];
  const b = m ? allBackends().find(x => serves(x, m.id)) : allBackends()[0];
  return {id: `dep-${n}`, model: m ? m.id : "", backend: b ? b.id : "", gpus: [], enabled: true, options: {}};
}
// For a new model, prefer a backend that fits the cards already chosen, so the GPU selection survives.
function pickBackend(d) {
  const fit = allBackends().filter(x => serves(x, d.model));
  const gs = (d.gpus || []).map(i => detectedGpus().find(x => x.index === i)).filter(Boolean);
  const ccFit = b => gs.every(g => ccOk(b, g));
  return fit.find(b => ccFit(b) && (!b.gpu_count || b.gpu_count === gs.length)) || fit.find(ccFit) || fit[0];
}
function switchBackend(d, id) {
  d.backend = id;
  const b = findBackend(id);
  if (!b) return;
  const envs = new Set((b.options || []).map(o => o.env));
  d.options = Object.fromEntries(Object.entries(d.options || {}).filter(([k]) => envs.has(k)));
  d.gpus = (d.gpus || []).filter(i => { const g = detectedGpus().find(x => x.index === i); return !g || ccOk(b, g); });
  const keep = new Set(paramsOf(b).map(p => p.name));
  for (const k of [...NUM_KEYS, "vision"]) if (!keep.has(k)) delete d[k];
}
function renderEditor() {
  const host = $("editor");
  keepFocus(host, () => host.replaceChildren(...(draft.length ? draft.map(depEditor)
    : [el("div", {class: "empty"}, el("strong", {text: "No deployments"}), "Add one, or apply a recommendation above.")])));
  updateWarnings(); updateDirty();
}
function field(id, label, control, hint) {
  return el("div", {class: "field"}, el("label", {for: id, text: label}), control, hint ? el("span", {class: "small", text: hint}) : null);
}
function switchCtl(id, k, checked, label, onchange) {
  const cb = el("input", {type: "checkbox", id, "data-k": k, checked});
  cb.onchange = () => onchange(cb.checked);
  return el("label", {class: "switch", for: id}, cb, el("span", {text: label}));
}
function depEditor(d, i) {
  const b = findBackend(d.backend);
  const live = status && (status.deployments || []).find(x => x.id === d.id);
  const box = el("div", {class: `editor-dep${d.enabled === false ? " disabled-dep" : ""}`, id: `ed-${i}`, role: "group", "aria-label": `Deployment ${d.id || i + 1}`});

  const idIn = el("input", {id: `ed-${i}-id`, "data-k": `${i}:id`, value: d.id || "", autocomplete: "off", spellcheck: "false"});
  idIn.oninput = () => { d.id = idIn.value.trim(); changed(); };
  const reset = el("button", {type: "button", class: "link", "data-k": `${i}:reset`, onclick: () => { resetRecommended(d); renderEditor(); }}, "Reset options to recommended");
  const remove = el("button", {type: "button", class: "danger", "data-k": `${i}:remove`, onclick: () => { draft.splice(i, 1); renderEditor(); }}, "Remove");
  box.append(el("div", {class: "ed-head"},
    el("div", {class: "field", style: "min-width:180px"}, el("label", {for: idIn.id, text: "Deployment ID"}), idIn),
    el("div", {class: "controls"},
      live ? tag(live.state, `now ${live.state}`) : tag("", "not running"),
      switchCtl(`ed-${i}-en`, `${i}:en`, d.enabled !== false, "Enabled", v => { d.enabled = v; box.classList.toggle("disabled-dep", !v); changed(); }),
      reset, remove)));

  // model + backend
  const models = allModels();
  const mSel = el("select", {id: `ed-${i}-model`, "data-k": `${i}:model`},
    models.map(m => el("option", {value: m.id, text: nameOf(m)})),
    findModel(d.model) ? null : el("option", {value: d.model || "", text: `${d.model || "(none)"} — unknown`}));
  mSel.value = d.model || "";
  mSel.onchange = () => {
    d.model = mSel.value;
    const cur = findBackend(d.backend);
    if (!cur || !serves(cur, d.model)) { const nb = pickBackend(d); if (nb) switchBackend(d, nb.id); }
    renderEditor();
  };
  const fit = allBackends().filter(x => serves(x, d.model));
  const bSel = el("select", {id: `ed-${i}-backend`, "data-k": `${i}:backend`},
    fit.map(x => el("option", {value: x.id, text: backendLabel(x)})),
    fit.some(x => x.id === d.backend) ? null : el("option", {value: d.backend || "", text: `${d.backend || "(none)"} — does not serve this model`}));
  bSel.value = d.backend || "";
  bSel.onchange = () => { switchBackend(d, bSel.value); renderEditor(); };
  const m = findModel(d.model);
  const grid = el("div", {class: "ed-grid"},
    field(mSel.id, "Model", mSel, m && (m.description || m.file || m.path) ? String(m.description || m.file || m.path) : null),
    field(bSel.id, "Backend", bSel, b && b.description ? b.description : null));
  for (const p of paramsOf(b)) {
    const lim = (b && b.limits && b.limits[p.name]) || [];
    const meta = Object.assign({}, PARAMS[p.name] || {}, {min: lim[0], max: lim[1], default: b && b.defaults ? b.defaults[p.name] : undefined}, p);
    const help = (b && b.param_help && b.param_help[p.name]) || meta.hint || meta.description || "";
    const type = meta.type || (typeof meta.default === "boolean" ? "bool" : "number");
    const id = `ed-${i}-p-${p.name}`;
    if (type === "bool") {
      grid.append(el("div", {class: "field"}, el("span", {class: "flabel", text: meta.label || p.name}),
        switchCtl(id, `${i}:p:${p.name}`, Boolean(d[p.name] ?? meta.default), meta.hint || meta.description || "on", v => { d[p.name] = v; changed(); })));
    } else {
      const inp = el("input", {type: "number", id, "data-k": `${i}:p:${p.name}`, min: meta.min, max: meta.max, step: meta.step || 1, inputmode: "numeric",
        value: isNum(d[p.name]) ? String(d[p.name]) : "", placeholder: meta.default !== undefined ? `default ${meta.default}` : "backend default"});
      inp.oninput = () => { const v = inp.value.trim(); d[p.name] = v === "" ? null : Number(v); changed(); };
      grid.append(field(id, meta.label || p.name, inp, `${rangeText(meta)} ${help}`));
    }
  }
  box.append(grid);

  // GPUs
  const gpus = detectedGpus();
  const gfs = el("fieldset", null, el("legend", {text: `GPUs${b && b.gpu_count ? ` — ${nameOf(b)} uses ${b.gpu_count} card${b.gpu_count === 1 ? "" : "s"}` : ""}${ccList(b) ? `, compute capability ${ccList(b).join(" or ")}` : ""}`}));
  const pick = el("div", {class: "gpu-pick"});
  if (!gpus.length) pick.append(el("span", {class: "small", text: "No GPUs detected."}));
  for (const g of gpus) {
    const ok = ccOk(b, g), checked = (d.gpus || []).includes(g.index);
    const others = draft.filter((x, j) => j !== i && x.enabled !== false && (x.gpus || []).includes(g.index)).map(x => x.id || "(unnamed)");
    const why = !ok ? `${nameOf(b)} needs compute capability ${ccList(b).join(" or ")}; this card is ${g.cc}.`
      : others.length ? `Also selected by ${others.join(", ")}.` : "";
    const id = `ed-${i}-g-${g.index}`;
    const cb = el("input", {type: "checkbox", id, "data-k": `${i}:g:${g.index}`, checked, disabled: !ok && !checked, "aria-describedby": why ? `${id}-why` : null});
    cb.onchange = () => {
      const set = new Set(d.gpus || []);
      if (cb.checked) set.add(g.index); else set.delete(g.index);
      d.gpus = [...set].sort((a, c) => a - c);
      renderEditor();
    };
    pick.append(el("label", {for: id}, cb, el("span", null,
      el("span", {text: `GPU ${g.index} · ${g.name || "?"} · cc ${g.cc ?? "?"} · ${gb(g.mem_total_mb)} GB`}),
      why ? el("span", {class: "why", id: `${id}-why`, text: ` — ${why}`}) : null)));
  }
  gfs.append(pick);
  box.append(gfs);

  // options
  const ofs = el("fieldset", null, el("legend", {text: "Options"}));
  const opts = (b && b.options) || [];
  const list = el("div", {class: "opts"});
  if (!b) list.append(el("span", {class: "small", text: "Pick a backend to see its options."}));
  else if (!opts.length) list.append(el("span", {class: "small", text: "This backend has no tunable options."}));
  for (const o of opts) list.append(optionEditor(d, i, o));
  ofs.append(list);
  box.append(ofs);

  box.append(el("ul", {class: "warn-list", id: `ed-${i}-warn`, "aria-live": "polite"}));
  box.append(el("div", {class: "mem", id: `ed-${i}-ram`, "aria-live": "polite"}));
  return box;
}
function backendLabel(b) {
  const bits = [nameOf(b)];
  if (b.gpu_count) bits.push(`${b.gpu_count} GPU${b.gpu_count === 1 ? "" : "s"}`);
  if (ccList(b)) bits.push(`cc ${ccList(b).join("/")}`);
  return bits.join(" · ");
}
function optionEditor(d, i, o) {
  const id = `ed-${i}-o-${o.env}`, k = `${i}:o:${o.env}`;
  const badges = el("span", {class: "tags"});
  const set = v => {
    d.options = d.options || {};
    if (v === null) delete d.options[o.env]; else d.options[o.env] = v;
    paintBadges(badges, o, optValue(d, o)); changed();
  };
  let ctl;
  const v = optValue(d, o);
  if (o.type === "bool") {
    ctl = el("input", {type: "checkbox", id, "data-k": k, checked: Boolean(norm(o, v))});
    ctl.onchange = () => set(ctl.checked);
  } else if (o.type === "number") {
    ctl = el("input", {type: "number", id, "data-k": k, min: o.min, max: o.max, step: o.step || "any", value: norm(o, v) === null ? "" : String(norm(o, v)),
      placeholder: o.default !== undefined ? String(o.default) : ""});
    ctl.oninput = () => { const s = ctl.value.trim(); if (s === "") set(null); else if (Number.isFinite(Number(s))) set(Number(s)); };
  } else {
    const ch = choicesOf(o);
    ctl = el("select", {id, "data-k": k}, ch.map(c => el("option", {value: String(c.value), text: c.label})));
    if (!ch.some(c => String(c.value) === String(v ?? ""))) ctl.append(el("option", {value: String(v ?? ""), text: show(v)}));
    ctl.value = String(v ?? "");
    ctl.onchange = () => { const c = ch.find(x => String(x.value) === ctl.value); set(c ? c.value : ctl.value); };
  }
  ctl.setAttribute("aria-describedby", `${id}-desc`);
  paintBadges(badges, o, v);
  const descBits = [];
  if (o.description) descBits.push(el("p", {text: o.description}));
  if (o.type === "number") descBits.push(el("p", null, el("b", {text: "Value: "}), rangeText(o)));
  if (o.change) descBits.push(el("p", {text: o.change}));
  if (o.effect) descBits.push(el("p", null, el("b", {text: "Effect: "}), o.effect));
  if (o.quality) descBits.push(el("p", null, el("b", {text: "Quality: "}), o.quality));
  if (o.type !== "number") descBits.push(el("p", {text: `Default: ${show(norm(o, o.default))}${o.recommended !== undefined ? ` · Recommended: ${show(norm(o, o.recommended))}` : ""}`}));
  return el("div", {class: `opt${o.experimental ? " is-exp" : ""}`},
    el("div", {class: "opt-head"}, el("label", {for: id, text: o.label || o.env}), el("span", {class: "opt-env", text: o.env}), badges),
    el("div", {class: "opt-ctl"}, ctl),
    el("div", {class: "opt-desc", id: `${id}-desc`}, descBits));
}
function paintBadges(host, o, v) {
  fill(host,
    o.recommended !== undefined && same(o, v, o.recommended) ? tag("good", "Recommended") : null,
    o.experimental ? tag("exp", "Experimental") : null,
    same(o, v, o.default) ? null : tag("info", "changed from default"));
}
function resetRecommended(d) {
  const b = findBackend(d.backend);
  d.options = {};
  for (const o of (b && b.options) || []) if (o.recommended !== undefined) d.options[o.env] = o.recommended;
}
function changed() { updateWarnings(); updateDirty(); }
function warningsFor(d, i) {
  const w = [], b = findBackend(d.backend), m = findModel(d.model), on = d.enabled !== false;
  if (!d.id) w.push(["bad", "Give this deployment an ID."]);
  else if (!/^[A-Za-z0-9._-]+$/.test(d.id)) w.push(["bad", "IDs may use letters, digits, dot, dash and underscore only."]);
  else if (draft.some((x, j) => j !== i && x.id === d.id)) w.push(["bad", `Another deployment is also called ${d.id}.`]);
  if (!m) w.push(["bad", `Unknown model ${d.model || "(none)"}.`]);
  if (!b) w.push(["bad", `Unknown backend ${d.backend || "(none)"}.`]);
  else {
    if (m && !serves(b, d.model)) w.push(["bad", `${nameOf(b)} does not serve ${nameOf(m)}.`]);
    const n = (d.gpus || []).length;
    if (b.gpu_count && n !== b.gpu_count) w.push([on ? "bad" : "", `${nameOf(b)} needs ${b.gpu_count} GPU${b.gpu_count === 1 ? "" : "s"}; ${n} selected.`]);
    for (const gi of d.gpus || []) {
      const g = detectedGpus().find(x => x.index === gi);
      if (!g) w.push(["bad", `GPU ${gi} is not detected on this host.`]);
      else if (!ccOk(b, g)) w.push(["bad", `GPU ${gi} (${g.name}) has compute capability ${g.cc}; ${nameOf(b)} needs ${ccList(b).join(" or ")}.`]);
    }
    for (const o of b.options || []) if (o.experimental && !same(o, optValue(d, o), o.default))
      w.push(["", `Experimental: ${o.label || o.env} is not at its default${o.quality ? ` (${o.quality})` : ""}.`]);
  }
  if (on) for (const gi of d.gpus || []) {
    const others = draft.filter((x, j) => j !== i && x.enabled !== false && (x.gpus || []).includes(gi)).map(x => x.id || "(unnamed)");
    if (others.length) w.push(["bad", `GPU ${gi} is also used by ${others.join(", ")}. Only one enabled deployment can use a card.`]);
  }
  return w;
}
function updateWarnings() {
  draft.forEach((d, i) => {
    const ul = $(`ed-${i}-warn`);
    if (ul) ul.replaceChildren(...warningsFor(d, i).map(([cls, msg]) => el("li", {class: cls, text: msg})));
  });
  const g = [];
  if (draft.length && !draft.some(d => d.enabled !== false)) g.push(["", "No deployment is enabled: the engine will serve nothing."]);
  $("global-warn").replaceChildren(...g.map(([cls, msg]) => el("li", {class: cls, text: msg})));
  scheduleRamCheck();
}

// recommendations
function renderRecs() {
  const recs = (settings && settings.recommendations) || [];
  const host = $("recs");
  if (!recs.length) { host.replaceChildren(el("span", {class: "small", text: "No recommendations for the detected cards."})); return; }
  host.replaceChildren(...recs.map(r => {
    const gpus = [].concat(r.gpus || []);
    const gnames = gpus.map(i => { const g = detectedGpus().find(x => x.index === i); return g ? `GPU ${i} ${g.name}` : `GPU ${i}`; });
    const perf = r.perf && typeof r.perf === "object" ? Object.entries(r.perf).map(([k, v]) => `${k}: ${show(v)}`).join(" · ") : r.perf;
    const opts = Object.entries(r.options || {}).map(([k, v]) => {
      const o = (findBackend(r.backend)?.options || []).find(x => x.env === k);
      return tag(o && o.experimental ? "exp" : "info", `${o ? o.label || k : k} = ${show(v)}`, k);
    });
    return el("div", {class: "rec"},
      el("div", null,
        el("div", {class: "tags"}, gnames.map(n => tag("info", n))),
        el("div", {style: "margin-top:6px"}, el("strong", {text: `${nameOf(findModel(r.model)) || r.model} on ${nameOf(findBackend(r.backend)) || r.backend}`})),
        r.reason ? el("p", {text: r.reason}) : null,
        perf ? el("p", {class: "dim", text: `Performance: ${perf}`}) : null,
        opts.length ? el("div", {class: "tags", style: "margin-top:6px"}, opts) : null),
      el("button", {type: "button", onclick: () => applyRec(r), "aria-label": `Apply recommendation: ${nameOf(findModel(r.model)) || r.model} on ${gnames.join(" and ")}`}, "Apply this"));
  }));
}
function applyRec(r) {
  const gpus = [].concat(r.gpus || []).map(Number).sort((a, b) => a - b);
  const key = JSON.stringify(gpus);
  let t = draft.find(d => JSON.stringify([...(d.gpus || [])].sort((a, b) => a - b)) === key)
    || draft.find(d => (d.gpus || []).some(g => gpus.includes(g)));
  if (!t) { t = newDep(); draft.push(t); }
  t.model = r.model; t.backend = r.backend; t.gpus = gpus; t.options = clone(r.options || {}); t.enabled = true;
  for (const k of [...NUM_KEYS, "vision"]) if (r[k] !== undefined) t[k] = r[k];
  renderEditor();
  const i = draft.indexOf(t), box = $(`ed-${i}`);
  if (box) { box.scrollIntoView({behavior: "smooth", block: "start"}); const n = $(`ed-${i}-model`); if (n) n.focus({preventScroll: true}); }
  text("save-state", `Recommendation applied to ${t.id}. Review it and press Save.`);
}

// saving
async function save() {
  const body = {deployments: draft.map(cleanDep)};
  $("save").disabled = true;
  text("save-state", "Saving…");
  let res;
  try { res = await api("/api/settings", body); }
  catch (e) {
    if (e.code === 401) return;
    res = e.body && (Array.isArray(e.body.errors) || e.body.ok === false) ? e.body : {ok: false, errors: [e.message], restart: []};
  }
  saveResult = {ok: Boolean(res.ok), errors: res.errors || [], restart: res.restart || [], done: new Set()};
  if (saveResult.ok) {
    try { adoptSettings(await api("/api/settings")); }
    catch (_) { savedDeps = clone(body.deployments); savedCanon = canon(savedDeps); }
    renderRecs(); renderEditor();
  } else updateDirty();
  renderSaveResult();
  text("save-state", saveResult.ok ? "Saved." : "Not saved: see the errors above.");
}
function renderSaveResult() {
  const host = $("save-result");
  if (!saveResult) { host.replaceChildren(); return; }
  const parts = [];
  if (saveResult.errors.length) {
    parts.push(el("div", {class: "notice"}, el("strong", {text: saveResult.ok ? "Saved with warnings:" : "The engine rejected these settings:"}),
      el("ul", {class: "result-errors"}, saveResult.errors.map(e => el("li", {text: errText(e)})))));
  } else if (saveResult.ok) parts.push(el("div", {class: "notice ok", text: "Settings saved."}));
  if (saveResult.ok && saveResult.restart.length) {
    parts.push(el("div", {class: "notice", style: "background:var(--pe-amber-soft);color:var(--pe-amber-text)"},
      el("strong", {text: "These deployments need a restart to use the new settings:"}),
      el("ul", {class: "restart-list"}, saveResult.restart.map(id => {
        const done = saveResult.done.has(id);
        return el("li", null, el("span", {class: "mono", text: id}),
          done ? tag("ok", "restart requested")
            : el("button", {type: "button", "data-k": `rs:${id}`, onclick: async () => {
              if (await depAction(id, "restart")) { saveResult.done.add(id); renderSaveResult(); }
            }}, "Restart now"));
      }))));
  }
  keepFocus(host, () => fill(host, parts));
}

// ---------- requests ----------
function renderRequests() {
  const query = $("search").value.toLowerCase(), filter = $("filter").value;
  const visible = records.filter(r => `${r.id} ${r.path} ${r.model} ${r.deployment}`.toLowerCase().includes(query)
    && (filter === "all" || (filter === "active" ? active(r) : r.state === filter)));
  const next = JSON.stringify([visible, selected]);
  if (stamps.requests === next) return;
  stamps.requests = next;
  const host = $("requests");
  const focusId = document.activeElement && document.activeElement.dataset.request;
  host.replaceChildren();
  if (!visible.length) host.append(el("div", {class: "empty", text: records.length ? "No matching requests." : "No requests yet. API calls appear here automatically."}));
  for (const r of visible) {
    const b = el("button", {type: "button", class: `request${selected === r.id ? " selected" : ""}`, "aria-pressed": String(selected === r.id), "aria-label": `Request ${r.id}, ${r.state}`},
      el("div", {class: "row"}, el("span", {text: isNum(r.started_at) ? new Date(r.started_at * 1000).toLocaleTimeString() : "—"}), tag(r.state, r.state)),
      el("div", {class: "endpoint", text: `POST ${r.path}`}),
      el("div", {class: "small", text: `${r.id} · ${secs(r.wallclock_s)} · ${r.deployment || "unrouted"}${r.model ? ` · ${r.model}` : ""} · ${r.stream ? "stream" : "JSON"}${r.http_status ? ` · HTTP ${r.http_status}` : ""}`}));
    b.dataset.request = r.id;
    b.onclick = async () => { selected = r.id; detail = null; detailStamp = ""; renderRequests(); await refreshDetail(); };
    host.append(b);
    if (focusId === r.id) b.focus({preventScroll: true});
  }
}
async function refreshDetail() {
  const id = selected;
  const summary = records.find(r => r.id === id);
  if (!summary) {
    selected = detail = null; detailStamp = "";
    $("selection").hidden = true; $("no-selection").hidden = false;
    return;
  }
  const st = JSON.stringify(summary);
  if (detail && detail.id === id && st === detailStamp && !active(summary)) return;
  let value;
  try { value = await api(`/api/requests?id=${encodeURIComponent(id)}`); } catch (e) { if (e.code !== 401) notice(e.message); return; }
  if (selected !== id) return;
  detail = value; detailStamp = st;
  $("selection").hidden = false; $("no-selection").hidden = true;
  text("detail-title", `${value.id} · ${value.path}`);
  text("detail-status", value.state); $("detail-status").className = `tag ${value.state}`;
  text("detail-time", isNum(value.started_at) ? new Date(value.started_at * 1000).toLocaleString() : "");
  text("d-wall", secs(value.wallclock_s ?? (isNum(value.started_at) ? Date.now() / 1000 - value.started_at : null)));
  text("d-queue", secs(value.queue_s)); text("d-first", secs(value.first_token_s));
  text("d-prompt", value.usage?.prompt_tokens ?? value.usage?.input_tokens ?? value.timings?.prompt_n ?? "—");
  text("d-output", value.usage?.completion_tokens ?? value.usage?.output_tokens ?? value.timings?.predicted_n ?? "—");
  const dr = decodeRate(value.timings), pr = prefillRate(value.timings);
  text("d-decode", isNum(dr) ? `${rate(dr)} t/s` : "—"); text("d-prefill", isNum(pr) ? `${rate(pr)} t/s` : "—");
  text("d-dep", value.deployment || "—"); text("d-model", value.model || "—");
  text("d-format", value.response_format ? (typeof value.response_format === "string" ? value.response_format : value.response_format.type || "custom") : "text");
  $("detail-error").hidden = !value.error; text("detail-error", errText(value.error));
  content();
}
function content() {
  if (!detail) return;
  let value = detail[pane];
  if (value && typeof value === "object") value = JSON.stringify(value, null, 2);
  if (!value) value = pane === "response" && detail.stream ? "Streaming response: see Output, and the request error if any." : "No content.";
  if (pane === "output" || pane === "response" || pane === "input") { try { value = JSON.stringify(JSON.parse(value), null, 2); } catch (_) {} }
  text("content", value);
  const note = pane === "output" && detail.error ? "Raw model output kept for diagnosis. The API returned an error."
    : pane === "input" ? "Original request body." : pane === "output" ? "Model answer. JSON is formatted here for readability."
    : pane === "reasoning" ? "Separate reasoning content, when the model produced it." : "API response body.";
  text("content-note", note + (detail[`${pane}_truncated`] ? " The monitor's copy is truncated; the API response was not shortened." : ""));
}
$("search").oninput = renderRequests;
$("filter").onchange = renderRequests;
const tabs = [...document.querySelectorAll("[role=tab]")];
function selectTab(t, focus) {
  pane = t.dataset.pane;
  for (const x of tabs) { const on = x === t; x.setAttribute("aria-selected", String(on)); x.tabIndex = on ? 0 : -1; }
  $("content").setAttribute("aria-labelledby", t.id);
  if (focus) t.focus();
  content();
}
tabs.forEach((t, i) => {
  t.onclick = () => selectTab(t, false);
  t.onkeydown = e => {
    const n = e.key === "ArrowRight" ? (i + 1) % tabs.length : e.key === "ArrowLeft" ? (i - 1 + tabs.length) % tabs.length
      : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : -1;
    if (n >= 0) { e.preventDefault(); selectTab(tabs[n], true); }
  };
});
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("content").textContent); text("copy", "Copied"); setTimeout(() => text("copy", "Copy"), 1500); }
  catch (_) { flash("Clipboard unavailable; select the text to copy it."); }
};
window.addEventListener("beforeunload", e => { if (isDirty()) { e.preventDefault(); e.returnValue = ""; } });

// ---------- start ----------
if (apiKey) { $("gate").hidden = true; notice("Connecting…", "info"); }
else showGateOnly("");
poll();
