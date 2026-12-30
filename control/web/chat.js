/* SPDX-License-Identifier: MPL-2.0 */ "use strict";
// Chat panel: a quick check that a model answers. Uses the page's API key and /v1/chat/completions (streamed).
// The conversation lives in memory only. Model text is only ever set through textContent.
// Loaded after monitor.js and uses its globals: $, el, fill, tag, apiKey, status, isNum, unauthorized.
(() => {
  const S = {history: [], busy: false, ctrl: null, model: "", modelsStamp: ""};
  const box = $("chat-log"), sel = $("chat-model"), input = $("chat-input"), send = $("chat-send"), stop = $("chat-stop"), clear = $("chat-clear"), note = $("chat-note");

  const fmt = (n, d = 1) => (isNum(n) ? n.toFixed(d) : "—");
  const setNote = (msg, kind) => { note.textContent = msg || ""; note.className = `small chat-note${kind ? " " + kind : ""}`; };

  // ---- models: every configured deployment, ready ones selectable
  function models() {
    const deps = (status && status.deployments) || [];
    return deps.filter(d => d.enabled !== false).map(d => ({id: d.model, name: d.model_name || d.model, dep: d.id, state: d.state}));
  }
  function renderModels() {
    const list = models(), stamp = JSON.stringify(list);
    if (stamp !== S.modelsStamp) {
      S.modelsStamp = stamp;
      const keep = sel.value || S.model;
      fill(sel, list.length ? list.map(m => el("option", {value: m.id, text: m.state === "ready" ? `${m.name} · ${m.dep}` : `${m.name} · ${m.dep} (${m.state})`}))
                            : [el("option", {value: "", text: "No deployments"})]);
      const pick = list.find(m => m.id === keep) || list.find(m => m.state === "ready") || list[0];
      if (pick) sel.value = pick.id;
    }
    updateButtons();
  }
  function current() { return models().find(m => m.id === sel.value); }
  function updateButtons() {
    const m = current();
    send.disabled = S.busy || !m || !input.value.trim();
    stop.disabled = !S.busy;
    clear.disabled = S.busy || !S.history.length;
    if (!S.busy && !note.dataset.keep) {
      if (!m) setNote("No model to chat with: configure a deployment in the settings below.");
      else if (m.state === "stopped" || m.state === "error") setNote(`${m.name} is ${m.state}: start it under Deployments first.`, "warn");
      else if (m.state !== "ready") setNote(`${m.name} is ${m.state}. A message waits up to 90 s for it.`, "warn");
      else if (note.classList.contains("warn")) setNote("");
    }
  }

  // ---- following the end: a view follows new text while it is at its end; a person who scrolls up stays where they are
  const atEnd = e => e.scrollHeight - e.scrollTop - e.clientHeight < 40;
  const follow = e => { e._stick = atEnd(e); e.addEventListener("scroll", () => { e._stick = atEnd(e); }); return e; };   // growing text fires no scroll event
  const keep = e => { if (e && e._stick !== false) e.scrollTop = e.scrollHeight; };
  follow(box);

  // ---- rendering
  function bubble(role) {
    const body = el("div", {class: "chat-text"});
    const node = el("div", {class: `chat-msg ${role}`}, el("div", {class: "chat-role small", text: role === "user" ? "You" : "Model"}), body);
    box.append(node);
    if (box.querySelector(".chat-empty")) box.querySelector(".chat-empty").remove();
    box.scrollTop = box.scrollHeight; box._stick = true;   // a new message: back to the end
    return {node, body};
  }
  function emptyState() {
    if (!box.children.length) box.append(el("div", {class: "chat-empty small", text: "Pick a model, type a message and press Send (or Ctrl+Enter). The chat is not saved; it is gone when you reload the page."}));
  }

  // ---- sending
  async function sendMessage() {
    const m = current(), msg = input.value.trim();
    if (!m || !msg || S.busy) return;
    S.busy = true; S.model = m.id; delete note.dataset.keep; setNote(`Waiting for ${m.name}…`);
    input.value = "";
    S.history.push({role: "user", content: msg});
    bubble("user").body.textContent = msg;
    const out = bubble("assistant");
    const think = el("details", {class: "chat-think", hidden: true}, el("summary", {text: "Thinking"}), follow(el("div", {class: "chat-think-text"})));
    const thinkText = think.querySelector(".chat-think-text");
    out.node.insertBefore(think, out.body);
    const meta = el("div", {class: "chat-meta small"});
    out.node.append(meta);
    updateButtons();

    S.ctrl = new AbortController();
    const t0 = performance.now(); let tFirst = 0, answer = "", reasoning = "", usage = null, timings = null, finish = null, failed = "";
    try {
      const res = await fetch("/v1/chat/completions", {
        method: "POST", signal: S.ctrl.signal, cache: "no-store",
        headers: {"Content-Type": "application/json", Authorization: `Bearer ${apiKey}`},
        body: JSON.stringify({model: m.id, stream: true, stream_options: {include_usage: true}, max_tokens: 4096, messages: S.history}),
      });
      if (res.status === 401) { unauthorized(); throw new Error("The API key was rejected."); }
      if (!res.ok) {
        let msgErr = `HTTP ${res.status}`;
        try { const j = JSON.parse(await res.text()); const e = j && j.error; msgErr = (e && (e.message || (typeof e === "string" ? e : ""))) || msgErr; } catch (_) {}
        if (res.status === 503) msgErr += ". The model is starting, restarting or stopped; try again in a moment.";
        if (res.status === 404) msgErr += ". This model is not served right now.";
        throw new Error(msgErr);
      }
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "";
      const onEvent = data => {
        if (data === "[DONE]") return;
        let j; try { j = JSON.parse(data); } catch (_) { return; }
        if (j.error) { failed = (j.error.message || String(j.error)); return; }
        if (j.usage) usage = j.usage;
        if (j.timings) timings = j.timings;
        const c = j.choices && j.choices[0];
        if (!c) return;
        const d = c.delta || {};
        const r = d.reasoning_content || d.reasoning || "", t = d.content || "";
        if ((r || t) && !tFirst) { tFirst = performance.now(); setNote(`${m.name} is answering…`); }
        if (r) { reasoning += r; think.hidden = false; thinkText.textContent = reasoning; keep(thinkText); if (!answer) think.open = true; }
        if (t) { if (!answer && think.open) think.open = false; answer += t; out.body.textContent = answer; }
        if (c.finish_reason) finish = c.finish_reason;
        keep(box);
      };
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).replace(/\r$/, ""); buf = buf.slice(i + 1);
          if (line.startsWith("data:")) onEvent(line.slice(5).trim());
        }
      }
      if (failed) throw new Error(failed);
    } catch (e) {
      if (e.name === "AbortError") failed = "stopped";
      else failed = e.message || String(e);
    }
    const t1 = performance.now();
    if (answer) S.history.push({role: "assistant", content: answer});
    else if (failed !== "stopped") S.history.pop();          // nothing came back: do not keep the unanswered question in the context
    if (!answer && !reasoning) out.body.textContent = failed === "stopped" ? "(stopped before the first token)" : failed ? `No answer: ${failed}` : "(empty answer)";
    else if (failed && failed !== "stopped") out.body.textContent = answer + `\n\n[cut off: ${failed}]`;
    // speed: the engine's own timings when it sends them, else measured here
    const n = (timings && timings.predicted_n) || (usage && usage.completion_tokens) || null;
    const tps = timings && isNum(timings.predicted_per_second) ? timings.predicted_per_second
              : (n && tFirst && t1 > tFirst ? (n - 1) / ((t1 - tFirst) / 1000) : null);
    const parts = [];
    if (tFirst) parts.push(`first token ${fmt((tFirst - t0) / 1000, 2)} s`);
    if (n) parts.push(`${n} tokens`);
    if (tps) parts.push(`${fmt(tps)} tok/s`);
    if (usage && usage.prompt_tokens) parts.push(`prompt ${usage.prompt_tokens} tokens`);
    if (finish === "length") parts.push("cut off at the length limit");
    fill(meta, failed && failed !== "stopped" ? tag("bad", "error") : failed === "stopped" ? tag("warn", "stopped") : tag("ok", "done"), " ", parts.join(" · "));
    if (failed && failed !== "stopped") { out.node.classList.add("failed"); setNote(failed, "bad"); note.dataset.keep = "1"; }
    else setNote("");
    keep(box);   // the line with tokens and speed, or the folded thinking part, changed the height once more
    S.busy = false; S.ctrl = null;
    updateButtons();
    input.focus();
  }

  send.onclick = sendMessage;
  stop.onclick = () => { if (S.ctrl) S.ctrl.abort(); };
  clear.onclick = () => { S.history = []; box.replaceChildren(); emptyState(); delete note.dataset.keep; setNote(""); updateButtons(); };
  input.addEventListener("input", updateButtons);
  input.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); sendMessage(); } });
  sel.addEventListener("change", () => { delete note.dataset.keep; updateButtons(); });
  emptyState();
  setInterval(renderModels, 1000);
  renderModels();
})();
