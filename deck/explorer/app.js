// DoA Explorer core: API, tabs, URL state, runs. Pages live in pages.js, plots in mc.js, the stepper in dbg.js and
// the algorithm tabs in alg.js. Every number shown comes from the server (registry, run records), never from here.
"use strict";
const App = {
  reg: null, blocks: null,
  TABS: [{ id: "flow", label: "Flow" }, { id: "scene", label: "Scene" }, { id: "estimator", label: "Estimator" },
         { id: "refine", label: "Refinement" }, { id: "score", label: "Score" }],
  open: [],                     // algorithm keys with an open tab, in opening order
  st: { tab: "flow", run: null, cmp: [], cell: null, i: null, step: 0, blk: {} },
  runs: {},                     // id -> {state, setup, result}
  listeners: [],
  SLOT: ["#257de0", "#f47230", "#00b894", "#f2a600"],   // compared runs: dataviz categorical slots 1-4, fixed order
  slotOf: {},                   // run id -> slot colour, kept while the run stays compared
  POLL_MS: 800,
};

App.api = async function (name, params = {}) {
  const r = await fetch(`/api/x/${name}?` + new URLSearchParams(params));
  const j = await r.json().catch(() => ({ error: `bad reply from ${name}` }));
  if (!r.ok || j.error) throw new Error(j.error || `${name}: HTTP ${r.status}`);
  return j;
};
App.toast = function (msg) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.style.display = "block";
  clearTimeout(App._tt); App._tt = setTimeout(() => (t.style.display = "none"), 7000);
};
App.el = (tag, attrs = {}, html = "") => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "on") for (const [ev, f] of Object.entries(v)) e.addEventListener(ev, f);
    else if (k === "class") e.className = v; else e.setAttribute(k, v);
  }
  if (html) e.innerHTML = html;
  return e;
};
App.fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "—"
  : (typeof v === "string" ? v : v.toFixed(d).replace(/^-(0\.?0*)$/, "$1"));   // a value that rounds to 0 has no sign
App.sfmt = (v, d = 2) => { const s = App.fmt(v, d); return typeof v === "number" && v > 0 && /[1-9]/.test(s) ? "+" + s : s; };   // signed, never "+0.00"

// ---------------------------------------------------------------- names, colours, markers
App.alg = k => App.reg.algorithms[k];
App.name = k => App.reg.algorithms[k] ? App.reg.algorithms[k].name : (App.blocks.algorithms[k] || {}).name || k;
App.color = k => (App.reg.algorithms[k] || {}).color || "#666";
App.symbol = (k, deployed = true) => {      // Plotly marker: the algorithm's shape; filled = deployed, open = changed
  const m = (App.reg.algorithms[k] || {}).marker || "circle";
  return deployed ? m : m + "-open";
};
App.dot = k => App.cdot(App.color(k));
App.cdot = c => `<span class="dot" style="background:${c}"></span>`;
App.SCEN_LABEL = { single: "one source", reuse15: "reuse ≥15°", reuse25: "reuse ≥25°", multipath15: "multipath ≥15°",
                   multipath25: "multipath ≥25°" };
App.cellLabel = c => { const [s, col] = c.split("|"); return `${App.SCEN_LABEL[s] || s} · ${col}`; };
App.isPair = c => !c.startsWith("single|");
App.M = c => App.reg.scenarios[c.split("|")[0]].M;

// describe a setup: what differs from the deployed one
App.diff = function (setup) {
  const a = App.alg(setup.alg), out = [];
  for (const p of a.params) {
    const v = setup.params[p.name];
    if (p.apply === "net" ? v !== null : v !== p.default) out.push(`${p.label} ${v}`);
  }
  if (setup.refine !== a.refine) out.push(`refine: ${App.reg.refines[setup.refine].label}`);
  for (const p of App.reg.refines[setup.refine].params)
    if (setup.refine_params[p.name] !== p.default) out.push(`${p.label} ${setup.refine_params[p.name]}`);
  if (setup.snr) out.push(`SNR ${setup.snr[0]}–${setup.snr[1]} dB`);
  if (setup.rho !== null && setup.rho !== undefined) out.push(`ρ ${setup.rho}`);
  return out;
};
App.runLabel = function (r) {
  const d = App.diff(r.setup);
  return `${App.name(r.setup.alg)}${d.length ? " (" + d.join(", ") + ")" : " (deployed)"}`;
};
App.isDeployed = s => App.diff({ ...s, snr: null, rho: null }).length === 0;

// ---------------------------------------------------------------- runs
App.startRun = async function (setup, { activate = true, baselines = true, hidden = false } = {}) {
  const { setup: full, ...st } = await App.api("run", { setup: JSON.stringify(setup) });
  const known = !!(App.runs[st.id] && (App.runs[st.id].setup || App.runs[st.id].state));
  App.runs[st.id] = Object.assign(App.runs[st.id] || {}, { state: st });
  if (!App.runs[st.id].setup) App.runs[st.id].setup = full;     // the runner's setup: every parameter filled in
  if (hidden && !activate && !known) App.hide(st.id, false);
  if (activate) { App.unhide(st.id); App.st.run = st.id; App.saveHash(); }
  App.poll(st.id);
  if (baselines) App.baselines(setup);
  App.emit();
  return st.id;
};
// Each shown or compared run's colour, the same on every plot, dot and table: its algorithm's colour; slot colours
// only when one algorithm appears more than once (decided from the setups, so it never waits for a result)
App.runColors = function () {
  const ids = [...new Set([App.st.run, ...App.st.cmp].filter(id => id && App.runs[id] && App.runs[id].setup))];
  const algs = ids.map(id => App.runs[id].setup.alg), repeat = new Set(algs).size < algs.length;
  return Object.fromEntries(ids.map(id => [id, repeat ? App.slot(id) : App.color(App.runs[id].setup.alg)]));
};
// Runs kept out of the Runs list (the Scene tab's lookups, or removed with ×): the run stays cached on the server
App.HIDDEN_KEY = "doa_explorer_hidden_runs";
App.hidden = new Set(JSON.parse(localStorage.getItem(App.HIDDEN_KEY) || "[]"));
App.hide = function (id, emit = true) {
  App.hidden.add(id);
  localStorage.setItem(App.HIDDEN_KEY, JSON.stringify([...App.hidden]));
  if (!emit) return;
  if (App.st.run === id) App.st.run = null;
  App.st.cmp = App.st.cmp.filter(x => x !== id);
  App.saveHash(); App.emit();
};
App.unhide = function (id) {
  if (App.hidden.delete(id)) localStorage.setItem(App.HIDDEN_KEY, JSON.stringify([...App.hidden]));
};
// The chosen algorithm's deployed setting, and this algorithm's own, on the same scenes: every run is judged
// against them with a paired CI (a preset on the bench's scenes opens at once).
App.baselines = function (setup) {
  const scenes = { cells: setup.cells, first: setup.first, n: setup.n, snr: setup.snr, rho: setup.rho };
  const want = [{ alg: App.reg.chosen, ...scenes }];
  if (setup.alg !== App.reg.chosen) want.push({ alg: setup.alg, ...scenes });
  for (const w of want) App.startRun(w, { activate: false, baselines: false }).catch(e => App.toast(e.message));
};
App.poll = async function (id) {
  const r = App.runs[id];
  if (r._polling) return;
  r._polling = true;
  try {
    while (true) {
      try {
        const st = await App.api("status", { id });
        r.state = st;
        App.status();
        if (st.status === "done") { r.result = await App.api("result", { id }); r.setup = r.result.setup; break; }
        if (st.status === "error" || st.status === "stopped") { if (st.error) App.toast(st.error); break; }
        App.emit("progress");
      } catch (e) { console.warn(`status of ${id}: ${e.message}; asking again`); }   // one dropped request
      await new Promise(res => setTimeout(res, App.POLL_MS));
    }
  } finally { r._polling = false; App.emit(); }
};
App.loadRuns = async function () {
  for (const r of await App.api("runs")) {
    App.runs[r.id] = Object.assign(App.runs[r.id] || {}, { state: r.state, setup: r.setup, summary: r.cells });
  }
};
App.result = async function (id) {
  const r = App.runs[id];
  if (!r) return null;
  if (!r.result && r.state && r.state.status === "done") { r.result = await App.api("result", { id }); r.setup = r.result.setup; }
  return r.result || null;
};
// the run with the same scenes and this algorithm / setting (for the paired baselines)
App.findRun = function (pred) {
  return Object.entries(App.runs).find(([id, r]) => r.setup && pred(r.setup, r))?.[0] || null;
};
App.sameScenes = (a, b) => JSON.stringify([a.cells, a.first, a.n, a.snr, a.rho]) ===
                            JSON.stringify([b.cells, b.first, b.n, b.snr, b.rho]);
App.on = f => App.listeners.push(f);
App.emit = what => { App.status(); for (const f of App.listeners) try { f(what); } catch (e) { console.error(e); } };
App.status = function () {
  const live = Object.values(App.runs).filter(r => r.state && ["queued", "running"].includes(r.state.status));
  const el = document.getElementById("status");
  el.textContent = live.length ? `running ${live.length} run${live.length > 1 ? "s" : ""}: ` +
    live.map(r => `${Math.round(100 * r.state.done / Math.max(r.state.total, 1))} %`).join(", ") : "runner ready";
};
App.slot = function (id) {
  if (!App.slotOf[id]) {
    const used = new Set(Object.values(App.slotOf));
    App.slotOf[id] = App.SLOT.find(c => !used.has(c)) || App.SLOT[0];
  }
  return App.slotOf[id];
};

// ---------------------------------------------------------------- tabs and URL state
App.saveHash = function () {
  const s = App.st, p = new URLSearchParams();
  p.set("tab", s.tab);
  if (s.run) p.set("run", s.run);
  if (s.cmp.length) p.set("cmp", s.cmp.join(","));
  if (s.cell) p.set("cell", s.cell);
  if (s.i) p.set("i", s.i);
  if (s.step) p.set("step", s.step);
  if (App.open.length) p.set("open", App.open.join(","));
  const blk = Object.entries(s.blk).map(([k, v]) => `${k}:${v + 1}`).join(",");   // 1-based, as the pills
  if (blk) p.set("blk", blk);
  history.replaceState(null, "", "#" + p.toString());
};
App.readHash = function () {
  const p = new URLSearchParams(location.hash.slice(1)), s = App.st;
  s.tab = p.get("tab") || "flow";
  s.run = p.get("run"); s.cmp = (p.get("cmp") || "").split(",").filter(Boolean);
  s.cell = p.get("cell"); s.i = p.get("i") ? +p.get("i") : null; s.step = +(p.get("step") || 0);
  App.open = (p.get("open") || "").split(",").filter(k => k && App.blocks.algorithms[k]);
  s.blk = Object.fromEntries((p.get("blk") || "").split(",").filter(Boolean).map(t => t.split(":")).map(([k, v]) => [k, Math.max(0, +v - 1)]));
};
App.renderTabs = function () {
  const nav = document.getElementById("tabs");
  nav.innerHTML = "";
  for (const t of App.TABS) {
    const b = App.el("button", { role: "tab", "aria-selected": App.st.tab === t.id, on: { click: () => App.go(t.id) } }, t.label);
    nav.appendChild(b);
  }
  for (const k of App.open) {
    const id = "alg:" + k;
    const b = App.el("button", { role: "tab", class: "alg", "aria-selected": App.st.tab === id, title: "algorithm tab",
                                 on: { click: () => App.go(id) } }, `${App.reg.algorithms[k] ? App.dot(k) : ""}${App.name(k)}`);
    const x = App.el("span", { class: "x", title: "close", on: { click: e => { e.stopPropagation(); App.closeAlg(k); } } }, "×");
    b.appendChild(x);
    nav.appendChild(b);
  }
};
App.go = function (tab) {
  App.st.tab = tab;
  for (const sec of document.querySelectorAll("section.tab")) sec.classList.toggle("on", sec.dataset.tab === tab);
  if (tab.startsWith("alg:")) Alg.show(tab.slice(4));
  const page = Pages[tab];
  if (page && page.shown) page.shown();
  App.renderTabs();
  App.saveHash();
  window.dispatchEvent(new Event("resize"));             // Plotly charts drawn while hidden take their size now
};
App.openAlg = function (k, block = null) {
  if (!App.open.includes(k)) App.open.push(k);
  if (block !== null) App.st.blk[k] = block;
  Alg.ensure(k);
  App.go("alg:" + k);
};
App.closeAlg = function (k) {
  App.open = App.open.filter(x => x !== k);
  delete App.st.blk[k];
  const sec = document.querySelector(`section.tab[data-tab="alg:${k}"]`);
  if (sec) sec.remove();
  App.go(App.st.tab === "alg:" + k ? "estimator" : App.st.tab);
};

// deck/explorer/selftest.py opens the page with #selftest=1 in headless Edge: every LaTeX string of every algorithm
// (blocks.json) is typeset here, and the KaTeX error count goes into the title, which --dump-dom prints.
App.selftest = async function () {
  const box = App.el("div", { id: "selftest", style: "display:none" }), parts = [];
  for (const k of Object.keys(App.blocks.algorithms)) {             // the blocks' "on this scene" values too
    const bf = await App.api("blockfigs", { alg: k }).catch(() => ({ figs: {} }));
    for (const g of Object.values(bf.figs))
      for (const v of [g.vals, g.deck_vals]) for (const [kk, x] of Object.entries(v || {})) parts.push(Alg.keyHtml(kk), Alg.valHtml(x));
  }
  document.body.appendChild(box);
  for (const a of Object.values(App.blocks.algorithms)) {
    const s = [a.sub, a.inp, a.out, ...a.intro.flat()];
    for (const b of a.blocks) s.push(b.arrow, b.does, b.io, ...b.why);
    for (const p of a.pseudo) s.push(p.step, p.purpose);
    for (const t of s) parts.push(Tex.html(t));
    for (const b of a.blocks) for (const e of b.eqs) parts.push(Tex.html(e, true));
  }
  for (const y of Object.values(App.blocks.symbols)) parts.push(Tex.sym(y.tex), Tex.html(y.meaning), Tex.html(y.units));
  box.innerHTML = parts.join("<br>");
  const errs = document.querySelectorAll(".katex-error").length;
  document.title = `SELFTEST katex_errors=${errs} strings=${parts.length} tabs=${document.querySelectorAll("section.tab").length}`;
};

App.start = async function () {
  const selftest = /selftest=1/.test(location.hash);   // read before App.emit() rewrites the hash
  try {
    [App.reg, App.blocks] = await Promise.all([App.api("registry"), fetch("/x/blocks.json").then(r => r.json())]);
  } catch (e) {
    document.getElementById("main").innerHTML = `<div class="card"><h2>The runner does not answer</h2>
      <p>Start it with <span class="mono">python deck/gui/open_gui.py</span>, then reload. (${Tex.esc(e.message)})</p></div>`;
    return;
  }
  App.readHash();
  const main = document.getElementById("main");
  for (const t of App.TABS) {
    const sec = App.el("section", { class: "tab", "data-tab": t.id });
    main.appendChild(sec);
    Pages[t.id].build(sec);
  }
  for (const k of App.open) Alg.ensure(k);
  await App.loadRuns().catch(e => App.toast(e.message));
  for (const id of [App.st.run, ...App.st.cmp]) if (id && App.runs[id]) App.result(id).catch(() => {});
  App.go(App.st.tab);
  App.emit();
  if (selftest) App.selftest();
  // a pasted link or Back/Forward (saveHash uses replaceState, which fires no hashchange)
  window.addEventListener("hashchange", async () => {
    App.readHash();
    for (const k of App.open) Alg.ensure(k);
    await App.loadRuns().catch(() => {});
    for (const id of [App.st.run, ...App.st.cmp]) if (id && App.runs[id]) await App.result(id).catch(() => null);
    App.go(App.st.tab);
    App.emit();
  });
  document.addEventListener("keydown", e => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const d = e.key === "ArrowRight" ? 1 : -1;
      if (App.st.tab === "estimator") Dbg.move(d);
      else if (App.st.tab.startsWith("alg:")) Alg.move(App.st.tab.slice(4), d);
    }
  });
};
