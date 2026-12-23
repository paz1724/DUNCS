// DoA Explorer core: API, tabs, URL state, runs. Pages live in pages.js, plots in mc.js, the stepper in dbg.js and
// the algorithm tabs in alg.js. Every number shown comes from the server (registry, run records), never from here.
"use strict";
const App = {
  reg: null, blocks: null,
  TABS: [{ id: "flow", label: "Flow" }, { id: "scene", label: "Scene" }, { id: "estimator", label: "Estimator" },
         { id: "refine", label: "Refinement" }, { id: "score", label: "Score" }],
  open: [],                     // algorithm keys with an open tab, in opening order
  // cell: the scenario x column the Estimator tab shows; sel: the ticked series, each an algorithm key (its deployed
  // setting on the stored bench) or a variant's run id; mode: the main Monte Carlo chart, "seed" or "cdf";
  // dbg: the series the scene stepper and "estimate vs truth" show; i: its scene
  st: { tab: "flow", cell: null, sel: [], mode: "seed", dbg: null, i: null, step: 0, blk: {} },
  runs: {},                     // id -> {state, setup, result}
  dep: {},                      // "alg|cell" -> the run id of that algorithm's deployed setting on the stored bench
  listeners: [],
  SLOT: ["#257de0", "#f47230", "#00b894", "#f2a600"],   // the refinement tab's options: dataviz categorical slots 1-4
  DEFAULT_CELL: "multipath15|Synth→Synth",               // the Estimator tab opens on it
  DEFAULT_SEL_N: 4,             // ticked at first: the chosen algorithm and the best other deployed rows by pair GOSPA
  VAR_DASH: ["dot", "dash", "dashdot", "longdash"],     // a variant's line: the k-th ticked variant of one algorithm
  POLL_MS: 800,
  loadErr: {},      // cell -> the last failed load's message, shown in place of "loading …"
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

// Unicode glyph of each Plotly marker, filled and hollow: the algorithm list shows the plots' shapes, not colour alone
App.GLYPH = { circle: "●○", x: "✕✕", cross: "✚✚", square: "■□", diamond: "◆◇", "triangle-up": "▲△", hexagon: "⬢⬡",
              "triangle-down": "▼▽", "triangle-left": "◀◁", pentagon: "⬟⬠", "star-diamond": "✦✧",
              "triangle-right": "▶▷", "triangle-ne": "◥◹", star: "★☆", bowtie: "⧓⋈", hourglass: "⧗⧖" };   // the pilot designs
App.glyph = (k, filled = true) => { const g = App.GLYPH[(App.reg.algorithms[k] || {}).marker] || App.GLYPH.circle;
  return `<span class="glyph" style="color:${App.color(k)}">${g[filled ? 0 : 1]}</span>`; };

// describe a setup: what differs from the deployed one
App.diff = function (setup) {
  const a = App.alg(setup.alg), out = [];
  for (const p of a.params) {
    const v = setup.params[p.name];
    if (v === undefined) { out.push(`${p.label}: older run, before it existed`); continue; }   // e.g. lambda_model (12-22)
    if (p.apply === "net" ? v !== null : v !== p.default) out.push(`${p.label} ${v}`);
  }
  if (setup.refine !== a.refine) out.push(`refine: ${App.reg.refines[setup.refine].label}`);
  for (const p of App.reg.refines[setup.refine].params)
    if (setup.refine_params[p.name] !== p.default) out.push(`${p.label} ${setup.refine_params[p.name]}`);
  if (setup.snr) out.push(`SNR ${setup.snr[0]}–${setup.snr[1]} dB`);
  if (setup.rho !== null && setup.rho !== undefined) out.push(`ρ ${setup.rho}`);
  return out;
};
App.isDeployed = s => App.diff({ ...s, snr: null, rho: null }).length === 0;
// the stored bench's scenes: no SNR range or ρ of its own, and within the bench's scene count
App.benchScenes = s => !s.snr && (s.rho === null || s.rho === undefined) && s.first + s.n - 1 <= App.reg.scene.bench_n;
// a setup without its cells: the runs of one variant on different cells share it
App.skey = s => JSON.stringify([s.alg, Object.entries(s.params).sort(), s.refine, Object.entries(s.refine_params).sort(),
                                s.first, s.n, s.snr, s.rho, !!s.recompute]);

// ---------------------------------------------------------------- series: what the Estimator tab compares
App.isVar = key => !App.reg.algorithms[key];
App.varText = function (s) {        // a variant, briefly: what it changes, and its scenes when not the whole bench
  const d = App.diff(s);
  if (s.first !== 1 || s.n !== App.reg.scene.bench_n) d.push(`scenes ${s.first}–${s.first + s.n - 1}`);
  return (App.isDeployed(s) ? [s.recompute ? "deployed, recomputed" : "deployed", ...d] : d).join(", ");
};
// where a number comes from, when it is not from the code and weights in use (2026-12-20): a run made by older code,
// and a stored bench row older than its algorithm's weights. Empty when there is nothing to warn about
App.staleTag = st => st && st.stale ? `<span class="tag old" title="made ${st.made} with other code or weights than this runner holds: recompute it">older code</span>` : "";
App.benchTag = function (alg) {
  const p = App.reg.provenance, w = p && p.newer[alg];
  return w ? `<span class="tag old" title="the stored bench is from ${p.bench[alg]}, this algorithm's weights from ${w}: the bench has to be run again">bench older than weights</span>` : "";
};
// a runner that started before the code or weights on disk changed still computes with the old ones
App.banner = function () {
  const p = App.reg.provenance, cmd = '<span class="mono">python deck/gui/open_gui.py</span>';
  const msg = !p ? `This runner was started on an older version of its code. Stop it and start it again (${cmd}).`
    : p.changed.length ? `${p.changed.length} file${p.changed.length > 1 ? "s" : ""} changed after this runner started (${p.started}): ` +
      `${p.changed.map(f => Tex.esc(f)).join(", ")}. It still computes with the old ones. Stop it and start it again (${cmd}).` : null;
  if (msg) document.getElementById("main").before(App.el("div", { id: "banner", role: "alert" }, msg));
};
// a series' look on every plot: its algorithm's colour and marker; a variant is hollow, with its own line dash
App.ser = function (key) {
  if (!App.isVar(key))
    return { key, alg: key, variant: false, name: App.name(key), color: App.color(key), symbol: App.symbol(key), dash: "solid" };
  const r = App.runs[key];
  if (!r || !r.setup) return null;
  const alg = r.setup.alg;
  const j = Math.max(0, App.st.sel.filter(k => App.isVar(k) && App.runs[k] && App.runs[k].setup && App.runs[k].setup.alg === alg).indexOf(key));
  return { key, alg, variant: true, setup: r.setup, name: `${App.name(alg)} (${App.varText(r.setup)})`, color: App.color(alg),
           symbol: App.symbol(alg, false) + (j ? "-dot" : ""), dash: App.VAR_DASH[j % App.VAR_DASH.length] };
};
// the run that holds a series on a cell: a deployed algorithm's stored bench, or any run of the variant's setup
App.serRun = function (key, cell) {
  if (!App.isVar(key)) return App.dep[`${key}|${cell}`] || null;
  const v = App.runs[key];
  if (!v || !v.setup) return null;
  if (v.setup.cells.includes(cell)) return key;
  const sk = App.skey(v.setup), done = id => App.runs[id].state && App.runs[id].state.status === "done";
  const ids = Object.keys(App.runs).filter(id => { const s = App.runs[id].setup; return s && s.cells.includes(cell) && App.skey(s) === sk; });
  return ids.find(done) || ids[0] || null;
};
// the deployed run of an algorithm on the scenes of setup s, on a cell: the stored bench, or a run on those same scenes
App.baseRun = function (alg, s, cell) {
  if (App.benchScenes(s)) return App.dep[`${alg}|${cell}`] || null;
  return App.findRun((x, r) => !(r.state && r.state.stale) && x.alg === alg && App.isDeployed(x) && x.cells.includes(cell) && x.first === s.first && x.n === s.n &&
                          JSON.stringify(x.snr) === JSON.stringify(s.snr) && x.rho === s.rho);
};
App.defaultSel = function () {
  const C = App.reg.candidates, ch = App.reg.chosen;
  const rest = Object.keys(C).filter(k => k !== ch && !App.reg.algorithms[k].pilot)   // the deployed ones (Task 67)
    .sort((a, b) => C[a].pair[0] - C[b].pair[0]);
  return [ch, ...rest].slice(0, App.DEFAULT_SEL_N);
};

// variants: the runs made with the Run form (or opened from a link) in this browser; × takes one off the list
App.VARS_KEY = "doa_explorer_variants";
App.vars = JSON.parse(localStorage.getItem(App.VARS_KEY) || "[]");
App.saveVars = () => localStorage.setItem(App.VARS_KEY, JSON.stringify(App.vars));
App.addVar = function (id) {        // one entry per setup: a run of a listed variant on another cell joins that entry
  const s = App.runs[id] && App.runs[id].setup;
  const same = s && App.vars.find(v => App.runs[v] && App.runs[v].setup && App.skey(App.runs[v].setup) === App.skey(s));
  if (same) return same;
  if (!App.vars.includes(id)) { App.vars.push(id); App.saveVars(); }
  return id;
};
App.dropVar = function (id) {
  App.vars = App.vars.filter(x => x !== id); App.saveVars();
  App.st.sel = App.st.sel.filter(k => k !== id);
  if (App.st.dbg === id) App.st.dbg = null;
  App.saveHash(); App.emit();
};

// ---------------------------------------------------------------- runs
App.startRun = async function (setup) {
  const { setup: full, ...st } = await App.api("run", { setup: JSON.stringify(setup) });
  const was = App.runs[st.id];
  if (was && was.state && was.state.stale && !st.stale) {       // made again: drop the old records and differences
    delete was.result;
    for (const k of Object.keys(Mc._cmp)) if (k.split("|").includes(st.id)) delete Mc._cmp[k];
  }
  App.runs[st.id] = Object.assign(App.runs[st.id] || {}, { state: st });
  if (!App.runs[st.id].setup) App.runs[st.id].setup = full;     // the runner's setup: every parameter filled in
  App.poll(st.id);
  App.emit("progress");
  return st.id;
};
// a variant on scenes the stored bench lacks: the chosen algorithm's and its own deployed setting run on the same
// scenes, for the paired comparison (on the bench's scenes the stored bench is the pair)
App.baselines = function (setup) {
  if (App.benchScenes(setup)) return;
  const scenes = { cells: setup.cells, first: setup.first, n: setup.n, snr: setup.snr, rho: setup.rho };
  for (const alg of new Set([App.reg.chosen, setup.alg]))
    App.startRun({ alg, ...scenes }).catch(e => App.toast(e.message));
};
// every ticked series on the shown cell, and the deployed rows they are paired with: the stored bench opens at once
App.load = async function () {
  const cell = App.st.cell, algs = new Set([App.reg.chosen]), fail = e => { App.loadErr[cell] = e.message; return null; };
  delete App.loadErr[cell];                                   // picking the cell again retries
  for (const k of App.st.sel) { const s = App.ser(k); if (s) algs.add(s.alg); }
  await Promise.all([...algs].filter(a => !App.dep[`${a}|${cell}`]).map(async a => {
    App.dep[`${a}|${cell}`] = await App.startRun({ alg: a, cells: [cell], first: 1, n: App.reg.scene.bench_n });
  })).catch(e => { fail(e); App.toast(e.message); });
  const ids = [...algs].map(a => App.dep[`${a}|${cell}`]).concat(App.st.sel.map(k => App.serRun(k, cell))).filter(Boolean);
  await Promise.all(ids.map(id => App.result(id).catch(fail)));
  App.emit();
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
    App.runs[r.id] = Object.assign(App.runs[r.id] || {}, { state: r.state, setup: r.setup });
  }
};
App.result = async function (id) {
  const r = App.runs[id];
  if (!r) return null;
  if (!r.result && r.state && r.state.status === "done") { r.result = await App.api("result", { id }); r.setup = r.result.setup; }
  return r.result || null;
};
App.findRun = function (pred) {
  return Object.entries(App.runs).find(([id, r]) => r.setup && pred(r.setup, r))?.[0] || null;
};
App.on = f => App.listeners.push(f);
App.emit = what => { App.status(); for (const f of App.listeners) try { f(what); } catch (e) { console.error(e); } };
App.status = function () {
  const live = Object.values(App.runs).filter(r => r.state && ["queued", "running"].includes(r.state.status));
  const el = document.getElementById("status");
  el.textContent = live.length ? `running ${live.length} run${live.length > 1 ? "s" : ""}: ` +
    live.map(r => `${Math.round(100 * r.state.done / Math.max(r.state.total, 1))} %`).join(", ") : "runner ready";
};

// ---------------------------------------------------------------- tabs and URL state
App.saveHash = function () {
  const s = App.st, p = new URLSearchParams();
  p.set("tab", s.tab);
  p.set("cell", s.cell);
  p.set("sel", s.sel.join(","));                       // kept when empty: no series ticked is a state too
  if (s.mode !== "seed") p.set("mode", s.mode);
  if (s.dbg) p.set("dbg", s.dbg);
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
  s.cell = App.reg.cells.includes(p.get("cell")) ? p.get("cell") : App.DEFAULT_CELL;
  s.sel = p.has("sel") ? p.get("sel").split(",").filter(Boolean) : App.defaultSel();
  s.mode = p.get("mode") === "cdf" ? "cdf" : "seed";
  s.dbg = p.get("dbg"); s.i = p.get("i") ? +p.get("i") : null; s.step = +(p.get("step") || 0);
  App.open = (p.get("open") || "").split(",").filter(k => k && App.blocks.algorithms[k]);
  const ta = s.tab.startsWith("alg:") && s.tab.slice(4);          // a typed link may name the tab alone
  if (ta && App.blocks.algorithms[ta] && !App.open.includes(ta)) App.open.push(ta);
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
  for (const a of Object.values(App.blocks.algorithms))              // a tab's own redefinitions (the pilot designs')
    for (const y of Object.values(a.symbols || {})) parts.push(Tex.sym(y.tex), Tex.html(y.meaning), Tex.html(y.units));
  box.innerHTML = parts.join("<br>");
  const errs = document.querySelectorAll(".katex-error").length;
  document.title = `SELFTEST katex_errors=${errs} strings=${parts.length} tabs=${document.querySelectorAll("section.tab").length}`;
};

// the variants once the runs are known: a run named in a link joins the list; a run the runner no longer holds leaves it
App.linkVars = function () {
  App.vars = App.vars.filter(id => App.runs[id] && App.runs[id].setup); App.saveVars();
  App.st.sel = App.st.sel.filter(k => !App.isVar(k) || (App.runs[k] && App.runs[k].setup)).map(k => App.isVar(k) ? App.addVar(k) : k);
  App.st.sel = [...new Set(App.st.sel)];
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
  App.banner();
  App.readHash();
  const main = document.getElementById("main");
  for (const t of App.TABS) {
    const sec = App.el("section", { class: "tab", "data-tab": t.id });
    main.appendChild(sec);
    Pages[t.id].build(sec);
  }
  for (const k of App.open) Alg.ensure(k);
  await App.loadRuns().catch(e => App.toast(e.message));
  App.linkVars();
  document.getElementById("boot").remove();
  App.go(App.st.tab);
  App.emit();
  App.load();
  if (selftest) App.selftest();
  // a pasted link or Back/Forward (saveHash uses replaceState, which fires no hashchange)
  window.addEventListener("hashchange", async () => {
    App.readHash();
    for (const k of App.open) Alg.ensure(k);
    await App.loadRuns().catch(() => {});
    App.linkVars();
    App.go(App.st.tab);
    App.emit();
    App.load();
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
