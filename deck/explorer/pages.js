// The stage tabs: Flow (home), Scene, Estimator, Refinement, Score.
"use strict";
const Pages = {};
const $ = (sel, root = document) => root.querySelector(sel);

// ================================================================ Flow
Pages.flow = {
  build(sec) {
    const R = App.reg, sc = R.scene, ch = R.chosen;
    const box = (n, t, c, go) => `<div class="fbox" data-go="${go}" tabindex="0"><div class="n">${n}</div><div class="t">${t}</div><div class="c">${c}</div></div>`;
    const arrow = lbl => `<div class="farrow"><div>${lbl}</div><div class="ln"></div></div>`;
    sec.innerHTML = `
    <div class="card"><h2>The processing chain</h2>
      <div class="sub">Click a stage to open it. Each box shows what the deployed chain uses.</div>
      <div class="flow">
        ${box("1", "Scene", `${sc.N} antennas, ${sc.T} snapshots, 1 or 2 sources`, "scene")}
        ${arrow(Tex.html("snapshots $\\mathbf X$") + "<br>" + Tex.html(`$${sc.N}\\times${sc.T}$ complex`))}
        ${box("2", "Covariance", Tex.html("$\\hat{\\mathbf R}=\\tfrac1T\\mathbf X\\mathbf X^H$"), "scene")}
        ${arrow(Tex.html(`$\\hat{\\mathbf R}$, $${sc.N}\\times${sc.N}$`))}
        ${box("3", "Estimator", `${App.dot(ch)}${App.name(ch)} (chosen); ${Object.keys(R.algorithms).length} options`, "estimator")}
        ${arrow("a spectrum, a joint fit's angles, or μ and σ (DoAFormers)")}
        ${box("4", "Readout", "M peaks, or MAP within σ", "estimator")}
        ${arrow(Tex.html("raw angles, $M$ values"))}
        ${box("5", "Refinement", "each algorithm deploys its own: ML climb, two-start, prior or none", "refine")}
        ${arrow(Tex.html("$\\hat{\\boldsymbol\\theta}$, up to $M$ angles"))}
        ${box("6", "Score", `GOSPA (c = ${sc.gospa_c_deg}°), RMS, misses, CRLB`, "score")}
      </div>
    </div>
    <div class="row">
      <div class="card col"><h2>How to use it</h2><ul class="b">
        <li><b>Understand:</b> open a stage; each algorithm has a <b>Blocks</b> tab.</li>
        <li><b>Blocks:</b> click a block for its equations, plot and legend.</li>
        <li><b>Run:</b> Estimator tab: pick an algorithm, its parameters, scenes; press Run.</li>
        <li><b>See:</b> Monte Carlo plots; then one scene, step by step (<kbd>←</kbd> <kbd>→</kbd>).</li>
        <li><b>Decide:</b> every run shows its difference to the chosen algorithm, paired on the same scenes.</li>
      </ul></div>
      <div class="card col"><h2>Algorithms on the bench</h2>
        <div class="sub">GOSPA [deg] on two-source scenes: each cell's RMS over its ${sc.bench_n} scenes, averaged over
          ${R.cells.filter(c => !c.startsWith("single|")).length} cells; bootstrap 95% CI; lower is better.</div>
        <table class="t" id="flowcand"></table></div>
    </div>`;
    for (const b of sec.querySelectorAll(".fbox")) {
      b.addEventListener("click", () => App.go(b.dataset.go));
      b.addEventListener("keydown", e => { if (e.key === "Enter") App.go(b.dataset.go); });
    }
    const C = R.candidates;
    const ks = Object.keys(C).sort((a, b) => C[a].pair[0] - C[b].pair[0]);
    $("#flowcand", sec).innerHTML = `<tr><th>Algorithm</th><th class="num">pair GOSPA</th><th class="num">95% CI</th><th></th></tr>` +
      ks.map(k => `<tr class="click ${k === ch ? "chosen" : ""}" data-k="${k}"><td>${App.dot(k)}${App.name(k)}
        ${k === ch ? '<span class="tag chosen">chosen</span>' : ""}${R.algorithms[k].pilot ? '<span class="tag" title="a Swin/Caps pilot design: scored on the bench, not deployed">pilot</span>' : ""}</td><td class="num">${App.fmt(C[k].pair[0])}</td>
        <td class="num ci">${App.fmt(C[k].pair[1])} – ${App.fmt(C[k].pair[2])}</td>
        <td><button class="btn small" data-blocks="${k}">Blocks</button></td></tr>`).join("");
    for (const tr of sec.querySelectorAll("#flowcand tr[data-k]"))
      tr.addEventListener("click", e => { if (!e.target.dataset.blocks) { Pages.estimator.pick(tr.dataset.k); App.go("estimator"); } });
    for (const b of sec.querySelectorAll("[data-blocks]")) b.addEventListener("click", () => App.openAlg(b.dataset.blocks));
  },
};

// ================================================================ Scene
Pages.scene = {
  build(sec) {
    const R = App.reg, s = R.scene;
    const scen = Object.entries(R.scenarios).map(([k, v]) => `<tr><td>${App.SCEN_LABEL[k]}</td><td class="num">${v.M}</td>
      <td class="num">${v.gap === null ? "—" : `${v.gap}–${s.sep_max_deg}°`}</td><td class="num">${v.rho}</td>
      <td>${v.imbalance ? `${s.power_imbalance[0]}–${s.power_imbalance[1]}` : "equal"}</td></tr>`).join("");
    const cols = R.columns.map(c => `<tr><td>${c.name}</td><td>${c.dom === "synth" ? "synthetic" : "DataSim"}</td>
      <td>${c.datasim ? "DataSim (echoes)" : "synthetic"}</td></tr>`).join("");
    sec.innerHTML = `
    <div class="row">
      <div class="card col"><h2>What a scene is</h2><ul class="b">
        <li><b>Array:</b> ${s.N} elements, the recorded manifold, ${s.carrier_mhz} MHz.</li>
        <li><b>Snapshots:</b> T = ${s.T} per scene; ${Tex.html("$\\hat{\\mathbf R}=\\tfrac1T\\mathbf X\\mathbf X^H$")}.</li>
        <li><b>SNR:</b> per element, drawn in ${s.snr_db[0]}–${s.snr_db[1]} dB per scene.</li>
        <li><b>Sources:</b> inside ±65°; reported angles inside the ±${s.cone_deg}° cone.</li>
        <li><b>Multipath:</b> the pair's waveforms correlated, ρ = ${s.rho_partial}, random path phase.</li>
        <li><b>Reuse:</b> independent sources, the weaker at ${s.power_imbalance[0]}–${s.power_imbalance[1]} of the stronger.</li>
        <li><b>DataSim:</b> ${s.datasim_nrefl[0]}–${s.datasim_nrefl[1]} echoes per source, within ±${s.datasim_spread_deg}°, ${100 * s.datasim_power_budget}% power.</li>
        <li><b>Phase noise:</b> ${s.phase_noise_deg}° per element and snapshot.</li>
        <li><b>Count:</b> every algorithm is told the true number of sources M.</li>
      </ul></div>
      <div class="card col"><h2>Scenarios</h2>
        <table class="t"><tr><th>Scenario</th><th class="num">M</th><th class="num">separation</th><th class="num">ρ</th><th>power</th></tr>${scen}</table>
        <h2 style="margin-top:14px">Train → test columns</h2>
        <table class="t"><tr><th>Column</th><th>networks trained on</th><th>scenes</th></tr>${cols}</table>
        <p class="small muted">A cell = scenario × column. The bench holds ${s.bench_n} scenes per cell; a run may take more.</p>
      </div>
    </div>
    <div class="card"><h2>Look at one scene</h2>
      <div class="bar"><label class="f">cell<select id="sc-cell">${R.cells.map(c => `<option value="${c}">${App.cellLabel(c)}</option>`).join("")}</select></label>
        <label class="f">scene<input id="sc-i" type="number" min="1" max="${s.bench_n}" value="1" style="width:90px"></label>
        <button class="btn" id="sc-go">Show</button><span class="small muted" id="sc-note"></span></div>
      <div class="row"><div class="col"><div id="sc-scene" class="plot"></div></div><div class="col"><div id="sc-eig" class="plot"></div></div></div>
    </div>`;
    $("#sc-cell", sec).value = "multipath15|Synth→Sim";
    $("#sc-go", sec).addEventListener("click", () => this.show());
  },
  shown() { if (!this._drawn) { this._drawn = true; this.show(); } },   // the tab opens with a scene drawn
  async show() {
    const cell = $("#sc-cell").value, i = +$("#sc-i").value;
    $("#sc-note").textContent = "loading …";
    Plotly.purge($("#sc-scene")); Plotly.purge($("#sc-eig"));         // no stale scene under the new label
    try {
      const id = await App.startRun({ alg: App.reg.chosen, cells: [cell], first: 1, n: App.reg.scene.bench_n });
      const it = await App.api("item", { id, cell, i });
      Dbg.plotScene($("#sc-scene"), it);
      Dbg.plotEig($("#sc-eig"), it);
      $("#sc-note").textContent = `SNR ${App.fmt(it.snr, 1)} dB; truth ${it.gt.map(v => App.fmt(v, 1) + "°").join(", ")}` +
        (it.scene.coherence !== null ? `; waveform coherence |ρ| = ${it.scene.coherence}` : "");
    } catch (e) { App.toast(e.message); $("#sc-note").textContent = ""; }
  },
};

// ================================================================ Estimator
Pages.estimator = {
  form: null,
  build(sec) {
    sec.innerHTML = `
    <div class="card"><h2>Candidates</h2>
      <div class="sub">Each algorithm as deployed, on the full bench (${App.reg.scene.bench_n} scenes per cell${
        App.reg.provenance ? `, stored ${App.reg.provenance.bench[App.reg.chosen]}` : ""}). Click a row to set it up below.</div>
      <div class="sub">One source: every deployed chain ends with the ML fit, an ML refine or an ML-weighted MAP, so that column
        nearly agrees by design. Pairs separate the algorithms.</div>
      <div class="sub"><label><input type="checkbox" id="c-rankall"> <b>Rank with the pilot designs</b></label>
        <div class="muted">Off: cells won / lost among the bench algorithms only; the pilot designs (Swin/Caps, not
        deployed) are listed unranked. On: every row ranked together, by the Swin/Caps design deck's rule.</div></div>
      <table class="t" id="cand"></table></div>
    <div class="card"><h2>Compare</h2>
      <div class="sub">Pick a scenario, then tick any algorithms. A deployed row opens at once from the stored bench
        (${App.reg.scene.bench_n} scenes).</div>
      <div class="bar" style="margin-top:0"><label class="f">scenario<select id="c-scen">${Object.keys(App.reg.scenarios).map(s =>
          `<option value="${s}">${App.SCEN_LABEL[s] || s}</option>`).join("")}</select></label>
        <label class="f">train → test<select id="c-col">${App.reg.columns.map(c => `<option>${c.name}</option>`).join("")}</select></label>
        <span class="small muted" id="c-note"></span></div>
      <div class="bar"><b class="small">Algorithms</b>
        <button class="btn small" id="c-all">All</button><button class="btn small" id="c-none">None</button>
        <button class="btn small" id="c-chosen">Chosen only</button>
        <span class="small muted">Filled marker: deployed. Hollow: your variant, made with "Run a variant" below.</span></div>
      <div id="alglist" class="alglist"></div></div>
    <div class="card"><h2>Monte Carlo</h2><div id="mc"></div></div>
    <div class="card"><h2>Run a variant</h2><div class="sub">Change one algorithm's parameters, its last stage or its scenes;
      every other stage stays deployed. The run joins the list above, ticked.</div>
      <div id="setup"></div></div>
    <div class="card"><h2>One scene, step by step</h2><div id="dbg"></div></div>`;
    $("#c-rankall").addEventListener("change", () => this.cand());
    this.cand();
    this.form = { alg: App.reg.chosen, params: {}, refine: null, refine_params: {}, cells: [App.st.cell],
                  first: 1, n: App.reg.defaults.n, snr: null, rho: null, recompute: false };
    this.setup();
    const cellSel = () => this.setCell(`${$("#c-scen", sec).value}|${$("#c-col", sec).value}`);
    $("#c-scen", sec).addEventListener("change", cellSel);
    $("#c-col", sec).addEventListener("change", cellSel);
    $("#c-all", sec).addEventListener("click", () => this.tick([...Object.keys(App.reg.algorithms), ...App.st.sel.filter(App.isVar)]));
    $("#c-none", sec).addEventListener("click", () => this.tick([]));
    $("#c-chosen", sec).addEventListener("click", () => this.tick([App.reg.chosen]));
    Mc.build($("#mc", sec));
    Dbg.build($("#dbg", sec));
    // a progress tick changes only the algorithm list: plots redraw when a run's status changes (App.poll emits
    // then), so a batch's ticks do not redraw them while the runner still works
    App.on(what => {
      this.algList();
      if (what !== "progress") { Mc.render(); Dbg.render(); }
    });
  },
  shown() { this.algList(); Mc.render(); Dbg.render(); },
  setCell(cell) {
    App.st.cell = cell; App.st.i = null;
    if (this.form.cells.length === 1) { this.form.cells = [cell]; this.setup(); }   // the form follows a one-cell choice
    App.saveHash(); App.emit(); App.load();
  },
  tick(sel) { App.st.sel = [...new Set(sel)]; App.saveHash(); App.emit(); App.load(); },
  // the algorithms in the candidates table's order (best pair GOSPA first), each with its variants beneath it
  algList() {
    const host = $("#alglist");
    if (!host) return;
    const C = App.reg.candidates, cell = App.st.cell;
    $("#c-scen").value = cell.split("|")[0]; $("#c-col").value = cell.split("|")[1];
    const order = Object.keys(App.reg.algorithms).sort((a, b) => (C[a] ? C[a].pair[0] : 1e9) - (C[b] ? C[b].pair[0] : 1e9));
    const pil = k => !!(App.reg.algorithms[k] || {}).pilot;      // the pilot designs: a group of their own, last
    const entry = key => {
      const s = App.ser(key), on = App.st.sel.includes(key), id = App.serRun(key, cell), st = id && App.runs[id].state;
      const live = st && ["queued", "running"].includes(st.status);
      let status = "";
      if (live) status = `<span class="progress"><div style="width:${Math.round(100 * st.done / Math.max(st.total, 1))}%"></div></span>
        <button class="btn small" data-stop="${id}">Stop</button>`;
      else if (st && st.status === "error") status = `<span class="tag trails" title="${Tex.esc(st.error || "")}">error</span>`;
      else if (s.variant && !id) status = `<button class="btn small" data-here="${key}">run on this cell</button>`;
      else if (on && !id) status = `<span class="small muted">loading …</span>`;
      else if (s.variant && st && st.stale) status = `${App.staleTag(st)} <button class="btn small" data-redo="${id}">recompute</button>`;
      const lab = s.variant ? `${App.glyph(s.alg, false)}${Tex.esc(App.varText(s.setup))}`
        : `${App.glyph(key)}<b>${App.name(key)}</b>${key === App.reg.chosen ? ' <span class="tag chosen">chosen</span>' : ""}`;
      return `<div class="ent ${s.variant ? "var" : ""} ${s.variant && !id ? "off" : ""}"><label><input type="checkbox" data-sel="${key}"
        ${on ? "checked" : ""}>${lab}</label>${status}${s.variant ? `<button class="btn small x" data-drop="${key}"
        title="take this variant off the list (its runs stay cached)">×</button>` : ""}</div>`;
    };
    const grp = ks => ks.map(k => `<div class="algent">${entry(k)}${App.vars.filter(v => App.runs[v] && App.runs[v].setup && App.runs[v].setup.alg === k).map(entry).join("")}</div>`).join("");
    host.innerHTML = grp(order.filter(k => !pil(k))) +
      `<div class="small muted" style="margin:8px 0 2px">Pilot designs (Swin/Caps; not deployed)</div>` + grp(order.filter(pil));
    $("#c-note").textContent = `${App.cellLabel(cell)}: ${App.st.sel.length} ticked`;
    for (const c of host.querySelectorAll("[data-sel]")) c.addEventListener("change", () =>
      this.tick(c.checked ? [...App.st.sel, c.dataset.sel] : App.st.sel.filter(k => k !== c.dataset.sel)));
    for (const b of host.querySelectorAll("[data-here]")) b.addEventListener("click", () => this.runHere(b.dataset.here));
    for (const b of host.querySelectorAll("[data-redo]")) b.addEventListener("click", () => this.redo(b.dataset.redo));
    for (const b of host.querySelectorAll("[data-stop]")) b.addEventListener("click", () => App.api("stop", { id: b.dataset.stop }).catch(e => App.toast(e.message)));
    for (const b of host.querySelectorAll("[data-drop]")) b.addEventListener("click", () => App.dropVar(b.dataset.drop));
  },
  async runHere(key) {              // a listed variant on the shown cell: its setup, this cell only
    const s = App.runs[key].setup, setup = { ...s, cells: [App.st.cell] };
    try {
      await App.startRun(setup);
      App.baselines(setup);
      if (!App.st.sel.includes(key)) App.st.sel.push(key);
      App.saveHash(); App.emit(); App.load();
    } catch (e) { App.toast(e.message); }
  },
  async redo(id) {                  // a run of older code, made again with the code and weights in use
    const setup = App.runs[id].setup;
    try {
      await App.startRun(setup);
      App.baselines(setup);
      App.emit(); App.load();
    } catch (e) { App.toast(e.message); }
  },
  // another algorithm starts from its deployed setting on the cell's own scenes
  pick(k) { Object.assign(this.form, { alg: k, params: {}, refine: null, refine_params: {}, snr: null, rho: null, recompute: false }); this.setup(); },
  cand() {
    // option A (Task 67): off = the bench's own ranking (won / lost among its deployed rows; pilot rows unranked, listed
    // after them); on = every row ranked together (won_all / lost_all), as the Swin/Caps design deck
    const R = App.reg, C = R.candidates, all = !!($("#c-rankall") || {}).checked;
    const ranked = k => all || !R.algorithms[k].pilot;
    const wl = k => all ? [C[k].won_all, C[k].lost_all] : [C[k].won, C[k].lost];
    const n = Object.keys(C).filter(ranked).length;
    const ks = Object.keys(C).sort((a, b) => (ranked(b) - ranked(a)) || (C[a].pair[0] - C[b].pair[0]));
    const tm = k => { const t = R.algorithms[k].s_per_scene; return t ? App.fmt(t.pair, 3) : "—"; };
    $("#cand").innerHTML = `<tr><th>Algorithm</th><th>kind</th><th class="num">pair GOSPA [95% CI]</th><th class="num">one source</th>
      <th class="num" title="cells where it beats / trails another ranked algorithm, by the paired bootstrap; ${n - 1} rivals in each of 15 cells">cells won / lost${all ? " (all)" : ""}</th>
      <th class="num">s / scene</th><th>why it is here</th><th></th></tr>` +
      ks.map(k => { const c = C[k], a = R.algorithms[k];
        return `<tr class="click ${a.chosen ? "chosen" : ""}" data-k="${k}"><td>${App.dot(k)}<b>${a.name}</b> ${a.chosen ? '<span class="tag chosen">chosen</span>' : ""} ${App.benchTag(k)}</td>
          <td>${a.kind}</td><td class="num">${App.fmt(c.pair[0])} <span class="muted">[${App.fmt(c.pair[1])}, ${App.fmt(c.pair[2])}]</span></td>
          <td class="num">${App.fmt(c.single[0])}</td><td class="num">${ranked(k) ? `${wl(k)[0]} / ${wl(k)[1]}` : '<span class="muted" title="a pilot design: tick Rank with the pilot designs">unranked</span>'}</td><td class="num">${tm(k)}</td>
          <td class="small">${Tex.esc(a.why)}</td><td><button class="btn small" data-blocks="${k}">Blocks</button></td></tr>`; }).join("");
    for (const tr of document.querySelectorAll("#cand tr[data-k]"))
      tr.addEventListener("click", e => { if (!e.target.dataset.blocks) this.pick(tr.dataset.k); });
    for (const b of document.querySelectorAll("#cand [data-blocks]")) b.addEventListener("click", () => App.openAlg(b.dataset.blocks));
  },
  input(p, val, onchange, trained) {
    const id = "p-" + p.name, changed = p.apply === "net" ? val !== null && val !== undefined && val !== "" : val !== p.default;
    let ctl;
    const defTxt = p.apply === "net" ? `trained: ${Object.entries(trained || {}).map(([d, v]) => `${d === "synth" ? "Synth" : "Sim"} ${v}`).join(" / ")}`
                                     : `default ${p.default}`;
    if (p.type === "bool") ctl = `<select id="${id}" class="${changed ? "changed" : ""}"><option value="true">on</option><option value="false">off</option></select>`;
    else if (p.type === "choice") ctl = `<select id="${id}" class="${changed ? "changed" : ""}">${p.choices.map(c => `<option>${c}</option>`).join("")}</select>`;
    else ctl = `<input id="${id}" class="${changed ? "changed" : ""}" type="text" inputmode="decimal" placeholder="${p.apply === "net" ? "trained" : p.default}" value="${val === null || val === undefined ? "" : val}">`;
    const lab = App.el("label", { class: "f", title: `${p.help}\ncode: ${p.where}` }, `${Tex.esc(p.label)}${ctl}<span class="def">${Tex.esc(defTxt)}</span>`);
    const c = lab.querySelector("select, input");
    if (p.type === "bool") c.value = String(val);
    if (p.type === "choice") c.value = val;
    c.addEventListener("change", () => {
      let v = c.value;
      if (p.type === "bool") v = v === "true";
      else if (p.type !== "choice") v = v.trim() === "" ? (p.apply === "net" ? null : p.default) : (p.type === "int" ? parseInt(v) : (v === "inf" ? "inf" : parseFloat(v)));
      onchange(v);
    });
    return lab;
  },
  setup() {
    const f = this.form, R = App.reg, a = R.algorithms[f.alg];
    if (!f.refine) f.refine = a.refine;
    const host = $("#setup");
    host.innerHTML = "";
    const top = App.el("div", { class: "bar" });
    const algSel = App.el("label", { class: "f" }, `algorithm<select id="s-alg">${Object.entries(R.algorithms).map(([k, x]) =>
      `<option value="${k}">${x.name}${x.chosen ? " (chosen)" : ""}</option>`).join("")}</select>`);
    algSel.querySelector("select").value = f.alg;
    algSel.querySelector("select").addEventListener("change", e => this.pick(e.target.value));
    const rfSel = App.el("label", { class: "f", title: "the last stage" }, `refinement<select id="s-rf">${a.refines.map(k =>
      `<option value="${k}">${R.refines[k].label}${k === a.refine ? " (deployed)" : ""}</option>`).join("")}</select>`);
    rfSel.querySelector("select").value = f.refine;
    rfSel.querySelector("select").addEventListener("change", e => { f.refine = e.target.value; f.refine_params = {}; this.setup(); });
    if (f.refine !== a.refine) rfSel.querySelector("select").classList.add("changed");
    top.append(algSel, rfSel,
      App.el("button", { class: "btn small", on: { click: () => App.openAlg(f.alg) } }, "Blocks of this algorithm"),
      App.el("button", { class: "btn small", on: { click: () => { f.params = {}; f.refine = a.refine; f.refine_params = {}; this.setup(); } } }, "Reset to deployed"));
    host.appendChild(top);
    host.appendChild(App.el("p", { class: "small muted" }, `${Tex.esc(a.why)}. Refinement: ${Tex.esc(R.refines[f.refine].help)}.`));
    const specs = a.params.map(p => [p, "params"]).concat(R.refines[f.refine].params.map(p => [p, "refine_params"]));
    const main = App.el("div", { class: "grid" }), adv = App.el("div", { class: "grid" });
    for (const [p, where] of specs) {
      const cur = f[where][p.name] !== undefined ? f[where][p.name] : (p.apply === "net" ? null : p.default);
      (p.main ? main : adv).appendChild(this.input(p, cur, v => { f[where][p.name] = v; this.setup(); }, p.trained && p.trained[R.columns[0].dom] ?
        Object.fromEntries(Object.entries(p.trained).map(([d, t]) => [d, t[f.alg]])) : null));
    }
    if (!specs.length) host.appendChild(App.el("p", { class: "small muted" }, "No tunable parameters: the algorithm is fixed by its definition or its training."));
    if (main.children.length) host.appendChild(main);
    if (adv.children.length) {
      const d = App.el("details", { class: "adv" }, `<summary>Advanced (${adv.children.length})</summary>`);
      d.appendChild(adv); host.appendChild(d);
    }
    // scenes
    const sc = App.el("div", {}, `<h3 style="font-size:13px;margin:12px 0 4px">Scenes</h3>`);
    const grid = App.el("div", { class: "cells" });
    grid.innerHTML = `<div class="h">scenario \\ column</div>` + R.columns.map(c => `<div class="h">${c.name}</div>`).join("");
    for (const s of Object.keys(R.scenarios)) {
      grid.appendChild(App.el("div", {}, App.SCEN_LABEL[s]));
      for (const c of R.columns) {
        const cell = `${s}|${c.name}`;
        const lab = App.el("label", {}, `<input type="checkbox" ${f.cells.includes(cell) ? "checked" : ""}> `);
        lab.querySelector("input").addEventListener("change", e => {
          f.cells = e.target.checked ? [...f.cells, cell] : f.cells.filter(x => x !== cell);
          f.cells = R.cells.filter(x => f.cells.includes(x)); this.estimate(); });
        grid.appendChild(lab);
      }
    }
    sc.appendChild(grid);
    const quick = App.el("div", { class: "bar" });
    const setCells = fn => { f.cells = R.cells.filter(fn); this.setup(); };
    quick.append(App.el("button", { class: "btn small", on: { click: () => setCells(() => true) } }, `all ${App.reg.cells.length} cells`),
                 App.el("button", { class: "btn small", on: { click: () => setCells(App.isPair) } }, "all pair cells"),
                 App.el("button", { class: "btn small", on: { click: () => setCells(c => c.endsWith("Synth→Synth")) } }, "Synth→Synth column"));
    sc.appendChild(quick);
    const opt = App.el("div", { class: "grid", style: "margin-top:8px" });
    const num = (label, key, ph, title, parse) => {
      const l = App.el("label", { class: "f", title }, `${label}<input type="text" placeholder="${ph}" value="${f[key] === null || f[key] === undefined ? "" : f[key]}">`);
      l.querySelector("input").addEventListener("change", e => { f[key] = parse(e.target.value.trim()); this.estimate(); });
      return l;
    };
    opt.append(num("first scene", "first", "1", "scenes past the bench's 400 are fresh ones", v => v ? parseInt(v) : 1),
               num("scenes per cell", "n", String(R.defaults.n), `1..${R.defaults.max_n}`, v => v ? parseInt(v) : R.defaults.n));
    const snr = App.el("label", { class: "f", title: "blank: the generator's own range" }, `SNR range [dB]<input type="text" placeholder="${R.scene.snr_db.join("–")} (generator)" value="${f.snr ? f.snr.join("-") : ""}">`);
    snr.querySelector("input").addEventListener("change", e => { const m = e.target.value.match(/(-?[\d.]+)\s*[-–,]\s*(-?[\d.]+)/);
      f.snr = m ? [parseFloat(m[1]), parseFloat(m[2])] : null; this.estimate(); });
    const rho = App.el("label", { class: "f", title: "blank: the cell's own coherence (0 for reuse, 0.9 for multipath)" }, `pair coherence ρ<input type="text" placeholder="cell's own" value="${f.rho === null ? "" : f.rho}">`);
    rho.querySelector("input").addEventListener("change", e => { f.rho = e.target.value.trim() === "" ? null : parseFloat(e.target.value); this.estimate(); });
    const re = App.el("label", { class: "f", title: "the deployed setting on the bench's own scenes is read from the stored bench; tick to compute it with the code and weights in use" }, `recompute<input type="checkbox" id="s-recompute" style="width:auto;align-self:flex-start;margin:8px 0" ${f.recompute ? "checked" : ""}>`);
    re.querySelector("input").addEventListener("change", e => { f.recompute = e.target.checked; this.estimate(); });
    opt.append(snr, rho, re);
    sc.appendChild(opt);
    host.appendChild(sc);
    const bar = App.el("div", { class: "bar" });
    bar.append(App.el("button", { class: "btn primary", id: "s-run", on: { click: () => this.run() } }, "Run"),
               App.el("span", { id: "s-est", class: "small muted" }));
    host.appendChild(bar);
    this.estimate();
  },
  estimate() {
    const f = this.form, R = App.reg, t = R.algorithms[f.alg].s_per_scene, el = $("#s-est");
    if (!el) return;
    if (!f.cells.length) { el.textContent = "pick at least one cell"; return; }
    const dep = App.isDeployed({ ...f, params: this.full("params"), refine_params: this.full("refine_params"), refine: f.refine });
    if (dep && !f.recompute && !f.snr && f.rho === null && f.first + f.n - 1 <= R.scene.bench_n) {
      el.textContent = "the deployed setting on the bench's own scenes: opens at once from the stored bench (tick recompute to run it)"; return;
    }
    // a scene's full time in a run (drawing it, estimating, scoring), per algorithm
    const per = k => { const x = R.algorithms[k].s_per_scene; return x && (x.wall || x); };
    // a run from scene `first` also draws the first - 1 scenes before it (the cell's generator is sequential)
    const gen = R.scene.gen_s, skip = (c) => gen ? (f.first - 1) * (App.isPair(c) ? gen.pair : gen.single) : 0;
    const secOf = k => f.cells.reduce((s, c) => s + skip(c) + f.n * (per(k) ? (App.isPair(c) ? per(k).pair : per(k).single) : 0.05), 0);
    const fmtS = s => s < 90 ? Math.ceil(s) + " s" : Math.ceil(s / 60) + " min";
    // the deployed runs it is compared with (App.baselines): read from the stored bench on its own scenes, else computed
    const stored = !f.snr && f.rho === null && f.first + f.n - 1 <= R.scene.bench_n;
    const base = stored ? 0 : [R.chosen, f.alg].filter((k, j, a) => a.indexOf(k) === j && !(dep && k === f.alg))
      .reduce((s, k) => s + secOf(k), 0);
    // the runs share one runner and take turns for each scene, so together they take their combined time
    el.textContent = `${f.cells.length * f.n} scenes; about ${fmtS(secOf(f.alg) + base)}` + (t ? "" : " (not timed yet)") +
      (base ? ", together with the deployed runs it is compared with (these scenes are not in the stored bench)"
            : "; paired with the stored bench on the same scenes");
  },
  full(where) {
    const f = this.form, a = App.reg.algorithms[f.alg];
    const specs = where === "params" ? a.params : App.reg.refines[f.refine || a.refine].params;
    return Object.fromEntries(specs.map(p => [p.name, f[where][p.name] !== undefined ? f[where][p.name] : (p.apply === "net" ? null : p.default)]));
  },
  async run() {
    const f = this.form;
    if (!f.cells.length) return App.toast("pick at least one cell");
    try {
      const id = await App.startRun({ alg: f.alg, params: this.full("params"), refine: f.refine, refine_params: this.full("refine_params"),
                                      cells: f.cells, first: f.first, n: f.n, snr: f.snr, rho: f.rho, recompute: f.recompute });
      const s = App.runs[id].setup;
      // the deployed setting on the bench's own scenes is (part of) that algorithm's row; anything else is a variant
      const key = App.isDeployed(s) && App.benchScenes(s) && !s.recompute ? s.alg : App.addVar(id);
      App.baselines(s);
      if (!App.st.sel.includes(key)) App.st.sel.push(key);
      if (!s.cells.includes(App.st.cell)) App.st.cell = s.cells[0];          // show a cell the run covers
      App.st.dbg = key; App.st.i = null;
      App.saveHash(); App.emit(); App.load();
    } catch (e) { App.toast(e.message); }
  },
};

// ================================================================ Refinement
Pages.refine = {
  build(sec) {
    const R = App.reg;
    const users = k => Object.entries(R.algorithms).filter(([, a]) => a.refine === k).map(([x]) => App.dot(x) + App.name(x)).join(", ") || "—";
    const allowed = k => Object.entries(R.algorithms).filter(([, a]) => a.refines.includes(k)).length;
    sec.innerHTML = `
    <div class="row">
      <div class="card col"><h2>What the refinement does</h2><ul class="b">
        <li>A spectral readout often finds one lobe for a close pair.</li>
        <li>The ML fit is told M; each angle climbs its own lobe.</li>
        <li>A missing source is added where the fit improves most.</li>
        <li>A pair angle left on the ±70° edge is reported as a miss.</li>
      </ul><button class="btn" id="rf-blocks">Blocks of the ML refinement</button></div>
      <div class="card col"><h2>Options</h2><table class="t"><tr><th>Option</th><th>what it does</th><th>deployed by</th><th class="num">allowed for</th></tr>
        ${Object.entries(R.refines).map(([k, r]) => `<tr><td><b>${r.label}</b></td><td class="small">${Tex.esc(r.help)}</td>
          <td class="small">${users(k)}</td><td class="num">${allowed(k)}</td></tr>`).join("")}</table></div>
    </div>
    <div class="card"><h2>Compare the refinement options of one algorithm</h2>
      <div class="sub">Runs every option on the same scenes; each is judged against the deployed one, paired.</div>
      <div class="bar">
        <label class="f">algorithm<select id="rf-alg">${Object.entries(R.algorithms).filter(([, a]) => a.refines.length > 1)
          .map(([k, a]) => `<option value="${k}">${a.name}</option>`).join("")}</select></label>
        <label class="f">cell<select id="rf-cell">${R.cells.map(c => `<option value="${c}">${App.cellLabel(c)}</option>`).join("")}</select></label>
        <label class="f">scenes<input id="rf-n" type="text" value="${R.scene.bench_n}" style="width:80px"></label>
        <button class="btn primary" id="rf-go">Run every option</button><span class="small muted" id="rf-note"></span></div>
      <div class="row"><div class="col" id="rf-table"></div><div class="col"><div id="rf-plot" class="plot"></div></div></div>
    </div>`;
    $("#rf-alg", sec).value = "music";
    $("#rf-cell", sec).value = "multipath15|Synth→Synth";
    $("#rf-blocks", sec).addEventListener("click", () => App.openAlg("ref"));
    $("#rf-go", sec).addEventListener("click", () => this.go());
  },
  async go() {
    const alg = $("#rf-alg").value, cell = $("#rf-cell").value, n = parseInt($("#rf-n").value) || App.reg.scene.bench_n;
    const a = App.reg.algorithms[alg];
    $("#rf-note").textContent = "running …";
    try {
      const ids = {};
      for (const rf of a.refines) ids[rf] = await App.startRun({ alg, refine: rf, cells: [cell], first: 1, n });
      const wait = async id => { while (!(App.runs[id].state && ["done", "error", "stopped"].includes(App.runs[id].state.status)))
                                   await new Promise(r => setTimeout(r, App.POLL_MS)); return App.result(id); };
      const res = {};
      for (const [rf, id] of Object.entries(ids)) res[rf] = await wait(id);
      const base = ids[a.refine];
      const rows = [];
      for (const [rf, id] of Object.entries(ids)) {
        const s = res[rf] && res[rf].cells[cell];
        const d = rf === a.refine ? null : (await App.api("compare", { a: id, b: base }))[cell];
        rows.push(`<tr ${rf === a.refine ? 'class="chosen"' : ""}><td><b>${App.reg.refines[rf].label}</b>${rf === a.refine ? ' <span class="tag chosen">deployed</span>' : ""}</td>
          <td class="num">${s ? `${App.fmt(s.gospa)} <span class="muted">[${App.fmt(s.gospa_lo)}, ${App.fmt(s.gospa_hi)}]</span>` : "—"}</td>
          <td class="num">${s ? App.fmt(s.md_pct, 1) : "—"}</td>
          <td class="num">${d ? `${d.diff > 0 ? "+" : ""}${App.fmt(d.diff)} <span class="muted">[${App.fmt(d.lo)}, ${App.fmt(d.hi)}]</span> <span class="tag ${d.verdict}">${d.verdict}</span>` : "—"}</td></tr>`);
      }
      $("#rf-table").innerHTML = `<table class="t"><tr><th>refinement</th><th class="num">GOSPA [95% CI]</th><th class="num">MD %</th>
        <th class="num">vs deployed, paired</th></tr>${rows.join("")}</table>
        <p class="small muted">${App.cellLabel(cell)}, scenes 1–${n}. "beats": its whole 95% interval of the difference is below 0.</p>`;
      Mc.snrPlot($("#rf-plot"), Object.entries(ids).filter(([rf]) => res[rf] && res[rf].records[cell]).map(([rf], j) => ({
        key: rf, recs: res[rf].records[cell], color: App.SLOT[j % App.SLOT.length], name: App.reg.refines[rf].label, alg,
        variant: rf !== a.refine, symbol: App.symbol(alg, rf === a.refine), dash: rf === a.refine ? "solid" : "dot" })), cell);
      $("#rf-note").textContent = "";
    } catch (e) { App.toast(e.message); $("#rf-note").textContent = ""; }
  },
};

// ================================================================ Score
Pages.score = {
  build(sec) {
    const s = App.reg.scene, c = s.gospa_c_deg, p = s.gospa_p;
    const eq = t => `<div class="eq" style="font-size:16px;margin:8px 0">${Tex.html("$\\displaystyle " + t + "$", true)}</div>`;
    sec.innerHTML = `
    <div class="row">
      <div class="card col"><h2>GOSPA: the ranking metric</h2>
        ${eq(`\\mathrm{GOSPA}=\\Big(\\min_{\\pi}\\sum_{(i,j)\\in\\pi}\\min(|\\hat\\theta_j-\\theta_i|,c)^{${p}}+\\tfrac{c^{${p}}}{2}\\,\\big|\\,|\\hat{\\boldsymbol\\theta}|-|\\boldsymbol\\theta|\\,\\big|\\Big)^{1/${p}}`)}
        <ul class="b"><li>${Tex.html(`$c=${c}^\\circ$`)}: an error beyond it costs the same as a miss.</li>
          <li>${Tex.html("$\\pi$")}: the best one-to-one assignment of estimates to truths.</li>
          <li>A missing estimate costs ${Tex.html(`$c^{${p}}/2$`)}; it cannot be hidden.</li>
          <li>Per cell: the RMS of the per-scene GOSPA, with a bootstrap 95% CI.</li>
          <li>"beats": the paired difference's whole 95% interval lies below 0.</li></ul></div>
      <div class="card col"><h2>Detections, RMS and misses</h2>
        ${eq(`\\text{detected}\\iff |\\hat\\theta_{\\pi(i)}-\\theta_i|\\le\\min\\!\\big(${c}^\\circ,\\ \\tfrac12\\min_{k\\ne l}|\\theta_k-\\theta_l|\\big)\\quad(\\text{one source: }${c}^\\circ)`)}
        <ul class="b"><li><b>Matching:</b> one-to-one (Hungarian), cost capped at ${c}°: one estimate serves one source.</li>
          <li>Half the separation: one estimate cannot detect both sources.</li>
          <li>A source left without an estimate is a miss; its error is recorded as 180°.</li>
          <li><b>RMS:</b> over the detected sources only; read it with MD.</li>
          <li><b>MD %:</b> share of the true sources not detected.</li>
          <li><b>Per seed and CDF:</b> each scene's GOSPA, the number the table's RMS is taken over.</li></ul></div>
    </div>
    <div class="card"><h2>The Cramér–Rao bound</h2>
      ${eq("\\mathbf F=\\frac{2T}{\\sigma^2}\\,\\mathrm{Re}\\big[(\\mathbf D^H\\mathbf P_{\\mathbf A}^{\\perp}\\mathbf D)\\odot\\hat{\\mathbf P}_s^{T}\\big],\\qquad \\mathrm{CRB}(\\theta_m)=\\tfrac{180}{\\pi}\\sqrt{[\\mathbf F^{-1}]_{mm}}\\ [^\\circ]")}
      <ul class="b"><li>Deterministic (Stoica–Nehorai) bound for this scene's own waveforms.</li>
        <li>Per scene: the RMS over sources; per cell: the RMS over scenes.</li>
        <li>On GOSPA's scale it is multiplied by ${Tex.html("$\\sqrt{M}$")}: GOSPA adds the sources.</li>
        <li>It holds for unbiased estimators; a learned prior can sit below it.</li>
        <li>A reference, not a floor: GOSPA caps a large error, the CRLB does not. In hard cells a row can score below it.</li></ul></div>`;
  },
};
