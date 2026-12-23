// One scene, step by step: a single plot that redraws per step (the page never scrolls between steps), step pills,
// arrow keys and a strip of the running values. The step is kept when the scene changes, so scenes compare at it.
"use strict";
const Dbg = { host: null, item: null, steps: [], key: null, CONE_PAD: 5 };

Dbg.build = function (host) {
  Dbg.host = host;
  host.innerHTML = `<div id="d-empty" class="small muted">Tick an algorithm above; then pick a scene here (or click one in the plots above).</div>
  <div id="d-body" style="display:none">
    <div class="bar">
      <label class="f">series<select id="d-ser"></select></label>
      <label class="f">cell<span id="d-cell" class="small" style="padding:5px 0"></span></label>
      <label class="f">scene<span style="display:flex;gap:4px"><button class="btn small" id="d-prev">◀</button>
        <input id="d-i" type="text" style="width:70px"><button class="btn small" id="d-next">▶</button></span></label>
      <button class="btn small" id="d-worst">worst</button><button class="btn small" id="d-median">median</button>
      <button class="btn small" id="d-best">best</button>
      <button class="btn small" id="d-blocks">Blocks of this algorithm on this scene</button>
      <button class="btn small" id="d-why" title="redraw one ingredient of this scene many times (bench scenes only)">What makes it hard?</button>
      <span id="d-note" class="small muted"></span>
    </div>
    <div class="pills" id="d-pills"></div>
    <div class="pills" id="d-sub" style="margin-top:-4px"></div>
    <div class="stepper"><div><div class="explain" id="d-explain"></div><div id="d-plot" class="stepplot"></div>
      <div class="bar small muted" style="margin-top:2px"><button class="btn small" id="d-back">◀ Back</button>
        <button class="btn small" id="d-fwd">Next ▶</button><span>or <kbd>←</kbd> <kbd>→</kbd></span></div></div>
      <div class="chain" id="d-chain"></div></div>
    <div id="d-why-out" style="margin-top:10px"></div>
  </div>`;
  const q = s => host.querySelector(s);
  q("#d-ser").addEventListener("change", e => Dbg.open(e.target.value, App.st.i, false));
  q("#d-i").addEventListener("change", e => Dbg.open(App.st.dbg, parseInt(e.target.value) || 1, false));
  q("#d-prev").addEventListener("click", () => Dbg.nextScene(-1));
  q("#d-next").addEventListener("click", () => Dbg.nextScene(1));
  q("#d-worst").addEventListener("click", () => Dbg.rank("worst"));
  q("#d-median").addEventListener("click", () => Dbg.rank("median"));
  q("#d-best").addEventListener("click", () => Dbg.rank("best"));
  q("#d-back").addEventListener("click", () => Dbg.move(-1));
  q("#d-fwd").addEventListener("click", () => Dbg.move(1));
  q("#d-blocks").addEventListener("click", () => {
    const s = Mc.dbgSeries();
    if (s) { Alg.useScene(s.alg, s.id, App.st.cell, App.st.i); App.openAlg(s.alg); }
  });
  q("#d-why").addEventListener("click", () => Dbg.why());
};

Dbg.recs = () => { const s = Mc.dbgSeries(); return s ? s.recs : []; };
// a series' scene (i null: keep the scene if that series has it, else its first); scroll = bring the stepper into view
Dbg.open = function (key, i, scroll = true) {
  App.st.dbg = key; App.st.i = i; App.saveHash();
  if (scroll) Dbg.host.scrollIntoView({ behavior: "smooth", block: "start" });
  Mc.scatter(Mc.ready());
  Dbg.render();
};
Dbg.nextScene = function (d) {
  const R = Dbg.recs(); if (!R.length) return;
  const k = R.findIndex(r => r.i === App.st.i);
  Dbg.open(App.st.dbg, R[Math.max(0, Math.min(R.length - 1, k + d))].i, false);
};
Dbg.rank = function (which) {
  const R = [...Dbg.recs()].sort((a, b) => a.gospa - b.gospa);
  if (!R.length) return;
  Dbg.open(App.st.dbg, (which === "best" ? R[0] : which === "worst" ? R[R.length - 1] : R[Math.floor(R.length / 2)]).i, false);
};

Dbg.render = async function () {
  if (!Dbg.host) return;
  const q = s => Dbg.host.querySelector(s), S = Mc.ready(), ser = Mc.dbgSeries(S);
  if (!ser) { q("#d-body").style.display = "none"; q("#d-empty").style.display = ""; return; }
  q("#d-body").style.display = ""; q("#d-empty").style.display = "none";
  const R = ser.recs;
  let msg = "";
  if (App.st.i && !R.some(r => r.i === App.st.i)) {   // a scene this series lacks: its nearest scene, and say so
    const want = App.st.i, near = R.reduce((b, r) => Math.abs(r.i - want) < Math.abs(b.i - want) ? r : b, R[0]);
    msg = `scene ${want} is not in this series (scenes ${R[0].i}–${R[R.length - 1].i}): showing ${near.i}`;
    App.st.i = near.i; App.saveHash();
  }
  if (!App.st.i) App.st.i = R[0].i;
  q("#d-ser").innerHTML = S.map(x => `<option value="${x.key}">${Tex.esc(x.name)}</option>`).join("");
  q("#d-ser").value = ser.key; q("#d-cell").textContent = App.cellLabel(App.st.cell); q("#d-i").value = App.st.i;
  const s = ser.res.setup, id = ser.id;
  q("#d-why").disabled = !(s.snr === null && s.rho === null && App.st.i <= App.reg.scene.bench_n);
  const key = `${id}|${App.st.cell}|${App.st.i}`;
  if (key === Dbg.key && Dbg.item) { q("#d-note").textContent = msg; return Dbg.draw(); }
  Dbg.key = key;
  q("#d-note").textContent = "computing this scene …";
  try {
    const it = await App.api("item", { id, cell: App.st.cell, i: App.st.i });
    if (key !== Dbg.key) return;                       // a newer request won
    const prev = Dbg.steps[App.st.step];
    Dbg.item = it; Dbg.steps = Dbg.buildSteps(it);
    if (prev) {                                        // keep the step: same stage, same sub-step if it exists
      const same = Dbg.steps.findIndex(t => t.stage === prev.stage && t.sub === prev.sub);
      const stage = Dbg.steps.findIndex(t => t.stage === prev.stage);
      App.st.step = same >= 0 ? same : stage >= 0 ? stage : Math.min(App.st.step, Dbg.steps.length - 1);
    }
    App.st.step = Math.max(0, Math.min(App.st.step, Dbg.steps.length - 1));
    q("#d-note").textContent = msg;
    q("#d-why-out").innerHTML = "";
    Dbg.draw();
  } catch (e) { q("#d-note").textContent = ""; App.toast(e.message); }
};

Dbg.STAGES = [["scene", "1 Scene"], ["cov", "2 Covariance"], ["output", "3 Output"], ["readout", "4 Readout"],
              ["refine", "5 Refinement"], ["score", "6 Score"]];
Dbg.PARTS = [["schedule", "a λ, p per layer"], ["heat", "b spectrum per layer"], ["sparse", "c sparsity per layer"],
             ["stems", "d last layer"]];             // the Output step of an algorithm whose layers are MFOCUSS iterations
Dbg.buildSteps = function (it) {
  const st = [{ stage: "scene", sub: 0 }, { stage: "cov", sub: 0 }];
  if (it.layers) Dbg.PARTS.forEach(([part], k) => st.push({ stage: "output", sub: k, part }));
  else st.push({ stage: "output", sub: 0 });
  st.push({ stage: "readout", sub: 0 });
  const rf = it.refine;
  if (rf.kind === "none") st.push({ stage: "refine", sub: 0, none: true });
  else {
    rf.climbs.forEach((c, ci) => c.steps.forEach((u, k) => st.push({ stage: "refine", sub: st.filter(t => t.stage === "refine").length, climb: ci, k })));
    st.push({ stage: "refine", sub: st.filter(t => t.stage === "refine").length, result: true });
  }
  st.push({ stage: "score", sub: 0 });
  return st;
};
Dbg.move = function (d) {
  if (!Dbg.steps.length) return;
  App.st.step = Math.max(0, Math.min(Dbg.steps.length - 1, App.st.step + d));
  App.saveHash(); Dbg.draw();
};

Dbg.draw = function () {
  const it = Dbg.item, q = s => Dbg.host.querySelector(s);
  if (!it) return;
  App.st.step = Math.max(0, Math.min(App.st.step || 0, Dbg.steps.length - 1));   // a link may name a step this scene lacks
  const cur = Dbg.steps[App.st.step];
  q("#d-pills").innerHTML = Dbg.STAGES.map(([k, l]) => `<span class="pill ${cur.stage === k ? "on" : ""}" data-stage="${k}">${l}</span>`).join("");
  for (const p of q("#d-pills").children) p.addEventListener("click", () => {
    App.st.step = Dbg.steps.findIndex(t => t.stage === p.dataset.stage); App.saveHash(); Dbg.draw(); });
  const subs = Dbg.steps.map((t, k) => [t, k]).filter(([t]) => t.stage === cur.stage && !t.none);
  const subLabel = t => t.part ? Dbg.PARTS.find(([k]) => k === t.part)[1]
    : t.result ? "result" : `${it.refine.climbs.length > 1 ? "abc"[t.climb] : ""}${t.k + 1}`;
  q("#d-sub").innerHTML = subs.length > 1 ? subs.map(([t, k]) =>
    `<span class="pill sub ${k === App.st.step ? "on" : ""}" data-k="${k}">${subLabel(t)}</span>`).join("") : "";
  for (const p of q("#d-sub").children) p.addEventListener("click", () => { App.st.step = +p.dataset.k; App.saveHash(); Dbg.draw(); });
  Dbg[cur.stage](q("#d-plot"), it, cur);
  Dbg.chain(cur);
};

// ---------------------------------------------------------------- plots per stage
Dbg.lay = (extra = {}) => Mc.layout({ title: { text: "angle θ [deg]" }, range: [-90, 90] }, {}, Object.assign({
  shapes: [{ type: "rect", xref: "x", yref: "paper", x0: -90, x1: -App.reg.scene.cone_deg, y0: 0, y1: 1, fillcolor: "#f1f1f1", line: { width: 0 }, layer: "below" },
           { type: "rect", xref: "x", yref: "paper", x0: App.reg.scene.cone_deg, x1: 90, y0: 0, y1: 1, fillcolor: "#f1f1f1", line: { width: 0 }, layer: "below" }],
  margin: { l: 56, r: 12, t: 26, b: 44 } }, extra));
Dbg.truth = (it, lay) => { for (const g of it.gt) lay.shapes.push({ type: "line", xref: "x", yref: "paper", x0: g, x1: g, y0: 0, y1: 1,
                                                                   line: { color: Mc.INK, width: 1.5, dash: "dash" } }); return lay; };
Dbg.say = html => { Dbg.host.querySelector("#d-explain").innerHTML = html; };
Dbg.at = (grid, db, a) => { let k = 0; for (let j = 1; j < grid.length; j++) if (Math.abs(grid[j] - a) < Math.abs(grid[k] - a)) k = j; return db[k]; };
Dbg.algColor = it => App.color(it.alg);
Dbg.SKIP_INK = "#9a9a9a";                             // a curve that is not the algorithm's own (Hof's edge rule)
Dbg.FIT_INK = "#4d4d4d";                              // the refinement's ML fit: not the algorithm's spectrum
Dbg.mark = (it, deployed = true) => ({ symbol: App.symbol(it.alg, deployed), size: 12, color: Dbg.algColor(it), line: { color: "#fff", width: 1.5 } });

Dbg.plotScene = function (div, it) {
  const pw = it.scene.powers.length ? it.scene.powers : it.gt.map(() => 1);
  const tr = [{ type: "bar", name: "sources (direct path)", x: it.gt, y: pw, width: 1.2, marker: { color: Mc.INK },
                hovertemplate: "source at %{x:.2f}°, power %{y:.2f}<extra></extra>" }];
  if (it.scene.echoes.length) tr.push({ type: "bar", name: "echoes", x: it.scene.echoes.map(e => e.angle),
    y: it.scene.echoes.map(e => e.amp * e.amp * pw[e.src]), width: 1.2, marker: { color: "#9a9a9a" },
    customdata: it.scene.echoes.map(e => e.src + 1), hovertemplate: "echo of source %{customdata} at %{x:.1f}°, power %{y:.3f}<extra></extra>" });
  Plotly.react(div, tr, Dbg.lay({ yaxis: { title: { text: "power (linear)" }, gridcolor: Mc.GRID, rangemode: "tozero" }, barmode: "overlay" }), Mc.CFG);
};
Dbg.plotEig = function (div, it) {
  const n = it.eig.length;
  Plotly.react(div, [{ type: "bar", x: it.eig.map((_, k) => k + 1), y: it.eig.map(v => v / it.eig[0]), customdata: it.eig,
    marker: { color: it.eig.map((_, k) => k < it.M ? "#257de0" : "#9a9a9a") },
    hovertemplate: "ν<sub>%{x}</sub> = %{customdata:.4g} (noise power 1)<br>ν<sub>%{x}</sub>/ν<sub>1</sub> = %{y:.3g}<extra></extra>" }],
    Mc.layout({ title: { text: "eigenvalue index i (blue: the M signal ones)" }, dtick: 1, range: [0.4, n + 0.6] },
              { title: { text: "ν<sub>i</sub> / ν<sub>1</sub> (log)" }, type: "log" }, { margin: { l: 56, r: 12, t: 26, b: 44 } }), Mc.CFG);
};

Dbg.scene = function (div, it) {
  Dbg.plotScene(div, it);
  const sc = it.scene;
  Dbg.say(`<ul class="b"><li><b>Truth:</b> ${it.gt.map(v => App.fmt(v, 2) + "°").join(", ")}; SNR ${App.fmt(it.snr, 1)} dB per element.</li>
    ${it.M === 2 ? `<li><b>Waveforms:</b> correlation |ρ| = ${sc.coherence ?? "—"} over the ${App.reg.scene.T} snapshots${sc.path_phase_deg ? `; path phase ${sc.path_phase_deg}°` : ""}.</li>` : ""}
    <li><b>Echoes:</b> ${sc.echoes.length ? `${sc.echoes.length} (DataSim), grey bars` : "none (synthetic scene)"}.</li></ul>`);
};
Dbg.cov = function (div, it) {
  Dbg.plotEig(div, it);
  const gap = it.eig.length > it.M ? it.eig[it.M - 1] / it.eig[it.M] : null;
  Dbg.say(`<ul class="b"><li>${Tex.html("$\\hat{\\mathbf R}=\\tfrac1T\\mathbf X\\mathbf X^H$")}: ${it.eig.length} eigenvalues; the M = ${it.M} largest carry the sources.</li>
    <li>Signal-to-noise eigen gap ${Tex.html("$\\nu_M/\\nu_{M+1}$")} = ${gap ? gap.toPrecision(3) : "—"}: small means the sources hide in the noise.</li></ul>`);
};
Dbg.curve = function (it, extraTraces = [], lay = null, curveName = null) {
  const o = it.output;
  const tr = [{ type: "scatter", mode: "lines", name: curveName || o.label, x: o.grid, y: o.db,
                line: { color: o.kind === "skipped" ? Dbg.SKIP_INK : Dbg.algColor(it), width: 2 },
                hovertemplate: "%{x:.1f}°: %{y:.2f} dB<extra></extra>" }];
  return [tr.concat(extraTraces), Dbg.truth(it, lay || Dbg.lay({ yaxis: { title: { text: "dB re. max" }, gridcolor: Mc.GRID } }))];
};
Dbg.output = function (div, it, cur) {
  if (it.output.kind === "skipped") return Dbg.skipped(div, it);
  if (cur && cur.part) return Dbg[cur.part](div, it);
  const o = it.output, extra = [];
  const [tr, lay] = Dbg.curve(it, extra);
  if (o.mu) {
    o.mu.forEach((m, k) => lay.shapes.push({ type: "rect", xref: "x", yref: "paper", x0: m - o.sigma[k], x1: m + o.sigma[k], y0: 0, y1: 1,
                                             fillcolor: Dbg.algColor(it), opacity: 0.14, line: { width: 0 } }));
    tr.push({ type: "scatter", mode: "markers", name: "network μ (± σ shaded)", x: o.mu, y: o.mu.map(m => Dbg.at(o.grid, o.db, m)),
              marker: Dbg.mark(it, false), hovertemplate: "μ = %{x:.2f}°<extra></extra>" });
  }
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(o.kind === "spectrum" ? `<ul class="b"><li><b>${Tex.esc(o.label)}</b>: the curve the readout picks peaks from.</li>
      <li>Dashed lines: the truth; grey bands: outside the ±${App.reg.scene.cone_deg}° cone.</li></ul>`
    : `<ul class="b"><li><b>${Tex.esc(o.label)}</b>: ${!o.mu ? "the fit the joint search maximises"
        : o.readout !== "raw" ? "the fit the network's MAP readout maximises"
        : it.refine.kind === "none" ? "for reference only: this setting keeps the network's own picks"
        : "the fit the refinement climbs, from the network's own picks"}.</li>
      ${o.mu ? `<li>The network proposes μ = ${o.mu.map(v => App.fmt(v, 2) + "°").join(", ")} with σ = ${o.sigma.map(v => App.fmt(v, 2) + "°").join(", ")}.</li>` : ""}</ul>`);
};
// ---------------------------------------------------------------- MFOCUSS's layers (DU-MFOCUSS, MFOCUSS): Output sub-steps
Dbg.skipped = function (div, it) {
  const [tr, lay] = Dbg.curve(it);
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>No ${Tex.esc(App.name(it.alg))} ran on this scene.</b> Hof's edge rule: the beamscan's maximum is on the
      dictionary's end atom (${App.fmt(it.output.edge, 1)}°), so it returns no angle.</li>
    <li>Grey: that beamscan, not ${Tex.esc(App.name(it.alg))}'s spectrum.</li></ul>`);
};
Dbg.layerShade = (L, yref) => L.run < L.K ? [{ type: "rect", xref: "x", yref, x0: L.run + 0.5, x1: L.K + 0.5, y0: 0, y1: 1,
  fillcolor: "#f1f1f1", line: { width: 0 }, layer: "below" }] : [];
Dbg.strongest = M => M > 1 ? `${M} strongest peaks` : "strongest peak";   // "the 2 strongest peaks", "the strongest peak"
Dbg.schedule = function (div, it) {
  const L = it.layers, k = L.sched.lam.map((_, j) => j + 1), du = it.alg === "du";
  const ax = (t, dom) => ({ title: { text: t }, type: "log", domain: dom, gridcolor: Mc.GRID, zeroline: false, linecolor: "#bbb",
                            ticks: "outside", tickcolor: "#bbb", exponentformat: "power" });
  const line = (name, y, yaxis, alg, deployed) => ({ type: "scatter", mode: "lines+markers", name, x: k, y, yaxis,
    line: { color: App.color(alg), width: 2 }, legendgroup: name,
    marker: { symbol: App.symbol(alg, deployed), size: 8, color: App.color(alg), line: { color: App.color(alg), width: 1.5 } },
    hovertemplate: `layer %{x}: %{y:.3g}<extra>${Tex.esc(name)}</extra>` });
  const own = App.name(it.alg), ba = L.base_alg || "mfocuss", bn = App.name(ba);   // DU's anchor: MFOCUSS tuned
  const tr = [line(`${own} λ<sub>k</sub>`, L.sched.lam, "y", it.alg, true), line(`${own} p<sub>k</sub>`, L.sched.p, "y2", it.alg, true)];
  if (L.base) tr.push(Object.assign(line(`${bn}'s own λ`, L.base.lam, "y", ba, false), { line: { color: App.color(ba), width: 1.5, dash: "dot" } }),
                      Object.assign(line(`${bn}'s own p`, L.base.p, "y2", ba, false), { line: { color: App.color(ba), width: 1.5, dash: "dot" } }));
  const bound = yref => ({ type: "line", xref: "paper", yref, x0: 0, x1: 1, y0: 1, y1: 1, line: { color: Mc.INK, width: 1.5, dash: "dot" } });
  const lay = Mc.layout({ title: { text: "layer k (one MFOCUSS iteration)" }, range: [0.5, L.K + 0.5], anchor: "y2" }, {}, {
    yaxis: ax("λ<sub>k</sub> (log)", [0.54, 1]), yaxis2: ax("p<sub>k</sub> (log)", [0, 0.46]),
    shapes: [...Dbg.layerShade(L, "paper"), bound("y"), bound("y2")],
    annotations: [{ xref: "paper", yref: "y", x: 1, y: 0, text: [...L.sched.lam, ...L.sched.p].some(v => v >= 1) ? "upper bound 1 (dotted): reached" : "upper bound 1 (dotted), never reached", showarrow: false,
                    xanchor: "right", yanchor: "bottom", font: { size: 11, color: Mc.INK } }],
    margin: { l: 64, r: 12, t: 26, b: 44 } });
  Plotly.react(div, tr, lay, Mc.CFG);
  // one format for every value: 1 − x near the upper bound, else 2 significant digits (exponent below 0.1)
  const fv = v => v >= 0.999 ? "1 − " + (1 - v).toExponential(1) : v < 0.1 ? v.toExponential(1) : v.toPrecision(2);
  const rng = v => { const lo = fv(Math.min(...v)), hi = fv(Math.max(...v));   // equal once shown: float32 noise is not a range
    return lo === hi ? `${lo} in every layer` : `${lo} to ${hi}`; };
  const inside = [...L.sched.lam, ...L.sched.p].every(v => v > 0 && v < 1);
  Dbg.say(`<ul class="b"><li><b>${own}'s λ<sub>k</sub> and p<sub>k</sub></b> on this scene: λ ${rng(L.sched.lam)}, p ${rng(L.sched.p)}.
      ${inside ? "Both stay strictly inside (0, 1)." : "<b>Not inside (0, 1) on every layer.</b>"}</li>
    ${du ? `<li>${Tex.html("$v_k=\\sigma(\\mathrm{logit}\\,v^{0}_k+\\Delta_k)$")}: DU shifts ${bn}'s own value (hollow ${App.GLYPH[App.alg(ba).marker][1]}) in log-odds; |Δ<sub>k</sub>| ≤ ${L.s_max}.</li>` : ""}
    ${it.alg === "mft" ? `<li>One λ and one p for every layer: the ${L.estimator} estimator's pick from this scene's features.</li>` : ""}
    <li>It ran ${L.run} of ${L.K} layers${L.run < L.K ? "; grey: after Hof's stop rule" : ""}. MCP: none in this ${own}.</li></ul>`);
};
Dbg.heat = function (div, it) {
  const L = it.layers, y = L.heat.map((_, j) => j + 1);
  const px = [], py = [];
  L.peaks.forEach((pk, j) => pk.forEach(a => { px.push(a); py.push(j + 1); }));
  const tr = [{ type: "heatmap", x: L.grid, y, z: L.heat, zmin: L.floor, zmax: 0, name: "spectrum per layer",
                colorscale: [[0, "#ffffff"], [0.5, "#a9a9b8"], [1, "#1f1f3a"]],
                colorbar: { title: { text: "dB re. the layer's max", side: "right" }, thickness: 12, len: 0.9 },
                hovertemplate: "layer %{y}, %{x:.1f}°: %{z:.1f} dB<extra></extra>" },
              { type: "scatter", mode: "markers", name: `the ${Dbg.strongest(it.M)} per layer`, x: px, y: py,
                marker: Object.assign(Dbg.mark(it, true), { size: 7, line: { color: "#fff", width: 1 } }),
                hovertemplate: "layer %{y}: peak at %{x:.2f}°<extra></extra>" }];
  const lay = Dbg.truth(it, Dbg.lay({ yaxis: { title: { text: "layer k" }, range: [L.run + 0.5, 0.5], gridcolor: Mc.GRID } }));
  lay.legend = { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { size: 11 } };
  lay.showlegend = true;
  Plotly.react(div, tr, lay, Mc.CFG);
  const runs = ok => {                               // the layers where ok(j) holds, as "layer a" / "layers a–b, c"
    const r = [];
    L.peaks.forEach((_, j) => { if (ok(j)) { const t = r[r.length - 1]; if (t && t[1] === j) t[1] = j + 1; else r.push([j + 1, j + 1]); } });
    return !r.length ? "" : `layer${r.length > 1 || r[0][0] !== r[0][1] ? "s" : ""} ${r.map(([a, b]) => a === b ? a : `${a}–${b}`).join(", ")}`;
  };
  const few = runs(j => L.peaks[j].length < it.M), weak = runs(j => L.peak_db[j].some(v => v < L.weak_db));
  Dbg.say(`<ul class="b"><li><b>Each row is one layer's power spectrum</b>, in dB re. that layer's maximum (floor ${L.floor} dB),
      max-pooled to ${App.fmt(L.grid[1] - L.grid[0], 1)}°. Layer 1 is at the top.</li>
    <li>Markers: the ${Dbg.strongest(it.M)} per layer. Dashed: the truth.${few ? ` Fewer than ${it.M} peak${it.M > 1 ? "s" : ""} on ${few}.` : ""}</li>
    ${weak ? `<li>On ${weak}, a marked peak is under ${L.weak_db} dB: a weak side lobe, not a second path.</li>` : ""}</ul>`);
};
Dbg.sparse = function (div, it) {
  const L = it.layers, k = L.atoms.map((_, j) => j + 1);
  const tr = [{ type: "scatter", mode: "lines+markers", name: "atoms kept (not pruned)", x: k, y: L.atoms, line: { color: Dbg.algColor(it), width: 2 },
                marker: { symbol: App.symbol(it.alg, true), size: 8, color: Dbg.algColor(it) }, hovertemplate: "layer %{x}: %{y} atoms kept<extra></extra>" },
              { type: "scatter", mode: "lines+markers", name: `atoms within ${-L.floor} dB of the layer's max`, x: k, y: L.above,
                line: { color: Mc.INK, width: 2, dash: "dash" }, marker: { symbol: "circle-open", size: 8, color: Mc.INK },
                hovertemplate: "layer %{x}: %{y} atoms above the floor<extra></extra>" }];
  const lay = Mc.layout({ title: { text: "layer k" }, range: [0.5, L.K + 0.5] },
                        { title: { text: "atoms (log)" }, type: "log", dtick: 1, range: [-0.1, Math.log10(L.G) + 0.15] },
                        { shapes: [...Dbg.layerShade(L, "paper"),
                                   { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: it.M, y1: it.M, line: { color: Mc.INK, width: 1, dash: "dot" } }],
                          annotations: [{ xref: "paper", yref: "y", x: 1, y: Math.log10(it.M), text: `M = ${it.M} source${it.M > 1 ? "s" : ""}`, showarrow: false,
                                          xanchor: "right", yanchor: "bottom", font: { size: 11, color: Mc.INK } }],
                          margin: { l: 56, r: 12, t: 26, b: 44 } });
  Plotly.react(div, tr, lay, Mc.CFG);
  const last = L.above[L.above.length - 1];
  Dbg.say(`<ul class="b"><li><b>How sparse each layer is:</b> ${L.G} atoms at the start; ${L.atoms[L.atoms.length - 1]} kept at the last layer,
      ${last} of them within ${-L.floor} dB of its maximum.</li>
    <li>The readout then takes the M = ${it.M} largest peak${it.M > 1 ? "s" : ""} among the ${last} atoms within ${-L.floor} dB.</li></ul>`);
};
Dbg.stems = function (div, it) {
  const o = it.output, L = it.layers, xs = [], ys = [], tx = [], ty = [];
  o.grid.forEach((g, j) => { if (o.db[j] > L.floor) { xs.push(g, g, null); ys.push(L.floor, o.db[j], null); tx.push(g); ty.push(o.db[j]); } });
  const tr = [{ type: "scatter", mode: "lines", name: "last layer: atoms above the floor", x: xs, y: ys, line: { color: Dbg.algColor(it), width: 2 }, hoverinfo: "skip" },
              { type: "scatter", mode: "markers", name: "atom power", x: tx, y: ty, showlegend: false,
                marker: { symbol: "circle", size: 8, color: Dbg.algColor(it), line: { color: "#fff", width: 1.5 } },
                hovertemplate: "%{x:.1f}°: %{y:.2f} dB<extra></extra>" },
              { type: "scatter", mode: "markers", name: `raw angles (${it.raw.length} of ${it.M})`, x: it.raw, y: it.raw.map(a => Dbg.at(o.grid, o.db, a)),
                marker: Object.assign(Dbg.mark(it, false), { size: 13 }), hovertemplate: "%{x:.3f}°<extra></extra>" }];
  const lay = Dbg.truth(it, Dbg.lay({ yaxis: { title: { text: "dB re. max" }, range: [L.floor - 1, 2], gridcolor: Mc.GRID } }));
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>${Tex.esc(o.label)}</b>, as stems: ${tx.length} atom${tx.length === 1 ? "" : "s"} above ${L.floor} dB
      (${tx.map(v => App.fmt(v, 1) + "°").join(", ")}).</li>
    <li>The readout picks the ${Dbg.strongest(it.M)} (M = ${it.M}): ${it.raw.map(v => App.fmt(v, 2) + "°").join(", ") || "none"}.</li></ul>`);
};
Dbg.readout = function (div, it) {
  const o = it.output;
  const [tr, lay] = Dbg.curve(it);
  tr.push({ type: "scatter", mode: "markers", name: `raw angles (${it.raw.length} of ${it.M})`, x: it.raw, y: it.raw.map(a => Dbg.at(o.grid, o.db, a)),
            marker: Dbg.mark(it, false), hovertemplate: "%{x:.3f}°<extra></extra>" });
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>Raw angles:</b> ${it.raw.length ? it.raw.map(v => App.fmt(v, 3) + "°").join(", ") : "none"} (${it.raw.length} of M = ${it.M}).</li>
    ${it.raw.length < it.M ? "<li>Fewer than M: the curve has fewer separated peaks than sources.</li>" : ""}</ul>`);
};
Dbg.refine = function (div, it, cur) {
  const rf = it.refine;
  if (cur.none) {
    const [tr, lay] = Dbg.curve(it);
    tr.push({ type: "scatter", mode: "markers", name: "final = raw", x: it.est, y: it.est.map(a => Dbg.at(it.output.grid, it.output.db, a)), marker: Dbg.mark(it) });
    Plotly.react(div, tr, lay, Mc.CFG);
    Dbg.say(`<ul class="b"><li>No refinement in this setup: the final angles are the raw ones.</li></ul>`); return;
  }
  if (cur.result) return Dbg.refineResult(div, it);
  const c = rf.climbs[cur.climb], u = c.steps[cur.k];
  const lay = Dbg.truth(it, Dbg.lay({ yaxis: { title: { text: "1-D fit with the others projected out [dB]" }, gridcolor: Mc.GRID } }));
  for (const o of u.others) lay.shapes.push({ type: "line", xref: "x", yref: "paper", x0: o, x1: o, y0: 0, y1: 1, line: { color: "#9a9a9a", width: 2, dash: "dot" } });
  const tr = [{ type: "scatter", mode: "lines", name: `ML fit, 1-D (not ${App.name(it.alg)}'s spectrum)`, x: rf.grid, y: u.f,
                line: { color: Dbg.FIT_INK, width: 2 },
                hovertemplate: "%{x:.1f}°: %{y:.2f} dB<extra></extra>" }];
  if (u.frm !== null) tr.push({ type: "scatter", mode: "markers", name: "from", x: [u.frm], y: [Dbg.at(rf.grid, u.f, u.frm)], marker: Dbg.mark(it, false) });
  tr.push({ type: "scatter", mode: "markers", name: "to", x: [u.to], y: [Dbg.at(rf.grid, u.f, u.to)], marker: Dbg.mark(it, true) });
  if (u.frm !== null && u.frm !== u.to) lay.annotations = [{ x: u.to, y: Dbg.at(rf.grid, u.f, u.to), ax: u.frm, ay: Dbg.at(rf.grid, u.f, u.frm),
    xref: "x", yref: "y", axref: "x", ayref: "y", showarrow: true, arrowhead: 2, arrowwidth: 1.5, arrowcolor: Mc.INK }];
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>${rf.climbs.length > 1 ? `Start ${"abc"[cur.climb]} (${Tex.esc(c.start)}), ` : ""}update ${cur.k + 1} of ${c.steps.length}</b>:
      ${u.step === "add" ? "a missing source is added at the fit's best angle" : `sweep ${u.sweep}, angle ${u.k + 1} climbs its own lobe`}.</li>
    <li>${u.frm === null ? "" : `${App.fmt(u.frm, 2)}° → `}${App.fmt(u.to, 2)}°; dotted grey: the other angles, projected out.</li>
    <li>The curve is the ML fit this update climbs, not ${Tex.esc(App.name(it.alg))}'s spectrum (step 3).</li></ul>`);
};
Dbg.refineResult = function (div, it) {
  const rf = it.refine;
  const [tr, lay] = Dbg.curve(it, [], Dbg.lay({ yaxis: { title: { text: "ML fit [dB]" }, gridcolor: Mc.GRID } }));
  tr[0] = { type: "scatter", mode: "lines", name: "beamscan (ML for one source)", x: it.beamscan.grid, y: it.beamscan.db, line: { color: "#9a9a9a", width: 2 } };
  rf.climbs.forEach((c, k) => tr.push({ type: "scatter", mode: "markers", name: `climb ${rf.climbs.length > 1 ? "abc"[k] + " " : ""}result` + (rf.kept === k ? " (kept)" : ""),
    x: c.est, y: c.est.map(a => Dbg.at(it.beamscan.grid, it.beamscan.db, a)), marker: Object.assign(Dbg.mark(it, rf.kept === undefined || rf.kept === k), { size: 11 }) }));
  tr.push({ type: "scatter", mode: "markers", name: "final", x: it.est, y: it.est.map(a => Dbg.at(it.beamscan.grid, it.beamscan.db, a)),
            marker: { symbol: "star", size: 15, color: Mc.INK } });
  Plotly.react(div, tr, lay, Mc.CFG);
  const lines = [];
  if (rf.kind === "two_start") lines.push(`<li>Two climbs; kept ${"ab"[rf.kept]}: it leaves less power unexplained (${rf.climbs.map((c, k) => `${"ab"[k]} ${(100 * c.resid).toFixed(2)}%`).join(", ")}).</li>`);
  if (rf.kind === "prior") lines.push(`<li>Prior pick: <b>${Tex.esc(String(rf.evidence.source))}</b>; the ML gain must pay for the move (window ±${rf.win}°).</li>`);
  if (rf.drop_edge && it.M === 2 && it.est.length < rf.climbs[rf.kept || 0].est.length) lines.push(`<li>An angle on the ±${rf.cone_edge}° edge was dropped: a miss.</li>`);
  Dbg.say(`<ul class="b"><li><b>Final angles:</b> ${it.est.map(v => App.fmt(v, 3) + "°").join(", ") || "none"}.</li>${lines.join("")}</ul>`);
};
Dbg.score = function (div, it) {
  const s = it.score, lay = Dbg.truth(it, Dbg.lay({ yaxis: { visible: false, range: [0, 1] }, showlegend: true }));
  const tr = [{ type: "scatter", mode: "markers", name: "final estimates", x: it.est, y: it.est.map(() => 0.5), marker: Dbg.mark(it) },
              { type: "scatter", mode: "markers", name: "truth", x: it.gt, y: it.gt.map(() => 0.5), marker: { symbol: "line-ns", size: 30, line: { color: Mc.INK, width: 2 } } }];
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>GOSPA ${App.fmt(s.gospa, 3)}°</b>; errors per source ${s.errs.map(e => App.fmt(e, 3) + "°").join(", ")}; missed ${s.miss} of ${it.M}.</li>
    <li>CRLB here: ${s.crb === null ? "—" : App.fmt(s.crb, 3) + "° per source"}; the Score tab defines each.</li></ul>`);
};

Dbg.chain = function (cur) {
  const it = Dbg.item, s = it.score, k = cur.stage;
  const ent = (stage, label, val) => `<div class="${stage === k ? "now" : ""}"><div class="k">${label}</div><div class="v">${val}</div></div>`;
  const ref = it.refine.kind === "none" ? "none" : App.reg.refines[it.refine.kind] ? App.reg.refines[it.refine.kind].label : it.refine.kind;
  Dbg.host.querySelector("#d-chain").innerHTML =
    ent("scene", "scene", `${App.cellLabel(it.cell)}, #${it.i}<br>SNR ${App.fmt(it.snr, 1)} dB · truth ${it.gt.map(v => App.fmt(v, 2) + "°").join(", ")}`) +
    ent("cov", "covariance", `ν<sub>M</sub>/ν<sub>M+1</sub> = ${it.eig.length > it.M ? (it.eig[it.M - 1] / it.eig[it.M]).toPrecision(3) : "—"}`) +
    ent("output", "output", Tex.esc(it.output.label)) +
    ent("readout", "raw angles", it.raw.map(v => App.fmt(v, 3) + "°").join(", ") || "none") +
    ent("refine", `refinement: ${Tex.esc(ref)}`, it.est.map(v => App.fmt(v, 3) + "°").join(", ") || "none") +
    ent("score", "score", `GOSPA <b>${App.fmt(s.gospa, 3)}°</b> · missed ${s.miss}<br>CRLB ${s.crb === null ? "—" : App.fmt(s.crb, 3) + "°"}`) +
    `<div class="k" style="margin-top:14px">algorithm</div><div>${App.dot(it.alg)}${Tex.esc((Mc.dbgSeries() || { name: App.name(it.alg) }).name)}</div>`;
};

// ---------------------------------------------------------------- what makes this scene hard (the bench's ingredient study)
Dbg.why = async function () {
  const out = Dbg.host.querySelector("#d-why-out"), [scen, col] = App.st.cell.split("|");
  const t0 = Date.now(), msg = () => `redrawing each ingredient 100 times: ${Math.round((Date.now() - t0) / 1000)} s so far …`;
  out.innerHTML = `<div class="bar"><div class="spin"></div><span class="small muted" id="d-why-t">${msg()}</span></div>`;
  const tick = setInterval(() => { const t = out.querySelector("#d-why-t"); if (t) t.textContent = msg(); }, 1000);
  try {
    const r = await fetch(`/api/ingredients?` + new URLSearchParams({ scen, col: col.replace("→", "-to-"), i: App.st.i - 1, draws: 100 }));
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || "ingredients failed");
    const rows = Object.entries(j.rows).map(([name, o]) => `<tr><td class="small muted">${Tex.esc(j.groups[o.group] || o.group)}</td><td>${Tex.esc(name)}</td>
      <td class="num">${o.pct["50"].toFixed(2)}° <span class="muted">[${o.pct["25"].toFixed(2)}, ${o.pct["75"].toFixed(2)}]</span></td>
      <td class="num">${o.music_two === undefined ? "—" : (100 * o.music_two).toFixed(0) + "%"}</td>
      <td>${o.median_verdict ? `<span class="tag">${Tex.esc(o.median_verdict)}</span> vs "${Tex.esc(o.vs)}"` : ""}</td></tr>`).join("");
    out.innerHTML = `<h3 style="font-size:13px;margin:6px 0">What makes this scene hard: one ingredient redrawn ${j.draws} times (took ${Math.round(j.elapsed_s)} s)</h3>
      <table class="t"><tr><th>held fixed</th><th>row</th><th class="num">ML-2D error, median [quartiles]</th><th class="num">MUSIC finds both</th><th>vs the group's first row</th></tr>${rows}</table>
      <p class="small muted">ML-2D is the accuracy reference. If fresh noise fixes the scene, the noise draw made it hard; if a fresh waveform does, the coherence did.</p>`;
  } catch (e) { out.innerHTML = ""; App.toast(e.message); }
  finally { clearInterval(tick); }
};
