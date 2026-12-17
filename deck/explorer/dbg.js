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
Dbg.buildSteps = function (it) {
  const st = [{ stage: "scene", sub: 0 }, { stage: "cov", sub: 0 }, { stage: "output", sub: 0 }, { stage: "readout", sub: 0 }];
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
  const cur = Dbg.steps[App.st.step];
  q("#d-pills").innerHTML = Dbg.STAGES.map(([k, l]) => `<span class="pill ${cur.stage === k ? "on" : ""}" data-stage="${k}">${l}</span>`).join("");
  for (const p of q("#d-pills").children) p.addEventListener("click", () => {
    App.st.step = Dbg.steps.findIndex(t => t.stage === p.dataset.stage); App.saveHash(); Dbg.draw(); });
  const subs = Dbg.steps.map((t, k) => [t, k]).filter(([t]) => t.stage === "refine" && !t.none);
  q("#d-sub").innerHTML = cur.stage === "refine" && subs.length > 1 ? subs.map(([t, k]) =>
    `<span class="pill sub ${k === App.st.step ? "on" : ""}" data-k="${k}">${t.result ? "result" : `${it.refine.climbs.length > 1 ? "abc"[t.climb] : ""}${t.k + 1}`}</span>`).join("") : "";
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
  const tr = [{ type: "scatter", mode: "lines", name: curveName || o.label, x: o.grid, y: o.db, line: { color: Dbg.algColor(it), width: 2 },
                hovertemplate: "%{x:.1f}°: %{y:.2f} dB<extra></extra>" }];
  return [tr.concat(extraTraces), Dbg.truth(it, lay || Dbg.lay({ yaxis: { title: { text: "dB re. max" }, gridcolor: Mc.GRID } }))];
};
Dbg.output = function (div, it) {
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
  const tr = [{ type: "scatter", mode: "lines", name: "objective of this update", x: rf.grid, y: u.f, line: { color: Dbg.algColor(it), width: 2 },
                hovertemplate: "%{x:.1f}°: %{y:.2f} dB<extra></extra>" }];
  if (u.frm !== null) tr.push({ type: "scatter", mode: "markers", name: "from", x: [u.frm], y: [Dbg.at(rf.grid, u.f, u.frm)], marker: Dbg.mark(it, false) });
  tr.push({ type: "scatter", mode: "markers", name: "to", x: [u.to], y: [Dbg.at(rf.grid, u.f, u.to)], marker: Dbg.mark(it, true) });
  if (u.frm !== null && u.frm !== u.to) lay.annotations = [{ x: u.to, y: Dbg.at(rf.grid, u.f, u.to), ax: u.frm, ay: Dbg.at(rf.grid, u.f, u.frm),
    xref: "x", yref: "y", axref: "x", ayref: "y", showarrow: true, arrowhead: 2, arrowwidth: 1.5, arrowcolor: Mc.INK }];
  Plotly.react(div, tr, lay, Mc.CFG);
  Dbg.say(`<ul class="b"><li><b>${rf.climbs.length > 1 ? `Start ${"abc"[cur.climb]} (${Tex.esc(c.start)}), ` : ""}update ${cur.k + 1} of ${c.steps.length}</b>:
      ${u.step === "add" ? "a missing source is added at the fit's best angle" : `sweep ${u.sweep}, angle ${u.k + 1} climbs its own lobe`}.</li>
    <li>${u.frm === null ? "" : `${App.fmt(u.frm, 2)}° → `}${App.fmt(u.to, 2)}°; dotted grey: the other angles, projected out.</li></ul>`);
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
