// Monte Carlo panel: the shown run and the compared runs on the same plots, every number from the run records.
"use strict";
const Mc = {
  host: null, scope: null, _cmp: {},
  CFG: { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] },
  INK: "#191919", INK2: "#666666", GRID: "#ececec",
  ERR_FLOOR: 0.01, ERR_CLIP: 90,           // error CDF axis [deg]: log, a miss sits at the 90° clip
  CELLS_MIN_H: 340, CELLS_PAD_H: 80, CELL_ROW_H: 14, RUN_ROW_H: 12,   // "GOSPA per cell" box height [px]
};
Mc.layout = (x, y, extra = {}) => Object.assign({
  margin: { l: 56, r: 12, t: 8, b: 44 }, font: { family: "system-ui, Segoe UI, sans-serif", size: 12, color: Mc.INK },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "closest",
  legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { size: 11 } },
  xaxis: Object.assign({ gridcolor: Mc.GRID, zeroline: false, linecolor: "#bbb", ticks: "outside", tickcolor: "#bbb" }, x),
  yaxis: Object.assign({ gridcolor: Mc.GRID, zeroline: false, linecolor: "#bbb", ticks: "outside", tickcolor: "#bbb" }, y),
}, extra);

Mc.build = function (host) {
  Mc.host = host;
  host.innerHTML = `<div id="mc-empty" class="small muted">Run something (or pick a run above) to see its Monte Carlo results.</div>
    <div id="mc-body" style="display:none">
      <div id="mc-head" class="small" style="margin-bottom:8px"></div>
      <div id="mc-table" style="overflow-x:auto"></div>
      <div id="mc-cmp" style="overflow-x:auto;margin-top:10px"></div>
      <div class="bar" style="margin:10px 0"><label class="f">plots pool<select id="mc-scope"></select></label>
        <span class="small muted">Click a point in "estimate vs truth" or a bin of the histogram to open that scene below.</span></div>
      <div class="plots">
        ${Mc.box("mc-cells", "GOSPA per cell", "Lower is better; bars are 95% bootstrap CIs; ― is the CRLB on GOSPA's scale.")}
        ${Mc.box("mc-snr", "GOSPA vs SNR", "Where each run loses accuracy; the dashed line is the bound.")}
        ${Mc.box("mc-cdf", "Error per source (CDF)", "Further left is better; a miss sits at 90°.")}
        ${Mc.box("mc-sep", "Missed sources vs separation", "Two-source scenes: where close pairs merge.")}
        ${Mc.box("mc-scatter", "Estimate vs truth (shown run)", "On the diagonal is right; off it, a wrong lobe.")}
        ${Mc.box("mc-hist", "Per-scene GOSPA", "Few large values or many small ones?")}
      </div></div>`;
  host.querySelector("#mc-scope").addEventListener("change", e => { Mc.scope = e.target.value; Mc.plots(); });
};
Mc.box = (id, title, q) => `<div class="plotbox"><h3>${title}</h3><p class="q">${q}</p><div id="${id}" class="plot"></div></div>`;

// the runs on the plots: the shown run and the compared ones, each with its colour (one run: its algorithm's colour)
Mc.series = function () {
  const ids = [...new Set([App.st.run, ...App.st.cmp].filter(id => id && App.runs[id] && App.runs[id].result))];
  const col = App.runColors();
  return ids.map(id => { const r = App.runs[id];
    return { id, res: r.result, alg: r.setup.alg, deployed: r.result.deployed, name: App.runLabel(r), color: col[id] }; });
};

Mc.render = async function () {
  if (!Mc.host) return;
  const id = App.st.run, r = id && App.runs[id];
  const body = Mc.host.querySelector("#mc-body"), empty = Mc.host.querySelector("#mc-empty");
  if (!r || !r.state) { body.style.display = "none"; empty.style.display = ""; return; }
  if (r.state.status !== "done") {
    body.style.display = "none"; empty.style.display = "";
    empty.textContent = r.state.status === "running" || r.state.status === "queued"
      ? `Running: ${r.state.done} / ${r.state.total} scenes` +
        (r.state.eta_s ? `, about ${Math.ceil(r.state.eta_s)} s left` : "") : `Run ${r.state.status}. ${r.state.error || ""}`;
    return;
  }
  const res = await App.result(id);
  if (!res) return;
  body.style.display = ""; empty.style.display = "none";
  const cells = res.setup.cells;
  const sel = Mc.host.querySelector("#mc-scope");
  const opts = [];
  if (cells.filter(App.isPair).length > 1) opts.push(["pairs", "all two-source cells of the run"]);
  if (cells.filter(c => !App.isPair(c)).length > 1) opts.push(["singles", "all one-source cells of the run"]);
  for (const c of cells) opts.push([c, App.cellLabel(c)]);
  const keep = opts.some(o => o[0] === Mc.scope) ? Mc.scope : opts[0][0];
  sel.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  sel.value = Mc.scope = keep;
  await Mc.table(res);
  await Mc.cmpTable(res);
  Mc.plots();
};

// the compared runs against the shown one, per cell of the shown run: paired only where the scenes are the same
Mc.cmpTable = async function (res) {
  const box = Mc.host.querySelector("#mc-cmp"), id = App.st.run, cells = res.setup.cells;
  const others = Mc.series().filter(s => s.id !== id);
  if (!others.length) { box.innerHTML = ""; return; }
  const rows = [];
  for (const s of others) {
    const d = await Mc.paired(s.id, id);
    rows.push(`<tr><td>${App.cdot(s.color)}${Tex.esc(s.name)}<div class="small muted">scenes ${s.res.setup.first}–${s.res.setup.first + s.res.setup.n - 1}</div></td>` +
      cells.map(c => { const x = s.res.cells[c];
        if (!x) return `<td class="num muted">—</td>`;
        const p = d[c];
        return `<td class="num">${App.fmt(x.gospa)}<div class="small">${p ? `${App.sfmt(p.diff)} <span class="muted">[${App.fmt(p.lo)}, ${App.fmt(p.hi)}]</span> <span class="tag ${p.verdict}">${p.verdict}</span>`
          : '<span class="muted">not paired: other scenes</span>'}</div></td>`; }).join("") + "</tr>");
  }
  box.innerHTML = `<table class="t"><tr><th>compared run: GOSPA, and its paired difference to the shown run</th>${cells.map(c => `<th class="num">${App.cellLabel(c)}</th>`).join("")}</tr>${rows.join("")}</table>`;
};

Mc.paired = async function (a, b) {
  const k = a + "|" + b;
  if (!Mc._cmp[k]) Mc._cmp[k] = await App.api("compare", { a, b });
  return Mc._cmp[k];
};
Mc.table = async function (res) {
  const id = App.st.run, s = res.setup, ch = App.reg.chosen;
  const find = alg => App.findRun((x, r) => x.alg === alg && App.isDeployed(x) && App.sameScenes(x, s) && r.state && r.state.status === "done");
  const bChosen = s.alg === ch && res.deployed ? null : find(ch);
  const bOwn = res.deployed ? null : find(s.alg);
  const dC = bChosen ? await Mc.paired(id, bChosen) : null, dO = bOwn ? await Mc.paired(id, bOwn) : null;
  const need = [...(bChosen === null && !(s.alg === ch && res.deployed) ? [ch] : []), ...(bOwn === null && !res.deployed ? [s.alg] : [])];
  const pending = need.some(alg => App.findRun((x, r) => x.alg === alg && App.isDeployed(x) && App.sameScenes(x, s) &&
                                                         r.state && ["queued", "running"].includes(r.state.status)));
  const base = !need.length ? "" : pending ? ' <span class="small muted">(its baseline runs on these scenes are still running)</span>'
    : ' <button class="btn small" id="mc-base">Run the baselines on these scenes</button>';
  const dcell = (d, c) => !d || !d[c] ? "—" : `${App.sfmt(d[c].diff)} <span class="muted">[${App.fmt(d[c].lo)}, ${App.fmt(d[c].hi)}]</span> <span class="tag ${d[c].verdict}">${d[c].verdict}</span>`;
  const own = Mc.series().find(x => x.id === id);
  Mc.host.querySelector("#mc-head").innerHTML = `<b>${own ? App.cdot(own.color) : App.dot(s.alg)}${Tex.esc(App.runLabel(App.runs[id]))}</b> — scenes ${s.first}–${s.first + s.n - 1} per cell` +
    (res.preset ? ' <span class="tag">from the stored bench</span>' : "") + base;
  const bb = Mc.host.querySelector("#mc-base");
  if (bb) bb.addEventListener("click", () => { bb.disabled = true; App.baselines(s); });
  const rows = s.cells.map(c => { const x = res.cells[c] || {};
    return `<tr class="click" data-cell="${c}"><td>${App.cellLabel(c)}</td>
      <td class="num">${App.fmt(x.gospa)} <span class="muted">[${App.fmt(x.gospa_lo)}, ${App.fmt(x.gospa_hi)}]</span></td>
      <td class="num">${App.fmt(x.rms)}</td><td class="num">${App.fmt(x.md_pct, 1)}</td><td class="num">${App.fmt(x.crlb_gospa)}</td>
      <td class="num">${App.fmt(x.count_ok_pct, 0)}</td><td class="num">${App.fmt(x.s_per_scene, 3)}</td>
      ${s.alg === ch && res.deployed ? "" : `<td class="num">${dcell(dC, c)}</td>`}${res.deployed ? "" : `<td class="num">${dcell(dO, c)}</td>`}</tr>`; });
  Mc.host.querySelector("#mc-table").innerHTML = `<table class="t"><tr><th>cell</th><th class="num">GOSPA [95% CI]</th><th class="num">RMS (detected)</th>
    <th class="num">MD %</th><th class="num" title="CRLB × √M">CRLB on GOSPA scale</th><th class="num" title="scenes with M estimates">M angles %</th>
    <th class="num">s / scene</th>${s.alg === ch && res.deployed ? "" : `<th class="num">vs ${App.name(ch)} (chosen), paired</th>`}
    ${res.deployed ? "" : `<th class="num">vs its deployed setting, paired</th>`}</tr>${rows.join("")}</table>
    <p class="small muted">Differences are this run minus the other, RMS GOSPA [deg] on the same scenes: "beats" = the whole 95% interval below 0.</p>`;
  for (const tr of Mc.host.querySelectorAll("#mc-table tr[data-cell]"))
    tr.addEventListener("click", () => { Mc.scope = tr.dataset.cell; Mc.host.querySelector("#mc-scope").value = tr.dataset.cell; Mc.plots(); });
};

Mc.cellsOf = (res, scope) => scope === "pairs" ? res.setup.cells.filter(App.isPair)
  : scope === "singles" ? res.setup.cells.filter(c => !App.isPair(c)) : res.setup.cells.includes(scope) ? [scope] : [];
Mc.recs = (res, cells) => cells.flatMap(c => (res.records[c] || []).map(r => Object.assign({ cell: c }, r)));
Mc.rms = v => v.length ? Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length) : null;

Mc.plots = function () {
  const S = Mc.series();
  if (!S.length) return;
  const scope = Mc.scope;
  Mc.cellsPlot(Mc.host.querySelector("#mc-cells"), S);
  Mc.snrPlot(Mc.host.querySelector("#mc-snr"), S, null, scope);
  Mc.cdfPlot(Mc.host.querySelector("#mc-cdf"), S, scope);
  Mc.sepPlot(Mc.host.querySelector("#mc-sep"), S, scope);
  Mc.scatterPlot(Mc.host.querySelector("#mc-scatter"), S.find(s => s.id === App.st.run) || S[0], scope);
  Mc.histPlot(Mc.host.querySelector("#mc-hist"), S, scope);
};
Mc.mk = (s, extra = {}) => Object.assign({ symbol: App.symbol(s.alg, s.deployed), size: 9, color: s.color,
                                           line: { color: s.color, width: s.deployed ? 0 : 2 } }, extra);

Mc.cellsPlot = function (div, S) {
  const cells = [...new Set(S.flatMap(s => s.res.setup.cells))].filter(c => S.some(s => s.res.cells[c]));
  // horizontal: a cell's full name reads on the y axis at any cell count; the box grows with cells x runs
  const y = cells.map(App.cellLabel);
  const tr = S.map(s => ({ type: "scatter", mode: "markers", orientation: "h", name: s.name, y, x: cells.map(c => (s.res.cells[c] || {}).gospa ?? null),
    error_x: { type: "data", symmetric: false, array: cells.map(c => { const v = s.res.cells[c]; return v ? v.gospa_hi - v.gospa : null; }),
               arrayminus: cells.map(c => { const v = s.res.cells[c]; return v ? v.gospa - v.gospa_lo : null; }), color: s.color, thickness: 1.5, width: 4 },
    marker: Mc.mk(s), hovertemplate: "%{y}<br>GOSPA %{x:.2f}°<extra>" + Tex.esc(s.name) + "</extra>" }));
  const ref = S[0];
  tr.push({ type: "scatter", mode: "markers", orientation: "h", name: "CRLB × √M", y, x: cells.map(c => (ref.res.cells[c] || {}).crlb_gospa ?? null),
            marker: { symbol: "line-ns", size: 16, line: { color: Mc.INK2, width: 2 } }, hovertemplate: "%{y}<br>bound %{x:.2f}°<extra></extra>" });
  const h = Math.max(Mc.CELLS_MIN_H, Mc.CELLS_PAD_H + cells.length * (Mc.CELL_ROW_H + Mc.RUN_ROW_H * S.length));
  div.style.height = h + "px";
  Plotly.react(div, tr, Mc.layout({ title: { text: "GOSPA [deg]" }, rangemode: "tozero" }, { type: "category", autorange: "reversed" },
                                  { scattermode: "group", scattergap: 0.4, height: h, margin: { l: 200, r: 12, t: 8, b: 44 } }), Mc.CFG);
};

Mc.snrPlot = function (div, S, cellsFixed = null, scope = null) {
  const bin = App.reg.defaults.snr_bin_db, tr = [];
  let crb = null;
  for (const s of S) {
    const cells = cellsFixed || Mc.cellsOf(s.res, scope);
    const R = Mc.recs(s.res, cells);
    if (!R.length) continue;
    const b = {};
    for (const r of R) { const k = Math.floor(r.snr / bin) * bin; (b[k] = b[k] || []).push(r); }
    const ks = Object.keys(b).map(Number).sort((p, q) => p - q);
    tr.push({ type: "scatter", mode: "lines+markers", name: s.name, x: ks.map(k => k + bin / 2), y: ks.map(k => Mc.rms(b[k].map(r => r.gospa))),
              line: { color: s.color, width: 2, dash: s.deployed ? "solid" : "dot" }, marker: Mc.mk(s),
              customdata: ks.map(k => b[k].length), hovertemplate: "SNR %{x} dB<br>GOSPA %{y:.2f}° (%{customdata} scenes)<extra>" + Tex.esc(s.name) + "</extra>" });
    if (!crb) crb = { ks, y: ks.map(k => { const v = b[k].filter(r => r.crb !== null); if (!v.length) return null;
                                           return Mc.rms(v.map(r => r.crb * Math.sqrt(App.M(r.cell)))); }) };
  }
  if (crb) tr.push({ type: "scatter", mode: "lines", name: "CRLB × √M", x: crb.ks.map(k => k + bin / 2), y: crb.y,
                     line: { color: Mc.INK2, width: 2, dash: "dash" }, hovertemplate: "bound %{y:.2f}°<extra></extra>" });
  Plotly.react(div, tr, Mc.layout({ title: { text: "per-element SNR [dB], bin centre" } }, { title: { text: "GOSPA [deg]" }, rangemode: "tozero" }), Mc.CFG);
};

Mc.cdfPlot = function (div, S, scope) {
  const tr = S.map(s => {
    const e = Mc.recs(s.res, Mc.cellsOf(s.res, scope)).flatMap(r => r.errs).map(v => Math.max(v, Mc.ERR_FLOOR)).sort((a, b) => a - b);
    return { type: "scatter", mode: "lines", name: s.name, x: e, y: e.map((_, k) => (k + 1) / e.length),
             line: { color: s.color, width: 2, dash: s.deployed ? "solid" : "dot", shape: "hv" },
             hovertemplate: "error ≤ %{x:.2f}°: %{y:.1%}<extra>" + Tex.esc(s.name) + "</extra>" };
  });
  Plotly.react(div, tr, Mc.layout({ type: "log", title: { text: "|error| per source [deg] (log)" }, range: [Math.log10(Mc.ERR_FLOOR), Math.log10(Mc.ERR_CLIP)] },
                                  { title: { text: "share of sources" }, range: [0, 1.02], tickformat: ".0%" }), Mc.CFG);
};

Mc.sepPlot = function (div, S, scope) {
  const bin = App.reg.defaults.sep_bin_deg, tr = [];
  for (const s of S) {
    const R = Mc.recs(s.res, Mc.cellsOf(s.res, scope)).filter(r => r.gt.length === 2);
    if (!R.length) continue;
    const b = {};
    for (const r of R) { const k = Math.floor(Math.abs(r.gt[1] - r.gt[0]) / bin) * bin; (b[k] = b[k] || []).push(r); }
    const ks = Object.keys(b).map(Number).sort((p, q) => p - q);
    tr.push({ type: "scatter", mode: "lines+markers", name: s.name, x: ks.map(k => k + bin / 2),
              y: ks.map(k => 100 * b[k].reduce((t, r) => t + r.miss, 0) / (2 * b[k].length)), customdata: ks.map(k => b[k].length),
              line: { color: s.color, width: 2, dash: s.deployed ? "solid" : "dot" }, marker: Mc.mk(s),
              hovertemplate: "separation %{x}°<br>missed %{y:.1f}% (%{customdata} scenes)<extra>" + Tex.esc(s.name) + "</extra>" });
  }
  const lay = Mc.layout({ title: { text: "true separation [deg], bin centre" } }, { title: { text: "missed sources [%]" }, rangemode: "tozero" });
  if (!tr.length) lay.annotations = [{ text: "no two-source scenes in this pool", showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }];
  Plotly.react(div, tr, lay, Mc.CFG);
};

Mc.scatterPlot = function (div, s, scope) {
  const R = Mc.recs(s.res, Mc.cellsOf(s.res, scope)), x = [], y = [], cd = [];
  for (const r of R) for (const g of r.gt) {
    if (!r.est.length) continue;
    const e = r.est.reduce((b, v) => Math.abs(v - g) < Math.abs(b - g) ? v : b, r.est[0]);
    x.push(g); y.push(e); cd.push([r.cell, r.i, r.gospa]);
  }
  const lim = App.reg.scene.cone_deg + 5;
  Plotly.react(div, [
    { type: "scatter", mode: "lines", x: [-lim, lim], y: [-lim, lim], line: { color: Mc.INK2, width: 1, dash: "dash" }, hoverinfo: "skip", showlegend: false },
    { type: "scattergl", mode: "markers", name: s.name, x, y, customdata: cd, marker: Mc.mk(s, { size: 7, opacity: 0.6 }),
      hovertemplate: "truth %{x:.2f}°, nearest estimate %{y:.2f}°<br>%{customdata[0]} scene %{customdata[1]}<br>GOSPA %{customdata[2]:.2f}°<extra></extra>" }],
    Mc.layout({ title: { text: "true angle [deg]" }, range: [-lim, lim] }, { title: { text: "nearest estimate [deg]" }, range: [-lim, lim], scaleanchor: "x" }, { showlegend: false }), Mc.CFG);
  div.removeAllListeners && div.removeAllListeners("plotly_click");
  div.on("plotly_click", ev => { const p = ev.points.find(q => q.customdata); if (p) Dbg.open(p.customdata[0], p.customdata[1]); });
};

Mc.histPlot = function (div, S, scope) {
  const tr = S.map(s => ({ type: "histogram", name: s.name, x: Mc.recs(s.res, Mc.cellsOf(s.res, scope)).map(r => r.gospa),
    xbins: { start: 0, size: 0.5 }, marker: { color: s.color, line: { color: "#fff", width: 1 } }, opacity: S.length > 1 ? 0.55 : 0.9,
    hovertemplate: "GOSPA %{x}°: %{y} scenes<extra>" + Tex.esc(s.name) + "</extra>" }));
  Plotly.react(div, tr, Mc.layout({ title: { text: "per-scene GOSPA [deg]" } }, { title: { text: "scenes" } }, { barmode: "overlay" }), Mc.CFG);
  div.removeAllListeners && div.removeAllListeners("plotly_click");
  div.on("plotly_click", ev => {       // a bin: open its worst scene of the shown run
    const p = ev.points[0], s = S[p.curveNumber];                   // pointNumbers: the scenes in the clicked bin
    const R = Mc.recs(s.res, Mc.cellsOf(s.res, scope));
    const inBin = (p.pointNumbers || []).map(k => R[k]).filter(Boolean).sort((a, b) => b.gospa - a.gospa);
    if (inBin.length && s.id === App.st.run) Dbg.open(inBin[0].cell, inBin[0].i);
    else if (inBin.length) App.toast("pick that run with 'show' to open its scenes");
  });
};
