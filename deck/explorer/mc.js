// Monte Carlo panel: every ticked series on the chosen cell, on the same table and plots; every number from the run records.
"use strict";
const Mc = {
  host: null, _cmp: {}, _gen: 0,          // _gen: the latest render; an older one still waiting on the runner stops
  CFG: { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] },
  INK: "#191919", INK2: "#666666", GRID: "#ececec",
  GOSPA_FLOOR: 0.01,                       // CDF axis [deg]: log, so a scene at or below it sits on the floor
  CLIP_Q: 0.99, CLIP_PAD: 1.15,            // per seed: the y axis stops at the 99th percentile x 1.15 (the old page's rule)
  CDF_MARKS: [0.1, 0.25, 0.5, 0.75, 0.9],  // CDF: a marker at these shares of scenes, so a curve reads by shape too
  MAIN_H: 420,                             // the per-seed / CDF chart's height [px]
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
  host.innerHTML = `<div id="mc-empty" class="small muted"></div>
    <div id="mc-body" style="display:none">
      <div id="mc-table" style="overflow-x:auto"></div>
      <div class="plots" style="margin-top:12px">
        <div class="plotbox wide"><div class="phead"><h3 id="mc-main-t"></h3>
          <div class="seg" role="group" aria-label="chart mode"><button type="button" data-mode="seed">Per seed</button>
            <button type="button" data-mode="cdf">CDF</button></div></div>
          <p class="q" id="mc-main-q"></p><div id="mc-main" class="plot" style="height:${Mc.MAIN_H}px"></div></div>
        ${Mc.box("mc-snr", "GOSPA vs SNR", "Where each algorithm loses accuracy; the dashed line is the CRLB reference.")}
        ${Mc.box("mc-sep", "Missed sources vs separation", "Two-source scenes: where close pairs merge.")}
        <div class="plotbox"><div class="phead"><h3>Estimate vs truth</h3><label class="small muted">series
          <select id="mc-sc-ser"></select></label></div>
          <p class="q">On the diagonal is right; off it, a wrong lobe. Click a point to open its scene below.</p>
          <div id="mc-scatter" class="plot"></div></div>
      </div></div>`;
  for (const b of host.querySelectorAll("[data-mode]"))
    b.addEventListener("click", () => { App.st.mode = b.dataset.mode; App.saveHash(); Mc.mainPlot(Mc.ready()); });
  host.querySelector("#mc-sc-ser").addEventListener("change", e => Dbg.open(e.target.value, null));
};
Mc.box = (id, title, q) => `<div class="plotbox"><h3>${title}</h3><p class="q">${q}</p><div id="${id}" class="plot"></div></div>`;

// every ticked series with its run on the shown cell (id), the run's result, and the cell's records and summary
Mc.series = function () {
  const cell = App.st.cell;
  return App.st.sel.map(App.ser).filter(Boolean).map(s => {
    const id = App.serRun(s.key, cell), r = id && App.runs[id], res = r && r.result;
    return Object.assign(s, { id, state: r && r.state, res, recs: res ? res.records[cell] || null : null, sum: res ? res.cells[cell] : null });
  });
};
Mc.ready = () => Mc.series().filter(s => s.recs && s.recs.length);
// the series the stepper and "estimate vs truth" show: the picked one while it is ticked and ready, else the first ready
Mc.dbgSeries = function (S = Mc.ready()) { return S.find(s => s.key === App.st.dbg) || S[0] || null; };

Mc.render = async function () {
  if (!Mc.host) return;
  const all = Mc.series(), S = all.filter(s => s.recs && s.recs.length);
  const body = Mc.host.querySelector("#mc-body"), empty = Mc.host.querySelector("#mc-empty");
  if (!S.length) {
    body.style.display = "none"; empty.style.display = "";
    const err = App.loadErr[App.st.cell];
    empty.textContent = !App.st.sel.length ? "Tick at least one algorithm above."
      : err ? `Could not load the ticked algorithms on this cell: ${err}; pick the cell again to retry.`
      : "Loading the ticked algorithms on this cell …";
    return;
  }
  const gen = ++Mc._gen;
  if (!(await Mc.table(all, gen))) return;            // a newer render (another cell or tick) took over
  body.style.display = ""; empty.style.display = "none";
  Mc.plots(S);
};

// a CI bound near 0 at the runner's 3 decimals: "0.000" is a bound under 0.0005 in size, its side given by the verdict
Mc.bound = v => typeof v === "number" && Math.abs(v) < 0.005 ? v.toFixed(3) : App.fmt(v);
Mc.paired = async function (a, b) {
  const k = a + "|" + b;
  if (!Mc._cmp[k]) Mc._cmp[k] = await App.api("compare", { a, b });
  return Mc._cmp[k];
};
// a paired difference against another algorithm's deployed setting on the same scenes, as a table cell
Mc.pairCell = async function (s, alg) {
  const cell = App.st.cell, b = App.baseRun(alg, s.res.setup, cell), r = b && App.runs[b];
  if (!b) return { html: '<span class="muted">its baseline is not run</span>', missing: true };
  if (!r.state || r.state.status !== "done") return { html: '<span class="muted">baseline running …</span>' };
  const d = (await Mc.paired(s.id, b))[cell];
  if (!d) return { html: '<span class="muted">no shared scenes</span>' };
  return { html: `${App.sfmt(d.diff)} <span class="muted">[${Mc.bound(d.lo)}, ${Mc.bound(d.hi)}]</span> <span class="tag ${d.verdict}">${d.verdict}</span>` +
                 `<div class="small muted">${d.n} paired scenes</div>` };
};
// a run's own estimator time per scene; the stored bench keeps none, so its rows quote the measured timing (timing.json)
Mc.secs = function (s, x) {
  if (x.s_per_scene !== null && x.s_per_scene !== undefined) return App.fmt(x.s_per_scene, 3);
  const t = App.reg.algorithms[s.alg].s_per_scene, v = t && (App.isPair(App.st.cell) ? t.pair : t.single);
  return v === null || v === undefined ? "—" : `<span class="muted" title="measured by the parity check (timing.json): the stored bench keeps no times">${App.fmt(v, 3)}*</span>`;
};
Mc.table = async function (all, gen) {
  const ch = App.reg.chosen, cell = App.st.cell, rows = [], missing = [];
  for (const s of all) {
    const head = `<td>${App.glyph(s.alg, !s.variant)}${Tex.esc(s.name)}${s.key === ch ? ' <span class="tag chosen">chosen</span>' : ""} ${s.variant ? App.staleTag(s.state) : App.benchTag(s.alg)}</td>`;
    if (!s.recs) {
      const err = App.loadErr[cell], wait = err ? `could not load: ${Tex.esc(err)}; pick the cell again to retry` : "loading …";
      const st = s.state, why = !s.id ? (s.variant ? "not run on this cell: use “run on this cell” above" : wait)
        : st && ["queued", "running"].includes(st.status) ? `running: ${st.done} / ${st.total} scenes`
        : st && st.status !== "done" ? `run ${st.status}${st.error ? ": " + Tex.esc(st.error) : ""}` : wait;
      rows.push(`<tr>${head}<td colspan="9" class="small muted">${why}</td></tr>`);
      continue;
    }
    const x = s.sum || {}, set = s.res.setup;
    const vc = s.key === ch ? { html: "—" } : await Mc.pairCell(s, ch);
    const vo = s.variant ? await Mc.pairCell(s, s.alg) : { html: "—" };
    if (vc.missing || vo.missing) missing.push(s);
    if (gen !== Mc._gen) return false;
    rows.push(`<tr class="click" data-key="${s.key}" title="show this series in the scene stepper and in “estimate vs truth”">${head}
      <td class="num">${set.first}–${set.first + set.n - 1}</td>
      <td class="num">${App.fmt(x.gospa)} <span class="muted">[${App.fmt(x.gospa_lo)}, ${App.fmt(x.gospa_hi)}]</span></td>
      <td class="num">${App.fmt(x.rms)}</td><td class="num">${App.fmt(x.md_pct, 1)}</td><td class="num">${App.fmt(x.count_ok_pct, 0)}</td>
      <td class="num">${App.fmt(x.crlb_gospa)}</td><td class="num">${Mc.secs(s, x)}</td>
      <td class="num">${vc.html}</td><td class="num">${vo.html}</td></tr>`);
  }
  if (gen !== Mc._gen) return false;
  Mc.host.querySelector("#mc-table").innerHTML = `<table class="t"><tr><th>${Tex.esc(App.cellLabel(cell))}</th><th class="num">scenes</th>
    <th class="num">GOSPA [95% CI]</th><th class="num">RMS (detected)</th><th class="num">MD %</th>
    <th class="num" title="scenes with M estimates">M angles %</th><th class="num" title="the cell's CRLB (RMS per source) × √M. Not a floor: GOSPA caps a large error, the CRLB does not">CRLB reference (√M·RMS)</th>
    <th class="num">s / scene</th><th class="num">vs ${App.name(ch)} (chosen), paired</th><th class="num">vs its deployed setting, paired</th></tr>
    ${rows.join("")}</table>
    <p class="small muted">Differences are this row minus the other, RMS GOSPA [deg] on the scenes both ran:
      "beats" = the whole 95% interval below 0. * s / scene measured by the parity check.
      The CRLB reference is not a floor: GOSPA caps a large error, the CRLB does not, so a row can score below it. Click a row to step through its scenes below.
      ${App.isPair(cell) ? "" : "<br>One source: every deployed chain ends with the ML fit, an ML refine or an ML-weighted MAP, so these rows nearly agree by design. Pairs separate the algorithms."}
      ${missing.length ? '<button class="btn small" id="mc-base">Run the baselines on these scenes</button>' : ""}</p>`;
  for (const tr of Mc.host.querySelectorAll("#mc-table tr[data-key]"))
    tr.addEventListener("click", () => Dbg.open(tr.dataset.key, null));
  const bb = Mc.host.querySelector("#mc-base");
  if (bb) bb.addEventListener("click", () => { bb.disabled = true; for (const s of missing) App.baselines({ ...s.res.setup, cells: [cell] }); });
  return true;
};

Mc.plots = function (S) {
  Mc.mainPlot(S);
  Mc.snrPlot(Mc.host.querySelector("#mc-snr"), S, App.st.cell);
  Mc.sepPlot(Mc.host.querySelector("#mc-sep"), S);
  Mc.scatter(S);
};
Mc.mk = (s, extra = {}) => Object.assign({ symbol: s.symbol, size: 9, color: s.color, line: { color: s.color, width: s.variant ? 2 : 0 } }, extra);
Mc.crlb = S => { const c = S.map(s => s.sum && s.sum.crlb_gospa).find(v => v !== null && v !== undefined); return c === undefined ? null : c; };
Mc.click = function (div) {        // a point carries [series key, scene]: open that scene in the stepper
  div.removeAllListeners && div.removeAllListeners("plotly_click");
  div.on("plotly_click", ev => { const p = ev.points.find(q => q.customdata); if (p) Dbg.open(p.customdata[0], p.customdata[1]); });
};

// the old page's two views of one quantity, the per-scene GOSPA: each scene as a point, or their empirical CDF
Mc.mainPlot = function (S) {
  if (!S.length) return;
  const div = Mc.host.querySelector("#mc-main"), crlb = Mc.crlb(S), cdf = App.st.mode === "cdf";
  for (const b of Mc.host.querySelectorAll("[data-mode]")) b.classList.toggle("on", b.dataset.mode === App.st.mode);
  const n = S.reduce((t, s) => t + s.recs.length, 0);
  Mc.host.querySelector("#mc-main-t").textContent = cdf ? "GOSPA per scene: empirical CDF" : "GOSPA per scene: one point per seed";
  const tr = [];
  if (cdf) {
    for (const s of S) {
      const g = s.recs.map(r => [Math.max(r.gospa, Mc.GOSPA_FLOOR), r.i]).sort((a, b) => a[0] - b[0]), m = g.length;
      const cd = g.map(v => [s.key, v[1]]), nm = Tex.esc(s.name);
      tr.push({ type: "scatter", mode: "lines", legendgroup: s.key, showlegend: false, x: g.map(v => v[0]), y: g.map((_, k) => (k + 1) / m),
                customdata: cd, line: { color: s.color, width: 2, dash: s.dash, shape: "hv" },
                hovertemplate: `GOSPA ≤ %{x:.2f}°: %{y:.1%} of scenes<extra>${nm}</extra>` });
      const at = Mc.CDF_MARKS.map(q => Math.min(m - 1, Math.max(0, Math.ceil(q * m) - 1)));
      tr.push({ type: "scatter", mode: "markers", legendgroup: s.key, name: s.name, x: at.map(k => g[k][0]), y: at.map(k => (k + 1) / m),
                customdata: at.map(k => cd[k]), marker: Mc.mk(s), hovertemplate: `GOSPA ≤ %{x:.2f}°: %{y:.0%} of scenes<extra>${nm}</extra>` });
    }
    if (crlb !== null) tr.push({ type: "scatter", mode: "lines", name: "CRLB reference, √M·RMS", x: [crlb, crlb], y: [0, 1],
                                 line: { color: Mc.INK2, width: 2, dash: "dash" }, hovertemplate: "CRLB reference %{x:.2f}°<extra></extra>" });
    const low = S.reduce((t, s) => t + s.recs.filter(r => r.gospa <= Mc.GOSPA_FLOOR).length, 0);
    Mc.host.querySelector("#mc-main-q").textContent = `Share of the ${n} scene runs at or below each GOSPA. Further left is better at every ` +
      `percentile. Markers at 10, 25, 50, 75 and 90%.` + (low ? ` ${low} scene run${low > 1 ? "s" : ""} at or below ${Mc.GOSPA_FLOOR}° sit at ${Mc.GOSPA_FLOOR}°.` : "");
    Plotly.react(div, tr, Mc.layout({ type: "log", title: { text: "GOSPA per scene [deg] (log)" } },
                                    { title: { text: "share of scenes" }, range: [0, 1.02], tickformat: ".0%" }), Mc.CFG);
  } else {
    const all = S.flatMap(s => s.recs.map(r => r.gospa)).sort((a, b) => a - b);
    const top = (all[Math.min(all.length - 1, Math.floor(all.length * Mc.CLIP_Q))] || 1) * Mc.CLIP_PAD;
    const over = all.filter(v => v > top).length;
    for (const s of S)
      tr.push({ type: "scatter", mode: "markers", name: s.name, x: s.recs.map(r => r.i), y: s.recs.map(r => r.gospa),
                customdata: s.recs.map(r => [s.key, r.i]), marker: Mc.mk(s, { size: 7, opacity: 0.75 }),
                hovertemplate: `scene %{x}<br>GOSPA %{y:.2f}°<extra>${Tex.esc(s.name)}</extra>` });
    const xs = S.flatMap(s => s.recs.map(r => r.i)), x0 = Math.min(...xs), x1 = Math.max(...xs);
    if (crlb !== null) tr.push({ type: "scatter", mode: "lines", name: "CRLB reference, √M·RMS", x: [x0, x1], y: [crlb, crlb],
                                 line: { color: Mc.INK2, width: 2, dash: "dash" }, hovertemplate: "CRLB reference %{y:.2f}°<extra></extra>" });
    Mc.host.querySelector("#mc-main-q").textContent = `Each point is one scene (seed): x its index, y its GOSPA; ${n} scene runs. ` +
      `The y axis stops at the 99th percentile` + (over ? `: ${over} point${over > 1 ? "s" : ""} above it (the CDF shows them).` : ".") +
      " Click a point to open its scene below.";
    Plotly.react(div, tr, Mc.layout({ title: { text: "scene (seed) index" } }, { title: { text: "GOSPA per scene [deg]" }, range: [0, top] }), Mc.CFG);
  }
  Mc.click(div);
};

// S: [{key, recs, name, color, symbol, dash, variant}] on one cell (the refinement tab passes its own)
Mc.snrPlot = function (div, S, cell) {
  const bin = App.reg.defaults.snr_bin_db, tr = [], M = App.M(cell);
  let crb = null;
  for (const s of S) {
    const b = {};
    for (const r of s.recs) { const k = Math.floor(r.snr / bin) * bin; (b[k] = b[k] || []).push(r); }
    const ks = Object.keys(b).map(Number).sort((p, q) => p - q);
    tr.push({ type: "scatter", mode: "lines+markers", name: s.name, x: ks.map(k => k + bin / 2), y: ks.map(k => Mc.rms(b[k].map(r => r.gospa))),
              line: { color: s.color, width: 2, dash: s.dash }, marker: Mc.mk(s),
              customdata: ks.map(k => b[k].length), hovertemplate: "SNR %{x} dB<br>GOSPA %{y:.2f}° (%{customdata} scenes)<extra>" + Tex.esc(s.name) + "</extra>" });
    if (!crb) crb = { ks, y: ks.map(k => { const v = b[k].filter(r => r.crb !== null); if (!v.length) return null;
                                           return Mc.rms(v.map(r => r.crb * Math.sqrt(M))); }) };
  }
  if (crb) tr.push({ type: "scatter", mode: "lines", name: "CRLB reference, √M·RMS", x: crb.ks.map(k => k + bin / 2), y: crb.y,
                     line: { color: Mc.INK2, width: 2, dash: "dash" }, hovertemplate: "CRLB reference %{y:.2f}°<extra></extra>" });
  Plotly.react(div, tr, Mc.layout({ title: { text: "per-element SNR [dB], bin centre" } }, { title: { text: "GOSPA [deg]" }, rangemode: "tozero" }), Mc.CFG);
};
Mc.rms = v => v.length ? Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length) : null;

Mc.sepPlot = function (div, S) {
  const bin = App.reg.defaults.sep_bin_deg, tr = [];
  for (const s of S) {
    const R = s.recs.filter(r => r.gt.length === 2);
    if (!R.length) continue;
    const b = {};
    for (const r of R) { const k = Math.floor(Math.abs(r.gt[1] - r.gt[0]) / bin) * bin; (b[k] = b[k] || []).push(r); }
    const ks = Object.keys(b).map(Number).sort((p, q) => p - q);
    tr.push({ type: "scatter", mode: "lines+markers", name: s.name, x: ks.map(k => k + bin / 2),
              y: ks.map(k => 100 * b[k].reduce((t, r) => t + r.miss, 0) / (2 * b[k].length)), customdata: ks.map(k => b[k].length),
              line: { color: s.color, width: 2, dash: s.dash }, marker: Mc.mk(s),
              hovertemplate: "separation %{x}°<br>missed %{y:.1f}% (%{customdata} scenes)<extra>" + Tex.esc(s.name) + "</extra>" });
  }
  const lay = Mc.layout({ title: { text: "true separation [deg], bin centre" } }, { title: { text: "missed sources [%]" }, rangemode: "tozero" });
  if (!tr.length) Object.assign(lay, { xaxis: { visible: false }, yaxis: { visible: false },
    annotations: [{ text: "one-source cell: no separation", showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }] });
  Plotly.react(div, tr, lay, Mc.CFG);
};

Mc.scatter = function (S) {
  if (!Mc.host) return;
  const s = Mc.dbgSeries(S), sel = Mc.host.querySelector("#mc-sc-ser"), div = Mc.host.querySelector("#mc-scatter");
  sel.innerHTML = S.map(x => `<option value="${x.key}">${Tex.esc(x.name)}</option>`).join("");
  if (!s) return;
  sel.value = s.key;
  const x = [], y = [], cd = [];
  for (const r of s.recs) for (const g of r.gt) {
    if (!r.est.length) continue;
    const e = r.est.reduce((b, v) => Math.abs(v - g) < Math.abs(b - g) ? v : b, r.est[0]);
    x.push(g); y.push(e); cd.push([s.key, r.i, r.gospa]);
  }
  const lim = App.reg.scene.cone_deg + 5;
  Plotly.react(div, [
    { type: "scatter", mode: "lines", x: [-lim, lim], y: [-lim, lim], line: { color: Mc.INK2, width: 1, dash: "dash" }, hoverinfo: "skip", showlegend: false },
    { type: "scatter", mode: "markers", name: s.name, x, y, customdata: cd, marker: Mc.mk(s, { size: 7, opacity: 0.6 }),
      hovertemplate: "truth %{x:.2f}°, nearest estimate %{y:.2f}°<br>scene %{customdata[1]}, GOSPA %{customdata[2]:.2f}°<extra></extra>" }],
    Mc.layout({ title: { text: "true angle [deg]" }, range: [-lim, lim] }, { title: { text: "nearest estimate [deg]" }, range: [-lim, lim], scaleanchor: "x" }, { showlegend: false }), Mc.CFG);
  Mc.click(div);
};
