// Algorithm tabs: the block diagram (every block clickable), then one block at a time: its equations (KaTeX), its real
// output on a scene (the algorithm deck's own figure functions, run on that scene), a legend of every symbol, what it
// does / takes / gives, and where the code is. The last step is the pseudocode. Content: blocks.json, exported from
// deck/build_algo_deck.py, so the tab and the deck say the same thing.
"use strict";
const Alg = { scene: {}, figs: {} };

Alg.ensure = function (k) {
  if (document.querySelector(`section.tab[data-tab="alg:${k}"]`)) return;
  const sec = App.el("section", { class: "tab", "data-tab": "alg:" + k });
  document.getElementById("main").appendChild(sec);
  const a = App.blocks.algorithms[k];
  const io = (t, html) => `<div class="blk io"><div class="n">${t}</div>${html}</div>`;
  const arrow = t => `<div class="barrow"><div>${Tex.html(t)}</div><div class="ln"></div></div>`;
  const diag = [io("input", Tex.html(a.inp))];
  a.blocks.forEach((b, j) => {
    diag.push(arrow(j === 0 ? "" : a.blocks[j - 1].arrow));
    diag.push(`<div class="blk" data-b="${j}" tabindex="0"><div class="n">block ${j + 1}</div>${Tex.esc(b.title)}</div>`);
  });
  diag.push(arrow(a.blocks[a.blocks.length - 1].arrow), io("output", Tex.html(a.out)));
  const pseudo = `<div class="blk" data-b="${a.blocks.length}" tabindex="0"><div class="n">all steps</div>Pseudocode</div>`;
  const run = App.reg.algorithms[k];
  sec.innerHTML = `
  <div class="card"><h2>${run ? App.dot(k) : ""}${Tex.esc(a.name)}</h2><div class="sub">${Tex.html(a.sub)}</div>
    <ul class="b">${a.intro.map(([l, t]) => `<li><b>${Tex.html(l)}</b> ${Tex.html(t)}</li>`).join("")}</ul>
    <div class="diagram">${diag.join("")}</div>
    <div class="diagram pseudo">${pseudo}</div>
    <div class="bar small"><span class="muted">Plots drawn on:</span><select id="a-scene-${k}"></select>
      ${run ? `<button class="btn small" id="a-run-${k}">Set up a run of ${Tex.esc(a.name)}</button>` : ""}<span id="a-used-${k}" class="muted"></span></div>
  </div>
  <div class="card"><div class="pills" id="a-pills-${k}"></div><div id="a-demo-${k}"></div>
    <div class="bar small muted"><button class="btn small" id="a-back-${k}">◀ Back</button><button class="btn small" id="a-next-${k}">Next ▶</button>
      <span>or <kbd>←</kbd> <kbd>→</kbd></span></div></div>`;
  for (const b of sec.querySelectorAll(".blk[data-b]")) {
    b.addEventListener("click", () => Alg.go(k, +b.dataset.b));
    b.addEventListener("keydown", e => { if (e.key === "Enter") Alg.go(k, +b.dataset.b); });
  }
  sec.querySelector(`#a-back-${k}`).addEventListener("click", () => Alg.move(k, -1));
  sec.querySelector(`#a-next-${k}`).addEventListener("click", () => Alg.move(k, 1));
  sec.querySelector(`#a-scene-${k}`).addEventListener("change", e => {
    Alg.scene[k] = e.target.value === "deck" ? null : JSON.parse(e.target.value); Alg.load(k); });
  if (run) sec.querySelector(`#a-run-${k}`).addEventListener("click", () => { Pages.estimator.pick(k); App.go("estimator"); });
  if (App.st.blk[k] === undefined) App.st.blk[k] = 0;
};
Alg.useScene = (k, id, cell, i) => { Alg.scene[k] = { id, cell, i }; };
Alg.show = function (k) {
  Alg.ensure(k);
  const sel = document.getElementById(`a-scene-${k}`), sc = Alg.scene[k];
  sel.innerHTML = `<option value="deck">the deck's example scenes</option>` +
    (sc ? `<option value='${JSON.stringify(sc)}'>scene ${sc.i} of ${App.cellLabel(sc.cell)} (your run)</option>` : "");
  sel.value = sc ? JSON.stringify(sc) : "deck";
  Alg.load(k);
};
Alg.move = function (k, d) {
  const n = App.blocks.algorithms[k].blocks.length;
  Alg.go(k, Math.max(0, Math.min(n, (App.st.blk[k] || 0) + d)));
};
Alg.go = function (k, j) { App.st.blk[k] = j; App.saveHash(); Alg.draw(k); };

Alg.load = async function (k) {
  const sc = Alg.scene[k], key = k + "|" + (sc ? `${sc.id}|${sc.cell}|${sc.i}` : "deck");
  Alg.draw(k);
  if (Alg.figs[key] || k === "pseudo") return;
  Alg.figs[key] = "loading";
  try {
    const p = { alg: k };
    if (sc) Object.assign(p, { id: sc.id, cell: sc.cell, i: sc.i });
    Alg.figs[key] = await App.api("blockfigs", p);
  } catch (e) { Alg.figs[key] = { error: e.message }; }
  Alg.draw(k);
};

// which scene a block's values come from: its "scene" (pair / single / both, or its own sentence) and the scenes used
Alg.valsScene = function (b, F, live) {
  const u = live && F && F.used ? F.used : null;
  if (!u) return "on the deck's example scene";
  return b.scene === "pair" ? `on ${u.pair}` : b.scene === "single" ? `on ${u.single}`
       : b.scene === "both" ? `on ${u.pair} and ${u.single}` : b.scene ? b.scene : "on this scene";
};
// a value with its own $...$ is mixed text; a bare one with TeX syntax is a symbol; anything else is plain text
Alg.valHtml = v => String(v).includes("$") ? Tex.html(String(v)) : /[\\^_]/.test(String(v)) ? Tex.sym(String(v)) : Tex.esc(String(v));
Alg.keyHtml = Alg.valHtml;
Alg.legend = function (keys, a) {
  const S = Object.assign({}, App.blocks.symbols, (a && a.symbols) || {});   // a tab may redefine a symbol (pilot tabs: k)
  return `<table class="leg">${keys.filter(s => S[s]).map(s => `<tr><td>${Tex.sym(S[s].tex)}</td><td>${Tex.html(S[s].meaning)}</td>
    <td class="muted">${S[s].units === "--" ? "" : Tex.html(S[s].units)}</td></tr>`).join("")}</table>`;
};

Alg.draw = function (k) {
  const a = App.blocks.algorithms[k], j = App.st.blk[k] || 0, n = a.blocks.length;
  const sec = document.querySelector(`section.tab[data-tab="alg:${k}"]`);
  if (!sec) return;
  for (const b of sec.querySelectorAll(".blk[data-b]")) b.classList.toggle("on", +b.dataset.b === j);
  const pills = sec.querySelector(`#a-pills-${k}`);
  pills.innerHTML = a.blocks.map((b, i) => `<span class="pill ${i === j ? "on" : ""}" data-j="${i}">${i + 1} ${Tex.esc(b.title)}</span>`).join("") +
    `<span class="pill ${j === n ? "on" : ""}" data-j="${n}">Pseudocode</span>`;
  for (const p of pills.children) p.addEventListener("click", () => Alg.go(k, +p.dataset.j));
  const demo = sec.querySelector(`#a-demo-${k}`);
  const sc = Alg.scene[k], fk = k + "|" + (sc ? `${sc.id}|${sc.cell}|${sc.i}` : "deck"), F = Alg.figs[fk];
  const used = sec.querySelector(`#a-used-${k}`);
  used.textContent = F && F.used ? ` two sources: ${F.used.pair}` + (F.used.single ? `; one source: ${F.used.single}` : "") : "";
  if (j === n) {                                     // pseudocode
    demo.innerHTML = `<h3 style="margin:4px 0 8px">Pseudocode, in the code's order</h3>
      <table class="t"><tr><th class="num">#</th><th>step</th><th>purpose</th><th class="num">block</th><th>code</th></tr>
      ${a.pseudo.map((s, i) => `<tr><td class="num">${i + 1}</td><td>${Tex.html(s.step)}</td><td class="small">${Tex.html(s.purpose)}</td>
        <td class="num">${Number.isInteger(s.block) && s.block > 0 ? `<a href="#" data-j="${s.block - 1}">${s.block}</a>` : s.block ? Tex.esc(String(s.block).replace("--", "–")) : "—"}</td><td class="mono">${Tex.esc(s.code || "")}</td></tr>`).join("")}</table>
      <h3 style="margin:12px 0 4px;font-size:13px">Symbols</h3>${Alg.legend(a.pseudo_syms, a)}`;
    for (const l of demo.querySelectorAll("a[data-j]")) l.addEventListener("click", e => { e.preventDefault(); Alg.go(k, +l.dataset.j); });
    return;
  }
  const b = a.blocks[j];
  let fig;
  if (!b.fig) fig = `<p class="small muted">This block has no plot.</p>`;
  else if (!F || F === "loading") fig = `<div class="figwrap"><div class="spin"></div><p class="small muted">drawing this algorithm's blocks on the scene (first time: up to a minute) …</p></div>`;
  else if (F.error) fig = `<p class="small" style="color:var(--bad)">${Tex.esc(F.error)}</p>`;
  else {
    const g = F.figs[b.fig] || {};
    const live = g.present, url = live ? g.url : g.deck_url, vals = live ? g.vals : g.deck_vals;
    fig = `<img src="${url}" alt="${Tex.esc(b.title)}">${live ? "" : `<p class="small muted">This block's figure searches its own example scene: shown as in the deck.</p>`}` +
      (vals && Object.keys(vals).length ? `<table class="leg small"><tr><td colspan="2" class="muted">${Tex.esc(Alg.valsScene(b, F, live))}</td></tr>${Object.entries(vals).map(([kk, v]) =>
        `<tr><td>${Alg.keyHtml(kk)}</td><td>${Alg.valHtml(v)}</td></tr>`).join("")}</table>` : "");
  }
  demo.innerHTML = `<div class="demo"><div>
      <h3 style="margin:4px 0">Block ${j + 1}: ${Tex.esc(b.title)}</h3>
      ${b.eqs.map(e => `<div class="eq">${Tex.html(e, true)}</div>`).join("")}
      ${fig}</div>
    <div><ul class="b"><li><b>Does:</b> ${Tex.html(b.does)}</li><li><b>In → out:</b> ${Tex.html(b.io)}</li>
      ${b.why.map(w => `<li><b>Why:</b> ${Tex.html(w)}</li>`).join("")}</ul>
      <h3 style="margin:10px 0 4px;font-size:13px">Symbols</h3>${Alg.legend(b.syms, a)}
      <p class="small muted" style="margin-top:10px">Code: <span class="mono">${Tex.esc(b.code)}</span></p></div></div>`;
};
