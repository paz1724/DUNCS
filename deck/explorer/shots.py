"""Screenshots of the DoA Explorer for the decks, with the position of every element a slide marks (2026-12-10).

    python deck/explorer/shots.py        any Python with websocket-client; the runner must be up (open_gui.py),
                                         and deck_data.py example must have run (the Estimator views show its variant)

Headless Edge, its own profile, a debug port checked free; only the Edge this script starts is closed.
-> data/simulations/Plots/explorer/<view>.png, and data/simulations/results/explorer_shots.json:
   {view: {w, h, marks: {selector: [x, y, w, h] as fractions of the image}}}
"""
import base64, json, os, socket, subprocess, sys, tempfile, time, urllib.parse, urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "data/simulations/results"
OUT = ROOT / "data/simulations/Plots/explorer"
EDGE = Path(r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
URL = os.environ.get("EXPLORER_URL", "http://localhost:8790/")   # another runner instance: EXPLORER_URL
VIEW_W, VIEW_H, SCALE = 1440, 900, 2             # CSS px viewport; images at 2x for the slides
READY_S, SETTLE_S, POLL_S = 120.0, 2.5, 0.5      # wait for the marked elements, then let plots and maths settle
CLIP_PAD = 8                                     # CSS px around a view's clip
DEBUG_STEP = "output"                            # the debug view opens on the step whose pill names this
STEP_S = 1.0                                     # seconds after each scripted control change
AFTER_STEPS = ("#p-", "#d-sub")                  # elements that appear only once the scripted steps ran
PILOT_TAB, PILOT_BLK = "swin_c", 5               # the pilot tab the decks show: DoA-Swin-Tok (C), its MAP block
LAYER_ALG, LAYER_CELL, LAYER_SCENE = "du", "multipath15|Sim\u2192Sim", 1   # 2026-12-18: DU-MFOCUSS's layers, one scene
LAYER_CELL_TEXT = "multipath \u2265 15\u00b0, Sim\u2192Sim"
LAYER_PARTS = ("schedule", "heat", "sparse", "stems")    # the Output step's sub-steps, in dbg.js's Dbg.PARTS order
TUNED_ALG = "mft"                                # 2026-12-22: MFOCUSS tuned, the anchor DU-MFOCUSS starts from


def views():
    ex = json.loads((RES / "explorer_example.json").read_text(encoding="utf-8"))
    figs = json.loads((RES / "algo_deck_figures.json").read_text(encoding="utf-8"))["meta"]["pair"]
    run = ex["ids"]["changed"]
    big = max(ex["cells"], key=lambda c: abs(ex["cells"][c]["diff"]["diff"]))   # the example's largest gap (its slide's cell)
    q = lambda **k: "#" + urllib.parse.urlencode(k, safe=",:|")
    # the Estimator tab on that cell: the chosen algorithm, the example's algorithm as deployed, and its variant
    est = lambda **k: q(tab="estimator", cell=big, sel=f"{ex['chosen']},{ex['alg']},{run}", dbg=run, **k)
    # the Run form as the user fills it for the example: algorithm, the changed parameter, the pair cells
    fill = [f"(() => {{ const s = document.querySelector('#s-alg'); s.value = {json.dumps(ex['alg'])};"
            f" s.dispatchEvent(new Event('change')); }})()",
            f"(() => {{ const i = document.querySelector('#p-{ex['param']}'); i.value = '{ex['changed']:g}';"
            f" i.dispatchEvent(new Event('change')); }})()",
            "[...document.querySelectorAll('button')].find(b => b.textContent === 'all pair cells').click()"]
    step = (f"[...document.querySelectorAll('#d-pills > *')].find(b => b.textContent.toLowerCase()"
            f".includes({json.dumps(DEBUG_STEP)})).click()")
    # (view, hash, steps run first, the region to capture, the elements a slide marks[, the caption a slide states]);
    # "card:<title>" = the card with that heading
    return [
        ("flow", q(tab="flow"), [], ["header", "card:The processing chain"],
         ["#tabs", ".flow", ".fbox[data-go=estimator]", ".fbox[data-go=refine]", ".fbox[data-go=score]"]),
        ("run", est(), fill, ["card:Run a variant"], ["#s-alg", f"#p-{ex['param']}", ".cells", "#s-run"]),
        ("compare", est(), [], ["card:Compare"], ["#c-scen", "#c-col", ".ent.var"]),
        ("mc_table", est(), [], ["#mc-table"], ["#mc-table th:nth-last-child(2)", "#mc-table th:last-child"]),
        ("mc_seed", est(), [], [".plotbox.wide"], [".seg", "#mc-main"]),
        ("mc_cdf", est(mode="cdf"), [], [".plotbox.wide"], [".seg", "#mc-main"]),
        ("debug", q(tab="estimator", cell=figs["cell"], sel=f"{ex['chosen']},{run}", dbg=run, i=figs["seed"]), [step],
         ["card:One scene, step by step"], ["#d-ser", "#d-pills", "#d-chain", "#d-plot", "#d-i"]),
        ("alg", q(tab="alg:du", open="du", blk="du:1"), [], ["#main"], [".diagram", ".demo"]),
        # Task 67: the Candidates card ranking all 15 (the pilot designs' toggle ticked), and a pilot design's tab
        ("cand_pilots", q(tab="estimator"), ["document.querySelector('#c-rankall').click()"], ["card:Candidates"],
         ["#c-rankall", "#cand tr[data-k=caps]"]),
        ("alg_pilot", q(tab=f"alg:{PILOT_TAB}", open=PILOT_TAB, blk=f"{PILOT_TAB}:{PILOT_BLK}"), [], ["#main"],
         [".diagram", ".demo"]),
        # 2026-12-18: the Output step's four sub-steps for DU-MFOCUSS as deployed, on one scene
        *[(f"du_layers_{chr(97 + k)}", q(tab="estimator", cell=LAYER_CELL, sel=LAYER_ALG, dbg=LAYER_ALG, i=LAYER_SCENE),
           [f"Dbg.steps.length && (App.st.step = Dbg.steps.findIndex(t => t.part === {json.dumps(part)}), Dbg.draw())"],
           ["#d-pills", "#d-sub", "#d-plot"], ["#d-plot .main-svg"], f"{LAYER_CELL_TEXT}, scene {LAYER_SCENE}")
          for k, part in enumerate(LAYER_PARTS)],
        # 2026-12-22: MFOCUSS tuned's one (lambda, p) pair, held over every layer, on the same scene
        ("mft_layers_a", q(tab="estimator", cell=LAYER_CELL, sel=TUNED_ALG, dbg=TUNED_ALG, i=LAYER_SCENE),
         [f"Dbg.steps.length && (App.st.step = Dbg.steps.findIndex(t => t.part === {json.dumps(LAYER_PARTS[0])}), Dbg.draw())"],
         ["#d-pills", "#d-sub", "#d-plot"], ["#d-plot .main-svg"], f"{LAYER_CELL_TEXT}, scene {LAYER_SCENE}"),
    ]


JS_FIND = """
window.__find = s => s.startsWith("card:")
  ? [...document.querySelectorAll(".card")].find(c => (c.querySelector("h2") || {}).textContent?.trim().startsWith(s.slice(5)))
  : document.querySelector(s);
window.__rect = s => { const e = __find(s); if (!e) return null; const r = e.getBoundingClientRect();
  return [r.left + scrollX, r.top + scrollY, r.width, r.height]; };
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Page:
    def __init__(self, port):
        t0 = time.time()
        while True:
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5))
                page = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                if time.time() - t0 > READY_S:
                    raise
                time.sleep(POLL_S)
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=120, suppress_origin=True)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps(dict(id=self.n, method=method, params=params)))
        while True:
            r = json.loads(self.ws.recv())
            if r.get("id") == self.n:
                if "error" in r:
                    raise RuntimeError(f"{method}: {r['error']}")
                return r["result"]

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"page: {r['exceptionDetails'].get('text')} in {expr[:80]}")
        return r["result"].get("value")


def wait_for(pg, sels):
    t0 = time.time()
    while time.time() - t0 < READY_S:
        pg.js(JS_FIND)
        if all(pg.js(f"(() => {{ const r = __rect({json.dumps(s)}); return !!r && r[2] > 0 && r[3] > 0; }})()") for s in sels):
            return
        time.sleep(POLL_S)
    raise SystemExit(f"not on the page after {READY_S:.0f} s: "
                     + ", ".join(s for s in sels if not pg.js(f"!!__find({json.dumps(s)})")))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    port, prof = free_port(), tempfile.mkdtemp(prefix="explorer_shots_")
    edge = subprocess.Popen([str(EDGE), "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                             f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                             f"--window-size={VIEW_W},{VIEW_H}", "about:blank"])
    meta = {}
    try:
        pg = Page(port)
        pg.call("Emulation.setDeviceMetricsOverride", width=VIEW_W, height=VIEW_H, deviceScaleFactor=SCALE, mobile=False)
        for name, h, steps, clip_sels, marks, *cap in views():
            pg.call("Page.navigate", url="about:blank")
            pg.call("Page.navigate", url=URL + h)
            wait_for(pg, [m for m in clip_sels + marks if not m.startswith(AFTER_STEPS)])
            for js in steps:
                pg.js(js)
                time.sleep(STEP_S)
            wait_for(pg, clip_sels + marks)
            time.sleep(SETTLE_S)
            pg.js(JS_FIND)
            rs = [pg.js(f"__rect({json.dumps(s)})") for s in clip_sels]
            x0 = max(0.0, min(r[0] for r in rs) - CLIP_PAD); y0 = max(0.0, min(r[1] for r in rs) - CLIP_PAD)
            x1 = max(r[0] + r[2] for r in rs) + CLIP_PAD; y1 = max(r[1] + r[3] for r in rs) + CLIP_PAD
            w, hh = x1 - x0, y1 - y0
            img = pg.call("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                          clip=dict(x=x0, y=y0, width=w, height=hh, scale=1))
            (OUT / f"{name}.png").write_bytes(base64.b64decode(img["data"]))
            mk = {}
            for s in marks:
                r = pg.js(f"__rect({json.dumps(s)})")
                mk[s] = [round((r[0] - x0) / w, 4), round((r[1] - y0) / hh, 4), round(r[2] / w, 4), round(r[3] / hh, 4)]
            meta[name] = dict(w=round(w * SCALE), h=round(hh * SCALE), hash=h, marks=mk, **({"caption": cap[0]} if cap else {}))
            print("shot", name, meta[name]["w"], "x", meta[name]["h"], flush=True)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(edge.pid)], capture_output=True)
    (RES / "explorer_shots.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SAVED", RES / "explorer_shots.json")


if __name__ == "__main__":
    main()
