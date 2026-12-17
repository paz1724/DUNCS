"""Export the algorithm deck's block definitions for the DoA Explorer (Task 63, 2026-12-09).

    python deck/explorer/export_blocks.py      -> deck/explorer/blocks.json

The explorer's algorithm tabs show the SAME blocks, equations, symbol legends and pseudocode as the algorithm deck
(deck/build_algo_deck.py: ALGS, SYM, build_algs). Nothing is retyped: this script imports that module and writes
what it holds. The source hash of build_algo_deck.py is stored, so deck/explorer/selftest.py can tell a stale export.

Task 67 (2026-12-17): the Swin/Caps pilot designs' tabs (swin, swin_a, swin_b, swin_c, caps: engine.ALGOS keys) come
from deck/build_swincaps_deck.py the same way: its swin_alg, caps_alg and swin_c_alg diagrams and pseudocode, and its
step slides' blocks (blk_step_*). Their plots are drawn live with the TRAINED networks (deck/explorer/pilot_figs.py), so
the few sentences where the deck describes its own untrained plots or slide numbers are reworded (GUI_TEXT), and every
block's plot is "on the chosen pair scene". Its source hash is stored too (source2_hash).
"""
import sys, json, hashlib, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.argv = [sys.argv[0]]
for p in (str(ROOT), str(ROOT / "deck")):
    if p not in sys.path:
        sys.path.insert(0, p)
import build_algo_deck as BA

OUT = Path(__file__).resolve().parent / "blocks.json"
SRC = ROOT / "deck/build_algo_deck.py"
SRC2 = ROOT / "deck/build_swincaps_deck.py"           # the pilot designs' tabs (Task 67)
PILOT = ("swin", "swin_a", "swin_b", "swin_c", "caps")  # engine.ALGOS keys, in tab order
# The deck's wording -> the Explorer's, where the deck describes its own (untrained) plots, a slide number or its own
# example scene; applied in this order to every string of the pilot tabs.
GUI_TEXT = [
    ("reused from Lite; untrained prototype.", "warm-started from Lite's; trained in the pilot."),
    ("; untrained prototype.", "; trained in the pilot."),
    ("The plot uses Lite's proposal. Plot: the untrained prototype; trained results: the pilot slides.",
     "The plot: this network's own proposal and its MAP pick, on this scene."),
    ("The plot: the split an ideal routing would find, from the truth.",
     "The plot: the trained coupling, against the split an ideal routing would find (from the truth)."),
    ("(block S.7)", "(DoA-Swin's block 7)"), ("(Pilot 1f)", "(step B)"), ("(S.6)", "(DoA-Swin's block 6)"),
    ("(S.7)", "(DoA-Swin's block 7)")]
# the Caps heads block's first "why" quotes the deck example's correlations: the tab shows this scene's under the plot
CAPS_HEADS_WHY = "MVDR keeps its path at gain 1, yet a coherent echo cancels it. This scene's correlations: under the plot."
# the Caps MAP block's first "why" quotes Lite's deck example at 0 dB: the tab lists this scene's ρ and β instead
CAPS_MAP_WHY = (r"$\beta$ blends $\beta_{\mathrm{inc}}$ and $\beta_{\mathrm{coh}}$ by the pair's coherence $\rho$. "
                r"This scene's $\rho$ and $\beta$: under the plot.")
ENGINE = Path(__file__).resolve().parent / "engine.py"   # its ALGOS names are the labels of the algorithm tabs


def source_hash(src=SRC):
    return hashlib.sha1(src.read_bytes()).hexdigest()[:12]


def block(b):
    return dict(title=b["title"], arrow=b.get("arrow", ""), fig=b.get("fig"), scene=b.get("scene"), eqs=b["eqs"],
                does=b["does"], io=b["io"], why=b["why"], syms=b["syms"], code=b["code"])


def gui_text(x):
    if isinstance(x, str):
        for a, b in GUI_TEXT:
            x = x.replace(a, b)
        return x
    if isinstance(x, list):
        return [gui_text(v) for v in x]
    if isinstance(x, tuple):
        return tuple(gui_text(v) for v in x)
    if isinstance(x, dict):
        return {k: gui_text(v) for k, v in x.items()}
    return x


def pilot_algs(SC):
    """The five pilot tabs from deck/build_swincaps_deck.py (imported as SC): DoA-Swin (its seven blocks), Swin A (block
    7 = step A's ML refine), Swin B (block 2 = step B's covariance channels), Swin C (the deck's step-C diagram, its token
    block split in the deck's two slides) and DoA-Caps. Every plot is live on the chosen pair scene (scene "pair")."""
    sw, cp, sc = SC.swin_alg(), SC.caps_alg(), SC.swin_c_alg()
    S = sw["blocks"]
    plots = ("Plots:", "the trained network of the scene's domain, on the chosen pair scene.")

    def alg(base, name, sub, intro, blocks, pseudo, pseudo_syms, diag_syms):
        return dict(name=name, sub=sub, inp=base["inp"], out=base["out"], intro=[list(t) for t in intro] + [list(plots)],
                    diag_syms=diag_syms, blocks=[dict(block(b), scene="pair") for b in blocks],
                    pseudo=[dict(step=p[0], purpose=p[1], block=p[2], code=p[3]) for p in pseudo], pseudo_syms=pseudo_syms)

    a_blk = dict(SC.blk_step_a(), arrow=S[6]["arrow"], fig="xa_refine")
    b_blk = dict(SC.blk_step_b_in(), arrow=S[1]["arrow"])
    c_start = dict(SC.blk_step_c_start(), arrow=r"$\mathbf g^{(0)}$")
    c_tok = dict(SC.blk_step_c_tok(), arrow=sc["blocks"][1]["arrow"])
    ps = list(sw["pseudo"])
    pa = ps[:-2] + [(r"$\hat{\boldsymbol\theta}\leftarrow\operatorname{ml\_refine\_count}(\mathbf X,\boldsymbol\mu,M)$",
                     "each angle climbs its own lobe of the fit; a merged one is re-added", 7, "eval_150.ml_refine_count"),
                    (r"\textbf{return} $\operatorname{sort}(\hat{\boldsymbol\theta})$", "the estimates", 7,
                     "eval_150.ml_refine_count")]
    pb = ps[:1] + [(sc["pseudo"][0][0], sc["pseudo"][0][1], 2, sc["pseudo"][0][3])] + ps[2:]
    remap = {1: 1, 3: 4, 4: 5}                       # the deck's 4 blocks -> the tab's 5 (block 2 split in two)
    pc = [(p[0], p[1], 2 if j == 1 else 3 if p[2] == 2 else remap[p[2]], p[3]) for j, p in enumerate(sc["pseudo"])]
    out = {
        "swin": alg(sw, sw["name"], sw["sub"], sw["intro"], S, ps, sw["pseudo_syms"], sw["diag_syms"]),
        "swin_a": alg(sw, "DoA-Swin + ML refine (A)", "Pilot step A: DoA-Swin's own angles, then MUSIC's count-aware ML refine",
                      [("What:", "DoA-Swin (pilot run 2), its readout replaced."),
                       ("Readout:", "the count-aware ML refine, started from the network's own angles."),
                       ("Blocks:", "1–6 as DoA-Swin; block 7 is the refine.")],
                      S[:6] + [a_blk], pa, [k for k in sw["pseudo_syms"] if k != "thv"] + ["mlrc", "X"], sw["diag_syms"]),
        "swin_b": alg(sw, "DoA-Swin-Cov (B)", "Pilot step B: DoA-Swin with the covariance as 2N more input rows per bin",
                      [("What:", "DoA-Swin retrained with the covariance channels."),
                       ("New:", "block 2: each bin's input also holds the normalised covariance times its steering vector."),
                       ("Unchanged:", "the windows, merging, heads and MAP readout (DoA-Swin's blocks 3–7).")],
                      [S[0], b_blk] + S[2:], pb, sw["pseudo_syms"] + ["ck", "Rn"], sw["diag_syms"]),
        "swin_c": alg(sc, sc["name"] + " (C)", sc["sub"], sc["intro"],
                      [b_blk, c_start, c_tok, S[5], S[6]], pc, sc["pseudo_syms"], sc["diag_syms"]),
        "caps": alg(cp, cp["name"], cp["sub"], cp["intro"], cp["blocks"], cp["pseudo"], cp["pseudo_syms"], cp["diag_syms"]),
    }
    hb = next(b for b in out["caps"]["blocks"] if b["title"] == "Source capsules and heads")
    hb["why"] = [CAPS_HEADS_WHY] + hb["why"][1:]
    mb = next(b for b in out["caps"]["blocks"] if b["fig"] == "cp_6")
    assert mb["why"][0].startswith("At 0 dB"), mb["why"][0]
    mb["why"] = [CAPS_MAP_WHY] + mb["why"][1:]
    return gui_text(out)


def tab_refs(x, names):
    """The deck's "section N" is the explorer's tab of the N-th algorithm (same order): say so in every string."""
    if isinstance(x, str):
        return re.sub(r"\bsection (\d+)", lambda m: f"the {names[int(m.group(1)) - 1]} tab", x)
    if isinstance(x, list):
        return [tab_refs(v, names) for v in x]
    if isinstance(x, dict):
        return {k: tab_refs(v, names) for k, v in x.items()}
    return x


def main():
    BA.build_algs()
    algs = {}
    for k in BA.SECTIONS:
        if k not in BA.ALGS:
            raise SystemExit(f"section {k} missing: run deck/algo_deck_figures.py first")
        a = BA.ALGS[k]
        algs[k] = dict(name=a["name"], sub=a["sub"], inp=a["inp"], out=a["out"],
                       intro=[list(t) for t in a["intro"]], diag_syms=a["diag_syms"],
                       blocks=[block(b) for b in a["blocks"]],
                       pseudo=[dict(step=s[0], purpose=s[1], block=s[2], code=s[3]) for s in a["pseudo"]],
                       pseudo_syms=a["pseudo_syms"])
    # the deck's "section N" becomes the tab the page opens for it, by that tab's own label. engine.py is read as
    # text: importing it needs the .venv, and this script needs python-pptx. A section without an algorithm tab
    # (the shared refinement stage) keeps the deck's name, less a trailing parenthetical (none are nested).
    tabs = dict(re.findall(r'^\s*"(\w+)": dict\(name="([^"]+)"', ENGINE.read_text(encoding="utf-8"), re.M))
    names = [tabs.get(k) or re.sub(r"\s*\([^)]*\)$", "", BA.ALGS[k]["name"]) for k in BA.SECTIONS]
    algs = tab_refs(algs, names)
    # the pilot tabs (Task 67): build_swincaps_deck adds its symbols to build_algo_deck's table (and redefines a few:
    # OVERRIDE). The shared table gets the new ones; a redefinition stays the pilot tabs' own (each tab's "symbols").
    base = dict(BA.SYM)
    import build_swincaps_deck as SC
    over = {k: dict(tex=v[0], meaning=v[1], units=v[2]) for k, v in SC.OVERRIDE.items()}
    for k, a in pilot_algs(SC).items():
        algs[k] = dict(a, symbols=over)
    new = {k: v for k, v in BA.SYM.items() if k not in base}
    assert all(BA.SYM[k] == base[k] for k in base if k not in SC.OVERRIDE), "the pilot deck changed a shared symbol"
    sym = tab_refs({k: dict(tex=v[0], meaning=v[1], units=v[2]) for k, v in {**base, **new}.items()}, names)
    used = {s for a in algs.values() for s in a["diag_syms"] + a["pseudo_syms"]} | \
           {s for a in algs.values() for b in a["blocks"] for s in b["syms"]}
    missing = sorted(used - set(sym) - set(over))
    if missing:
        raise SystemExit(f"symbols without a legend entry: {missing}")
    OUT.write_text(json.dumps(dict(source=str(SRC.relative_to(ROOT)), source_hash=source_hash(),
                                   source2=str(SRC2.relative_to(ROOT)), source2_hash=source_hash(SRC2),
                                   order=list(BA.SECTIONS) + list(PILOT), algorithms=algs, symbols=sym),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"SAVED {OUT} ({len(algs)} algorithms, {sum(len(a['blocks']) for a in algs.values())} blocks, "
          f"{len(sym)} symbols)")


if __name__ == "__main__":
    main()
