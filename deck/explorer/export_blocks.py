"""Export the algorithm deck's block definitions for the DoA Explorer (Task 63, 2026-12-09).

    python deck/explorer/export_blocks.py      -> deck/explorer/blocks.json

The explorer's algorithm tabs show the SAME blocks, equations, symbol legends and pseudocode as the algorithm deck
(deck/build_algo_deck.py: ALGS, SYM, build_algs). Nothing is retyped: this script imports that module and writes
what it holds. The source hash of build_algo_deck.py is stored, so deck/explorer/selftest.py can tell a stale export.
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
ENGINE = Path(__file__).resolve().parent / "engine.py"   # its ALGOS names are the labels of the algorithm tabs


def source_hash():
    return hashlib.sha1(SRC.read_bytes()).hexdigest()[:12]


def block(b):
    return dict(title=b["title"], arrow=b.get("arrow", ""), fig=b.get("fig"), scene=b.get("scene"), eqs=b["eqs"],
                does=b["does"], io=b["io"], why=b["why"], syms=b["syms"], code=b["code"])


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
    sym = tab_refs({k: dict(tex=v[0], meaning=v[1], units=v[2]) for k, v in BA.SYM.items()}, names)
    used = {s for a in algs.values() for s in a["diag_syms"] + a["pseudo_syms"]} | \
           {s for a in algs.values() for b in a["blocks"] for s in b["syms"]}
    missing = sorted(used - set(sym))
    if missing:
        raise SystemExit(f"symbols without a legend entry: {missing}")
    OUT.write_text(json.dumps(dict(source=str(SRC.relative_to(ROOT)), source_hash=source_hash(), order=BA.SECTIONS,
                                   algorithms=algs, symbols=sym), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"SAVED {OUT} ({len(algs)} algorithms, {sum(len(a['blocks']) for a in algs.values())} blocks, "
          f"{len(sym)} symbols)")


if __name__ == "__main__":
    main()
