"""Figures of deck/du_layer_sweep.py's records: per block of layers, which lambda / p the score prefers, against DU's
trained values (2026-12-18).

summary(file) condenses a record to what the figures draw (the progress deck freezes it); heat() and end_curve() draw
from a summary.

    python deck/du_layer_sweep_plot.py        -> data/simulations/Plots/du_layer_sweep/sweep_{heat_m1,heat_m2,end}.png
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

RES = Path(r"C:/GitHub/DUNCS/data/simulations/results")
OUT = Path(r"C:/GitHub/DUNCS/data/simulations/Plots/du_layer_sweep")
DU_COL, MF_COL = "#8970CE", "#9E2B2B"          # the Explorer's colours (deck/explorer/engine.py)
BEST_COL = "#FFD400"                            # the star on a block's significantly better value
BOOT, CI, SEED = 2000, (2.5, 97.5), 0           # paired bootstrap of the score difference to DU as trained
CLIP_PCT = 15.0                                 # colour scale: score change clipped at +/- this many %
TEXT_Z = 6                                      # cell numbers above every line, so a marker never hides one
V_CLIP = 1e-12                                  # values drawn on a log-odds axis are kept inside (V_CLIP, 1 - V_CLIP)
logit = lambda v: np.log(np.asarray(v, float)) - np.log1p(-np.asarray(v, float))
tick = lambda v: f"{v:g}" if v < 0.999 else f"1−{1 - v:.0e}"
REG = {1: "one source", 2: "two sources"}
SYM = {"lam": "λ", "p": "p"}


def summary(f):
    """A sweep record -> per block and grid value: the score change vs DU as trained [%] and its verdict; the end
    curves; DU's and MFOCUSS's per-layer medians. Plain lists only (JSON)."""
    d = json.load(open(f))
    kinds = np.array(d["kinds"]); ks = sorted(set(kinds))
    R = {tuple(json.loads(k)): np.asarray(v, float) for k, v in d["results"].items()}
    mf = R[("mfocuss",)]
    rms = lambda g, m: np.sqrt(np.mean(g[m] ** 2))
    score = lambda g: float(np.mean([rms(g, kinds == k) / rms(mf, kinds == k) for k in ks]))
    rng = np.random.default_rng(SEED)
    boots = [np.stack([rng.choice(i, len(i)) for _ in range(BOOT)]) for i in (np.where(kinds == k)[0] for k in ks)]
    score_b = lambda g: np.mean([np.sqrt(np.mean(g[b] ** 2, axis=1)) / np.sqrt(np.mean(mf[b] ** 2, axis=1))
                                 for b in boots], axis=0)
    s_tr, b_tr = score(R[("trained",)]), score_b(R[("trained",)])

    def verdict(g):
        lo, hi = np.percentile(score_b(g) - b_tr, CI)
        return "better" if hi < 0 else "worse" if lo > 0 else "tie"

    K, B, E = d["K"], d["block"], d["end_layers"]
    out = dict(M=d["M"], n=d["n"], K=K, block=B, end_layers=E, s_tr=s_tr, boot=BOOT, ci=list(CI),
               trained=d["trained"], mfocuss=d["mfocuss"], grid={}, change={}, verdict={}, end={})
    for w in ("lam", "p"):
        grid = d["lam_grid"] if w == "lam" else d["p_grid"]
        out["grid"][w] = grid
        out["change"][w] = [[100 * (score(R[(w, b, b + B, v)]) / s_tr - 1) for b in range(0, K, B)] for v in grid]
        out["verdict"][w] = [[verdict(R[(w, b, b + B, v)]) for b in range(0, K, B)] for v in grid]
        out["end"][w] = dict(score=[score(R[(w, K - E, K, v)]) for v in grid],
                             verdict=[verdict(R[(w, K - E, K, v)]) for v in grid])
    return out


def counts(s):
    """How many changes are better, worse or tied with DU as trained: one block at a time, and the last layers set to
    one value."""
    blk = [x for w in ("lam", "p") for row in s["verdict"][w] for x in row]
    end = [x for w in ("lam", "p") for x in s["end"][w]["verdict"]]
    return {part: {k: v.count(k) for k in ("better", "worse", "tie")} for part, v in (("blocks", blk), ("end", end))}


def heat(s, ax, which, title, fs=7.5):
    K, B = s["K"], s["block"]
    grid = s["grid"][which]
    y = logit(grid)
    edges = np.concatenate([[y[0] - (y[1] - y[0]) / 2], (y[1:] + y[:-1]) / 2, [y[-1] + (y[-1] - y[-2]) / 2]])
    blocks = list(range(0, K, B))
    Z, S = np.array(s["change"][which]), np.array(s["verdict"][which], object)
    xe = np.arange(0, K + 1, B) + 0.5
    pc = ax.pcolormesh(xe, edges, np.clip(Z, -CLIP_PCT, CLIP_PCT), cmap="RdBu_r",
                       norm=TwoSlopeNorm(0, -CLIP_PCT, CLIP_PCT), shading="flat")
    starred = False
    for j, b in enumerate(blocks):
        for i in range(len(grid)):
            t = f"{Z[i, j]:+.0f}" if abs(Z[i, j]) >= 0.5 else "0"
            ax.text(b + B / 2 + 0.5, y[i], t, ha="center", va="center", fontsize=fs, zorder=TEXT_Z,
                    fontweight="bold" if S[i, j] != "tie" else "normal",
                    color="white" if abs(Z[i, j]) > 0.6 * CLIP_PCT else "#222")
        best = int(np.nanargmin(Z[:, j]))
        if S[best, j] == "better":
            ax.plot(b + B / 2 + 0.5, y[best], marker="*", ms=15, mfc=BEST_COL, mec="#222", mew=0.8, ls="none",
                    zorder=5, label=None if starred else "best value of the block (significantly better)")
            starred = True
    k = np.arange(1, K + 1)
    med = np.clip(np.array(s["trained"][f"{which}_med"]), V_CLIP, 1 - V_CLIP)
    q = np.clip(np.array(s["trained"][f"{which}_q"]), V_CLIP, 1 - V_CLIP)
    ax.fill_between(k, logit(q[0]), logit(q[1]), color=DU_COL, alpha=0.18, lw=0)
    ax.plot(k, logit(med), "-h", color=DU_COL, ms=5, lw=1.8, label="DU trained (median over scenes; band 10–90 %)")
    mfm = np.clip(np.array(s["mfocuss"][f"{which}_med"]), V_CLIP, 1 - V_CLIP)
    ax.plot(k, logit(mfm), ":D", color=MF_COL, mfc="none", ms=4, lw=1.0, zorder=TEXT_Z - 1,
            label="MFOCUSS's own (median)")
    ax.set_yticks(y); ax.set_yticklabels([tick(v) for v in grid])
    ax.set_ylim(edges[0], edges[-1]); ax.set_xlim(0.5, K + 0.5)
    ax.set_xticks([b + 1 for b in blocks] + [K])
    ax.set_xlabel(f"layer k (one MFOCUSS iteration); cells = blocks of {B} layers")
    ax.set_ylabel(f"{SYM[which]} set in that block (log-odds axis)")
    ax.set_title(title, fontsize=11, loc="left")
    return pc


def end_curve(ss, ax, which):
    for s, mk in ss:
        grid = s["grid"][which]
        sc, st = s["end"][which]["score"], s["end"][which]["verdict"]
        lab = REG[s["M"]]
        ln, = ax.plot(logit(grid), sc, "-" + mk, ms=7, lw=1.8, label=f"{lab}: last {s['end_layers']} layers set to the value")
        ax.plot([logit(v) for v, t in zip(grid, st) if t == "better"], [x for x, t in zip(sc, st) if t == "better"],
                mk, ms=12, mfc="none", mec=ln.get_color(), mew=1.5)
        ax.axhline(s["s_tr"], color=ln.get_color(), ls="--", lw=1)
        ax.text(logit(grid)[0], s["s_tr"], f" {lab}: DU as trained {s['s_tr']:.3f}", va="bottom", fontsize=8,
                color=ln.get_color())
    ax.axhline(1, color=MF_COL, ls=":", lw=1.2)
    ax.text(logit(grid)[-1], 1, "MFOCUSS = 1 ", ha="right", va="bottom", fontsize=8, color=MF_COL)
    ax.set_xticks(logit(grid)); ax.set_xticklabels([tick(v) for v in grid], fontsize=8, rotation=40)
    ax.set_xlabel(f"{SYM[which]} in the last layers (log-odds axis)")
    ax.set_ylabel("score: RMS GOSPA / MFOCUSS's (lower is better)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper center")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ss = [summary(RES / f"du_layer_sweep_m{M}.json") for M in (1, 2)]
    for s in ss:
        fig, axs = plt.subplots(1, 2, figsize=(17, 6.2), constrained_layout=True)
        for ax, w in zip(axs, ("lam", "p")):
            pc = heat(s, ax, w, f"{REG[s['M']]}: score change when {SYM[w]} of ONE block is replaced "
                                f"(% vs DU as trained; blue = better)")
        fig.colorbar(pc, ax=axs, shrink=0.8, label=f"score change vs DU as trained [%] (clipped ±{CLIP_PCT:g})")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.07), fontsize=9)
        fig.suptitle(f"DU-MFOCUSS, {REG[s['M']]}, synthetic validation scenes (n = {s['n']}), DU's own output. Bold = "
                     f"paired bootstrap 95 % CI excludes 0. DU as trained: {s['s_tr']:.3f} × MFOCUSS", fontsize=11)
        fig.savefig(OUT / f"sweep_heat_m{s['M']}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(REG[s["M"]], counts(s))
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    for ax, w in zip(axs, ("lam", "p")):
        end_curve([(s, "o" if s["M"] == 1 else "s") for s in ss], ax, w)
    fig.suptitle("What the last layers want: score when λ (left) or p (right) of the last layers is one value "
                 "(ringed = significantly better than DU as trained)", fontsize=11)
    fig.savefig(OUT / "sweep_end.png", dpi=110, bbox_inches="tight")
    print("figures in", OUT)


if __name__ == "__main__":
    main()
