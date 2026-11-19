"""Depth and learned-parameter count of the DEPLOYED DU-MFOCUSS, for the deck.

DU-MFOCUSS is Hof's MFOCUSS_Core unrolled (src/models_pack/du_hof_mfocuss.py): K layers, each with
a learned lambda_k and p_k, one schedule for a single source and one for a pair. Each schedule is a
cosine series of n_basis coefficients, so the learned parameters are those coefficients.

    python deck/du_param_count.py        -> data/simulations/results/du_params.json
"""
import sys, json
sys.argv = [sys.argv[0]]                      # eval_150 parses its own argv at import
sys.path.insert(0, r"c:/GitHub/DUNCS")
import deck.eval_150 as E

OUT = r"c:/GitHub/DUNCS/data/simulations/results/du_params.json"


def main():
    out = {}
    for dom, models in E.LEARNED.items():
        du = models["du"]
        groups = {name: int(sum(du.theta[m][row].size for m in du.REGIMES))
                  for row, name in enumerate(("lambda_schedule", "p_schedule"))}
        out[dom] = {"layers": int(du.K), "extend_iters": 0,
                    "learned_params": int(sum(groups.values())), "by_tensor": groups}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
