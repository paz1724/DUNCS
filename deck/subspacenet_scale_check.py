"""SubspaceNet on the REAL recordings, with and without its unit-RMS input (deck slide data).

Same checkpoint, same instances; the only difference is the scale-free input added to
SubspaceNet.get_learned_covariance on 2026-10-15. The "without" path is that same function with
its "---- 0. Scale-free input ----" block removed, so nothing else can differ.

    python deck/subspacenet_scale_check.py     -> data/simulations/results/ssn_scale.json
"""
import sys, os, json, types, inspect, textwrap, warnings
warnings.filterwarnings("ignore")
ROOT = r"c:/GitHub/DUNCS"
sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.argv = [sys.argv[0]]
import numpy as np, torch
import deck.eval_real as ER
import src.models_pack.subspacenet as SSN

OUT = os.path.join(ROOT, "data/simulations/results/ssn_scale.json")
CKPT = "music_150MHz_synth.pt"                 # the deployed synth checkpoint, as deck/eval_real.py uses
N_INST = 400                                   # deck/eval_real.py's default instance count
AMP_PCTL = (5, 50, 95)
BLOCK_START, BLOCK_END = "# ---- 0. Scale-free input ----", "# ---- 1. Input features"

torch.set_grad_enabled(False)


def unnormalized_glc():
    """get_learned_covariance exactly as it is, minus its scale-free input block."""
    src = textwrap.dedent(inspect.getsource(SSN.SubspaceNet.get_learned_covariance))
    a, b = src.index(BLOCK_START), src.index(BLOCK_END)
    ns = {}
    exec(src[:a] + src[b:], vars(SSN), ns)
    return ns["get_learned_covariance"]


def rms_deg(model, inst):
    tt = lambda x: torch.tensor(x, dtype=torch.complex128, device=ER.device)[None]
    est = np.array([float(np.rad2deg(model(tt(x), 1)[0].cpu().numpy().ravel()[0])) for x, _, _ in inst])
    az = np.array([a for _, a, _ in inst])
    return float(np.sqrt(np.mean((est - az) ** 2)))


def main():
    inst = ER.load_instances(N_INST)
    m = ER.build("SubspaceNet", dict(tau=7, diff_method="music_1D"), CKPT)
    with_norm = rms_deg(m, inst)
    m.get_learned_covariance = types.MethodType(unnormalized_glc(), m)     # instance attr wins
    without = rms_deg(m, inst)
    amp = np.array([np.sqrt(np.mean(np.abs(x) ** 2)) for x, _, _ in inst])
    out = {"n": len(inst), "checkpoint": CKPT, "rms_without_deg": round(without, 2),
           "rms_with_deg": round(with_norm, 2),
           "amp_per_element": {f"p{q}": float(f"{np.percentile(amp, q):.2g}") for q in AMP_PCTL}}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()
