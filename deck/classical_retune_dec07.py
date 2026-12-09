"""Task 62 step C (2026-12-07): re-run the classical rows' two dev-scene choices on the CURRENT generator.

Both were made on the old generator (multipath path phase 0 deg; random since 2026-11-30):
  - MFOCUSS's pair lambda (deck/mf_pair_lambda_scan.py, 2026-11-19: 3e-4);
  - the count-aware ML refinement's cone-edge drop (deck/refine_edge_check.py drop_edge, 2026-11-23: adopted).
Each script runs unchanged; only its output goes to a *_dec07.json file, so the slides that show the original
rounds keep their data.

    CUDA_VISIBLE_DEVICES=-1 python deck/classical_retune_dec07.py lambda [workers]
    CUDA_VISIBLE_DEVICES=-1 python deck/classical_retune_dec07.py edge [n_per_pairing_per_seed] [workers]
"""
import sys, os
sys.path.insert(0, r"c:/GitHub/DUNCS"); os.chdir(r"c:/GitHub/DUNCS")
R = r"c:/GitHub/DUNCS/data/simulations/results/"

if __name__ == "__main__":       # spawned pool workers re-import this file as __mp_main__: nothing to run there
    WHICH = sys.argv[1]
    if WHICH == "lambda":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        import deck.mf_pair_lambda_scan as S
        S.OUT = R + "mf_pair_lambda_scan_dec07.json"
        S.main()
    elif WHICH == "edge":
        sys.argv = [sys.argv[0]] + sys.argv[2:] + ["drop_edge"]
        import deck.refine_edge_check as S
        S.OUT = R + "refine_edge_check_{}_dec07.json"
        S.main()
    else:
        raise SystemExit("lambda | edge")
