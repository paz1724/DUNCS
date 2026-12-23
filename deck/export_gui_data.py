"""Export the per-realization traces + the published table as one JSON for the verification GUI.

The GUI recomputes every statistic from the RAW per-source errors rather than trusting a
pre-aggregated number, so it can show where a table value comes from -- and disagree with it.
"""
import json, sys, inspect
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deck.doa_scenes import GOSPA_C_DEG, detection_threshold

RES = Path(r"C:/GitHub/DUNCS/data/simulations/results")
# Canonical traces by default, so the GUI and the performance tables come from the SAME run.
# It previously read the 150-seed _diag file while the tables were at 400, which made every
# "agreement with published table" check disagree for a reason that was not a defect.
NPZ = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "eval_150_traces.npz"
TABLE = NPZ.with_name(NPZ.name.replace("_traces.npz", ".json"))     # the table OF THAT SAME run
OUT = Path(r"C:/GitHub/DUNCS/deck/gui/doa_verify_data.json")
# Errors, estimates, azimuths and SNRs leave at 1e-6. At 1e-3 a 10.0000958-deg error became 10.000 and passed the
# page's e <= 10 detection test, and rounded azimuths moved the tables' rule (GUI check, 2026-11-21).
EXPORT_DECIMALS = 6

SCEN = ["single", "reuse15", "reuse25", "multipath15", "multipath25"]
COLS = ["Synth-to-Synth", "Synth-to-Sim", "Sim-to-Sim"]
COL_TABLE = {"Synth-to-Synth": "Synth\u2192Synth", "Synth-to-Sim": "Synth\u2192Sim",
             "Sim-to-Sim": "Sim\u2192Sim"}
# Each "(Hof raw)" / "(raw)" row sits under the row that ends in the count-aware ML refinement of it. Rows are
# keyed by their results-file names here; the GUI gets each under the name it is shown by (the run's meta.labels).
METHODS = ["ML (beamscan)", "ML-2D (joint)", "ML-AP (alt. proj.)", "MUSIC (classical)", "MUSIC (Hof raw)",
           "MFOCUSS", "MFOCUSS (Hof raw)", "MFOCUSS tuned", "MFOCUSS tuned (raw)", "IAA", "IAA (Hof raw)", "SubspaceNet-MUSIC", "SubspaceNet-MUSIC (raw)",
           "DoAFormer", "DoAFormer (raw)", "DoAFormer-Lite", "DU-MFOCUSS", "DU-MFOCUSS (raw)",
           "DU-MFOCUSS-guarded"]   # a row the run lacks is skipped


def main():
    d = np.load(NPZ, allow_pickle=False)
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    lab = table["meta"].get("labels", {})            # results-file name -> the name the GUI shows
    out = {"meta": {}, "errors": {}, "table": {}, "crlb": {}}
    nreal = 0
    for sc in SCEN:
        out["errors"][sc] = {}
        out["table"][sc] = {}
        out["crlb"][sc] = {}
        for c in COLS:
            out["errors"][sc][c] = {}
            out["table"][sc][c] = {}
            tc = COL_TABLE[c]
            cr = table["cells"].get(f"{sc}|{tc}|CRLB")
            out["crlb"][sc][c] = cr[0] if cr else None
            for m in METHODS:
                k = f"{sc}__{c}__{m}"
                if k in d.files:
                    a = np.asarray(d[k], float)
                    if a.ndim == 1:
                        a = a[:, None]
                    nreal = max(nreal, a.shape[0])
                    out["errors"][sc][c][lab.get(m, m)] = [[round(float(x), EXPORT_DECIMALS) for x in row] for row in a]
                # Published value for THIS method. It used to sit after the az/snr loop below, so it
                # ran once with the loop's last `m`: only DU-MFOCUSS-guarded ever got a published
                # entry, and the GUI's table comparison silently checked one method of ten.
                t = table["cells"].get(f"{sc}|{tc}|{m}")
                if t:
                    out["table"][sc][c][lab.get(m, m)] = {"rms": t[0], "md": t[1], "rms_all": t[2], "gospa": t[4]}
                ke = f"{sc}__{c}____est__{m}"             # per-seed estimates, NaN-padded (deck/eval_150.py)
                if ke in d.files:
                    out.setdefault("est", {}).setdefault(sc, {}).setdefault(c, {})[lab.get(m, m)] = [
                        [None if not np.isfinite(v) else round(float(v), EXPORT_DECIMALS) for v in row]
                        for row in np.atleast_2d(np.asarray(d[ke], float))]
            for mk, field in (("__az", "az"), ("__snr", "snr")):
                kk = f"{sc}__{c}__{mk}"
                if kk in d.files:
                    v = np.asarray(d[kk], float)
                    out.setdefault(field, {}).setdefault(sc, {})[c] = (
                        [[round(float(x), EXPORT_DECIMALS) for x in row] for row in v] if v.ndim > 1
                        else [round(float(x), EXPORT_DECIMALS) for x in v])
    out["meta"] = {"realizations": nreal, "scenarios": SCEN, "columns": COLS,
                   "methods": [lab.get(m, m) for m in METHODS if lab.get(m, m) in out["errors"]["single"][COLS[0]]],
                   "table_realizations": table["meta"].get("N"),
                   "carrier_mhz": table["meta"].get("carrier_mhz"),
                   # the tables' scoring, so the GUI recomputes the published numbers by the same rule
                   "detect_cap_deg": inspect.signature(detection_threshold).parameters["cap_deg"].default,
                   "gospa_c_deg": GOSPA_C_DEG,
                   "run": TABLE.stem,    # the seed runner's reruns are checked against THIS run
                   # rows that END in the count-aware ML refinement -> the Hof output each refines
                   "count_refined": {lab.get(k, k): v for k, v in table["meta"].get("count_refined", {}).items()},
                   # DU's deployed row ends in a prior search, not in the refinement alone (2026-11-23)
                   "du_row": lab.get("DU-MFOCUSS", "DU-MFOCUSS"), "du_deploy": table["meta"].get("du_deploy"),
                   # a pair angle the refinement leaves on the cone edge is not reported (2026-11-23)
                   "refine_drop_edge": table["meta"].get("refine_drop_edge"),
                   # SubspaceNet's deployed row climbs only in these columns, else it is its raw row (2026-12-07)
                   "ssn_refine": (lambda s: s and {"row": lab.get(s["row"], s["row"]), "raw": lab.get(s["raw"], s["raw"]),
                                                   "columns": [c for c in COLS if COL_TABLE[c] in s["columns"]]}
                                  )(table["meta"].get("ssn_refine")),
                   "note": table["meta"].get("note", "")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({kb:.0f} KB, {nreal} realizations, {len(out['meta']['methods'])} methods)")


if __name__ == "__main__":
    main()
