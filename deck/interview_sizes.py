"""Full interview deck only: the size of every legend symbol, as letters, then this scene's numbers.

sizes(D) -> {symbol key: LaTeX text for the legends' Size column and the deep dives' where-lines}.
Every number is read from the real-run data (interview_deep_data.load()), never typed:
N elements, T snapshots, M sources, G dictionary atoms, the network's widths, DU's layers and basis.
"""
SCALAR, OP, CONST = "scalar", "operator", "constant"


def dims(D):
    """The scene's and the models' sizes, from the arrays themselves."""
    N, T = D["model"]["x"].shape
    L, du = D["lite"], D["du"]
    return dict(N=N, T=T, M=len(D["model"]["gt"]), G=du["Af"].shape[1], Gml=len(D["refine"]["grid"]),
                Gmap=len(L["grid"]), d=L["d"], nh=L["nh"], dh=L["dh"], ffn=L["ffn"], ntok=L["Z"].shape[0],
                nfeat=L["Z"].shape[1], K=du["K"], nb=du["n_basis"], m1=du["m1"], win=int(round(2 * L["win"] / L["step"])) + 1)


def mat(rs, cs, r, c):
    return r"$%s\times %s=%d\times%d$" % (rs, cs, r, c)


def network(N, T, d, dh):
    """The symbols whose size follows a transformer's width: sizes() gives Lite's; the DoAFormer section swaps in its own."""
    return {"Hm": mat("(N{+}T)", "d", N + T, d), "Win": mat("2N", "d", 2 * N, d), "Ppos": mat("(N{+}T)", "d", N + T, d),
            "dm": mat("d", "1", d, 1), "qm": mat("d", "1", d, 1), "vh": mat("d", "1", d, 1) + " each",
            "Wqkv": mat("d", "d_h", d, dh) + " each"}


def sizes(D):
    z = dims(D)
    N, T, M, G, d, dh = z["N"], z["T"], z["M"], z["G"], z["d"], z["dh"]
    assert z["ntok"] == N + T and z["nfeat"] == 2 * N and d == z["nh"] * dh

    import eval_150 as E                                   # the deployed (λ, p) estimator: MFOCUSS tuned's
    from src.methods_pack.lp_estimator import load as lp_load
    W1 = next(iter(lp_load(E.LP_ESTIMATOR, "synth").nets.values()))["W1"]
    nh, nf = W1.shape                                      # hidden units, features

    def per(what, n, sym):
        return r"%s, $%s=%d$ of them" % (what, sym, n)

    S = {
        # the scene
        "X": mat("N", "T", N, T), "xt": mat("N", "1", N, 1), "R": mat("N", "N", N, N), "Rtrue": mat("N", "N", N, N),
        "A": mat("N", "M", N, M), "a": mat("N", "1", N, 1), "ag": mat("N", "1", N, 1), "Ad": mat("N", "G", N, G),
        "al": mat("M", "1", M, 1), "epsv": mat("N", "1", N, 1), "Ra": mat("M", "M", M, M), "Id": mat("N", "N", N, N),
        "thv": mat("M", "1", M, 1), "thatv": r"$\le M=%d$ angles" % M, "tstar": mat("M", "1", M, 1),
        "thraw": mat("M", "1", M, 1), "thref": mat("M", "1", M, 1), "zeta": mat("M", "1", M, 1),
        "theta": SCALAR, "that": SCALAR, "thg": per(SCALAR, G, "G"), "an": SCALAR, "etan": SCALAR, "eta": per(SCALAR + " per atom", G, "G"), "deta": per(SCALAR + " per atom", G, "G"),
        "Reta": mat("N", "N", N, N), "pinvop": OP, "E12": SCALAR,
        "vrho": SCALAR, "psi": SCALAR, "Dl": SCALAR, "Lw": SCALAR, "L": SCALAR, "thR": SCALAR,
        "N": SCALAR, "T": SCALAR, "M": SCALAR, "G": SCALAR, "K": SCALAR, "d": SCALAR, "dh": SCALAR, "Mhat": SCALAR,
        "nel": r"index $1..N$", "m": r"index $1..M$", "i": r"index $1..N$", "g": r"index $1..G$", "k": r"index $1..K$",
        "j": CONST, "pic": CONST,
        # projectors and fits
        "PA": mat("N", "N", N, N), "Pp": mat("N", "N", N, N), "Pm": mat("N", "N", N, N), "PAm": mat("N", "N", N, N),
        "Abar": mat("N", "(M-1)", N, M - 1), "Apinv": mat("M", "N", M, N), "Pls": mat("M", "M", M, M),
        "Pab": SCALAR, "rho": SCALAR, "fm": per(SCALAR + " per angle", z["Gml"], r"G_{\mathrm{ML}}"),
        "s": per(SCALAR + " per angle", G, "G"), "llik": SCALAR, "ell": r"index $0..\tau-1$", "CRB": SCALAR + " per source",
        "J": mat("M", "M", M, M), "Adot": mat("N", "M", N, M), "Cset": r"$\le %d^2+2$ pairs" % z["win"],
        "w": SCALAR, "WW": SCALAR, "beta": SCALAR, "bb": SCALAR, "bs": SCALAR, "kap": SCALAR, "dmin": SCALAR, "cG": SCALAR, "c": SCALAR,
        "calG": SCALAR, "LNLL": SCALAR, "Lang": SCALAR, "Lcnt": SCALAR, "rm": SCALAR + " per source",
        "err": SCALAR + " per source", "calS": "set of sources", "calD": r"subset of $\mathcal S$", "cmap": SCALAR,
        # MUSIC
        "nu": per(SCALAR, N, "N"), "e": mat("N", "1", N, 1), "En": mat("N", "(N-M)", N, N - M),
        "SMU": per(SCALAR + " per angle", G, "G"), "Slin": per(SCALAR + " per angle", G, "G"),
        # MFOCUSS and DU
        "gamma": per(SCALAR + " per atom", G, "G"), "Gam": mat("G", "G", G, G) + " (diagonal)",
        "Dg": r"$m_k\times m_k$, $m_k\le G$ kept", "Bm": mat("G", "T", G, T), "Bg": mat("1", "T", 1, T),
        "UV": r"$\mathbf U$: $%d\times%d$; $\mathbf V$: $m_k\times %d$" % (N, N, N), "vs": per(SCALAR, N, "N"),
        "om": per(SCALAR, N, "N"), "lam": SCALAR + " per layer", "p": SCALAR + " per layer", "lamp": SCALAR,
        "lam0": per(SCALAR, z["K"], "K") + " each", "dlam": per(SCALAR, z["K"], "K") + " each",
        "lphat": "2 scalars per scene",
        "dmax": SCALAR, "logit": OP, "vth": r"$%d$ per shift" % z["nb"], "SMF": per(SCALAR + " per angle", G, "G"),
        # the network
        "Z": mat("(N{+}T)", "2N", N + T, 2 * N), "zn": mat("1", "2N", 1, 2 * N), **network(N, T, d, dh),
        "mu": SCALAR + " per source", "sig": SCALAR + " per source", "sl": SCALAR,
        # operators and conventions
        "fro": OP, "LN": OP, "MHA": OP, "FFN": OP, "fp": OP, "MLAP": OP, "mlrc": OP, "pick": OP, "climb": OP,
        "herm": OP, "transp": OP, "had": OP, "Ex": OP, "sg": OP, "star": OP, "CN": "distribution", "Ngauss": "distribution",
        "Pi": r"a matching of $M$ pairs",
        # MFOCUSS tuned's (λ, p) estimator: sizes read from the deployed estimator
        "GOS": SCALAR, "bgm": SCALAR + " per atom", "bpk": SCALAR, "cnu": SCALAR, "dom1": SCALAR,
        "fvec": r"$%d\times1$" % nf, "ftil": r"$%d\times1$" % nf, "leaf": "one grid pair", "lu": "4 scalars",
        "onet": "2 scalars", "sigf": OP,
        "W12": r"$\mathbf W_1$: $%d\times%d$; $\mathbf W_2$: $2\times%d$; biases to match" % (nh, nf, nh),
        # the remaining algo-deck symbols
        "at": mat("N", "1", N, 1), "Xb": mat("N", "T", N, T), "Rb": mat("N", "N", N, N), "Y": mat("N", "1", N, 1),
        "Ri": mat("N", "N", N, N), "Cn": mat("N", "N", N, N), "Rz": mat("N", "N", N, N),
        "thsn": mat("M", "1", M, 1), "thmu": mat("M", "1", M, 1), "thab": mat("M", "1", M, 1) + " each",
        "Xi": r"$m_k\times N$, $m_k\le G$ kept", "I": r"$m_k\le G$ atom indices", "q": per(SCALAR, N, "N"),
        "Th70": r"$G_{\mathrm{ML}}=%d$ angles" % z["Gml"], "SIAA": SCALAR + " per angle", "SSN": SCALAR + " per angle",
        "lamz": SCALAR, "xr": SCALAR, "F": SCALAR, "H": SCALAR, "tau": SCALAR, "r": SCALAR, "smm": SCALAR,
        "eps": SCALAR, "phi": SCALAR, "AR": OP, "CNN": OP, "rule": OP,
    }
    return S
