"""DoAFormer, block by block, on one bench scene (2026-11-29, the user: "add the doa former very detailed block diagram
to the presentation and each block should be a hyperlink to another slide that explains the block in detail and latex
equations and purpose and plot of example if needed").

Runs the bench's DoAFormer (eval_150's synthetic-trained model, as the bench builds it) on the typical scene of one
cell: the scene whose DoAFormer GOSPA is nearest the cell's median (the bench's traces). Every block is recomputed by
hand from the model's own modules: tokens, embedding, each encoder layer (self-attention weights), the count head,
each decoder layer (query self-attention, cross-attention weights), the angle head. The hand pass must reproduce the
model's output; then the plots and every block's weight count are written for build_impl_deck.py.

    CUDA_VISIBLE_DEVICES=-1 python deck/doaformer_blocks.py
    -> data/simulations/results/doaformer_blocks.json, data/simulations/Plots/impl/dfm_block_{tokens,pos,enc,dec,head}.png
"""
import os, sys, json, re
for p in (r"c:/GitHub/DUNCS", r"c:/GitHub/DUNCS/deck", r"c:/GitHub/DUNCS/deck/gui"):
    sys.path.insert(0, p)
os.chdir(r"c:/GitHub/DUNCS")
sys.argv = sys.argv[:1]
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seed_server as S
from doa_scenes import gospa_sets

E = S.E
SCEN, COL, COL_KEY, DOM = "multipath25", "Synth→Synth", "Synth-to-Synth", "synth"
ROW = "DoAFormer"
ROW_RAW = "DoAFormer (raw)"       # the network's mu, before the MAP readout (since 2026-12-07)
SPEC = "doaformermap"            # retrain_150.py's spec of the deployed DoAFormer
OUT = r"c:/GitHub/DUNCS/data/simulations/results/doaformer_blocks.json"
PLOTS = r"c:/GitHub/DUNCS/data/simulations/Plots/impl"
TR = r"c:/GitHub/DUNCS/data/simulations/results/eval_150_traces.npz"
TRAIN_SRC = r"c:/GitHub/DUNCS/deck/retrain_150.py"
MATCH_TOL = 1e-4               # the hand pass and the model must agree to this [rad] / [model units]
DPI = 130
SEQ_CMAP = "Blues"             # magnitudes (attention, similarity): one hue, light to dark
DIV_CMAP = "RdBu_r"            # signed values (tokens): two hues, white at zero


def pick_seed(tr):
    """0-based: the scene whose DoAFormer GOSPA (the deployed MAP output) is nearest the cell's median."""
    gt = tr[f"{SCEN}__{COL_KEY}____az"]
    est = tr[f"{SCEN}__{COL_KEY}____est__{ROW}"]
    g = np.array([gospa_sets(e[np.isfinite(e)], t) for e, t in zip(est, gt)])
    return int(np.argmin(np.abs(g - np.median(g)))), float(np.median(g))


def block_params(m):
    """Learned numbers per block, from the model's own parameters."""
    sd = {k: v for k, v in m.named_parameters()}
    n = lambda pre: int(sum(v.numel() for k, v in sd.items() if k.startswith(pre)))
    enc = n("encoder.")
    dec = n("decoder.")
    out = dict(input_proj=n("input_proj."), input_norm=n("input_norm."), pos_embed=n("pos_embed"),
               query_embed=n("query_embed"), encoder=enc, encoder_layer=n("encoder.layers.0."),
               enc_attn=n("encoder.layers.0.self_attn."), enc_ffn=n("encoder.layers.0.linear"),
               enc_norm=n("encoder.layers.0.norm"), decoder=dec, decoder_layer=n("decoder.layers.0."),
               dec_self=n("decoder.layers.0.self_attn."), dec_cross=n("decoder.layers.0.multihead_attn."),
               dec_ffn=n("decoder.layers.0.linear"), dec_norm=n("decoder.layers.0.norm"),
               angle_head=n("angle_head."), sigma_head=n("sigma_head."), count_head=n("count_head."),
               total=int(sum(v.numel() for v in sd.values())))
    assert out["total"] == sum(out[k] for k in ("input_proj", "input_norm", "pos_embed", "query_embed", "encoder",
                                                 "decoder", "angle_head", "sigma_head", "count_head")), "a block is missing"
    return out


def hand_pass(m, x):
    """Every block by hand. Returns the intermediates and checks the result against the model's forward."""
    xt = torch.tensor(x, dtype=torch.complex128)[None]
    with torch.no_grad():
        tok = m._tokens(xt)                                                  # [1, n_tok, 2N]
        proj = m.input_proj(tok)
        h = m.input_norm(proj) + m.pos_embed.unsqueeze(0)
        h0 = h.clone()
        enc_attn = []
        for L in m.encoder.layers:
            assert not L.norm_first, "the slides describe post-norm layers"
            a, w = L.self_attn(h, h, h, need_weights=True, average_attn_weights=False)
            enc_attn.append(w[0].numpy())                                    # [heads, n_tok, n_tok]
            h = L.norm1(h + a)
            h = L.norm2(h + L.linear2(L.activation(L.linear1(h))))
        if m.encoder.norm is not None:
            h = m.encoder.norm(h)
        mem = h
        mem_model = m.encoder(h0)
        count_logits = m.count_head(mem.mean(dim=1))
        M = 2
        z = m.query_embed[:M].unsqueeze(0)
        q0 = z.clone()
        dec_self, dec_cross = [], []
        for L in m.decoder.layers:
            a, w = L.self_attn(z, z, z, need_weights=True, average_attn_weights=False)
            dec_self.append(w[0].numpy())
            z = L.norm1(z + a)
            a, w = L.multihead_attn(z, mem, mem, need_weights=True, average_attn_weights=False)
            dec_cross.append(w[0].numpy())                                   # [heads, M, n_tok]
            z = L.norm2(z + a)
            z = L.norm3(z + L.linear2(L.activation(L.linear1(z))))
        if m.decoder.norm is not None:
            z = m.decoder.norm(z)
        pre = m.angle_head(z).squeeze(-1)                                    # [1, M]
        ang = torch.tanh(pre) * m.angle_scale
        pre_s = m.sigma_head(z).squeeze(-1)                                  # [1, M]
        sig = torch.exp(m.log_sig_lo + (m.log_sig_hi - m.log_sig_lo) * torch.sigmoid(pre_s).double())
        m.use_map = False
        try:
            ang_model = m(xt, M)[0]
        finally:
            m.use_map = True
        sig_model = m.last_sigma
        map_deg = np.rad2deg(m(xt, M)[0][0].cpu().numpy())                   # the deployed output: MAP readout
        dz = float((m.decoder(q0, mem_model) - z).abs().max())
    assert float((mem - mem_model).abs().max()) < MATCH_TOL and dz < MATCH_TOL, "the hand pass differs from the model"
    assert float((ang.double() - ang_model).abs().max()) < MATCH_TOL, "the angles differ from the model's"
    assert float((sig - sig_model).abs().max()) < MATCH_TOL, "sigma differs from the model's"
    return dict(tokens=tok[0].numpy(), h0=h0[0].numpy(), enc_attn=enc_attn, mem=mem[0].numpy(),
                count_p=torch.softmax(count_logits, -1)[0].numpy(), dec_self=dec_self, dec_cross=dec_cross,
                pre=pre[0].numpy(), ang_deg=np.rad2deg(ang[0].numpy()), activation=L.activation.__name__,
                pre_sigma=pre_s[0].numpy(), sigma_deg=np.rad2deg(sig[0].numpy()), map_deg=map_deg)


def tok_labels(m):
    N, T = m.N, m.T
    return [f"R̂ row {n + 1}" for n in range(N)] + [f"snapshot {t + 1}" for t in range(T)]


def fig_tokens(m, r):
    N = m.N
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    v = np.abs(r["tokens"]).max()
    im = ax.imshow(r["tokens"], cmap=DIV_CMAP, vmin=-v, vmax=v, aspect="auto")
    ax.set_yticks(range(len(tok_labels(m))), tok_labels(m), fontsize=8.5)
    ax.set_xticks(range(2 * N), [f"Re {k + 1}" for k in range(N)] + [f"Im {k + 1}" for k in range(N)], fontsize=8.5,
                  rotation=45)
    ax.axhline(N - 0.5, color="#333333", lw=1.2); ax.axvline(N - 0.5, color="#333333", lw=1.0, ls=":")
    ax.set_title("The 13 tokens of this scene (unit-Frobenius scaled)", fontsize=10.5)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("value", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{PLOTS}/dfm_block_tokens.png", dpi=DPI)


def fig_pos(m):
    P = m.pos_embed.detach().numpy()
    Pn = P / np.linalg.norm(P, axis=1, keepdims=True)
    C_ = Pn @ Pn.T
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(C_, cmap=DIV_CMAP, vmin=-1, vmax=1)
    lab = tok_labels(m)
    ax.set_xticks(range(len(lab)), lab, fontsize=8, rotation=60, ha="right")
    ax.set_yticks(range(len(lab)), lab, fontsize=8)
    ax.set_title("Learned position vectors: cosine similarity", fontsize=10.5)
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("cos(p_i, p_j)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{PLOTS}/dfm_block_pos.png", dpi=DPI)
    return C_


def fig_enc(m, r):
    lab = tok_labels(m)
    L = len(r["enc_attn"])
    fig, axes = plt.subplots(1, L, figsize=(4.3 * L, 4.6))
    for k, (ax, w) in enumerate(zip(np.atleast_1d(axes), r["enc_attn"])):
        im = ax.imshow(w.mean(0), cmap=SEQ_CMAP, vmin=0, vmax=max(a.mean(0).max() for a in r["enc_attn"]))
        ax.set_title(f"encoder layer {k + 1}", fontsize=10.5)
        ax.set_xticks(range(len(lab)), [s.replace("snapshot ", "s").replace("R̂ row ", "R") for s in lab], fontsize=7.5,
                      rotation=90)
        ax.set_yticks(range(len(lab)), [s.replace("snapshot ", "s").replace("R̂ row ", "R") for s in lab], fontsize=7.5)
        ax.set_xlabel("attends to (key)", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("token (query)", fontsize=9)
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.8).set_label("attention weight, mean of the heads", fontsize=9)
    fig.savefig(f"{PLOTS}/dfm_block_enc.png", dpi=DPI, bbox_inches="tight")


def fig_dec(m, r):
    lab = [s.replace("snapshot ", "s").replace("R̂ row ", "R") for s in tok_labels(m)]
    L = len(r["dec_cross"])
    fig, axes = plt.subplots(L, 1, figsize=(7.0, 1.6 * L + 1.2), sharex=True)
    vmax = max(w.mean(0).max() for w in r["dec_cross"])
    for k, (ax, w) in enumerate(zip(np.atleast_1d(axes), r["dec_cross"])):
        im = ax.imshow(w.mean(0), cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="auto")
        ax.set_yticks(range(w.shape[1]), [f"query {q + 1}" for q in range(w.shape[1])], fontsize=8.5)
        ax.set_title(f"decoder layer {k + 1}: cross-attention to the 13 encoded tokens", fontsize=10)
    np.atleast_1d(axes)[-1].set_xticks(range(len(lab)), lab, fontsize=8.5)
    fig.colorbar(im, ax=list(np.atleast_1d(axes)), shrink=0.85).set_label("weight, mean of the heads", fontsize=9)
    fig.savefig(f"{PLOTS}/dfm_block_dec.png", dpi=DPI, bbox_inches="tight")


def fig_head(m, r, gt):
    th_max = float(np.rad2deg(m.angle_scale))
    zz = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.plot(zz, th_max * np.tanh(zz), color="#333333", lw=1.6, label=f"θ = {th_max:g}° · tanh(z)")
    ax.axhline(th_max, color="#999999", ls=":", lw=1); ax.axhline(-th_max, color="#999999", ls=":", lw=1)
    o = np.argsort(r["ang_deg"])
    for k, (z, a, sg, mp) in enumerate(zip(r["pre"][o], r["ang_deg"][o], r["sigma_deg"][o], np.sort(r["map_deg"]))):
        ax.errorbar([z], [a], yerr=[sg], ls="none", marker="o", ms=9, mfc="white", mew=2, color="#1f77b4", capsize=4,
                    label="network: μ ± σ (raw)" if k == 0 else None)
        ax.plot([z], [mp], ls="none", marker="s", ms=8, color="#B4531A", label="after the MAP readout" if k == 0 else None)
        ax.annotate(f"μ {a:.1f}°, σ {sg:.1f}° → {mp:.1f}°", (z, a), textcoords="offset points", xytext=(10, -14),
                    fontsize=8.5)
    for k, g in enumerate(np.sort(gt)):
        ax.axhline(g, color="#2E7D32", ls="--", lw=1.1, label="truths" if k == 0 else None)
    ax.set_xlabel("z = wᵀq + b (the head's input, one per source)", fontsize=9.5)
    ax.set_ylabel("angle [deg]", fontsize=9.5)
    ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{PLOTS}/dfm_block_head.png", dpi=DPI)


def train_settings():
    src = open(TRAIN_SRC, encoding="utf-8").read()
    ep = re.search(rf'"{SPEC}": (\d+)\}}\[WHICH\]', src).group(1)
    n_tr = re.search(r"^N_TR_DEFAULT = (\d+)", src, re.M).group(1)
    drop = re.search(r'"--dropout" in sys\.argv else ([\d.]+)', src).group(1)
    frac = re.search(r"SINGLE_FRAC, COH_FRAC = ([\d.]+), ([\d.]+)", src)
    opt = re.search(r"opt = torch\.optim\.AdamW\(model\.parameters\(\), lr=([\d.e-]+), weight_decay=([\d.e-]+)\)", src)
    batch = re.search(r"^BATCH = (\d+)", src, re.M).group(1)
    clip = re.search(r"clip_grad_norm_\(model\.parameters\(\), ([\d.]+)\)", src).group(1)
    return dict(epochs=int(ep), n_train=int(n_tr), dropout=float(drop), single_frac=float(frac.group(1)),
                coh_frac=float(frac.group(2)),
                lr=float(opt.group(1)), weight_decay=float(opt.group(2)), batch=int(batch), clip=float(clip))


def main():
    tr = np.load(TR)
    i, med = pick_seed(tr)
    gt = x = None
    for gt, x, snr in E.cell_scenes(SCEN, COL, i + 1):
        pass
    m = E.LEARNED[DOM]["dfm"].eval()
    r = hand_pass(m, x)
    st = tr[f"{SCEN}__{COL_KEY}____est__{ROW_RAW}"][i]
    assert np.allclose(np.sort(r["ang_deg"]), np.sort(st[np.isfinite(st)]), atol=1e-3), "mu differs from the bench"
    st = tr[f"{SCEN}__{COL_KEY}____est__{ROW}"][i]
    assert np.allclose(np.sort(r["map_deg"]), np.sort(st[np.isfinite(st)]), atol=1e-3), "MAP differs from the bench"
    L0 = m.encoder.layers[0]
    fig_tokens(m, r); C_ = fig_pos(m); fig_enc(m, r); fig_dec(m, r); fig_head(m, r, gt)
    lab = tok_labels(m)
    top_cross = [[lab[int(j)] for j in np.argsort(w.mean(0)[q])[::-1][:3]] for w in r["dec_cross"] for q in range(2)]
    res = dict(scen=SCEN, col=COL, seed=i + 1, cell_median_gospa=med, gt=np.sort(gt).tolist(), snr_db=float(snr),
               out_deg=np.sort(r["ang_deg"]).tolist(), gospa=gospa_sets(r["map_deg"], gt),
               gospa_mu=gospa_sets(r["ang_deg"], gt), map_deg=np.sort(r["map_deg"]).tolist(),
               sigma_deg=r["sigma_deg"][np.argsort(r["ang_deg"])].tolist(),
               sigma_range_deg=[float(np.rad2deg(np.exp(m.log_sig_lo))), float(np.rad2deg(np.exp(m.log_sig_hi)))],
               nll_weight=float(m.nll_weight),
               pre=r["pre"].tolist(), count_p=r["count_p"].tolist(),
               N=m.N, T=m.T, n_tok=len(lab), d=int(m.pos_embed.shape[1]), heads=int(L0.self_attn.num_heads),
               d_k=int(m.pos_embed.shape[1]) // int(L0.self_attn.num_heads), ffn=int(L0.linear1.out_features),
               n_enc=len(m.encoder.layers), n_dec=len(m.decoder.layers), q_bank=int(m.Q),
               dropout=float(L0.dropout.p), activation=r["activation"], norm_first=bool(L0.norm_first),
               theta_max_deg=float(np.rad2deg(m.angle_scale)), refine_deg=float(m.refine_deg or 0),
               params=block_params(m), train=train_settings(),
               pos_cos_offdiag_max=float(np.max(C_[~np.eye(len(C_), dtype=bool)])),
               pos_cos_offdiag_mean=float(np.mean(np.abs(C_[~np.eye(len(C_), dtype=bool)]))),
               enc_attn_max=[float(w.mean(0).max()) for w in r["enc_attn"]],
               top_cross=top_cross,
               cross_cov_share=[[float(w.mean(0)[q, :m.N].sum()) for q in range(w.shape[1])] for w in r["dec_cross"]])
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("seed", "gt", "out_deg", "sigma_deg", "map_deg", "gospa", "gospa_mu",
                                          "cell_median_gospa", "count_p", "pre",
                                          "params", "train", "activation", "dropout", "top_cross")}, indent=1,
                     ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
