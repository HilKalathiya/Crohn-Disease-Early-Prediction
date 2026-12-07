"""Results of the push-for-accuracy runs (analysis only)."""
import os, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "temorary solution", "DataCrohnIPI")
d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
y = (d.label != "N").values.astype(int)
def oof(run, tta=1):
    p = np.full(len(y), np.nan)
    for f in range(1, 6):
        fp = os.path.join(ROOT, "runs", run, f"oof_fold{f}_tta{tta}.npy")
        if not os.path.exists(fp): return None
        p[np.load(os.path.join(ROOT, "runs", run, f"idx_fold{f}.npy"))] = np.load(fp)
    return p
def m(p, yy=y):
    pr = p > 0.5
    return dict(acc=100*(pr == yy).mean(), sens=100*pr[yy == 1].mean(), spec=100*(~pr[yy == 0]).mean(), auc=100*roc_auc_score(yy, p))
def ci(p, n=2000):
    rng = np.random.default_rng(0); v = [m(p[i], y[i])["acc"] for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return f"[{np.percentile(v,2.5):.2f}, {np.percentile(v,97.5):.2f}]"
def mcn(a, b):
    ca, cb = (a > 0.5) == y, (b > 0.5) == y; n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return f"A-only={n01} B-only={n10} p={binomtest(n01, n01+n10).pvalue:.3g}"
fmt = lambda r: "  ".join(f"{k}={v:.2f}" for k, v in r.items())
runs = ["r0_baseline", "r3_aug_mtl_attn", "x3_aug_mtl_attn_seed1", "p0_imnet_full_e30_s0", "p1_kc_full_e30_s0", "p2_kc_full_e30_s1", "p3_kc_full_e30_s2"]
P = {r: oof(r) for r in runs}
for tta in (0, 1):
    print(f"== single runs, tta{tta} ==")
    for r in runs:
        p = oof(r, tta)
        if p is not None: print(f"{r:24s} {fmt(m(p))}  acc95CI {ci(p)}")
kc = [P[r] for r in ["p1_kc_full_e30_s0", "p2_kc_full_e30_s1", "p3_kc_full_e30_s2"] if P[r] is not None]
if kc:
    print("\n== KC seeds mean ± sd (TTA) ==")
    ms = [m(p) for p in kc]; print("  ".join(f"{k}={np.mean([x[k] for x in ms]):.2f}±{np.std([x[k] for x in ms]):.2f}" for k in ms[0]))
    ens = np.mean(kc, 0); print("\n== KC ensemble of", len(kc), "seeds (TTA) ==\n", fmt(m(ens)), " acc95CI", ci(ens))
    print("per-fold acc:", [round(100*(((ens > 0.5) == y)[d.fold.values == f]).mean(), 2) for f in range(1, 6)])
    print("\n== paired McNemar (TTA) ==")
    print("r0 baseline -> KC ensemble:", mcn(P["r0_baseline"], ens))
    base_ens = (P["r3_aug_mtl_attn"] + P["x3_aug_mtl_attn_seed1"]) / 2
    print("previous best (r3+x3 ens) -> KC ensemble:", mcn(base_ens, ens))
    if P["p0_imnet_full_e30_s0"] is not None: print("p0 ImageNet init -> p1 KC init (same seed):", mcn(P["p0_imnet_full_e30_s0"], P["p1_kc_full_e30_s0"]))
    thr = np.quantile(ens[y == 0], 0.9524); print(f"\nsensitivity at paper specificity 95.24%: {100*(ens[y == 1] > thr).mean():.2f}")
    print("\n== per-lesion detection rate, KC ensemble ==")
    for lab in ["N", "E", "O", "AU", "U3-10", "U>10", "S"]:
        k = (d.label == lab).values; print(f"{lab:6s} n={k.sum():4d}  {100*((ens[k] > 0.5) == (lab != 'N')).mean():.2f}")
    err = np.where((ens > 0.5) != y)[0]; print("\nerrors:", len(err), "by true label:", d.label.values[err].tolist().count("N"), "normals called lesion;", dict(pd.Series(d.label.values[err]).value_counts()))
