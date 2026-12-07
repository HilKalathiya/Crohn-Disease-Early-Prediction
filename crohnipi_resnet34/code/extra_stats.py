"""Paired comparisons that the paper needs (analysis only, no training)."""
import os, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "temorary solution", "DataCrohnIPI")
d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
y = (d.label != "N").values.astype(int)

def oof(run, tta):
    p = np.full(len(y), np.nan)
    for f in range(1, 6):
        p[np.load(os.path.join(ROOT, "runs", run, f"idx_fold{f}.npy"))] = np.load(os.path.join(ROOT, "runs", run, f"oof_fold{f}_tta{tta}.npy"))
    return p

def m(p, yy=y):
    pr = p > 0.5
    return dict(acc=100 * (pr == yy).mean(), sens=100 * pr[yy == 1].mean(), spec=100 * (~pr[yy == 0]).mean(), auc=100 * roc_auc_score(yy, p))

def mcn(a, b):
    ca, cb = (a > 0.5) == y, (b > 0.5) == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return f"A-only correct={n01}, B-only correct={n10}, p={binomtest(n01, n01 + n10).pvalue:.3g}"

def boot_diff(a, b, n=2000):
    rng = np.random.default_rng(0); da, du = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); ma, mb = m(a[i], y[i]), m(b[i], y[i])
        da.append(mb["acc"] - ma["acc"]); du.append(mb["auc"] - ma["auc"])
    return f"dAcc {np.mean(da):+.2f} [{np.percentile(da,2.5):+.2f},{np.percentile(da,97.5):+.2f}]  dAUC {np.mean(du):+.2f} [{np.percentile(du,2.5):+.2f},{np.percentile(du,97.5):+.2f}]"

fmt = lambda r: "  ".join(f"{k}={v:.2f}" for k, v in r.items())
print("== B vs A, both with 8-view TTA (B better if B-only correct > A-only correct) ==")
for a, b in [("r0_baseline", "r3_aug_mtl_attn"), ("x2_baseline_seed1", "x3_aug_mtl_attn_seed1"), ("r0_baseline", "x1_aug_e30"),
             ("r0_baseline", "r4_full_320"), ("x4_baseline_320", "r4_full_320")]:
    print(f"{a} -> {b}: {mcn(oof(a,1), oof(b,1))} | {boot_diff(oof(a,1), oof(b,1))}")
print("\n== Seed means (TTA) ==")
for name, runs in [("baseline 224", ["r0_baseline", "x2_baseline_seed1"]), ("full 224", ["r3_aug_mtl_attn", "x3_aug_mtl_attn_seed1"])]:
    rs = [m(oof(r, 1)) for r in runs]
    print(name, "  ".join(f"{k}={np.mean([r[k] for r in rs]):.2f}±{np.std([r[k] for r in rs]):.2f}" for k in rs[0]))
print("\n== 2-seed ensembles (mean prob, TTA) ==")
eb = (oof("r0_baseline", 1) + oof("x2_baseline_seed1", 1)) / 2
ef = (oof("r3_aug_mtl_attn", 1) + oof("x3_aug_mtl_attn_seed1", 1)) / 2
print("baseline ens:", fmt(m(eb))); print("full ens:    ", fmt(m(ef)))
print("ens baseline -> ens full:", mcn(eb, ef), "|", boot_diff(eb, ef))
print("\n== Sensitivity at the paper's specificity (95.24 %) ==")
for r in ["r0_baseline", "r3_aug_mtl_attn", "r4_full_320"]:
    p = oof(r, 1); thr = np.quantile(p[y == 0], 0.9524)
    print(r, f"thr={thr:.3f} sens={100*(p[y==1] > thr).mean():.2f}")
