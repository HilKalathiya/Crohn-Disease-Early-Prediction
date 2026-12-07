"""Pool out-of-fold predictions, compute paper metrics, bootstrap CIs and McNemar vs baseline."""
import os, json, glob, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CROHNIPI_DIR", os.path.join(ROOT, "..", "temorary solution", "DataCrohnIPI"))
if not os.path.exists(DATA): DATA = os.path.join(ROOT, "data", "DataCrohnIPI")
d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
yb = (d.label != "N").values.astype(int)

def oof(run, tta):
    p = np.full(len(yb), np.nan)
    for f in range(1, 6):
        fp = os.path.join(ROOT, "runs", run, f"oof_fold{f}_tta{tta}.npy")
        if not os.path.exists(fp): return None
        p[np.load(os.path.join(ROOT, "runs", run, f"idx_fold{f}.npy"))] = np.load(fp)
    return p

def metrics(p, y=yb):
    pr = (p > 0.5).astype(int)
    tp = ((pr == 1) & (y == 1)).sum(); tn = ((pr == 0) & (y == 0)).sum()
    return dict(acc=100 * (pr == y).mean(), sens=100 * tp / (y == 1).sum(), spec=100 * tn / (y == 0).sum(),
                f1=100 * 2 * tp / (2 * tp + (pr != y).sum()), auroc=100 * roc_auc_score(y, p))

def boot_ci(p, key, n=2000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(p), len(p)); v.append(metrics(p[i], yb[i])[key])
    return np.percentile(v, [2.5, 97.5])

def mcnemar(pa, pb):
    ca = (pa > 0.5) == yb; cb = (pb > 0.5) == yb
    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    return b, c, binomtest(b, b + c, 0.5).pvalue if b + c else 1.0

RUNS = [("r0_baseline", "ResNet-34 baseline (flip aug)"), ("r1_aug", "+ capsule-aware augmentation"),
        ("r2_aug_mtl", "+ lesion-type auxiliary head"), ("r3_aug_mtl_attn", "+ spatial-attention pooling"),
        ("r4_full_320", "+ native 320 px resolution")] + [(r, r) for r in sorted(os.listdir(os.path.join(ROOT, "runs"))) if r.startswith("x")]
base = oof("r0_baseline", 0)
rows, out = [], {}
for run, desc in RUNS:
    for tta in (0, 1):
        p = oof(run, tta)
        if p is None: continue
        m = metrics(p); lo, hi = boot_ci(p, "acc")
        b, c, pv = (0, 0, float("nan")) if (run == "r0_baseline" and not tta) else mcnemar(base, p)
        rows.append(dict(run=run, config=desc + (" + 8-view TTA" if tta else ""), **{k: round(v, 2) for k, v in m.items()},
                         acc_ci=f"[{lo:.2f}, {hi:.2f}]", mcnemar_vs_base=f"b={b}, c={c}, p={pv:.2g}"))
        # per-fold accuracy
        f_acc = [round(100 * (((p > 0.5) == yb)[d.fold.values == f]).mean(), 2) for f in range(1, 6)]
        out[f"{run}_tta{tta}"] = dict(rows[-1], per_fold_acc=f_acc, fold_sd=round(float(np.std(f_acc, ddof=1)), 2))
df = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(df.to_string(index=False))
json.dump(out, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
df.to_csv(os.path.join(ROOT, "results_table.csv"), index=False)

# per-lesion detection rate (recall of 'pathological' within each lesion type), best run
best = max(out, key=lambda k: out[k]["acc"]); run, tta = best.rsplit("_tta", 1)
p = oof(run, int(tta)); pb0 = oof("r0_baseline", 0)
print("\nbest:", best)
for lab in ["N", "E", "O", "AU", "U3-10", "U>10", "S"]:
    m = (d.label == lab).values
    tgt = 0 if lab == "N" else 1
    print(f"{lab:6s} n={m.sum():4d}  baseline={100*((pb0[m]>0.5)==tgt).mean():6.2f}  ours={100*((p[m]>0.5)==tgt).mean():6.2f}")
