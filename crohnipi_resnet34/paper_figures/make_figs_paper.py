"""Figures of the IEEE conference paper (revision 2), drawn at their final printed size for the two-column IEEEtran layout
(single column 3.5 in, double column 7.16 in), so no text is below 8 pt on paper. Saved as PDF (LaTeX), SVG (Word) and PNG.
Style: flat rounded boxes, one stroke width (0.7 pt), straight orthogonal connectors, a muted palette (slate blue for the
unchanged backbone/data, teal for the components added in this work, greys for neutral elements), Times New Roman 8 pt.
All numbers come from the same saved out-of-fold predictions as report v5 (paper_resnet34/runs); nothing is retrained.
Photographs are the original CrohnIPI frames; attention overlays are cropped from the v5 attention figure (figs_v5/fig_attention.png),
which was produced by inference only with the saved fold models (heatmaps_v3.py)."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import roc_curve, roc_auc_score
from PIL import Image
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "figures"); os.makedirs(OUT, exist_ok=True)
# Inputs (set these environment variables; nothing is downloaded):
#   PAPER_RUNS_DIR  folder with train.py's runs/ (out-of-fold predictions), i.e. the folder where train.py ran
#   CROHNIPI_DIR    CrohnIPI folder with CrohnIPI_description.csv and imgs/
#   REPORT_FIGS_DIR folder that holds figs_v5/fig_samples.png and figs_v5/fig_attention.png (sample and attention panels,
#                   made by heatmaps.py from CrohnIPI frames; not redistributed here)
R = os.environ.get("PAPER_RUNS_DIR", os.path.join(HERE, "..", "code"))
DATA = os.environ.get("CROHNIPI_DIR", os.path.join(HERE, "..", "data", "DataCrohnIPI"))
REP = os.environ.get("REPORT_FIGS_DIR", os.path.join(HERE, "..", "report_figs"))
FS = 8
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#4d4d4d", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "svg.fonttype": "path", "pdf.fonttype": 42,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})
# palette: slate (backbone / data), teal (added in this work), warm accent (outputs), greys
SLATE, SLATE_L = "#3e5c80", "#e3eaf3"
TEAL, TEAL_L = "#2a7f7a", "#dcefed"
WARM, WARM_L = "#b5651d", "#f6e7d8"
INK, MID, LINE, PALE = "#1a1a1a", "#333333", "#555555", "#f3f3f3"   # revision 3: darker greys for print contrast
LW = 0.7
FT = 7.5         # diagram text at the v2 size (r3: owner asked not to enlarge fonts; contrast improved via darker greys instead)
d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
y = (d.label != "N").values.astype(int)
ORDER = ["N", "E", "O", "AU", "U3-10", "U>10", "S"]


def oof(run, tta=1):
    p = np.full(len(y), np.nan)
    for f in range(1, 6):
        p[np.load(f"{R}/runs/{run}/idx_fold{f}.npy")] = np.load(f"{R}/runs/{run}/oof_fold{f}_tta{tta}.npy")
    return p


def save(fig, name, tight=False):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight" if tight else None, pad_inches=0.02, dpi=600 if ext == "png" else None)
    plt.close(fig)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.set_aspect("auto"); ax.set_autoscale_on(False)
    return fig, ax


def photo(ax, im, x, y, w, h, ec=None):
    ax.imshow(np.asarray(im), extent=(x, x + w, y, y + h), aspect="auto", zorder=2, interpolation="lanczos")
    if ec: ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=LW, zorder=3))


def rbox(ax, x, y, w, h, fc="white", ec=LINE, r=0.04, lw=LW, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def txt(ax, x, y, s, size=FS, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", INK)
    ax.text(x, y, s, fontsize=size, zorder=5, **kw)


def path(ax, pts, c=LINE, lw=LW, head=True):
    """Orthogonal connector through the given points; arrow head at the last point."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if head:
        ax.plot(xs[:-1] + [xs[-1]], ys[:-1] + [ys[-1]], color=c, lw=lw, solid_capstyle="butt", zorder=3)
        ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=c, lw=lw,
                    shrinkA=0, shrinkB=0), zorder=4)
    else:
        ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="butt", zorder=3)



SAMP = Image.open(os.path.join(REP, "figs_v5", "fig_samples.png")).convert("RGB")       # row 1 of the v5 sample figure (native 320 px)
tiles = [SAMP.crop((j * 330, 66, j * 330 + 320, 386)) for j in range(7)]

# ===================================================================================== Fig. 1: pipeline (double column)
W, H = 7.16, 1.00
fig, ax = canvas(W, H)
st = [("Data", SLATE, ["CrohnIPI, 7 classes", "3,484 frames, 320 px", "1,360 lesion frames"]),
      ("Pre-processing", SLATE, ["Bicubic to 224 px", "ImageNet normalis.", "Cached on the GPU"]),
      ("Fold split", TEAL, ["Official folds 1–5", "Train on 4, test on 1", "Same for all runs"]),
      ("Training", TEAL, ["Capsule-aware augm.", "AdamW, cosine LR", "Two-task loss, fp16"]),
      ("Inference", TEAL, ["Final-epoch weights", "8-view rotational TTA", "Fused probability"]),
      ("Evaluation", WARM, ["3,484 pooled scores", "Acc, Se, Sp, AUROC", "CIs, McNemar tests"])]
gap = 0.14; x0 = 0.03; bw = (W - 2 * x0 - 5 * gap) / 6; yb, bh = 0.25, 0.70
rbox(ax, x0 + 2 * (bw + gap) - 0.06, 0.02, 3 * bw + 2 * gap + 0.12, 0.96, fc=PALE, ec="none", r=0.05, z=0)
txt(ax, x0 + 3.5 * bw + 3 * gap, 0.12, "repeated for each of the five test folds (one model per fold)", style="italic", color=MID, size=FT)
txt(ax, x0 + bw + gap / 2, 0.12, "done once", style="italic", color=MID, size=FT)
txt(ax, x0 + 5.5 * bw + 5 * gap, 0.12, "on all 3,484 frames", style="italic", color=MID, size=FT)
for i, (t, c, lines) in enumerate(st):
    x = x0 + i * (bw + gap)
    rbox(ax, x, yb, bw, bh, fc="white", ec=c)
    ax.add_patch(plt.Circle((x + 0.12, yb + bh - 0.125), 0.068, fc=c, ec="none", zorder=4))
    txt(ax, x + 0.12, yb + bh - 0.128, str(i + 1), color="white", fontweight="bold", size=7)
    txt(ax, x + 0.22, yb + bh - 0.125, t, ha="left", fontweight="bold", color=c)
    for k, s_ in enumerate(lines): txt(ax, x + bw / 2, yb + bh - 0.30 - k * 0.13, s_, size=FT)
    if i < 5: path(ax, [(x + bw, yb + bh / 2), (x + bw + gap, yb + bh / 2)], c=MID)
save(fig, "fig1_pipeline")

# ===================================================================================== Fig. 2 (dataset): one frame per class + summary (single column; a full-width version pushed the paper to 9 pages)
NAMES = ["Normal (N)", "Erythema (E)", "Oedema (O)", "Aphthoid (AU)", "Ulcer 3–10 mm", "Ulcer > 10 mm", "Stenosis (S)"]
COUNTS = [2124, 125, 149, 251, 408, 297, 130]
W, ts, x0f = 3.5, 0.72, 0.08                    # revision 3: 8-pt labels with clear space above and below every photo
gx = (W - 2 * x0f - 4 * ts) / 3
name_h, gap_n, gap_c, cnt_h, gap_r = 0.15, 0.07, 0.08, 0.13, 0.10
rowh = name_h + gap_n + ts + gap_c + cnt_h + gap_r
H = 2 * rowh - gap_r + 0.02
fig, ax = canvas(W, H)
for k in range(8):
    col, row = k % 4, k // 4
    x = x0f + col * (ts + gx); top = H - 0.01 - row * rowh
    yb_ = top - name_h - gap_n - ts
    if k < 7:
        c = SLATE if k == 0 else WARM
        txt(ax, x + ts / 2, top - name_h / 2, NAMES[k], color=c, fontweight="bold")
        photo(ax, tiles[k], x, yb_, ts, ts, ec=c)
        txt(ax, x + ts / 2, yb_ - gap_c - cnt_h / 2, f"{COUNTS[k]:,} frames", color=INK)
    else:
        rbox(ax, x - 0.03, yb_ - gap_c - cnt_h, ts + 0.06, top - (yb_ - gap_c - cnt_h), fc=PALE, ec=LINE, r=0.04)
        lines_ = ["CrohnIPI", "3,484 frames", "PillCam SB3", "320×320 px", "5 official folds", "3 IBD experts", "κ = 0.79"]
        y0 = top - 0.12
        for j_, s_ in enumerate(lines_):
            txt(ax, x + ts / 2, y0 - j_ * 0.152, s_, color=SLATE if j_ == 0 else INK, fontweight="bold" if j_ == 0 else "normal")
save(fig, "fig2_dataset")

# ===================================================================================== Fig. 3: architecture (double column, research style)
# Feature maps drawn as cuboids (front-face height ~ spatial size, thickness ~ log2 channels), as in CNN papers;
# equation numbers are read from the paper source (common.EQ), so the labels cannot go stale.
import common as _C
EQN = _C.EQ
from matplotlib.patches import Polygon

def cuboid(ax, x, y, t, s, fc, ec, k=(0.22, 0.15)):
    dx, dy = k[0] * s, k[1] * s
    ax.add_patch(Polygon([(x, y + s), (x + dx, y + s + dy), (x + t + dx, y + s + dy), (x + t, y + s)], closed=True, fc=fc[1], ec=ec, lw=LW, zorder=3))
    ax.add_patch(Polygon([(x + t, y), (x + t + dx, y + dy), (x + t + dx, y + s + dy), (x + t, y + s)], closed=True, fc=fc[2], ec=ec, lw=LW, zorder=3))
    ax.add_patch(Rectangle((x, y), t, s, fc=fc[0], ec=ec, lw=LW, zorder=4))
    return t + dx                                   # total drawn width

def vec(ax, x, yc, h, fc, ec, w=0.09):
    ax.add_patch(Rectangle((x, yc - h / 2), w, h, fc=fc, ec=ec, lw=LW, zorder=4))

def arrow(ax, a, b): path(ax, [a, b], c=INK)

SL3 = ("#c9d6e6", "#e4ebf4", "#9fb4cf")            # front / top / side faces (slate = pre-trained)
TE3 = ("#bfe0dc", "#def0ee", "#8fc6bf")            # teal = added in this work
W, H = 7.16, 2.66
fig, ax = canvas(W, H)
rbox(ax, 0.00, 0.30, 3.70, 2.34, fc=SLATE_L, ec="none", r=0.05, z=0)
rbox(ax, 3.76, 0.30, 2.52, 2.34, fc=TEAL_L, ec="none", r=0.05, z=0)
rbox(ax, 6.34, 0.30, 0.82, 2.34, fc=WARM_L, ec="none", r=0.05, z=0)
txt(ax, 1.85, 2.50, "ResNet-34 trunk (ImageNet weights, unchanged)", fontweight="bold", color=SLATE)
txt(ax, 5.02, 2.50, "Added in this paper (75,018 param.)", fontweight="bold", color=TEAL)
txt(ax, 6.75, 2.50, "Inference", fontweight="bold", color=WARM)
cy = 1.42
photo(ax, tiles[5], 0.08, cy - 0.30, 0.60, 0.60, ec=SLATE)
txt(ax, 0.38, cy + 0.44, "Input", fontweight="bold", color=SLATE)
txt(ax, 0.38, cy - 0.44, "3×224×224")
stages = [("Stem", 64, "64×56×56", "9.5 k", 0.80), ("Layer 1", 64, "64×56×56", "0.22 M", 0.80), ("Layer 2", 128, "128×28×28", "1.12 M", 0.58),
          ("Layer 3", 256, "256×14×14", "6.82 M", 0.42), ("Layer 4", 512, "512×7×7", "13.11 M", 0.30)]
prev = 0.68
for k, (nm, ch, sz, pr, s) in enumerate(stages):
    t = 0.04 * np.log2(ch / 32) + 0.03
    xc = 1.02 + 0.605 * k
    wtot = t + 0.22 * s; x = xc - wtot / 2
    arrow(ax, (prev + 0.03, cy), (x - 0.03, cy))
    cuboid(ax, x, cy - s / 2, t, s, SL3, SLATE)
    if k == 4: txt(ax, x + t / 2, cy, "F", style="italic", fontweight="bold", color=SLATE)
    txt(ax, xc, cy + 0.62, nm, fontweight="bold", color=SLATE)
    txt(ax, xc, cy - 0.53, sz); txt(ax, xc, cy - 0.67, pr, color=MID)
    prev = x + wtot
txt(ax, 1.85, 0.45, "Output size (C×H×W) and parameters per stage; residual blocks, Eq. (%d)" % EQN["eq:block"], color=MID)
xF = prev
# ---- two pooling branches from F
yT, yB = 2.00, 0.88
path(ax, [(xF + 0.03, cy), (3.88, cy)], c=INK, head=False)
path(ax, [(3.88, cy), (3.88, yT), (3.96, yT)], c=INK)
path(ax, [(3.88, cy), (3.88, yB), (3.96, yB)], c=INK)
rbox(ax, 3.96, yT - 0.17, 0.86, 0.34, fc="white", ec=SLATE)
txt(ax, 4.39, yT + 0.06, "Global avg. pool", size=FT); txt(ax, 4.39, yT - 0.08, "Eq. (%d)" % EQN["eq:gap"], size=FT)
arrow(ax, (4.82, yT), (4.92, yT)); vec(ax, 4.92, yT, 0.28, SL3[0], SLATE); txt(ax, 5.20, yT + 0.08, "512", size=FT)
rbox(ax, 3.96, yB - 0.24, 0.86, 0.48, fc="white", ec=TEAL)
txt(ax, 4.39, yB + 0.13, "Attention scorer", fontweight="bold", color=TEAL)
txt(ax, 4.39, yB - 0.01, "two 1×1 convs"); txt(ax, 4.39, yB - 0.15, "softmax, Eq. (%d)" % EQN["eq:attn"])
gx0, cs = 4.93, 0.042
hm = np.exp(-(((np.arange(7)[:, None] - 2.4) ** 2 + (np.arange(7)[None, :] - 4.2) ** 2) / 2.4))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#ffffff", TEAL])
for i in range(7):
    for j in range(7):
        ax.add_patch(Rectangle((gx0 + j * cs, yB - 3.5 * cs + (6 - i) * cs), cs, cs, fc=cmap(0.05 + 0.95 * hm[i, j]), ec="white", lw=0.3, zorder=3))
arrow(ax, (4.82, yB), (gx0 - 0.01, yB))
txt(ax, gx0 + 3.5 * cs, yB - 0.27, "a$_{ij}$")
arrow(ax, (gx0 + 7 * cs + 0.01, yB), (5.30, yB))
rbox(ax, 5.30, yB - 0.13, 0.32, 0.26, fc="white", ec=TEAL); txt(ax, 5.46, yB, "Σ", fontweight="bold")
txt(ax, 5.46, yB - 0.27, "512")
# concatenation g (1,024) with dropout
gxv = 5.74
path(ax, [(5.02, yT), (gxv + 0.05, yT), (gxv + 0.05, cy + 0.31)], c=INK)
path(ax, [(5.62, yB), (gxv + 0.05, yB), (gxv + 0.05, cy - 0.31)], c=INK)
vec(ax, gxv, cy, 0.62, TE3[0], TEAL, w=0.10)
txt(ax, 5.50, cy + 0.16, "g", style="italic", fontweight="bold", color=TEAL); txt(ax, 5.50, cy + 0.02, "1,024")
txt(ax, 5.50, cy - 0.12, "dropout"); txt(ax, 5.50, cy - 0.26, "0.2")
hx, hw = 5.95, 0.30
for yy, lab, nm in [(cy + 0.30, "→ 2", "binary"), (cy - 0.30, "→ 7", "type")]:
    rbox(ax, hx, yy - 0.19, hw, 0.38, fc="white", ec=TEAL)
    txt(ax, hx + hw / 2, yy + 0.07, "FC", fontweight="bold", color=TEAL); txt(ax, hx + hw / 2, yy - 0.08, lab)
    txt(ax, hx + hw / 2, yy + (0.29 if yy > cy else -0.29), nm, color=TEAL)
path(ax, [(gxv + 0.10, cy), (5.89, cy), (5.89, cy + 0.30), (hx, cy + 0.30)], c=INK)
path(ax, [(5.89, cy), (5.89, cy - 0.30), (hx, cy - 0.30)], c=INK)
txt(ax, 5.02, 0.45, "Loss L$_{bin}$ + 0.5 L$_7$, Eq. (%d)" % EQN["eq:loss"], color=MID)
# inference column: fusion -> TTA -> threshold -> label
ix, iw = 6.40, 0.70
boxes = [("Fusion", "Eq. (%d)" % EQN["eq:fuse"], 2.02), ("TTA, 8 views", "Eq. (%d)" % EQN["eq:tta"], 1.52), ("P > 0.5 ?", None, 1.06), ("Output", "lesion / normal", 0.62)]
for k_, (a_, b_, yy) in enumerate(boxes):
    hh = 0.36 if b_ else 0.24
    rbox(ax, ix, yy - hh / 2, iw, hh, fc="white" if k_ < 3 else WARM_L, ec=WARM)
    if b_: txt(ax, ix + iw / 2, yy + 0.07, a_, fontweight="bold", color=WARM); txt(ax, ix + iw / 2, yy - 0.08, b_)
    else: txt(ax, ix + iw / 2, yy, a_, fontweight="bold", color=WARM if k_ == 2 else INK)
    if k_: arrow(ax, (ix + iw / 2, boxes[k_ - 1][2] - (0.18 if boxes[k_ - 1][1] else 0.12)), (ix + iw / 2, yy + hh / 2))
path(ax, [(hx + hw, cy + 0.30), (6.33, cy + 0.30), (6.33, 2.02), (ix, 2.02)], c=INK)
path(ax, [(hx + hw, cy - 0.30), (6.33, cy - 0.30), (6.33, cy + 0.30)], c=INK, head=False)
for k_, (c3, ec, lab) in enumerate([(SL3, SLATE, "pre-trained, unchanged"), (TE3, TEAL, "added and trained in this paper"), ((WARM_L,), WARM, "inference only (no parameters)")]):
    lx = 0.10 + k_ * 2.35
    ax.add_patch(Rectangle((lx, 0.07), 0.16, 0.13, fc=c3[0], ec=ec, lw=LW, zorder=4)); txt(ax, lx + 0.22, 0.135, lab, ha="left")
save(fig, "fig3_architecture")

# ===================================================================================== Fig. 4: results, three panels (double column)
ENS = np.mean([oof(r) for r in ["p1_kc_full_e30_s0", "p2_kc_full_e30_s1", "p3_kc_full_e30_s2"]], 0)
C1, C2, C3, C0 = "#9db7d5", SLATE, TEAL, "#b0b0b0"
fig = plt.figure(figsize=(7.16, 2.20))
axa = fig.add_axes([0.055, 0.25, 0.25, 0.64]); axb = fig.add_axes([0.385, 0.19, 0.25, 0.70]); axc = fig.add_axes([0.715, 0.25, 0.28, 0.64])
cfg = [("r0_baseline", "1\nbase"), ("r1_aug", "2\n+augm."), ("r2_aug_mtl", "3\n+head"), ("r3_aug_mtl_attn", "4\n+attn."), ("r4_full_320", "5\n320 px")]
a0 = [100 * ((oof(r, 0) > 0.5) == y).mean() for r, _ in cfg]; a1 = [100 * ((oof(r, 1) > 0.5) == y).mean() for r, _ in cfg]
x = np.arange(5)
axa.bar(x - 0.19, a0, 0.36, color=C1, label="Single view"); axa.bar(x + 0.19, a1, 0.36, color=C2, label="8-view TTA")
axa.axhline(94.58, ls="--", color=MID, lw=0.7, label="ResNet-34 of de Maissin et al.")
axa.set_xticks(x); axa.set_xticklabels([n for _, n in cfg]); axa.set_ylim(94, 98.2); axa.set_yticks([94, 95, 96, 97]); axa.set_ylabel("Accuracy (%)")
axa.grid(axis="x", visible=False)
axa.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.4, borderaxespad=0.1, labelspacing=0.15, fontsize=7.5)
axa.set_title("(a) Progressive experiments", loc="left", fontweight="bold", pad=3)
print("progressive", [round(v, 2) for v in a0], [round(v, 2) for v in a1])
for p, lab, c in [(oof("r0_baseline", 0), "Base", C0), (oof("r0_baseline"), "Base+TTA", C1),
                  (oof("r3_aug_mtl_attn"), "Full+TTA", C2), (ENS, "Ens.+TTA", C3)]:
    fp, tp, _ = roc_curve(y, p); a = 100 * roc_auc_score(y, p); axb.plot(fp, tp, color=c, lw=1.0, label=f"{lab} ({a:.1f})"); print("auroc", lab, round(a, 2))
axb.plot(1 - 0.9524, 0.8816, marker="*", color=WARM, ms=7, ls="none", label="RAN", zorder=6)
axb.set_xlim(0, 0.2); axb.set_ylim(0.8, 1.0); axb.set_xticks([0, 0.05, 0.1, 0.15, 0.2]); axb.set_xticklabels(["0", ".05", ".10", ".15", ".20"])
axb.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0]); axb.set_yticklabels([".80", ".85", ".90", ".95", "1.0"])
axb.set_xlabel("1 − specificity", labelpad=1); axb.set_ylabel("Sensitivity", labelpad=1)
axb.legend(frameon=True, framealpha=1, edgecolor="#dddddd", loc="lower right", borderaxespad=0.2, handlelength=0.9, handletextpad=0.4, labelspacing=0.1, borderpad=0.25, fontsize=7.5)
axb.set_title("(b) ROC (zoomed), AUROC % in brackets", loc="left", fontweight="bold", pad=3)
xs = np.arange(7)
for i, (p, lab, c) in enumerate([(oof("r0_baseline", 0), "Base", C1), (oof("r3_aug_mtl_attn"), "Full+TTA", C2), (ENS, "Ens.+TTA", C3)]):
    v = [100 * ((p[(d.label == k).values] > 0.5) == (k != "N")).mean() for k in ORDER]; print("lesion", lab, [round(t, 2) for t in v])
    axc.bar(xs + (i - 1) * 0.27, v, 0.27, color=c, label=lab)
axc.set_xticks(xs); axc.set_xticklabels(["N", "E", "O", "AU", "U\n3–10", "U\n>10", "S"], fontsize=7.5); axc.set_ylim(80, 106)
axc.set_yticks([80, 85, 90, 95, 100]); axc.set_ylabel("Correctly classified (%)"); axc.grid(axis="x", visible=False)
axc.legend(frameon=False, ncol=3, loc="upper left", handlelength=0.8, handletextpad=0.3, columnspacing=0.5, borderaxespad=0.1, fontsize=7.5)
axc.set_title("(c) Per class (abbr. as in Table I)", loc="left", fontweight="bold", pad=3)
save(fig, "fig4_results")

# ===================================================================================== Fig. 5: input -> attention -> output (full width)
ATT = Image.open(os.path.join(REP, "figs_v5", "fig_attention.png")).convert("RGB")
def pair(n):                                    # tile n of the 4 x 4 v5 attention figure: (input frame, overlay), 320 px each
    cx, cy = (n % 4) * 688, (n // 4) * 462
    return ATT.crop((cx, cy + 128, cx + 320, cy + 448)), ATT.crop((cx + 326, cy + 128, cx + 646, cy + 448))
CASES = [(0, "Erythema", "lesion, P = 1.00", "correct"), (2, "Oedema", "lesion, P = 1.00", "correct"), (8, "Ulcer > 10 mm", "lesion, P = 1.00", "correct"),
         (10, "Stenosis", "lesion, P = 1.00", "correct"), (12, "Aphthoid ulc.", "normal, P = 0.00", "missed lesion"), (14, "Normal", "lesion, P = 1.00", "false alarm")]
W, H = 7.16, 2.88                              # full width: one column per case, input above its attention map
lab_w, gx = 0.16, 0.07
s = (W - lab_w - 5 * gx) / 6
fig, ax = canvas(W, H)
y_in = H - 0.27 - s; y_at = y_in - 0.04 - s
txt(ax, lab_w / 2 - 0.02, y_in + s / 2, "Input frame", color=MID, size=7.5, rotation=90)
txt(ax, lab_w / 2 - 0.02, y_at + s / 2, "Attention $a_{ij}$", color=MID, size=7.5, rotation=90)
for k, (n, gt, pred, verdict) in enumerate(CASES):
    x = lab_w + k * (s + gx)
    im, ov = pair(n)
    txt(ax, x + s / 2, H - 0.12, f"Truth: {gt}", fontweight="bold", size=8)
    c = TEAL if verdict == "correct" else "#b23a3a"
    photo(ax, im, x, y_in, s, s); photo(ax, ov, x, y_at, s, s)
    txt(ax, x + s / 2, y_at - 0.11, f"Output: {pred}", color=c, fontweight="bold", size=7.5)
    txt(ax, x + s / 2, y_at - 0.25, verdict, color=c, size=7.5)
save(fig, "fig5_io")
print("done")
