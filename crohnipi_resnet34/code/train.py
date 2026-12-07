"""CrohnIPI binary lesion detection with ResNet-34 (same backbone as de Maissin et al. 2021, Suppl. Table 3).

Protocol: official CrohnIPI 5-fold split (column 'Fold'), all 3484 consensus-labelled images,
binary task pathological (any lesion) vs non-pathological. Fixed recipe, final-epoch weights,
no model/epoch selection on the test fold. Out-of-fold probabilities are saved for paired tests.

Usage: python train.py <run_name> [--aug capsule|flip] [--mtl 0|1] [--attn 0|1] [--res 224|320]
                                  [--epochs 15] [--folds 1,2,3,4,5] [--seed 0]
"""
import os, sys, json, time, math, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CROHNIPI_DIR", os.path.join(ROOT, "..", "temorary solution", "DataCrohnIPI"))
if not os.path.exists(DATA): DATA = os.path.join(ROOT, "data", "DataCrohnIPI")
CLASSES = ["N", "E", "O", "AU", "U3-10", "U>10", "S"]

p = argparse.ArgumentParser()
p.add_argument("name"); p.add_argument("--aug", default="flip"); p.add_argument("--mtl", type=int, default=0)
p.add_argument("--attn", type=int, default=0); p.add_argument("--res", type=int, default=224)
p.add_argument("--epochs", type=int, default=15); p.add_argument("--folds", default="1,2,3,4,5")
p.add_argument("--seed", type=int, default=0); p.add_argument("--ls", type=float, default=0.0)
p.add_argument("--limit", type=int, default=0)  # smoke test only
p.add_argument("--amp", default="auto", help="auto|bf16|fp16|off")
p.add_argument("--init", default="imagenet", help="imagenet | kc (Kvasir-Capsule intermediate pre-training, see pretrain_kc.py)")
p.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights evaluated at test time (0 = off)")
a = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))
if DEV == "cuda": torch.backends.cudnn.benchmark = True
if a.amp == "auto":  # GPU: fp16; CPU: bf16 only if the CPU has native bf16 (AMX/AVX512-BF16), else fp32
    a.amp = "fp16" if DEV == "cuda" else ("bf16" if torch.backends.mkldnn.is_available() and getattr(torch.backends.cpu, "get_cpu_capability", lambda: "")() in ("AVX512", "AMX") else "off")
AMP_DT = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.amp)
def autocast(): return torch.autocast(DEV, dtype=AMP_DT, enabled=AMP_DT is not None)
scaler = torch.amp.GradScaler(enabled=(a.amp == "fp16" and DEV == "cuda"))
print("device", DEV, "amp", a.amp, "threads", torch.get_num_threads(), "data", DATA, flush=True)
OUT = os.path.join(ROOT, "runs", a.name); os.makedirs(OUT, exist_ok=True)
json.dump(vars(a), open(os.path.join(OUT, "config.json"), "w"), indent=1)

d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
y7 = d.label.map(CLASSES.index).values; yb = (y7 > 0).astype(int); folds = d.fold.values

def load(res):
    c = os.path.join(ROOT, "cache", f"imgs_{res}.npy"); os.makedirs(os.path.dirname(c), exist_ok=True)
    if not os.path.exists(c):
        np.save(c, np.stack([np.asarray(Image.open(os.path.join(DATA, "imgs", f)).convert("RGB").resize((res, res), Image.BICUBIC)) for f in d.frame]))
    return np.load(c)
X = load(a.res)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


class Net(nn.Module):
    """ResNet-34 trunk (unchanged) + optional spatial-attention pooling + optional lesion-type head."""
    def __init__(self, attn, mtl, init="imagenet"):
        super().__init__()
        self.trunk = timm.create_model("resnet34", pretrained=False, num_classes=0, global_pool="")
        wp = os.path.join(ROOT, "weights", "resnet34-43635321.pth")
        if not os.path.exists(wp):  # ImageNet ResNet-34 (torchvision-original weights, timm GitHub release)
            os.makedirs(os.path.dirname(wp), exist_ok=True)
            torch.hub.download_url_to_file("https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/resnet34-43635321.pth", wp)
        if init == "kc": wp = os.path.join(ROOT, "weights", "resnet34_kvasircapsule.pth")
        sd = torch.load(wp, map_location="cpu", weights_only=True)
        miss, _ = self.trunk.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=False)
        assert not miss, miss
        self.attn, self.mtl = attn, mtl
        dim = 512
        if attn:  # attention map over the 7x7 (10x10) grid: lesions are small and off-centre, GAP dilutes them
            self.att = nn.Sequential(nn.Conv2d(512, 128, 1), nn.ReLU(inplace=True), nn.Conv2d(128, 1, 1))
            dim = 1024  # concat [GAP, attention-pooled]
        self.drop = nn.Dropout(0.2)
        self.head_b = nn.Linear(dim, 2)
        if mtl: self.head_7 = nn.Linear(dim, 7)

    def forward(self, x, return_map=False):
        f = self.trunk(x)                       # B,512,h,w
        g = f.mean((2, 3))
        amap = None
        if self.attn:
            logit = self.att(f)                 # B,1,h,w
            amap = torch.softmax(logit.flatten(1), 1).view_as(logit)
            g = torch.cat([g, (f * amap).sum((2, 3))], 1)
        g = self.drop(g)
        out = (self.head_b(g), self.head_7(g) if self.mtl else None)
        return (out, amap, f) if return_map else out


def augment(x, kind):
    n = x.shape[0]; R = lambda *s: torch.rand(*s, device=x.device)
    if kind == "flip":  # baseline: flips only
        x = torch.where(R(n, 1, 1, 1) < 0.5, x.flip(3), x)
        return torch.where(R(n, 1, 1, 1) < 0.5, x.flip(2), x)
    # capsule-aware: circular FOV -> full rotation invariance; scale/translate (lesion position/size); photometric
    ang = R(n) * 2 * math.pi; sc = 1 / (0.85 + 0.3 * R(n)); flip = torch.where(R(n) < 0.5, -1.0, 1.0).to(x.device)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    tx, ty = (R(n) - 0.5) * 0.15, (R(n) - 0.5) * 0.15
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    b = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3; c = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3; s = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3
    hue = 1 + (R(n, 3, 1, 1) - 0.5) * 0.1  # mild per-channel gain (capsule white balance varies)
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * c + m * b; gr = x.mean(1, keepdim=True); x = (x - gr) * s + gr
    x = x * hue
    return x.clamp(0, 1)


def batch(idx):
    return torch.from_numpy(X[idx]).to(DEV).permute(0, 3, 1, 2).float().div(255)


def prob_path(out):
    pb = F.softmax(out[0].float(), 1)[:, 1]
    if out[1] is not None:  # pre-registered fusion: mean of binary head and 1 - P(normal) from lesion head
        pb = 0.5 * (pb + 1 - F.softmax(out[1].float(), 1)[:, 0])
    return pb


def predict(model, idx, tta):
    model.eval(); P = []
    with torch.no_grad(), autocast():
        for i in range(0, len(idx), 64):
            x = ((batch(idx[i:i + 64]) - MEAN) / STD).contiguous(memory_format=torch.channels_last)
            views = [x]
            if tta:  # 8 dihedral views (rotation/flip invariance of the circular capsule image)
                views = [v for k in range(4) for v in (x.rot90(k, (2, 3)), x.rot90(k, (2, 3)).flip(3))]
            P.append(torch.stack([prob_path(model(v)) for v in views]).mean(0).cpu().numpy())
    return np.concatenate(P)


BS, LR, WD = 32, 3e-4, 1e-4
summary = {}
for fold in [int(f) for f in a.folds.split(",")]:
    torch.manual_seed(a.seed + fold); np.random.seed(a.seed + fold)
    tr = np.where(folds != fold)[0]; te = np.where(folds == fold)[0]
    if a.limit: tr, te = tr[:a.limit], te[:a.limit]
    model = Net(a.attn, a.mtl, a.init).to(DEV, memory_format=torch.channels_last)
    ema = None
    if a.ema:
        import copy; ema = copy.deepcopy(model).eval()
        for q in ema.parameters(): q.requires_grad_(False)
    head_params = [p_ for n_, p_ in model.named_parameters() if not n_.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": model.trunk.parameters(), "lr": LR}, {"params": head_params, "lr": LR * 10}], weight_decay=WD)
    spe = math.ceil(len(tr) / BS); steps = a.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / spe) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    log = []
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(tr); t0 = time.time(); tl = 0
        for i in range(0, len(perm), BS):
            idx = np.sort(perm[i:i + BS])
            if len(idx) < 2: continue
            x = ((augment(batch(idx), a.aug) - MEAN) / STD).contiguous(memory_format=torch.channels_last)
            with autocast():
                ob, o7 = model(x)
                loss = F.cross_entropy(ob.float(), torch.from_numpy(yb[idx]).to(DEV), label_smoothing=a.ls)
                if a.mtl: loss = loss + 0.5 * F.cross_entropy(o7.float(), torch.from_numpy(y7[idx]).to(DEV), label_smoothing=a.ls)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for qe, q in zip(ema.parameters(), model.parameters()): qe.mul_(a.ema).add_(q.detach(), alpha=1 - a.ema)
                    for be, b_ in zip(ema.buffers(), model.buffers()): be.copy_(b_)
            tl += loss.item() * len(idx)
        log.append(dict(epoch=ep + 1, loss=round(tl / len(tr), 4), sec=round(time.time() - t0)))
        print(a.name, "fold", fold, log[-1], flush=True)
    if ema is not None: model = ema  # evaluate the EMA weights (decided a priori, not chosen on the test fold)
    torch.save(model.state_dict(), os.path.join(OUT, f"fold{fold}.pt"))
    r = {}
    for tta in (0, 1):
        pr = predict(model, te, tta); np.save(os.path.join(OUT, f"oof_fold{fold}_tta{tta}.npy"), pr)
        acc = ((pr > 0.5) == yb[te]).mean(); r[f"acc_tta{tta}"] = round(float(acc), 4)
    np.save(os.path.join(OUT, f"idx_fold{fold}.npy"), te)
    summary[fold] = dict(log=log, **r); print(a.name, "fold", fold, "TEST", r, flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
