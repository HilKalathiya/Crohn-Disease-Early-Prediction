"""Stage 1: domain-adaptive intermediate pre-training of ResNet-34 on Kvasir-Capsule (independent dataset, no CrohnIPI images).

ImageNet ResNet-34 -> supervised 14-class Kvasir-Capsule classification (capsule-aware augmentation) -> saves the trunk
weights to weights/resnet34_kvasircapsule.pth, which train.py can load with --init kc.
Kvasir-Capsule: Smedsrud et al., Sci Data 2021 (Olympus EC-S10 capsule, Norway). CrohnIPI: PillCam SB3, France -> no overlap.

Usage: python pretrain_kc.py [--epochs 8] [--cap 2500]
"""
import os, sys, glob, json, time, math, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
ROOT = os.path.dirname(os.path.abspath(__file__))
KC = os.path.join(ROOT, "..", "temorary solution", "Kvasir-Capsule", "labelled_images")
p = argparse.ArgumentParser(); p.add_argument("--epochs", type=int, default=8); p.add_argument("--cap", type=int, default=2500)
p.add_argument("--res", type=int, default=224); a = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); np.random.seed(0)
print("device", DEV, flush=True)

classes = sorted(d for d in os.listdir(KC) if os.path.isdir(os.path.join(KC, d)))
files, labels = [], []
rng = np.random.default_rng(0)
for ci, c in enumerate(classes):
    fs = sorted(glob.glob(os.path.join(KC, c, "**", "*.jpg"), recursive=True))
    if len(fs) > a.cap:  # cap the huge 'normal' / 'ileocecal valve' / 'reduced view' classes; sample across videos at random
        fs = list(rng.choice(fs, a.cap, replace=False))
    files += fs; labels += [ci] * len(fs)
labels = np.array(labels); print("classes", dict(zip(classes, np.bincount(labels).tolist())), "total", len(files), flush=True)

cache = os.path.join(ROOT, "cache", f"kc_{a.res}_cap{a.cap}.npy"); os.makedirs(os.path.dirname(cache), exist_ok=True)
if not os.path.exists(cache):
    X = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8, shape=(len(files), a.res, a.res, 3))
    for i, f in enumerate(files):
        X[i] = np.asarray(Image.open(f).convert("RGB").resize((a.res, a.res), Image.BICUBIC))
        if i % 2000 == 0: print("cache", i, flush=True)
    X.flush(); del X
X = np.load(cache, mmap_mode="r")

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
def augment(x):
    n = x.shape[0]; R = lambda *s: torch.rand(*s, device=x.device)
    ang = R(n) * 2 * math.pi; sc = 1 / (0.85 + 0.3 * R(n)); flip = torch.where(R(n) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos * flip, -sin, (R(n) - 0.5) * 0.15], 1), torch.stack([sin * flip, cos, (R(n) - 0.5) * 0.15], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="zeros", align_corners=False)
    b = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3; c = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3; s = 1 + (R(n, 1, 1, 1) - 0.5) * 0.3
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * c + m * b; g = x.mean(1, keepdim=True); x = (x - g) * s + g
    return (x * (1 + (R(n, 3, 1, 1) - 0.5) * 0.1)).clamp(0, 1)

model = timm.create_model("resnet34", pretrained=False, num_classes=len(classes))
wp = os.path.join(ROOT, "weights", "resnet34-43635321.pth")
sd = torch.load(wp, map_location="cpu", weights_only=True); model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=False)
model = model.to(DEV, memory_format=torch.channels_last)
cnt = np.bincount(labels); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=DEV); w = w / w.mean()
BS, LR = 48, 3e-4
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
spe = math.ceil(len(files) / BS); steps = a.epochs * spe
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / spe) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
log = []
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(len(files)); t0 = time.time(); tl = 0; corr = 0
    for i in range(0, len(perm), BS):
        idx = np.sort(perm[i:i + BS])
        x = torch.from_numpy(X[idx]).to(DEV).permute(0, 3, 1, 2).float().div(255)
        x = ((augment(x) - MEAN) / STD).contiguous(memory_format=torch.channels_last); yy = torch.from_numpy(labels[idx]).to(DEV)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            out = model(x); loss = F.cross_entropy(out.float(), yy, weight=w, label_smoothing=0.1)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tl += loss.item() * len(idx); corr += (out.argmax(1) == yy).sum().item()
    log.append(dict(epoch=ep + 1, loss=round(tl / len(files), 4), train_acc=round(corr / len(files), 4), sec=round(time.time() - t0)))
    print("kc", log[-1], flush=True)
sd = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("fc.")}
torch.save(sd, os.path.join(ROOT, "weights", "resnet34_kvasircapsule.pth"))
json.dump(dict(classes=classes, counts=np.bincount(labels).tolist(), log=log, args=vars(a)), open(os.path.join(ROOT, "weights", "resnet34_kvasircapsule.json"), "w"), indent=1)
print("saved weights/resnet34_kvasircapsule.pth", flush=True)
