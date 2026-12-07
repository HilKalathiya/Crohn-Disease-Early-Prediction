"""Figure: attention-pooling maps of the r3 model (fold 1) on held-out fold-1 images. Inference only."""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "temorary solution", "DataCrohnIPI")
NAMES = {"N": "Normal", "E": "Erythema", "O": "Oedema", "AU": "Aphthoid ulcer", "U3-10": "Ulcer 3-10 mm", "U>10": "Ulcer >10 mm", "S": "Stenosis"}

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = timm.create_model("resnet34", pretrained=False, num_classes=0, global_pool="")
        self.att = nn.Sequential(nn.Conv2d(512, 128, 1), nn.ReLU(inplace=True), nn.Conv2d(128, 1, 1))
        self.drop = nn.Dropout(0.2); self.head_b = nn.Linear(1024, 2); self.head_7 = nn.Linear(1024, 7)
    def forward(self, x):
        f = self.trunk(x); a = torch.softmax(self.att(f).flatten(1), 1).view(f.shape[0], 1, *f.shape[2:])
        g = torch.cat([f.mean((2, 3)), (f * a).sum((2, 3))], 1)
        p = 0.5 * (F.softmax(self.head_b(g), 1)[:, 1] + 1 - F.softmax(self.head_7(g), 1)[:, 0])
        return p, a

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = Net(); net.load_state_dict(torch.load(os.path.join(ROOT, "runs", "r3_aug_mtl_attn", "fold1.pt"), map_location="cpu")); net.eval().to(dev)
d = pd.read_csv(os.path.join(DATA, "CrohnIPI_description.csv")); d.columns = ["frame", "label", "fold"]
te = d[d.fold == 1].reset_index(drop=True)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
imgs = np.stack([np.asarray(Image.open(os.path.join(DATA, "imgs", f)).convert("RGB").resize((224, 224), Image.BICUBIC)) for f in te.frame])
P, A = [], []
with torch.no_grad():
    for i in range(0, len(imgs), 64):
        x = ((torch.from_numpy(imgs[i:i+64]).permute(0, 3, 1, 2).float() / 255 - mean) / std).to(dev)
        p, a = net(x); P.append(p.cpu()); A.append(a.cpu())
P = torch.cat(P).numpy(); A = torch.cat(A)
A = F.interpolate(A, size=(224, 224), mode="bilinear", align_corners=False)[:, 0].numpy()
y = (te.label != "N").values; pred = P > 0.5
rng = np.random.default_rng(0); pick = []
for lab in ["E", "O", "AU", "U3-10", "U>10", "S"]:  # one correctly detected example per lesion type (most confident)
    idx = np.where((te.label == lab).values & pred)[0]
    if len(idx): pick.append(idx[np.argmax(P[idx])])
fn = np.where(y & ~pred)[0]; fp = np.where(~y & pred)[0]
pick += list(fn[:1]) + list(fp[:1])
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig, ax = plt.subplots(2, len(pick), figsize=(2.3 * len(pick), 4.8))
for j, i in enumerate(pick):
    kind = "missed" if (y[i] and not pred[i]) else ("false alarm" if (not y[i] and pred[i]) else "detected")
    ax[0, j].imshow(imgs[i]); ax[0, j].set_title(f"{NAMES[te.label[i]]}\n{kind}, p={P[i]:.2f}", fontsize=8)
    ax[1, j].imshow(imgs[i]); ax[1, j].imshow(A[i] / A[i].max(), cmap="jet", alpha=0.45)
    for k in (0, 1): ax[k, j].axis("off")
plt.tight_layout(); out = os.path.join(ROOT, "figures", "attention_maps.png"); plt.savefig(out, dpi=200)
print("saved", out, "images:", [te.frame[i] for i in pick])
