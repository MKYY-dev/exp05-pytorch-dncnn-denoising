"""BSDS500 + BSD68, CPU DnCNN residual regression."""

from pathlib import Path
import torch, random, numpy as np
from torch import nn
from PIL import Image
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

torch.manual_seed(42)
random.seed(42)
torch.set_num_threads(1)


def read(p):
    return np.array(Image.open(p).convert("L"), np.float32) / 255


def thumb(p):
    return np.asarray(Image.open(p).convert("L").resize((32, 32)), float).flatten()


root = Path("BSR/BSDS500/data/images")
val = sorted(Path("BSD68").glob("*.png"))
assert len(val) == 68


def split(parts):
    paths = sorted(f for k in parts for f in (root / k).glob("*.jpg"))
    dist = cdist(list(map(thumb, paths)), list(map(thumb, val))) / 32
    return [p for p, d in zip(paths, dist.min(1)) if d > 10]


tr = split(["train", "val"])
te = split(["test"])
print(len(tr), len(val), len(te))
train = list(map(read, tr))
layers = [nn.Conv2d(1, 32, 3, padding=1), nn.ReLU()]
for _ in range(15):
    layers.extend(
        [nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU()]
    )
model = nn.Sequential(*layers, nn.Conv2d(32, 1, 3, padding=1))
opt = torch.optim.Adam(model.parameters(), lr=0.001)
sigma = 25 / 255


def crop(a):
    y = random.randrange(a.shape[0] - 31)
    x = random.randrange(a.shape[1] - 31)
    return a[y : y + 32, x : x + 32]


@torch.no_grad()
def evaluate(paths, final=False):
    model.eval()
    g = torch.Generator().manual_seed(987 if final else 123)
    scores = []
    if final:
        fig, ax = plt.subplots(2, 3, figsize=(10, 5))
    for i, p in enumerate(paths):
        a = read(p)
        h, w = a.shape
        if not final:
            a = a[h // 2 - 48 : h // 2 + 48, w // 2 - 48 : w // 2 + 48]
        x = torch.tensor(a)[None, None]
        y = x + torch.randn(x.shape, generator=g) * sigma
        out = y - model(y)
        scores.append(
            [-10 * torch.log10(((t - x) ** 2).mean()).item() for t in (y, out)]
        )
        if final and i < 2:
            for j, t in enumerate((y, out, x)):
                ax[i, j].imshow(t[0, 0], vmin=0, vmax=1, cmap="gray")
                ax[i, j].axis("off")
                ax[i, j].set_title(["Noisy", "DnCNN", "Reference"][j])
    if final:
        fig.tight_layout()
        fig.savefig("dn_examples.png", dpi=145)
        np.savetxt("dn_test.csv", scores, delimiter=",", header="noisy,denoised")
    return np.mean(scores, 0)


best = -1
for epoch in range(1, 11):
    model.train()
    losses = []
    if epoch == 8:
        opt.param_groups[0]["lr"] = 0.0002
    for step in range(80):
        x = torch.tensor(np.stack([crop(random.choice(train)) for i in range(12)]))[
            :, None
        ]
        noise = torch.randn_like(x) * sigma
        loss = (model(x + noise) - noise).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    v = evaluate(val)[1]
    print(epoch, round(np.mean(losses), 7), round(v, 4), flush=True)
    if v > best:
        torch.save(model.state_dict(), "dn_best.pth")
        best = v
model.load_state_dict(torch.load("dn_best.pth", weights_only=True))
print("test", evaluate(te, True))
