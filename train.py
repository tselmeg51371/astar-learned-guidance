"""usage: train.py <arch unet|tp> <target cf|f> <epochs> <threads>"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, time, json, numpy as np, torch
from unet import UNet; import tpmodel
arch, target, E, th = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(th); torch.manual_seed(0)
d = np.load('data/train.npz')
y = d['cf'] if target == 'cf' else d['focal']
X = tpmodel.make_input(d['maps'], d['starts'], d['goals'], target)
Y = torch.as_tensor(y, dtype=torch.float32)[:, None]
n = len(X); idx = torch.randperm(n); va, tr = idx[:400], idx[400:]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('төхөөрөмж:', dev)
model = (UNet() if arch == 'unet' else tpmodel.TransPathNet()).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=E * ((len(tr) + 31) // 32))
best, log = 1e9, []
for ep in range(E):
    model.train(); t0 = time.time(); perm = tr[torch.randperm(len(tr))]; tl = 0
    for b in range(0, len(perm), 32):
        j = perm[b:b + 32]
        loss = ((model(X[j].to(dev)) + 1) / 2 - Y[j].to(dev)).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(j)
    model.eval()
    with torch.no_grad():
        vl = sum((((model(X[va[b:b+64]].to(dev)) + 1) / 2 - Y[va[b:b+64]].to(dev)).pow(2).sum().item()) for b in range(0, 400, 64)) / (400 * 64 * 64)
    log.append(dict(ep=ep, train=tl / len(tr), val=vl, sec=time.time() - t0)); print(log[-1], flush=True)
    if vl < best: best = vl; torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f'data/{arch}_{target}.pt')
json.dump(log, open(f'data/log_{arch}_{target}.json', 'w'))
