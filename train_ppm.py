"""PPM (замын магадлалын зураг) загварыг өөр алдагдлын функцээр сургах.
usage: train_ppm.py <loss: thr|rank|rankhard> <epochs> <threads>
  thr      -- TransPath-ийн аргаар 0.95-аас бага зорилтыг 0 болгож MSE (хурц зорилт)
  rank     -- оновчтой замын нүд бусад нүднээс өндөр оноотой байхыг шаарддаг эрэмбийн алдагдал
  rankhard -- rank-тай ижил, гэхдээ сөрөг нүдний 3/4-ийг замаас 3 нүдээс ойр (хэцүү) нүднээс сонгоно
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import time, json, numpy as np, torch
import torch.nn.functional as F
from unet import UNet; import tpmodel
loss_name, E, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th); torch.manual_seed(0)
d = np.load('data/train.npz')
X = tpmodel.make_input(d['maps'], d['starts'], d['goals'], 'f')
Y = torch.as_tensor(d['focal'], dtype=torch.float32)[:, None]
FREE = torch.as_tensor(d['maps'] == 0)[:, None]
n = len(X); idx = torch.randperm(n); va, tr = idx[:400], idx[400:]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model = UNet().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=E * ((len(tr) + 31) // 32))

def loss_fn(out, y, free):
    p = (out + 1) / 2                                     # [0,1] муж
    if loss_name == 'thr':
        target = torch.where(y >= 0.95, y, torch.zeros_like(y))
        return (p - target).pow(2).mean()
    # rank: зураг бүрээс 128 эерэг (оновчтой замын ойр) ба 128 сөрөг нүд сонгож харьцуулна
    posm = (y >= 0.95) & free
    band = (F.max_pool2d(posm.float(), 7, stride=1, padding=3) > 0) & free & ~posm   # замаас <= 3 нүд
    total = 0.0
    for b in range(out.shape[0]):
        s = out[b, 0].flatten(); yb = y[b, 0].flatten(); fb = free[b, 0].flatten()
        pos = torch.nonzero((yb >= 0.95) & fb).flatten(); neg = torch.nonzero((yb < 0.95) & fb).flatten()
        if len(pos) == 0 or len(neg) == 0:
            continue
        ip = pos[torch.randint(len(pos), (128,))]; ineg = neg[torch.randint(len(neg), (128,))]
        hard = torch.nonzero(band[b, 0].flatten()).flatten()
        if loss_name == 'rankhard' and len(hard) > 0:         # 96 хэцүү + 32 санамсаргүй сөрөг
            ineg = torch.cat([hard[torch.randint(len(hard), (96,))], ineg[:32]])
        total = total + F.softplus(-(s[ip] - s[ineg]) * 4).mean()   # RankNet: log(1 + exp(-(s+ - s-)))
    return total / out.shape[0]

@torch.no_grad()
def val_score():
    """Баталгаажуулалт: эерэг нүд санамсаргүй сөрөг нүднээс өндөр оноотой байх магадлал (AUC)."""
    model.eval(); aucs = []
    for b in range(0, 400, 64):
        j = va[b:b + 64]; out = model(X[j].to(dev)).cpu()
        for k in range(len(j)):
            s = out[k, 0][FREE[j[k], 0]]; yk = Y[j[k], 0][FREE[j[k], 0]]
            pos, neg = s[yk >= 0.95], s[yk < 0.95]
            if len(pos) and len(neg):
                aucs.append((pos[:, None] > neg[None, :]).float().mean().item())
    return float(np.mean(aucs))

best, log = -1, []
for ep in range(E):
    model.train(); t0 = time.time(); perm = tr[torch.randperm(len(tr))]; tl = 0
    for b in range(0, len(perm), 32):
        j = perm[b:b + 32]
        loss = loss_fn(model(X[j].to(dev)), Y[j].to(dev), FREE[j].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(j)
    auc = val_score()
    log.append(dict(ep=ep, train=tl / len(tr), val_auc=auc, sec=time.time() - t0)); print(log[-1], flush=True)
    if auc > best:
        best = auc; torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f'data/unet_f_{loss_name}.pt')
json.dump(log, open(f'data/log_ppm_{loss_name}.json', 'w'))
