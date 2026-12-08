import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, time, json, numpy as np, torch
from unet import UNet; import tpmodel
torch.set_num_threads(2)
d = np.load('data/test_all.npz'); res = {}
for name, m in [('TransPath', tpmodel.load('cf')), ('U-Net', UNet())]:
    X = tpmodel.make_input(d['maps'][:64], d['starts'][:64], d['goals'][:64], 'cf'); m.eval()
    with torch.no_grad():
        for _ in range(5): m(X[:1])
        t1 = []
        for i in range(50):
            t0 = time.perf_counter(); m(X[i:i+1]); t1.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); m(X); tb = (time.perf_counter() - t0) / 64
    res[name] = dict(params=sum(p.numel() for p in m.parameters()), b1_ms=float(np.median(t1) * 1000), batch_ms=tb * 1000)
print(res); json.dump(res, open('res_timing.json', 'w'))
