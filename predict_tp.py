import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, time, numpy as np, torch, xml.etree.ElementTree as ET
import tpmodel
from gridlib import ground_truth
torch.set_num_threads(2)
def pg(e): return np.array([[float(i) for i in r.text.split()] for r in e])
# add repo OOD maps (9) to test set as type 4
d = dict(np.load('data/test.npz'))
M, S, G, H, CF, F = [], [], [], [], [], []
for idx in range(9):
    r = ET.parse(f'{tpmodel.TP_DIR}/maps/heatmap_{idx}_f.xml').getroot()
    grid = pg(r[0][6]).astype(np.uint8); sx, sy, gx, gy = [int(r[0][i].text) for i in range(4)]
    s = np.zeros((64, 64), np.uint8); s[sy, sx] = 1; g = np.zeros((64, 64), np.uint8); g[gy, gx] = 1
    hs, cf, foc, c = ground_truth(grid.astype(bool), (sy, sx), (gy, gx))
    M.append(grid); S.append(s); G.append(g); H.append(hs); CF.append(cf); F.append(foc)
# focal is already (C*/(g*+h*))**8 from gridlib.ground_truth
for k, v in zip(['maps', 'starts', 'goals', 'hstar', 'cf', 'focal'], [M, S, G, H, CF, F]):
    d[k] = np.concatenate([d[k], np.array(v).astype(d[k].dtype)])
d['types'] = np.concatenate([d['types'], np.full(9, 4)])
np.savez_compressed('data/test_all.npz', **d)
out = {}
for mode in ['cf', 'f']:
    m = tpmodel.load(mode)
    out[mode] = tpmodel.predict(m, d['maps'], d['starts'], d['goals'], mode)
    # timing: batch=1 on CPU
    ts = []
    for i in range(30):
        t0 = time.perf_counter(); tpmodel.predict(m, d['maps'][i:i+1], d['starts'][i:i+1], d['goals'][i:i+1], mode); ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter(); tpmodel.predict(m, d['maps'][:64], d['starts'][:64], d['goals'][:64], mode); tb = (time.perf_counter() - t0) / 64
    print(mode, 'batch1 ms median', np.median(ts[5:]) * 1000, 'batched ms/inst', tb * 1000)
    out[mode + '_t1'] = np.median(ts[5:]) * 1000; out[mode + '_tb'] = tb * 1000
np.savez_compressed('data/pred_transpath.npz', cf=out['cf'], f=out['f'], t1=np.array([out['cf_t1'], out['f_t1']]), tb=np.array([out['cf_tb'], out['f_tb']]))
