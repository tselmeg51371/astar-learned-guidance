import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, numpy as np, time
from gridlib import *
os.makedirs('data', exist_ok=True)
def build(split, per_type, seed):
    rng = np.random.default_rng(seed)
    M, S, G, H, CF, F, T = [], [], [], [], [], [], []
    for ti, (name, gen) in enumerate(GENERATORS.items()):
        k = 0
        while k < per_type:
            grid = gen(rng)
            task = sample_task(rng, grid)
            if task is None: continue
            s, t = task
            hs, cf, foc, c = ground_truth(grid, s, t)
            sm = np.zeros((N, N), np.uint8); sm[s] = 1
            gm = np.zeros((N, N), np.uint8); gm[t] = 1
            M.append(grid); S.append(sm); G.append(gm); H.append(hs.astype(np.float32))
            CF.append(cf.astype(np.float32)); F.append(foc.astype(np.float32)); T.append(ti)
            k += 1
    np.savez_compressed(f'data/{split}.npz', maps=np.array(M), starts=np.array(S), goals=np.array(G),
                        hstar=np.array(H), cf=np.array(CF), focal=np.array(F), types=np.array(T))
    print(split, len(M))
t=time.time()
build(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])); print(time.time()-t)
