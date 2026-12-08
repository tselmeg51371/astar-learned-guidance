"""Predictions for own-trained models + inference timing. usage: pred_own.py <arch> """
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, time, numpy as np, torch
from unet import UNet; import tpmodel
torch.set_num_threads(2)
arch = sys.argv[1]; d = np.load('data/test_all.npz'); out = {}
for target in ['cf', 'f']:
    m = UNet() if arch == 'unet' else tpmodel.TransPathNet()
    m.load_state_dict(torch.load(f'data/{arch}_{target}.pt', map_location='cpu')); m.eval()
    out[target] = np.concatenate([tpmodel.predict(m, d['maps'][b:b+64], d['starts'][b:b+64], d['goals'][b:b+64], target)
                                  for b in range(0, len(d['maps']), 64)])
np.savez_compressed(f'data/pred_{arch}.npz', **out)
