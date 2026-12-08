import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import sys, torch
from torch import nn
TP_DIR = os.environ.get('TRANSPATH_DIR', os.path.join(HERE, 'transpath'))
sys.path.insert(0, TP_DIR)
from modules.encoder import Encoder
from modules.decoder import Decoder
from modules.attention import SpatialTransformer
from modules.pos_emb import PosEmbeds

class TransPathNet(nn.Module):
    """Same architecture as TransPath's Autoencoder (without Lightning)."""
    def __init__(self, in_channels=2, out_channels=1, hidden=64, attn_blocks=4, heads=4,
                 downsample=3, res=(64, 64)):
        super().__init__()
        self.encoder = Encoder(in_channels, hidden, downsample, 0.15)
        r = (res[0] // 2 ** downsample, res[1] // 2 ** downsample)
        self.pos = PosEmbeds(hidden, r)
        self.transformer = SpatialTransformer(hidden, heads, hidden // heads, attn_blocks, 0.15)
        self.decoder_pos = PosEmbeds(hidden, r)
        self.decoder = Decoder(hidden, out_channels, downsample, 0.15)
    def forward(self, x):
        x = self.encoder(x); x = self.pos(x); x = self.transformer(x)
        x = self.decoder_pos(x); return self.decoder(x)

def load(mode):
    m = TransPathNet()
    sd = torch.load(f'{TP_DIR}/weights/{"cf" if mode=="cf" else "focal"}.pth', map_location='cpu')
    m.load_state_dict(sd); m.eval(); return m

def make_input(maps, starts, goals, mode):
    """maps: obstacles=1. cf model: [map, goal]; focal model: [map, start+goal]."""
    M = torch.as_tensor(maps, dtype=torch.float32)[:, None]
    G = torch.as_tensor(goals, dtype=torch.float32)[:, None]
    S = torch.as_tensor(starts, dtype=torch.float32)[:, None]
    return torch.cat([M, G if mode == 'cf' else S + G], 1)

@torch.no_grad()
def predict(model, maps, starts, goals, mode):
    return ((model(make_input(maps, starts, goals, mode)) + 1) / 2)[:, 0].numpy()
