import torch
from torch import nn
class Block(nn.Module):
    def __init__(s, i, o):
        super().__init__()
        s.b = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                            nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
    def forward(s, x): return s.b(x)
class UNet(nn.Module):
    """CNN-only baseline (no attention). 64x64 -> 8x8 bottleneck, like TransPath's encoder depth."""
    def __init__(s, cin=2, ch=(32, 64, 96, 128)):
        super().__init__()
        s.e = nn.ModuleList(); p = cin
        for c in ch: s.e.append(Block(p, c)); p = c
        s.mid = Block(ch[-1], ch[-1])
        s.up = nn.ModuleList(); s.d = nn.ModuleList()
        for c in reversed(ch):
            s.up.append(nn.Upsample(scale_factor=2)); s.d.append(Block(p + c, c)); p = c
        s.out = nn.Conv2d(p, 1, 1)
    def forward(s, x):
        skips = []
        for b in s.e: x = b(x); skips.append(x); x = nn.functional.max_pool2d(x, 2)
        x = s.mid(x)
        for u, b in zip(s.up, s.d): x = b(torch.cat([u(x), skips.pop()], 1))
        return torch.tanh(s.out(x))
