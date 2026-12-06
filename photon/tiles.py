"""Time-frequency tiles: windowed Fourier transforms on two grids with the same physical tile
size (short windows: fine in time; long windows: fine in frequency), and their inverse.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (NB, dev)
from photon.physics_fwm import (N_F)
from photon.physics_sfg import (N_S, S_SCALE)

# =====================================================================================
# 3. Tiles on two grids with the same physical tile size
# =====================================================================================
class Grid:
    def __init__(self, n, nfft, hop, nfft0):
        self.n, self.nfft, self.hop = n, nfft, hop
        self.nband, self.nframe = nfft // NB, n // hop + 1
        self.nt = self.nband * self.nframe
        i = torch.arange(self.nt, device=dev)
        self.GB, self.GM = (i // self.nframe).float(), (i % self.nframe).float()
        self.win = torch.hann_window(nfft, device=dev)
        self.win64 = torch.hann_window(nfft, device=dev, dtype=torch.float64)
        self.norm = math.sqrt(nfft / nfft0)
        self.lpad = nfft + hop * (self.nframe - 1)
        w2 = (self.win ** 2)[None, :, None].expand(1, nfft, self.nframe).contiguous()
        self.ENV = F.fold(w2, (1, self.lpad), (1, nfft), stride=(1, hop)).view(self.lpad).clamp_min(1e-11)

    def tiles(self, E, cdt=torch.complex64):
        win = self.win64 if cdt == torch.complex128 else self.win
        X = torch.stft(E.to(cdt), self.nfft, self.hop, window=win, center=True, pad_mode='constant',
                       return_complex=True, onesided=False)
        X = torch.fft.fftshift(X, dim=1).contiguous()
        n = X.shape[0]
        return X.view(n, self.nband, NB, self.nframe).permute(0, 1, 3, 2).reshape(n, self.nt, NB)

    def band_freq(self, b):
        return 2 * math.pi * (b * NB + (NB - 1) / 2 - self.nfft / 2) / self.nfft

class GridSet:
    def __init__(self, n, nffts, hops):
        self.n = n
        self.g0, self.g1 = Grid(n, nffts[0], hops[0], nffts[0]), Grid(n, nffts[1], hops[1], nffts[0])
        self.nt_all = self.g0.nt + self.g1.nt
        self.idx_all = torch.arange(self.nt_all, device=dev)
        self.hop_t = torch.tensor([float(h) for h in hops], device=dev)
        self.nfft_t = torch.tensor([float(x) for x in nffts], device=dev)
        self.hop0, self.nfft0 = hops[0], nffts[0]
        self.bw0 = NB * 2 * math.pi / nffts[0]
        self.om_off = ((NB - 1) / 2 - nffts[0] / 2) / NB
        self.wg = (2 * math.pi * torch.fft.fftfreq(n)).to(dev).float()

GS = {'fwmP': GridSet(N_F, (64, 256), (32, 128)),
      'sfg8264': GridSet(N_S, (64 * S_SCALE, 256 * S_SCALE), (32 * S_SCALE, 128 * S_SCALE))}
for k, gs in GS.items():
    print(f'   grid {k}: {gs.n} points, tiles {gs.g0.nband} x {gs.g0.nframe} (+ {gs.g1.nband} x {gs.g1.nframe})')

def grid_to_field(G, gs):
    g0 = gs.g0
    n = G.shape[0]
    X = G.reshape(n, g0.nband, g0.nframe, NB).permute(0, 1, 3, 2).reshape(n, g0.nfft, g0.nframe)
    seg = torch.fft.ifft(torch.fft.ifftshift(X, dim=1), dim=1) * g0.win[None, :, None]
    seg = torch.view_as_real(seg).permute(0, 3, 1, 2).reshape(n, 2 * g0.nfft, g0.nframe)
    y = F.fold(seg, (1, g0.lpad), (1, g0.nfft), stride=(1, g0.hop)).view(n, 2, g0.lpad)
    y = (y / g0.ENV)[:, :, g0.nfft // 2: g0.nfft // 2 + gs.n]
    return torch.complex(y[:, 0].contiguous(), y[:, 1].contiguous())

def centroid(E, gs):
    S = torch.fft.fft(E).abs().pow(2).float()
    return (S * gs.wg).sum(-1) / S.sum(-1).clamp_min(1e-30)
