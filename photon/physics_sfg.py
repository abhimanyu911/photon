"""Dispersion-controlled sum-frequency generation: the 32,768-point, 100-slice split-step
reference solver and the composite error of the chi(2) benchmark (rebuilt exactly from its seeds).
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (dev)

# =====================================================================================
# 2. The 8,264-format DCNS SFG physics (copied exactly from benchmark v3)
# =====================================================================================
S_SCALE = 8
N_S = 1024 * 4 * S_SCALE                 # 32,768 samples per field
DT_S = 1.0 / S_SCALE                     # in v3's time unit
Z_S, NSUB_S = 100, 2
KAPPA = 1.5
BETA_S = (20.0, 40.0, 20.0)              # GVD per crystal (v3 units^2) for A1, A2, A3
FS_PER_UNIT = 2.0                        # convention: one v3 time unit = 2 fs (tiles then match the FWM tiles physically)
GEN_CHUNK_S = 250                        # must stay 250: v3 drew its random numbers chunk by chunk
WP_S = (2 * math.pi * torch.fft.fftfreq(N_S, d=DT_S)).to(dev).double()

def U(n, a, b, g):
    return a + (b - a) * torch.rand(n, generator=g, dtype=torch.float64)

def gen_inputs_v3(n, g, G_rng=(200, 500), amp_rng=(0.3, 1.0)):
    tau, G = U(n, 8, 12, g), U(n, *G_rng, g)
    sod, tod = U(n, -50, 50, g), U(n, -1500, 1500, g)
    hp, hd, hw = U(n, -0.15, 0.15, g), U(n, 0, 0.95, g), U(n, 0.005, 0.03, g)
    shift, amp, r = U(n, -40, 40, g), U(n, *amp_rng, g), U(n, 0.85, 1.15, g)
    ph1, ph3 = U(n, 0, 2 * math.pi, g), U(n, 0, 2 * math.pi, g)
    dk, d1, d3 = U(n, -3, 3, g), U(n, 10, 40, g), -U(n, 10, 40, g)
    tau, G, sod, tod, hp, hd, hw, shift, amp, r, ph1, ph3, dk, d1, d3 = \
        [x.to(dev)[:, None] for x in (tau, G, sod, tod, hp, hd, hw, shift, amp, r, ph1, ph3, dk, d1, d3)]
    t = (torch.arange(N_S, device=dev, dtype=torch.float64)[None] - N_S / 2) * DT_S - shift
    S = torch.fft.fft(torch.exp(-2 * math.log(2) * t ** 2 / tau ** 2).to(torch.complex128))
    W = WP_S[None]
    shaper = (1 - hd * torch.exp(-((W - hp) / hw) ** 2)) * torch.exp(1j * (sod / 2 * W ** 2 + tod / 6 * W ** 3))
    A1 = torch.fft.ifft(S * shaper * torch.exp(1j * G / 2 * W ** 2))
    A3 = torch.fft.ifft(S * shaper * torch.exp(-1j * G / 2 * W ** 2))
    A1 = amp * A1 / A1.abs().amax(1, keepdim=True) * torch.exp(1j * ph1)
    A3 = amp * r * A3 / A3.abs().amax(1, keepdim=True) * torch.exp(1j * ph3)
    return A1, A3, dict(dk=dk, d1=d1, d3=d3, amp=amp)

@torch.no_grad()
def ssfm_v3(A1, A3, p):
    W = WP_S[None]
    A1, A3 = A1.to(torch.complex128), A3.to(torch.complex128)
    A2 = torch.zeros_like(A1)
    d1, d3, dk = p['d1'].double(), p['d3'].double(), p['dk'].double()
    h = 1.0 / (Z_S * NSUB_S)
    lin = lambda delta, beta: torch.exp(1j * (delta * W + beta / 2 * W ** 2) * (h / 2))
    L1, L2, L3 = lin(d1, BETA_S[0]), lin(0.0, BETA_S[1]), lin(d3, BETA_S[2])
    fl = lambda A, L: torch.fft.ifft(torch.fft.fft(A) * L)
    def rhs(A1, A2, A3, z):
        e = torch.exp(1j * dk * z)
        return (1j * KAPPA * A2 * A3.conj() * e, 1j * 2 * KAPPA * A1 * A3 * e.conj(), 1j * KAPPA * A2 * A1.conj() * e)
    z = 0.0
    for _ in range(Z_S * NSUB_S):
        A1, A2, A3 = fl(A1, L1), fl(A2, L2), fl(A3, L3)
        k1 = rhs(A1, A2, A3, z)
        k2 = rhs(A1 + h / 2 * k1[0], A2 + h / 2 * k1[1], A3 + h / 2 * k1[2], z + h / 2)
        k3 = rhs(A1 + h / 2 * k2[0], A2 + h / 2 * k2[1], A3 + h / 2 * k2[2], z + h / 2)
        k4 = rhs(A1 + h * k3[0], A2 + h * k3[1], A3 + h * k3[2], z + h)
        A1 = A1 + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        A2 = A2 + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        A3 = A3 + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        A1, A2, A3 = fl(A1, L1), fl(A2, L2), fl(A3, L3)
        z += h
    return A1, A2, A3

# the paper's composite metric, exactly as in v3 (same smoothing, EMD scaling and assumed clip ranges)
CLIPS = (0.2, 1.0, 0.02)
_r = 8 * S_SCALE
_sig = 2.0 * S_SCALE
_k = torch.exp(-torch.arange(-_r, _r + 1, device=dev).float() ** 2 / (2 * _sig ** 2))
_k = (_k / _k.sum())[None, None]

def composite(Ep, Et):
    Ip = F.conv1d(Ep.abs().pow(2).float()[:, None], _k, padding=_r)[:, 0]
    It = F.conv1d(Et.abs().pow(2).float()[:, None], _k, padding=_r)[:, 0]
    cos_err = 1 - (Ip * It).sum(1) / (Ip.norm(dim=1) * It.norm(dim=1) + 1e-30)
    nmse = ((Ip - It) ** 2).sum(1) / ((It ** 2).sum(1) + 1e-30)
    P = Ip / (Ip.sum(1, keepdim=True) + 1e-30); Q = It / (It.sum(1, keepdim=True) + 1e-30)
    emd = (P.cumsum(1) - Q.cumsum(1)).abs().sum(1) * DT_S / 1024
    s = [(x / c).clamp(0, 1) for x, c in zip((cos_err, nmse, emd), CLIPS)]
    return torch.sqrt(0.4 * s[0] ** 2 + 0.5 * s[1] ** 2 + 0.1 * s[2] ** 2)
