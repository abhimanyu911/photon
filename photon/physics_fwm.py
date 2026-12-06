"""Four-wave mixing in a gas-filled capillary: the split-step reference solver, the input
pulses and the spectral metrics of the chi(3) benchmark (parameter ranges of FusionNet, Table I).
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (dev)

# =====================================================================================
# 1. FWM-paper physics (identical to the chi(3) and chi(N) runs)
# =====================================================================================
N_F, DT_F, NZ_F = 2048, 2.0, 200
M_SPEC = 256
WIN_NM = {'pump': (510.0, 520.0), 'signal': (1000.0, 1060.0), 'idler': (330.0, 360.0)}
LAM_P, LAM_S, DLAM_P, DLAM_S, TAU = 515.0, 1030.0, 2.0, 12.0, 220.0
U11, NU_CLAD, A_EFF_FACTOR = 2.405, 1.45, 1.5
P_REF_T, P_REF_A = 293.0, 60e-6
C_NM, C_M = 299.792458, 2.99792458e-7
W_P, W_S = 2 * math.pi * C_NM / LAM_P, 2 * math.pi * C_NM / LAM_S
W_I = 2 * W_P - W_S
WG_F = (2 * math.pi * torch.fft.fftfreq(N_F, d=DT_F)).to(dev).double()
T_GRID_F = ((torch.arange(N_F, dtype=torch.float64) - N_F / 2) * DT_F).to(dev)
GASES = ('Ar', 'Kr', 'Xe')
SELL = {'Ar': (20332.29e-8, 206.12e-6, 34458.31e-8, 8.066e-3),
        'Kr': (26102.88e-8, 2.01e-6, 56946.82e-8, 10.043e-3),
        'Xe': (103701.61e-8, 12.75e-3, 31228.61e-8, 0.561e-3)}
N2_1BAR = {'Ar': 1.0e-23, 'Kr': 2.2e-23, 'Xe': 5.8e-23}
SELL_T = torch.tensor([SELL[g] for g in GASES], dtype=torch.float64, device=dev)
N2_T = torch.tensor([N2_1BAR[g] for g in GASES], dtype=torch.float64, device=dev)

def beta_of(w, gas, rho, a):
    lam2 = (2 * math.pi * C_NM / w / 1000) ** 2
    t = SELL_T[gas]
    S = t[:, 0:1] * lam2 / (lam2 - t[:, 1:2]) + t[:, 2:3] * lam2 / (lam2 - t[:, 3:4])
    return w * torch.sqrt(1 + rho * S) / C_M - U11 ** 2 * C_M / (2 * w * a ** 2)

def fibre_coeffs(gas, T, a, L, p_bar):
    rho = p_bar * 273.15 / T
    hw = 0.005
    st = hw * torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float64, device=dev)[None]
    out = {}
    for f, w0 in (('p', W_P), ('s', W_S), ('i', W_I)):
        b = beta_of(w0 + st, gas, rho, a)
        out['b0' + f] = b[:, 2:3]
        out['b1' + f] = (b[:, 3:4] - b[:, 1:2]) / (2 * hw)
        out['b2' + f] = (b[:, 3:4] - 2 * b[:, 2:3] + b[:, 1:2]) / hw ** 2
        out['b3' + f] = (b[:, 4:5] - 2 * b[:, 3:4] + 2 * b[:, 1:2] - b[:, 0:1]) / (2 * hw ** 3)
        lam_m = 2 * math.pi * C_NM / w0 * 1e-9
        out['a' + f] = (U11 / (2 * math.pi)) ** 2 * lam_m ** 2 / (2 * a ** 3) * (NU_CLAD ** 2 + 1) / math.sqrt(NU_CLAD ** 2 - 1)
        out['g' + f] = N2_T[gas][:, None] * rho * (w0 * 1e15) / (2.99792458e8 * A_EFF_FACTOR * a ** 2)
    for f in ('p', 's', 'i'):
        out['d' + f] = out['b1' + f] - out['b1p']
    out['dbeta'] = out['b0s'] + out['b0i'] - 2 * out['b0p']
    out['L'] = L
    return out

def to_generic(c):
    m = {'p': 0, 's': 1, 'i': 2}
    out = {'dk': c['dbeta'], 'L': c['L']}
    for f, k in m.items():
        out[f'd{k}'], out[f'b2_{k}'], out[f'b3_{k}'] = c['d' + f], c['b2' + f], c['b3' + f]
        out[f'al{k}'], out[f'k{k}'] = c['a' + f], c['g' + f]
    return out

def pm_pressures():
    out = []
    for k in range(3):
        gas = torch.tensor([k], device=dev)
        T, a, L = [torch.full((1, 1), v, dtype=torch.float64, device=dev) for v in (P_REF_T, P_REF_A, 1.0)]
        db0 = fibre_coeffs(gas, T, a, L, 0.0)['dbeta'].item()
        db1 = fibre_coeffs(gas, T, a, L, 1.0)['dbeta'].item()
        p = -db0 / (db1 - db0)
        p = p - fibre_coeffs(gas, T, a, L, p)['dbeta'].item() / (db1 - db0)
        out.append(min(max(p, 0.05), 5.0))
    return out

PRESS = torch.tensor(pm_pressures(), dtype=torch.float64, device=dev)
print('gas pressures (bar):', {g: round(float(p), 4) for g, p in zip(GASES, PRESS)})

@torch.no_grad()
def propagate_fwm(A0, A1, cf):
    W = WG_F[None]
    c = {k: v.double() for k, v in cf.items()}
    A0, A1 = A0.to(torch.complex128), A1.to(torch.complex128)
    A2 = torch.zeros_like(A0)
    h = c['L'] / NZ_F
    lin = lambda f: torch.exp((1j * (-c[f'd{f}'] * W + c[f'b2_{f}'] / 2 * W ** 2 - c[f'b3_{f}'] / 6 * W ** 3)
                               - c[f'al{f}'] / 2) * (h / 2))
    L0, L1, L2 = lin(0), lin(1), lin(2)
    k0, k1, k2, dk = c['k0'], c['k1'], c['k2'], c['dk']
    fl = lambda A, L_: torch.fft.ifft(torch.fft.fft(A) * L_)
    def rhs(A0, A1, A2, z):
        P0, P1, P2 = A0.abs() ** 2, A1.abs() ** 2, A2.abs() ** 2
        e = torch.exp(1j * dk * z)
        return (1j * k0 * ((P0 + 2 * (P1 + P2)) * A0 + 2 * A1 * A2 * A0.conj() * e),
                1j * k1 * ((P1 + 2 * (P0 + P2)) * A1 + A0 * A0 * A2.conj() * e.conj()),
                1j * k2 * ((P2 + 2 * (P0 + P1)) * A2 + A0 * A0 * A1.conj() * e.conj()))
    z = torch.zeros_like(h)
    for _ in range(NZ_F):
        A0, A1, A2 = fl(A0, L0), fl(A1, L1), fl(A2, L2)
        q1 = rhs(A0, A1, A2, z)
        q2 = rhs(A0 + h / 2 * q1[0], A1 + h / 2 * q1[1], A2 + h / 2 * q1[2], z + h / 2)
        q3 = rhs(A0 + h / 2 * q2[0], A1 + h / 2 * q2[1], A2 + h / 2 * q2[2], z + h / 2)
        q4 = rhs(A0 + h * q3[0], A1 + h * q3[1], A2 + h * q3[2], z + h)
        A0 = A0 + h / 6 * (q1[0] + 2 * q2[0] + 2 * q3[0] + q4[0])
        A1 = A1 + h / 6 * (q1[1] + 2 * q2[1] + 2 * q3[1] + q4[1])
        A2 = A2 + h / 6 * (q1[2] + 2 * q2[2] + 2 * q3[2] + q4[2])
        A0, A1, A2 = fl(A0, L0), fl(A1, L1), fl(A2, L2)
        z = z + h
    return A0, A1, A2

def chirp_param(dlam, lam):
    x = (C_NM * dlam / lam ** 2) * TAU / (2 * math.log(2) / math.pi)
    return math.sqrt(max(x * x - 1, 0.0))

C_P, C_S = chirp_param(DLAM_P, LAM_P), chirp_param(DLAM_S, LAM_S)

def input_pulses(Ep_uJ, Es_uJ, php, phs):
    env = lambda C: torch.exp(-2 * math.log(2) * (1 + 1j * C) * T_GRID_F[None] ** 2 / TAU ** 2)
    P0 = lambda E: E * 1e-6 / (1.0645 * TAU * 1e-15)
    return (torch.sqrt(P0(Ep_uJ)) * env(C_P) * torch.exp(1j * php),
            torch.sqrt(P0(Es_uJ)) * env(C_S) * torch.exp(1j * phs))

F_SORTED = torch.fft.fftshift(torch.fft.fftfreq(N_F, d=DT_F)).to(dev).double()
DF_F = 1.0 / (N_F * DT_F)
NU0 = {'pump': W_P / (2 * math.pi), 'signal': W_S / (2 * math.pi), 'idler': W_I / (2 * math.pi)}
WIN_OFF = {f: C_NM / torch.linspace(lo, hi, M_SPEC, dtype=torch.float64, device=dev) - NU0[f] for f, (lo, hi) in WIN_NM.items()}
WIN_IDX = {f: ((o - F_SORTED[0]) / DF_F).float() for f, o in WIN_OFF.items()}

def spectrum_on(E, key):
    S = torch.fft.fftshift(torch.fft.fft(E.to(torch.complex64)), dim=-1).abs().pow(2)
    x = WIN_IDX[key]
    i0 = x.floor().long().clamp(0, N_F - 2)
    w = (x - i0.float())[None]
    return S[:, i0] * (1 - w) + S[:, i0 + 1] * w

def spec_fwm(Ep, Es, Ei):
    return torch.stack([spectrum_on(Ep, 'pump'), spectrum_on(Es, 'signal'), spectrum_on(Ei, 'idler')], 1)

def mae_pct(P, T):
    return (P - T).abs().mean(-1) / T.amax(-1).clamp_min(1e-30) * 100

def field_nmse(Ep, Et):
    return (Ep - Et).abs().pow(2).sum(1) / Et.abs().pow(2).sum(1).clamp_min(1e-30)

def phys_vector_fwm(cf, Pref):
    L = cf['L'][:, 0]
    col = lambda k: cf[k][:, 0]
    Dd = [torch.asinh(col(f'd{f}') * L / 50) for f in range(3)]
    B2 = [torch.asinh(col(f'b2_{f}') * L / 100) for f in range(3)]
    B3 = [torch.asinh(col(f'b3_{f}') * L / 1000) for f in range(3)]
    AL = [col(f'al{f}') * L for f in range(3)]
    return torch.stack(Dd + B2 + B3 + AL + [col('dk') * L / 10, torch.asinh(col('k2') * Pref * L)]
                       + [torch.asinh(col(f'k{f}') * Pref * L) for f in range(3)], -1).float()
