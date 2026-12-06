"""The SFG and FWM datasets (training, validation, in-distribution and extrapolation tests),
built on import from fixed seeds, and the saved baseline results on the same test sets.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (CHI3_DIR, KIN, NB, PID, V3_DIR, dev)
from photon.physics_fwm import (DT_F, PRESS, fibre_coeffs, field_nmse, input_pulses, phys_vector_fwm,
    propagate_fwm, spec_fwm, to_generic)
from photon.physics_sfg import (BETA_S, FS_PER_UNIT, GEN_CHUNK_S, KAPPA, S_SCALE, U, gen_inputs_v3, ssfm_v3)
from photon.tiles import (GS)

# =====================================================================================
# 5. Datasets
# =====================================================================================
def sub(ds, ix):
    return {k: v[ix] for k, v in ds.items() if torch.is_tensor(v)}

def draw_fwmP(n, g, T_rng=(273.0, 293.0), a_rng=(50e-6, 70e-6), L_rng=(0.8, 1.0), E_rng=(10.0, 100.0)):
    gas = torch.randperm(n, generator=g) % 3
    T, a, L = U(n, *T_rng, g), U(n, *a_rng, g), U(n, *L_rng, g)
    ne = int(round((E_rng[1] - E_rng[0]) / 5)) + 1
    Ep = E_rng[0] + 5.0 * torch.randint(0, ne, (n,), generator=g).double()
    Es = E_rng[0] + 5.0 * torch.randint(0, ne, (n,), generator=g).double()
    phs, php = U(n, 0, 2 * math.pi, g), U(n, 0, 2 * math.pi, g)
    php = (2 * phs) % (2 * math.pi)
    return dict(gas=gas, T=T, a=a, L=L, Ep=Ep, Es=Es, php=php, phs=phs)

@torch.no_grad()
def build_fwm(n, seed, keep_targets=False, **rng):
    gs = GS['fwmP']
    g = torch.Generator().manual_seed(seed)
    prm = draw_fwmP(n, g, **rng)
    parts = []
    for i in range(0, n, 500):
        sl = slice(i, min(i + 500, n))
        q = {k: v[sl].to(dev) for k, v in prm.items()}
        c = lambda k: q[k][:, None]
        cf = to_generic(fibre_coeffs(q['gas'], c('T'), c('a'), c('L'), PRESS[q['gas']][:, None]))
        A0, A1 = input_pulses(c('Ep'), c('Es'), c('php'), c('phs'))
        O0, O1, O2 = propagate_fwm(A0, A1, cf)                          # pump, signal, idler
        B = A0.shape[0]
        Pref = torch.maximum(A0.abs().pow(2).amax(1), A1.abs().pow(2).amax(1))
        phys = phys_vector_fwm(cf, Pref)
        A0, A1, O0, O1, O2 = [x.to(torch.complex64) for x in (A0, A1, O0, O1, O2)]
        d = dict(A1=A0, A3=A1, O1=O0, O2=O2, O3=O1, phys=phys, pid=torch.full((B,), PID['fwmP'], device=dev),
                 sh=(torch.cat([cf['d0'], cf['d1'], cf['d2']], 1) * cf['L']).float() / DT_F,
                 qgen=torch.tensor((2, -1), device=dev).expand(B, 2).clone(), spec=spec_fwm(O0, O1, O2))
        G = gs.g0.tiles(torch.cat([A0, A1], 0)).view(2, B, gs.g0.nt, NB)
        d['s'] = (G.abs().pow(2).sum((-1, -2)).sum(0) / KIN).sqrt()
        if keep_targets:
            d['Og'] = gs.g0.tiles(torch.cat([O0, O2, O1], 0)).view(3, B, gs.g0.nt, NB).transpose(0, 1) / d['s'][:, None, None, None]
        parts.append(d)
    ds = {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]}
    ds['n'] = n
    return ds

@torch.no_grad()
def build_sfg(n, seed, keep_targets=False, **kw):
    gs = GS['sfg8264']
    g = torch.Generator().manual_seed(seed)
    parts = []
    for i in range(0, n, GEN_CHUNK_S):
        m_ = min(GEN_CHUNK_S, n - i)
        A1, A3, p = gen_inputs_v3(m_, g, **kw)
        O1, O2, O3 = ssfm_v3(A1, A3, p)                                  # A1 out, SFG, A3 out
        B = A1.shape[0]
        z = torch.zeros(B, device=dev, dtype=torch.float64)
        d1, d3, dk = p['d1'][:, 0], p['d3'][:, 0], p['dk'][:, 0]
        amp_pk = torch.maximum(A1.abs().amax(1), A3.abs().amax(1))
        disp_fs = [-d1 * FS_PER_UNIT, -d3 * FS_PER_UNIT, z]              # displacement over the crystal (slot 0, slot 1, generated)
        gvd_fs2 = [torch.full_like(z, b * FS_PER_UNIT ** 2) for b in (BETA_S[0], BETA_S[2], BETA_S[1])]
        phys = torch.stack([torch.asinh(x / 50) for x in disp_fs] + [torch.asinh(x / 100) for x in gvd_fs2] + [z] * 3 + [z] * 3
                           + [dk / 10, torch.asinh(2 * KAPPA * amp_pk)] + [z] * 3, -1).float()
        A1, A3, O1, O2, O3 = [x.to(torch.complex64) for x in (A1, A3, O1, O2, O3)]
        d = dict(A1=A1, A3=A3, O1=O1, O2=O2, O3=O3, phys=phys, pid=torch.full((B,), PID['sfg8264'], device=dev),
                 sh=(torch.stack([-d1, -d3, z], 1) * S_SCALE).float(),
                 qgen=torch.tensor((1, 1), device=dev).expand(B, 2).clone())
        G = gs.g0.tiles(torch.cat([A1, A3], 0)).view(2, B, gs.g0.nt, NB)
        d['s'] = (G.abs().pow(2).sum((-1, -2)).sum(0) / KIN).sqrt()
        if keep_targets:
            d['Og'] = gs.g0.tiles(torch.cat([O1, O2, O3], 0)).view(3, B, gs.g0.nt, NB).transpose(0, 1) / d['s'][:, None, None, None]
        parts.append(d)
    ds = {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]}
    ds['n'] = n
    return ds

print('\n================ BUILDING DATA ================')
t0 = time.time()
TR = {'sfg8264': build_sfg(6000, 1, keep_targets=True), 'fwmP': build_fwm(6000, 11, keep_targets=True)}
VA = {'sfg8264': build_sfg(600, 5), 'fwmP': build_fwm(776, 12)}
TESTS = {('sfg8264', 'in-dist'): build_sfg(1000, 2),
         ('sfg8264', 'OOD chirp'): build_sfg(1000, 3, G_rng=(550, 700)),
         ('sfg8264', 'OOD intensity'): build_sfg(1000, 4, amp_rng=(1.05, 1.3)),
         ('fwmP', 'in-dist'): build_fwm(1000, 13),
         ('fwmP', 'OOD energy 105-150 uJ'): build_fwm(500, 14, E_rng=(105.0, 150.0)),
         ('fwmP', 'OOD fibre a 70-80 um, L 1.0-1.2 m'): build_fwm(500, 15, a_rng=(70e-6, 80e-6), L_rng=(1.0, 1.2)),
         ('fwmP', 'OOD temperature 293-333 K'): build_fwm(500, 16, T_rng=(293.0, 333.0))}
DATA_MIN = (time.time() - t0) / 60
print(f'   built in {DATA_MIN:.1f} min | GPU memory in use {torch.cuda.memory_allocated() / 1e9:.1f} GB')

# ----------------------------- saved baselines (same test sets) -----------------------------
V3 = json.load(open(os.path.join(V3_DIR, 'results.json'))) if os.path.exists(os.path.join(V3_DIR, 'results.json')) else None
CHI3 = json.load(open(os.path.join(CHI3_DIR, 'results.json'))) if os.path.exists(os.path.join(CHI3_DIR, 'results.json')) else None
FWM_TEST_V = {'in-dist': 'in-dist', 'OOD energy 105-150 uJ': 'OOD energy 105-150 uJ',
              'OOD fibre a 70-80 um, L 1.0-1.2 m': 'OOD fibre a 70-80 um, L 1.0-1.2 m',
              'OOD temperature 293-333 K': 'OOD temperature 293-333 K'}

print('\n================ DATA IDENTITY CHECK vs benchmark v3 (copy baseline, field NMSE of A1 and A3) ================')
if V3 is not None:
    for tn in ('in-dist', 'OOD chirp', 'OOD intensity'):
        ds = TESTS[('sfg8264', tn)]
        a1 = field_nmse(ds['A1'], ds['O1']).mean().item(); a3 = field_nmse(ds['A3'], ds['O3']).mean().item()
        r1 = V3['nmse_mean'][tn]['copy baseline']['A1']; r3 = V3['nmse_mean'][tn]['copy baseline']['A3']
        ok = abs(a1 - r1) < 1e-3 * abs(r1) + 1e-6 and abs(a3 - r3) < 1e-3 * abs(r3) + 1e-6
        print(f'   {tn:14s} rebuilt A1 {a1:.6f} / v3 {r1:.6f} | A3 {a3:.6f} / v3 {r3:.6f}   ' + ('IDENTICAL' if ok else 'DIFFERENT - check'))
else:
    print('   v3 results.json not found: the LSTM baselines and the identity check are skipped')
