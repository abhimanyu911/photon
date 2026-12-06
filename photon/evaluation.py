"""Stage: test errors in and out of distribution, the phase-rule check and tile coverage.
Runs on import.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (CFG, CFG64_BAL, NB, TAGS, dev)
from photon.physics_fwm import (field_nmse, mae_pct, spec_fwm)
from photon.physics_sfg import (composite)
from photon.tiles import (GS)
from photon.representation import (assemble, tokenize)
from photon.datasets import (TESTS, VA, sub)
from photon.model import (ours_fields)
from photon.runs import (MODELS)

# =====================================================================================
# 9. Evaluation
# =====================================================================================
@torch.no_grad()
def evaluate(model, tag, ds, chunk=100):
    gs = GS[tag]
    out = {'metric': [], 'nmse': []}
    for i in range(0, ds['n'], chunk):
        S = sub(ds, torch.arange(i, min(i + chunk, ds['n']), device=dev))
        e0, eg, e1 = ours_fields(model, S, gs)
        if tag == 'sfg8264':                       # composite for A2, A1, A3 (v3 order)
            out['metric'].append(torch.stack([composite(eg, S['O2']), composite(e0, S['O1']), composite(e1, S['O3'])], 1).cpu())
            out['nmse'].append(torch.stack([field_nmse(eg, S['O2']), field_nmse(e0, S['O1']), field_nmse(e1, S['O3'])], 1).cpu())
        else:                                      # spectral MAE for pump, signal, idler
            out['metric'].append(mae_pct(spec_fwm(e0, e1, eg), S['spec']).cpu())
            out['nmse'].append(torch.stack([field_nmse(e0, S['O1']), field_nmse(e1, S['O3']), field_nmse(eg, S['O2'])], 1).cpu())
    return {k: torch.cat(v) for k, v in out.items()}

RESULTS = {}
for name, (r, model, hist, info) in MODELS.items():
    tags = [r['tag']] if r['kind'] == 'spec' else list(TAGS)
    RESULTS[name] = {key: evaluate(model, key[0], ds) for key, ds in TESTS.items() if key[0] in tags}

@torch.no_grad()
def phase_check(model, tag, n=64):
    gs, ds = GS[tag], VA[tag]
    S = sub(ds, torch.arange(n, device=dev))
    g = torch.Generator().manual_seed(9)
    p0 = (torch.rand(n, generator=g) * 2 * math.pi).to(dev)[:, None]
    p1 = (torch.rand(n, generator=g) * 2 * math.pi).to(dev)[:, None]
    S2 = dict(S); S2['A1'] = S['A1'] * torch.exp(1j * p0); S2['A3'] = S['A3'] * torch.exp(1j * p1)
    a, b = S['qgen'][:, 0:1].float(), S['qgen'][:, 1:2].float()
    expect = [torch.exp(1j * p0), torch.exp(1j * (a * p0 + b * p1)), torch.exp(1j * p1)]
    P0, P1 = ours_fields(model, S, gs), ours_fields(model, S2, gs)
    return [field_nmse(P1[k], P0[k] * expect[k]).mean().item() for k in range(3)]

PHASE = {}
for name, (r, model, hist, info) in MODELS.items():
    for tag in ([r['tag']] if r['kind'] == 'spec' else TAGS):
        PHASE[f'{name} | {tag}'] = phase_check(model, tag)

@torch.no_grad()
def coverage(cfg, tag, n=200):
    gs, ds = GS[tag], VA[tag]
    S = sub(ds, torch.arange(min(n, ds['n']), device=dev))
    q_ = assemble(tokenize(S, gs), cfg, gs)['qidx']
    Og = gs.g0.tiles(torch.cat([S['O1'], S['O2'], S['O3']], 0)).view(3, -1, gs.g0.nt, NB).transpose(0, 1).abs().pow(2).sum(-1)
    inside = Og.gather(2, q_).sum(-1) / Og.sum(-1).clamp_min(1e-30)
    return [(inside[:, k].mean().item(), inside[:, k].min().item()) for k in range(3)]

COVERAGE = {f'{tag} | {cn}': coverage(c, tag) for tag in TAGS for cn, c in (('walk-off tiles', CFG['D64']), ('mid tiles', CFG64_BAL))}
