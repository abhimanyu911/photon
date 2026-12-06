"""The PHOTON representation: phase tags, the pointwise monomial of the envelopes (the lift),
the tag selection rule of the product layer, and the tokenizer (strongest tiles of every wave
about its own carrier, with positions and physical descriptors).
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (KIN, NB, NMAX, SGRID_T, dev)
from photon.tiles import (centroid)

# =====================================================================================
# 4. Phase-tagged representation (unchanged)
# =====================================================================================
def monomial_exponents(q):
    a, b = q[:, 0:1], q[:, 1:2]
    return a.clamp(min=0), (-a).clamp(min=0), b.clamp(min=0), (-b).clamp(min=0)

def lift_field(A0, A1, q):
    n0, m0, n1, m1 = monomial_exponents(q)
    out = torch.ones_like(A0)
    for k in range(1, NMAX + 1):
        out = torch.where(n0 >= k, out * A0, out)
        out = torch.where(m0 >= k, out * A0.conj(), out)
        out = torch.where(n1 >= k, out * A1, out)
        out = torch.where(m1 >= k, out * A1.conj(), out)
    return out

SLOT_PHYS_IDX = torch.tensor([[f, 3 + f, 9 + f, 14 + f] for f in range(3)], device=dev)

def slot_desc(phys, q):
    a, b = q[:, 0].float(), q[:, 1].float()
    order, nconj = a.abs() + b.abs(), (-a).clamp(min=0) + (-b).clamp(min=0)
    one, zero = torch.ones_like(a), torch.zeros_like(a)
    ch = torch.stack([torch.stack([one, zero, one, zero, zero], -1),
                      torch.stack([zero, one, one, zero, zero], -1),
                      torch.stack([a, b, order, nconj, one], -1)], 1)
    return torch.cat([ch, phys[:, SLOT_PHYS_IDX], phys[:, None, 12:14].expand(-1, 3, -1)], -1)

LET_SLOT = torch.tensor([0, 0, 1, 1, 2, 2], device=dev)
LET_SIGN = torch.tensor([1, -1, 1, -1, 1, -1], device=dev)
I2 = torch.tensor(list(itertools.combinations_with_replacement(range(6), 2)), device=dev)
I3 = torch.tensor(list(itertools.combinations_with_replacement(range(6), 3)), device=dev)
NMONO = len(I2) + len(I3)
Q_SLOT0 = torch.tensor([1, 0], device=dev)
Q_SLOT1 = torch.tensor([0, 1], device=dev)

def prod_mask(q):
    B = q.shape[0]
    qs = torch.stack([Q_SLOT0.expand(B, 2), Q_SLOT1.expand(B, 2), q], 1)
    lq = qs[:, LET_SLOT] * LET_SIGN[None, :, None]
    mq = torch.cat([lq[:, I2].sum(2), lq[:, I3].sum(2)], 1)
    return (mq[:, :, None, :] == qs[:, None, :, :]).all(-1).float()

def tokenize(S, gs):
    q = S['qgen']
    A0, A1 = S['A1'].to(torch.complex128), S['A3'].to(torch.complex128)
    B = A0.shape[0]
    waves = torch.cat([A0, A1, lift_field(A0, A1, q)], 0)
    Gs = [g.tiles(waves, torch.complex128).view(3, B, g.nt, NB).transpose(0, 1) / g.norm for g in (gs.g0, gs.g1)]
    tot = Gs[0].abs().pow(2).sum((-1, -2))
    s = ((tot[:, 0] + tot[:, 1]) / KIN).sqrt()
    sP = (tot[:, 2] / KIN).sqrt().clamp_min(1e-20)
    cab = centroid(torch.stack([A0, A1], 1), gs)
    ca, cb = cab[:, 0], cab[:, 1]
    cl = q[:, 0].float() * ca + q[:, 1].float() * cb
    carrier = torch.stack([ca, cb, cl], 1)
    allt = torch.cat(Gs, 2) / torch.stack([s, s, sP], 1)[:, :, None, None]
    e = allt.abs().pow(2).sum(-1)
    rel = e / e.amax(-1, keepdim=True).clamp_min(1e-300)
    key = torch.round(rel * 1e9).long() * gs.nt_all + (gs.nt_all - 1 - gs.idx_all)
    idx = key.topk(KIN, dim=-1).indices
    topv = e.gather(-1, idx)
    tiles = allt.gather(2, idx[..., None].expand(-1, -1, -1, NB)).to(torch.complex64)
    is1 = idx >= gs.g0.nt
    isl = is1.long()
    i0, i1 = idx.clamp(max=gs.g0.nt - 1), (idx - gs.g0.nt).clamp(min=0, max=gs.g1.nt - 1)
    m = torch.where(is1, gs.g1.GM[i1], gs.g0.GM[i0])
    b = torch.where(is1, gs.g1.GB[i1], gs.g0.GB[i0])
    hop, nfft = gs.hop_t[isl], gs.nfft_t[isl]
    bf = torch.where(is1, gs.g1.band_freq(b), gs.g0.band_freq(b))
    env = tiles * torch.polar(torch.ones_like(m), -carrier[:, :, None] * (m * hop - nfft / 2))[..., None]
    n0, m0, n1, m1 = monomial_exponents(q)
    order = (n0 + m0 + n1 + m1).float()[:, 0]
    sh = S['sh']
    dl = ((n0 + m0).float()[:, 0] * sh[:, 0] + (n1 + m1).float()[:, 0] * sh[:, 1]) / order
    return dict(env=env, tpos=m * hop / gs.hop0, Om=(bf - carrier[:, :, None]) / gs.bw0, sig=is1.float(), scl=isl,
                tE=(topv / e.sum(-1, keepdim=True).clamp_min(1e-30)).float(), ca=ca, cb=cb, cl=cl,
                s=s.float(), sP=sP.float(), phys=S['phys'], sh=sh, q=q, dl=dl, desc=slot_desc(S['phys'], q))

def spread_feats(tE, t, Om, gs):
    w = tE / tE.sum(-1, keepdim=True).clamp_min(1e-12)
    tb, ob = (w * t).sum(-1, keepdim=True), (w * Om).sum(-1, keepdim=True)
    vo, vt = (w * (Om - ob) ** 2).sum(-1), (w * (t - tb) ** 2).sum(-1)
    cov = (w * (t - tb) * (Om - ob)).sum(-1)
    return torch.stack([vo.sqrt() / gs.g0.nband, vt.sqrt() / gs.g0.nframe, torch.asinh(cov / (vo + 1e-3)) / 3], -1)

def select_queries(kpos, carrier, keep, r, w, alpha, gs):
    g0 = gs.g0
    M = kpos.shape[0]
    mk = kpos[..., 0]
    bk = kpos[..., 1] - gs.om_off + carrier[:, None] / gs.bw0
    d = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    cm, cb = torch.broadcast_tensors(mk.round()[..., None, None] + d[:, None], bk.round()[..., None, None] + d[None, :])
    score = -((cm - mk[..., None, None]) ** 2 + (cb - bk[..., None, None]) ** 2)
    if alpha > 0:
        score = score + alpha * torch.log10(w + 1e-12)[..., None, None]
    ok = (cm >= 0) & (cm < g0.nframe) & (cb >= 0) & (cb < g0.nband)
    flat = (cb.clamp(0, g0.nband - 1) * g0.nframe + cm.clamp(0, g0.nframe - 1)).long().reshape(M, -1)
    score = score.masked_fill(~ok, -1e30).reshape(M, -1)
    best = torch.full((M, g0.nt), -3e30, device=dev).scatter_reduce(1, flat, score, reduce='amax', include_self=True)
    return best.topk(min(keep, g0.nt), dim=1).indices

def assemble(T, cfg, gs):
    B = T['s'].shape[0]
    content = T['env'].reshape(B, 3 * KIN, NB)
    pos = torch.stack([T['tpos'], T['Om'], T['sig']], -1).reshape(B, 3 * KIN, 3)
    glob = torch.cat([spread_feats(T['tE'][:, :2], T['tpos'][:, :2], T['Om'][:, :2], gs).reshape(B, 6),
                      torch.log(T['s'])[:, None], torch.log(T['sP'])[:, None]], 1)
    D0, D1, D2 = T['sh'][:, 0], T['sh'][:, 1], T['sh'][:, 2]
    dl = T['dl']
    carriers = torch.stack([T['ca'], T['cl'], T['cb']], 1)
    shifts = torch.stack([torch.stack([D0, D0, D0], -1),
                          torch.stack([(D0 + D2) / 2, (D1 + D2) / 2, (dl + D2) / 2], -1),
                          torch.stack([D1, D1, D1], -1)], 1)
    km = T['tpos'][:, None] - shifts[..., None] / gs.hop0
    kpos = torch.stack([km, T['Om'][:, None].expand(-1, 3, -1, -1), T['sig'][:, None].expand(-1, 3, -1, -1)], -1)
    kpos = kpos.reshape(B, 3, 3 * KIN, 3)
    sg = SGRID_T[cfg['SGRID']]
    if sg is None:
        ksel, wsel = kpos[..., :2], T['tE'].reshape(B, 1, 3 * KIN).expand(-1, 3, -1)
    else:
        Dw = torch.stack([D0, D1, dl], 1)
        Dk = torch.stack([D0, D2, D1], 1)
        shs = sg * Dw[:, None, :, None] + (1 - sg) * Dk[:, :, None, None]
        kms = T['tpos'][:, None, :, None, :] - shs[..., None] / gs.hop0
        oms = T['Om'][:, None, :, None, :].expand_as(kms)
        ksel = torch.stack([kms, oms], -1).reshape(B, 3, -1, 2)
        wsel = T['tE'][:, None, :, None, :].expand_as(kms).reshape(B, 3, -1)
    qidx = select_queries(ksel.reshape(B * 3, -1, 2), carriers.reshape(-1), cfg['KEEP'], cfg['RADIUS'],
                          wsel.reshape(B * 3, -1), cfg['ALPHA'], gs).view(B, 3, -1)
    qm, qb = gs.g0.GM[qidx], gs.g0.GB[qidx]
    qpos = torch.stack([qm, (gs.g0.band_freq(qb) - carriers[..., None]) / gs.bw0, torch.zeros_like(qm)], -1)
    return dict(content=content, pos=pos, scl=T['scl'].reshape(B, 3 * KIN), glob=glob, phys=T['phys'], desc=T['desc'],
                q=T['q'], kpos=kpos, qpos=qpos, qidx=qidx, qm=qm, carriers=carriers,
                NT=gs.g0.nt, hop0=gs.hop0, nfft0=gs.nfft0)
