"""The PHOTON transformer: phase-respecting linear maps, the product layer, attention with
rotary positions, and the encoder-decoder model `Ours`.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (DD, DEC_LAYERS, DEC_M, ENC_LAYERS, ENC_M, E_DESC, KIN, NB, PHYS_DIM, RB, RPROD,
    dev)
from photon.tiles import (grid_to_field)
from photon.representation import (I2, I3, NMONO, assemble, prod_mask, tokenize)

# =====================================================================================
# 6. The model (unchanged architecture; grid information comes in with the batch)
# =====================================================================================
def mixed_dirs3(npair, heads):
    mag = 1.0 / (32.0 ** (torch.arange(npair) / npair))
    th = torch.rand(heads, npair) * math.pi
    sg = torch.randn(heads, npair) * 0.5
    return mag[None, :, None] * torch.stack([torch.cos(th), torch.sin(th), sg], -1)

ang_of = lambda pos, Fd: torch.einsum('blc,hpc->blhp', pos, Fd)
cpb_feat = lambda dP: torch.sign(dP) * torch.log1p(dP.abs())

def rot(x, cs):
    c, s = cs
    xp = x.unflatten(-1, (-1, 2))
    x0, x1 = xp[..., 0], xp[..., 1]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2)

def gather_rows(x, nbr):
    return x[torch.arange(x.shape[0], device=x.device)[:, None, None], nbr]

def make_geo(qpos, kpos, nbr, Fd, Gd, Gc, ex=None):
    qa, qv, qc = ang_of(qpos, Fd), ang_of(qpos, Gd), ang_of(qpos, Gc)
    if kpos is qpos:
        ka, kv, kc = qa, qv, qc
    else:
        ka, kv, kc = ang_of(kpos, Fd), ang_of(kpos, Gd), ang_of(kpos, Gc)
    return dict(nbr=nbr, ex=ex, q_cs=(qa.cos(), qa.sin()), k_cs=(ka.cos(), ka.sin()),
                qv_cs=(qv.cos(), qv.sin()), kv_cs=(kv.cos(), kv.sin()),
                qc=torch.polar(torch.ones_like(qc), -qc), kc=torch.polar(torch.ones_like(kc), kc),
                feat=cpb_feat(qpos[:, :, None, :] - gather_rows(kpos, nbr)))

class DLin(nn.Module):
    def __init__(self, i, o, scale=1.0):
        super().__init__()
        s0 = scale / math.sqrt(2 * i)
        self.br, self.bi = nn.Parameter(torch.randn(o, i) * s0), nn.Parameter(torch.randn(o, i) * s0)
        self.kr, self.ki = nn.Parameter(torch.randn(RB, o, i) * 0.3 * s0), nn.Parameter(torch.randn(RB, o, i) * 0.3 * s0)
        self.u = nn.Linear(E_DESC, RB)
    def weights(self, e):
        u = self.u(e)
        return torch.complex(self.br + torch.einsum('bsr,roi->bsoi', u, self.kr),
                             self.bi + torch.einsum('bsr,roi->bsoi', u, self.ki))
    def forward(self, z, e):
        return torch.einsum('blsi,bsoi->blso', z, self.weights(e))

class ProdLayer(nn.Module):
    def __init__(self, cs):
        super().__init__()
        self.cs = cs
        self.pr = nn.Parameter(torch.randn(6, RPROD, cs) / math.sqrt(2 * cs))
        self.pi = nn.Parameter(torch.randn(6, RPROD, cs) / math.sqrt(2 * cs))
        self.wr = nn.Parameter(torch.zeros(NMONO * RPROD, 3 * cs))
        self.wi = nn.Parameter(torch.zeros(NMONO * RPROD, 3 * cs))
    def forward(self, c, pm):
        Bx, L = c.shape[:2]
        z = torch.stack([c[:, :, 0], c[:, :, 0].conj(), c[:, :, 1], c[:, :, 1].conj(), c[:, :, 2], c[:, :, 2].conj()], 2)
        lt = torch.einsum('blxc,xrc->blxr', z, torch.complex(self.pr, self.pi))
        lt = lt / torch.sqrt(1 + lt.abs().pow(2))
        p2 = lt[:, :, I2[:, 0]] * lt[:, :, I2[:, 1]]
        p3 = lt[:, :, I3[:, 0]] * lt[:, :, I3[:, 1]] * lt[:, :, I3[:, 2]]
        pmono = torch.cat([p2, p3], 2).reshape(Bx, L, NMONO * RPROD)
        W = torch.complex(self.wr, self.wi).view(NMONO, RPROD, 3, self.cs)
        Wb = (W[None] * pm[:, :, None, :, None]).reshape(Bx, NMONO * RPROD, 3 * self.cs)
        return torch.bmm(pmono, Wb).view(Bx, L, 3, self.cs)

class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        D, H, CS = cfg['D'], cfg['HEADS'], cfg['CS']
        self.D, self.H, self.DH, self.CS, self.CPH = D, H, D // H, CS, CS // H
        self.q, self.kv, self.o = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)
        self.cpb = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, H))
        nn.init.zeros_(self.cpb[2].weight); nn.init.zeros_(self.cpb[2].bias)
        self.cv, self.co = DLin(CS, CS), DLin(CS, CS)

    def forward(self, xq, xkv, ckv, g, e):
        B, Lq, _ = xq.shape
        Lk = xkv.shape[1]
        H, DH, CPH, CS = self.H, self.DH, self.CPH, self.CS
        q = rot(self.q(xq).view(B, Lq, H, DH), g['q_cs'])
        kv = self.kv(xkv).view(B, Lk, 2, H, DH)
        kvg = gather_rows(torch.cat([rot(kv[:, :, 0], g['k_cs']), rot(kv[:, :, 1], g['kv_cs'])], -1), g['nbr'])
        kg, vg = kvg[..., :DH], kvg[..., DH:]
        bias = self.cpb(g['feat'])
        if g['ex'] is not None:
            bias = bias.masked_fill(g['ex'][..., None], 0.0)
        s = torch.einsum('blhd,blmhd->blhm', q, kg) / math.sqrt(DH) + bias.transpose(-1, -2)
        w = torch.softmax(s, -1)
        o = rot(torch.einsum('blhm,blmhd->blhd', w, vg), (g['qv_cs'][0], -g['qv_cs'][1]))
        out = self.o(o.reshape(B, Lq, self.D))
        vc = self.cv(ckv, e).view(B, Lk, 3, H, CPH).transpose(2, 3).reshape(B, Lk, H, 3 * CPH) * g['kc']
        oc = torch.einsum('blhm,blmhc->blhc', w.to(vc.dtype), gather_rows(vc, g['nbr'])) * g['qc']
        oc = oc.view(B, Lq, H, 3, CPH).transpose(2, 3).reshape(B, Lq, 3, CS)
        return out, self.co(oc, e)

def block(cfg):
    D, CS = cfg['D'], cfg['CS']
    return nn.ModuleDict(dict(ln1=nn.LayerNorm(D), attn=Attn(cfg), ln2=nn.LayerNorm(D),
                              mlp=nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)),
                              mag=nn.Linear(3 * CS, D), gate=nn.Linear(D, 3 * CS),
                              c1=DLin(CS, CS), c2=DLin(CS, CS, scale=0.1), prod=ProdLayer(CS)))

def run_block(blk, x, c, xkv, ckv, g, e, pm):
    B, L = x.shape[:2]
    CS = c.shape[-1]
    h = blk['ln1'](x)
    dx, dc = blk['attn'](h, h if xkv is None else xkv, c if ckv is None else ckv, g, e)
    x, c = x + dx, c + dc
    x = x + blk['mag'](torch.log1p(c.abs().pow(2)).reshape(B, L, 3 * CS))
    x = x + blk['mlp'](blk['ln2'](x))
    c = c + blk['c2'](torch.sigmoid(blk['gate'](x)).view(B, L, 3, CS) * blk['c1'](c, e), e)
    c = c + blk['prod'](c, pm)
    return x, c

def enc_neighbours(pos, mm):
    P = torch.cat([torch.zeros(pos.shape[0], 1, 3, device=dev), pos], 1)
    dd = torch.cdist(P, P)
    dd[:, :, 0] = -1.0
    return dd.topk(mm, dim=-1, largest=False).indices

SEC = torch.tensor([0, 2, 1], device=dev)
WAVE = torch.arange(3, device=dev).repeat_interleave(KIN)
EYE3 = torch.eye(3, device=dev).to(torch.complex64)
ENC_Q0 = torch.arange(3 * KIN + 1, device=dev) == 0

class Ours(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D, H, CS = cfg['D'], cfg['HEADS'], cfg['CS']
        self.D, self.CS = D, CS
        npair, cph = (D // H) // 2, CS // H
        self.demb = nn.Sequential(nn.Linear(DD, 64), nn.GELU(), nn.Linear(64, E_DESC))
        self.typ, self.qfield = nn.Linear(E_DESC, D), nn.Linear(E_DESC, D)
        self.inp, self.scale_emb = nn.Linear(NB, D), nn.Embedding(2, D)
        self.tok0, self.qproc = nn.Linear(8 + PHYS_DIM, D), nn.Linear(PHYS_DIM, D)
        self.qconst = nn.Parameter(torch.zeros(D))
        self.Fe, self.Fdd = nn.Parameter(mixed_dirs3(npair, H)), nn.Parameter(mixed_dirs3(npair, H))
        self.Ge, self.Gdd = nn.Parameter(mixed_dirs3(npair, H)), nn.Parameter(mixed_dirs3(npair, H))
        self.Gce, self.Gcd = nn.Parameter(mixed_dirs3(3 * cph, H)), nn.Parameter(mixed_dirs3(3 * cph, H))
        self.enc = nn.ModuleList([block(cfg) for _ in range(ENC_LAYERS)])
        self.dec = nn.ModuleList([block(cfg) for _ in range(DEC_LAYERS)])
        self.lnm = nn.LayerNorm(D)
        self.c_in0, self.c_in1, self.c_out = DLin(NB, CS), DLin(NB, CS), DLin(CS, NB)

    def forward(self, Bt):
        cont = Bt['content']
        B, L = cont.shape[:2]
        D, CS = self.D, self.CS
        e = self.demb(Bt['desc'])
        pm = prod_mask(Bt['q'])
        x = self.inp(torch.log(1e-4 + cont.abs().pow(2))) + self.typ(e)[:, WAVE] + self.scale_emb(Bt['scl'])
        cv = cont.view(B, 3, KIN, NB)
        cw0 = torch.einsum('bwkn,bwcn->bwkc', cv, self.c_in0.weights(e))
        cw1 = torch.einsum('bwkn,bwcn->bwkc', cv, self.c_in1.weights(e))
        cw = torch.where(Bt['scl'].view(B, 3, KIN, 1) == 1, cw1, cw0)
        c = (cw[:, :, :, None, :] * EYE3[None, :, None, :, None]).reshape(B, L, 3, CS)
        x = torch.cat([self.tok0(torch.cat([Bt['glob'], Bt['phys']], 1))[:, None], x], 1)
        c = torch.cat([c.new_zeros(B, 1, 3, CS), c], 1)
        P = torch.cat([Bt['pos'].new_zeros(B, 1, 3), Bt['pos']], 1)
        nbr = enc_neighbours(Bt['pos'], ENC_M)
        g = make_geo(P, P, nbr, self.Fe, self.Ge, self.Gce, ex=(nbr == 0) | ENC_Q0[None, :, None])
        for blk in self.enc:
            x, c = run_block(blk, x, c, None, None, g, e, pm)
        mem, memc = self.lnm(x[:, 1:]), c[:, 1:]
        Q = Bt['qpos'].shape[2]
        qpos3 = Bt['qpos'].transpose(0, 1).reshape(3 * B, Q, 3)
        kpos3 = Bt['kpos'].transpose(0, 1).reshape(3 * B, L, 3)
        dnbr = torch.cdist(qpos3, kpos3).topk(DEC_M, dim=-1, largest=False).indices
        g = make_geo(qpos3, kpos3, dnbr, self.Fdd, self.Gdd, self.Gcd)
        e3, pm3 = e.repeat(3, 1, 1), pm.repeat(3, 1, 1)
        mem3, memc3 = mem.repeat(3, 1, 1), memc.repeat(3, 1, 1, 1)
        qf = self.qfield(e)[:, SEC].transpose(0, 1).reshape(3 * B, D)
        y = (self.qconst + qf + self.qproc(Bt['phys']).repeat(3, 1))[:, None].expand(3 * B, Q, D)
        cq = torch.zeros(3 * B, Q, 3, CS, dtype=torch.complex64, device=dev)
        for blk in self.dec:
            y, cq = run_block(blk, y, cq, mem3, memc3, g, e3, pm3)
        cq = cq.view(3, B, Q, 3, CS).gather(3, SEC.view(3, 1, 1, 1, 1).expand(3, B, Q, 1, CS)).squeeze(3)
        Wf = self.c_out.weights(e)[:, SEC]
        env = torch.einsum('fbqc,bfnc->fbqn', cq, Wf)
        ph = Bt['carriers'].T[:, :, None] * (Bt['qm'].transpose(0, 1) * Bt['hop0'] - Bt['nfft0'] / 2)
        env = env * torch.polar(torch.ones_like(ph), ph)[..., None]
        out = env.new_zeros(3, B, Bt['NT'], NB)
        return out.scatter(2, Bt['qidx'].transpose(0, 1)[..., None].expand(-1, -1, -1, NB), env)

def nparams(m):
    return sum(p.numel() for p in m.parameters())

def nmse_ps(p, t):
    return (p - t).abs().pow(2).flatten(1).sum(1) / t.abs().pow(2).flatten(1).sum(1).clamp_min(1e-20)

def loss_per_sample(model, S, gs):
    o = model(assemble(tokenize(S, gs), model.cfg, gs))
    return torch.stack([nmse_ps(o[f], S['Og'][:, f]) for f in range(3)], 0).mean(0)

@torch.no_grad()
def ours_fields(model, S, gs):
    was = model.training
    model.eval()
    B = S['A1'].shape[0]
    T = tokenize(S, gs)
    env = model(assemble(T, model.cfg, gs))
    model.train(was)
    E = grid_to_field(env.reshape(3 * B, gs.g0.nt, NB), gs).view(3, B, gs.n) * T['s'][None, :, None]
    return E[0], E[1], E[2]                                         # slot 0 out, generated, slot 1 out
