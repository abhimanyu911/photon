"""Stage: inference time and FLOPs per pulse for the models, the split-step solvers and the
baselines (timing only; baseline weights untrained). Runs on import.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (CFG, DEC_LAYERS, DEC_M, ENC_LAYERS, ENC_M, KIN, NB, RPROD, RUN_DIR, dev)
from photon.physics_fwm import (NZ_F, PRESS, WG_F, fibre_coeffs, input_pulses, to_generic)
from photon.physics_sfg import (BETA_S, KAPPA, NSUB_S, WP_S, Z_S, gen_inputs_v3)
from photon.tiles import (GS)
from photon.representation import (NMONO)
from photon.datasets import (TESTS, draw_fwmP, sub)
from photon.model import (Ours, nparams, ours_fields)

# =====================================================================================
# 12. INFERENCE TIMING + FLOPs for the CLEO summary: chi(2) SFG (32,768 points) AND chi(3) FWM (2,048 points)
#     Per pulse, batch 1 and batch 64, same GPU, same session:
#       ours D64 (0.29M), D96 (0.57M), D128 (0.95M)  -> full pipeline: raw input fields -> tokens -> model -> output fields
#       GPU split-step solver (fp32 and fp64)         -> the simulator that produced the data
#       LSTM at paper capacity (143.5M)               -> SFG only; rollout core only (100 slices, history 10), which favours it
#       FusionNet (5.4M)                              -> FWM only; network forward pass on its three inputs
#     Speed does not depend on the weight values, so the networks are timed with freshly initialised weights.
#     Nothing is trained. Results -> chiN_story/timing_cleo.json
# =====================================================================================
USE_CUDA_GRAPHS = True

def cuda_ms(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record()
    for _ in range(reps):
        fn()
    b_.record(); torch.cuda.synchronize()
    return a_.elapsed_time(b_) / reps

def capture_graph(fn, args):
    static = [x.clone() for x in args]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(*static)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*static)
    def replay(*new):
        for x, y in zip(static, new):
            x.copy_(y)
        graph.replay()
        return out
    return replay

# ---- split-step solvers with a selectable precision (same equations and step counts as ssfm_v3 / propagate_fwm above) ----
@torch.no_grad()
def ss_sfg(A1, A3, p, cdt):
    rdt = torch.float32 if cdt == torch.complex64 else torch.float64
    W = WP_S[None].to(rdt)
    A1, A3 = A1.to(cdt), A3.to(cdt)
    A2 = torch.zeros_like(A1)
    d1, d3, dk = p['d1'].to(rdt), p['d3'].to(rdt), p['dk'].to(rdt)
    h = 1.0 / (Z_S * NSUB_S)
    lin = lambda delta, beta: torch.exp(1j * (delta * W + beta / 2 * W ** 2) * (h / 2)).to(cdt)
    L1, L2, L3 = lin(d1, BETA_S[0]), lin(0.0, BETA_S[1]), lin(d3, BETA_S[2])
    fl = lambda A, L: torch.fft.ifft(torch.fft.fft(A) * L)
    def rhs(A1, A2, A3, z):
        e = torch.exp(1j * dk * z).to(cdt)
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

@torch.no_grad()
def ss_fwm(A0, A1, cf, cdt):
    rdt = torch.float32 if cdt == torch.complex64 else torch.float64
    W = WG_F[None].to(rdt)
    c = {k: v.to(rdt) for k, v in cf.items()}
    A0, A1 = A0.to(cdt), A1.to(cdt)
    A2 = torch.zeros_like(A0)
    h = c['L'] / NZ_F
    lin = lambda f: torch.exp((1j * (-c[f'd{f}'] * W + c[f'b2_{f}'] / 2 * W ** 2 - c[f'b3_{f}'] / 6 * W ** 3)
                               - c[f'al{f}'] / 2) * (h / 2)).to(cdt)
    L0, L1, L2 = lin(0), lin(1), lin(2)
    k0, k1, k2, dk = c['k0'], c['k1'], c['k2'], c['dk']
    fl = lambda A, L_: torch.fft.ifft(torch.fft.fft(A) * L_)
    def rhs(A0, A1, A2, z):
        P0, P1, P2 = A0.abs() ** 2, A1.abs() ** 2, A2.abs() ** 2
        e = torch.exp(1j * dk * z).to(cdt)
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

# ---- baselines, timing only (same layer sizes as the benchmarks; weights untrained) ----
T_V, T_H, T_HIST, T_Z = 8264, 2048, 10, 100                 # LSTM paper capacity: vector 8,264, hidden 2,048, history 10, 100 slices
T_MSPEC, T_TLEN, T_NPHYS = 256, 400, 8                      # FusionNet inputs: 256 spectral points, 400 time samples, 8 constants

class TimingLSTM(nn.Module):
    def __init__(self, v=T_V, h=T_H):
        super().__init__()
        self.lstm = nn.LSTM(v, h, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, 2 * h), nn.Tanh(), nn.Linear(2 * h, v), nn.Sigmoid())
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])

@torch.no_grad()
def lstm_rollout(net, x):                                    # x: (B, history, V); 100 autoregressive slice predictions
    for _ in range(T_Z):
        y = net(x)
        x = torch.cat([x[:, 1:], y[:, None]], 1)
    return x[:, -1]

class TimingSE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(c, max(c // r, 2)), nn.ReLU(), nn.Linear(max(c // r, 2), c), nn.Sigmoid())
    def forward(self, x):
        return x * self.f(x.mean(-1))[..., None]

class TimingFusionNet(nn.Module):
    def __init__(self, m=T_MSPEC, nphys=T_NPHYS, d=128):
        super().__init__()
        self.m = m
        ch, conv = [2, 4, 8, 16, 32, 32], []
        for ci, co in zip(ch[:-1], ch[1:]):
            conv += [nn.Conv1d(ci, co, 5, padding=2), nn.BatchNorm1d(co), nn.ReLU()]
        self.spec_conv, self.spec_att = nn.Sequential(*conv), TimingSE(32)
        self.spec_head = nn.Sequential(nn.MaxPool1d(2), nn.Flatten(), nn.Linear(32 * (m // 2), 256), nn.ReLU(), nn.Linear(256, d))
        self.lstm = nn.LSTM(2, 256, num_layers=3, batch_first=True)
        self.t_att = nn.MultiheadAttention(256, 8, batch_first=True)
        self.t_head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, d))
        self.phys_net = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
                                      nn.Conv1d(16, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
                                      nn.Flatten(), nn.Linear(16 * nphys, 100), nn.ReLU())
        self.phys_head = nn.Linear(100, d)
        self.mix = nn.Parameter(torch.zeros(3))
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 512, dropout=0.1, batch_first=True), 1,
                                         enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(3 * d, 2048), nn.ReLU(), nn.Linear(2048, 3 * m))
    def forward(self, spec, temp, phys):
        fs = self.spec_head(self.spec_att(self.spec_conv(spec)))
        h, _ = self.lstm(temp)
        a, _ = self.t_att(h, h, h)
        ft = self.t_head(a.mean(1))
        fp = self.phys_head(self.phys_net(phys[:, None]))
        w = torch.softmax(self.mix, 0) * 3
        z = self.enc(torch.stack([w[0] * fs, w[1] * ft, w[2] * fp], 1) + self.pos)
        return self.out(z.flatten(1)).view(-1, 3, self.m)

# ---- FLOPs per pulse: 2 x multiply-adds of the matrix work + 5 n log2(n) per length-n FFT; elementwise operations excluded ----
T_FRAMES = {'sfg8264': ((129, 512), (33, 2048)), 'fwmP': ((65, 64), (17, 256))}   # (time frames, window length) of the two tile grids

def flops_ours(cfg, tag):
    D, H, CS, keep = cfg['D'], cfg['HEADS'], cfg['CS'], cfg['KEEP']
    def blk(Lq, Lk, m):
        real = Lq * (6 * D * D + 6 * CS * D) + Lk * 2 * D * D + Lq * m * (2 * D + 96 + 32 * H)
        cplx = 4 * ((Lk + 3 * Lq) * 3 * CS * CS + Lq * (6 * RPROD * CS + NMONO * RPROD * 3 * CS) + (Lk + Lq) * 3 * CS) + 2 * Lq * m * 3 * CS
        return real + cplx
    macs = ENC_LAYERS * blk(3 * KIN + 1, 3 * KIN + 1, ENC_M) + DEC_LAYERS * blk(3 * keep, 9 * KIN, DEC_M)
    macs += 3 * KIN * (NB * D + 4 * NB * CS) + 3 * keep * 4 * CS * NB
    f = lambda fr, n: fr * 5 * n * math.log2(n)
    (fa, na), (fb, nb_) = T_FRAMES[tag]
    return 2 * macs + 3 * (f(fa, na) + f(fb, nb_)) + 3 * f(fa, na)

def flops_lstm(v=T_V, h=T_H, hist=T_HIST, z=T_Z):
    return 2 * z * (4 * hist * h * (v + h) + 6 * h * h + 2 * h * v)

def flops_fusionnet(M=T_MSPEC, T=T_TLEN, nphys=T_NPHYS, d=128):
    ch = [2, 4, 8, 16, 32, 32]
    macs = sum(M * 5 * ci * co for ci, co in zip(ch[:-1], ch[1:])) + 32 * (M // 2) * 256 + 256 * d
    macs += T * 4 * 256 * ((2 + 256) + 512 + 512)                    # three LSTM layers, hidden 256, over T time samples
    macs += 4 * T * 256 * 256 + 2 * T * T * 256                       # self-attention over the T LSTM outputs
    macs += 256 * 256 + 256 * d + nphys * (3 * 16 + 3 * 16 * 16) + 16 * nphys * 100 + 100 * d
    macs += 3 * (4 * d * d + 2 * d * 512) + 3 * d * 2048 + 2048 * 3 * M
    return 2 * macs

def time_pipe(name, fn, args, B, reps):
    out = dict(eager=None, graph=None)
    try:
        out['eager'] = cuda_ms(lambda: fn(*args), reps) / B
    except Exception as ex:
        print(f'   {name} (batch {B}) eager failed: {type(ex).__name__}: {str(ex)[:120]}')
        torch.cuda.empty_cache()
        return out
    if USE_CUDA_GRAPHS:
        try:
            rp = capture_graph(fn, args)
            out['graph'] = cuda_ms(lambda: rp(*args), reps) / B
        except Exception as ex:
            print(f'   (CUDA graph not available for {name}, batch {B}: {type(ex).__name__}; eager time used)')
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
    return out

T_RESULTS, T_INFO = {}, {}
if dev != 'cuda':
    print('timing needs a GPU runtime')
else:
    print('\n================ INFERENCE TIMING (per pulse) ================')
    torch.backends.cudnn.benchmark = True
    T_MODELS = {c: Ours(CFG[c]).to(dev).eval() for c in ('D64', 'D96', 'D128')}
    lstm_net, fus_net = TimingLSTM().to(dev).eval(), TimingFusionNet().to(dev).eval()
    T_INFO['LSTM'] = dict(params=nparams(lstm_net), flops=flops_lstm())
    T_INFO['FusionNet'] = dict(params=nparams(fus_net), flops=flops_fusionnet())
    print(f'   parameters: LSTM {nparams(lstm_net):,} | FusionNet {nparams(fus_net):,} | '
          + ' | '.join(f'ours {c} {nparams(m):,}' for c, m in T_MODELS.items()))
    g_t = torch.Generator().manual_seed(777)
    for tag in ('sfg8264', 'fwmP'):
        gs = GS[tag]
        for B in (1, 64):
            S = sub(TESTS[(tag, 'in-dist')], torch.arange(B, device=dev))
            pipes = []
            for c, m in T_MODELS.items():                    # ours: raw fields -> tokens -> model -> output fields
                def _f(A1, A3, S=S, m=m, gs=gs):
                    S2 = dict(S); S2['A1'] = A1; S2['A3'] = A3
                    return ours_fields(m, S2, gs)
                pipes.append((f'ours {c}', _f, (S['A1'], S['A3']), 10))
                T_INFO[f'ours {c} | {tag}'] = dict(params=nparams(m), flops=flops_ours(CFG[c], tag))
            if tag == 'sfg8264':
                A1, A3, p = gen_inputs_v3(B, g_t)
                for nm, cdt in (('split-step fp32', torch.complex64), ('split-step fp64', torch.complex128)):
                    pipes.append((nm, (lambda a, b, p=p, cdt=cdt: ss_sfg(a, b, p, cdt)), (A1, A3), 3))
                x = torch.rand(B, T_HIST, T_V, device=dev)
                pipes.append(('LSTM (paper capacity, rollout core)', (lambda x_: lstm_rollout(lstm_net, x_)), (x,), 3))
            else:
                prm = draw_fwmP(B, g_t)
                q = {k: v.to(dev) for k, v in prm.items()}
                col = lambda k: q[k][:, None]
                cf = to_generic(fibre_coeffs(q['gas'], col('T'), col('a'), col('L'), PRESS[q['gas']][:, None]))
                A0, A1 = input_pulses(col('Ep'), col('Es'), col('php'), col('phs'))
                for nm, cdt in (('split-step fp32', torch.complex64), ('split-step fp64', torch.complex128)):
                    pipes.append((nm, (lambda a, b, cf=cf, cdt=cdt: ss_fwm(a, b, cf, cdt)), (A0, A1), 3))
                sp, tm, ph = torch.rand(B, 2, T_MSPEC, device=dev), torch.rand(B, T_TLEN, 2, device=dev), torch.rand(B, T_NPHYS, device=dev)
                with torch.no_grad():
                    pipes.append(('FusionNet', (lambda a, b, c_: fus_net(a, b, c_)), (sp, tm, ph), 10))
            for nm, fn, args, reps in pipes:
                with torch.no_grad():
                    r = time_pipe(nm, fn, args, B, reps)
                T_RESULTS[(tag, B, nm)] = r
                e_, g_ = r['eager'], r['graph']
                print(f'   {tag:8s} batch {B:3d}  {nm:38s} eager {"   n/a  " if e_ is None else f"{e_:8.3f}"} ms   '
                      f'graph {"   n/a  " if g_ is None else f"{g_:8.3f}"} ms')
            torch.cuda.empty_cache()

    best = lambda r: None if r is None or (r['eager'] is None and r['graph'] is None) else min(v for v in r.values() if v is not None)
    print('\n================ SUMMARY (per pulse; best of eager and CUDA graph) ================')
    for tag, title, base in (('sfg8264', 'chi(2) SFG, 32,768 points', 'LSTM (paper capacity, rollout core)'), ('fwmP', 'chi(3) FWM, 2,048 points', 'FusionNet')):
        print(f'-- {title}')
        print(f'   {"model":38s} {"params":>12s} {"GFLOPs":>9s} | {"batch 1 ms":>10s} {"batch 64 ms":>11s} | '
              f'{"vs split-step fp32 (b64)":>24s} {"vs " + base.split(" ")[0] + " (b64)":>16s} {"TFLOP/s (b64)":>14s}')
        ss = best(T_RESULTS.get((tag, 64, 'split-step fp32'))); bb = best(T_RESULTS.get((tag, 64, base)))
        rows = [f'ours {c}' for c in T_MODELS] + [base, 'split-step fp32', 'split-step fp64']
        for nm in rows:
            info = T_INFO.get(f'{nm} | {tag}') or T_INFO.get(nm.split(' ')[0]) or {}
            t1, t64 = best(T_RESULTS.get((tag, 1, nm))), best(T_RESULTS.get((tag, 64, nm)))
            fl = info.get('flops')
            f_ = lambda v, w=10, d=3: f'{v:{w}.{d}f}' if v is not None else ' ' * (w - 3) + 'n/a'
            print(f'   {nm:38s} {info.get("params", 0):>12,} {f_(None if fl is None else fl / 1e9, 9)} | {f_(t1)} {f_(t64, 11)} | '
                  f'{f_(None if not (ss and t64) else ss / t64, 23, 1)}x {f_(None if not (bb and t64) else bb / t64, 15, 2)}x '
                  f'{f_(None if not (fl and t64) else fl / (t64 * 1e-3) / 1e12, 14, 2)}')
    print('   "vs" columns: how many times faster than that reference at batch 64 (below 1 means slower).')
    print('   LSTM: rollout core only, no encoding of fields to its 8,264-value vectors or back, so its time is a lower bound.')
    print('   FusionNet: network forward pass only; it outputs three spectra, not complex fields.')
    with open(os.path.join(RUN_DIR, 'timing_cleo.json'), 'w') as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(0),
                       timing_ms={f'{k[0]} | batch {k[1]} | {k[2]}': v for k, v in T_RESULTS.items()},
                       info=T_INFO), f, indent=1)
    print('   saved to', os.path.join(RUN_DIR, 'timing_cleo.json'))
