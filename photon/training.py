"""Validation metrics, checkpointing and the training loop (cosine schedule, resumable).
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (CKPT_EVERY_MIN, EVAL_EVERY, GEN_BATCH_PER, LR, MIN_FRAC, PATIENCE, RUN_DIR,
    SAFETY_CAP_MIN, SEED, SPEC_BATCH, TAGS, VAL_N_SFG, WARMUP, dev)
from photon.physics_fwm import (mae_pct, spec_fwm)
from photon.tiles import (GS)
from photon.datasets import (TR, VA, sub)
from photon.model import (Ours, loss_per_sample, nparams, ours_fields)

# =====================================================================================
# 7. Validation metrics and training
# =====================================================================================
@torch.no_grad()
def val_exit_sfg(model, n=VAL_N_SFG, chunk=100):
    """v3's selection score: 0.7 NMSE(A2) + 0.3 (NMSE(A1) + NMSE(A3)), errors summed over samples."""
    ds, gs = VA['sfg8264'], GS['sfg8264']
    e, r = [0.0] * 3, [0.0] * 3
    for i in range(0, n, chunk):
        S = sub(ds, torch.arange(i, min(i + chunk, n), device=dev))
        P = ours_fields(model, S, gs)
        for f, T in enumerate((S['O1'], S['O2'], S['O3'])):
            e[f] += (P[f] - T).abs().pow(2).sum().item(); r[f] += T.abs().pow(2).sum().item()
    nm = [e[f] / r[f] for f in range(3)]
    return 0.7 * nm[1] + 0.3 * (nm[0] + nm[2])

@torch.no_grad()
def val_mae_fwm(model, chunk=250):
    ds, gs = VA['fwmP'], GS['fwmP']
    tot, n = 0.0, 0
    for i in range(0, ds['n'], chunk):
        S = sub(ds, torch.arange(i, min(i + chunk, ds['n']), device=dev))
        e0, eg, e1 = ours_fields(model, S, gs)
        m = mae_pct(spec_fwm(e0, e1, eg), S['spec'])
        tot += m.sum().item(); n += m.numel()
    return tot / n

VAL_FN = {'sfg8264': val_exit_sfg, 'fwmP': val_mae_fwm}

def ck_path(stage, kind, d=None):
    return os.path.join(d or RUN_DIR, f'{stage}_{kind}.pt')

def save_atomic(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)

def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}

def load_final(stage, model, d=None, quiet=False):
    p = ck_path(stage, 'final', d)
    if not os.path.exists(p):
        return None
    ck = torch.load(p, map_location=dev, weights_only=False)
    model.load_state_dict(ck['model'])
    if not quiet:
        print(f'  [{stage}] finished checkpoint found: loaded, training skipped')
    return ck['hist'], ck['info']

class Sampler:
    def __init__(self, n, seed, bs):
        self.idx = torch.arange(n, device=dev)
        self.bs = bs
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.order, self.pos = None, 0
    def next(self):
        if self.order is None or self.pos + self.bs > len(self.idx):
            self.order = self.idx[torch.randperm(len(self.idx), device=dev, generator=self.g)]
            self.pos = 0
        b = self.order[self.pos:self.pos + self.bs]
        self.pos += self.bs
        return b

def cosine_lambda(total):
    return lambda s: min(1.0, (s + 1) / WARMUP) * (MIN_FRAC + (1 - MIN_FRAC) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

def train_generic(stage, model, opt, sched, loss_fn, eval_fn, max_steps):
    done = load_final(stage, model)
    if done is not None:
        return done
    st = dict(hist=dict(step=[], train=[], val=[], lr=[], pp=[]), best=float('inf'), best_state=snapshot(model),
              bad=0, best_step=0, step=0, minutes=0.0)
    p = ck_path(stage, 'latest')
    if os.path.exists(p):
        ck = torch.load(p, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        for k in st:
            st[k] = ck[k]
        print(f'  [{stage}] resumed at step {st["step"]} ({st["minutes"]:.1f} min already spent)')
    t0, last_ck, m0, reason = time.time(), time.time(), st['minutes'], 'max steps'
    run, run_pp, nrun = 0.0, None, 0
    while st['step'] < max_steps:
        model.train()
        loss, pp = loss_fn()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run += loss.item(); nrun += 1; st['step'] += 1
        if pp is not None:
            run_pp = pp.detach() if run_pp is None else run_pp + pp.detach()
        if st['step'] % EVAL_EVERY:
            continue
        v = eval_fn(model)
        lr = opt.param_groups[0]['lr']
        for k, x in (('step', st['step']), ('train', run / nrun), ('val', v), ('lr', lr)):
            st['hist'][k].append(x)
        st['hist']['pp'].append(None if run_pp is None else (run_pp / nrun).tolist())
        run, run_pp, nrun = 0.0, None, 0
        if v < st['best'] * (1 - 1e-3) if v > 0 else v < st['best'] - 1e-3:
            st.update(best=v, best_state=snapshot(model), bad=0, best_step=st['step'])
        else:
            st['bad'] += 1
        st['minutes'] = m0 + (time.time() - t0) / 60
        if len(st['hist']['val']) % 10 == 1:
            ppx = st['hist']['pp'][-1]
            pps = '' if ppx is None else '  train SFG / FWM ' + ' / '.join(f'{x:.2e}' for x in ppx)
            print(f'  [{stage}] step {st["step"]:6d}  train {st["hist"]["train"][-1]:.3e}{pps}  val {v:.4g}  '
                  f'lr {lr:.1e}  {st["minutes"]:.0f} min')
        stop = None
        if st['bad'] >= PATIENCE:
            stop = f'early stopping ({PATIENCE} evaluations without improvement)'
        elif st['minutes'] > SAFETY_CAP_MIN:
            stop = f'SAFETY CAP ({SAFETY_CAP_MIN} min) - not converged'
        if stop is None and (time.time() - last_ck) / 60 > CKPT_EVERY_MIN:
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), **st), p)
            last_ck = time.time()
        if stop:
            reason = stop
            break
    model.load_state_dict(st['best_state'])
    info = dict(steps=st['step'], best_step=st['best_step'], best_val=st['best'], reason=reason, minutes=st['minutes'],
                params=nparams(model))
    save_atomic(dict(model=model.state_dict(), hist=st['hist'], info=info), ck_path(stage, 'final'))
    print(f'  [{stage}] stopped at step {st["step"]} ({reason}); best val {st["best"]:.4g} at step {st["best_step"]}; '
          f'{st["minutes"]:.1f} min')
    return st['hist'], info

def run_training(r):
    torch.manual_seed(SEED)
    cfg = r['cfg']
    model = Ours(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[cfg['name']], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(r['steps']))
    if r['kind'] == 'spec':
        tag = r['tag']
        smp = Sampler(TR[tag]['n'], SEED, SPEC_BATCH)
        loss_fn = lambda: (loss_per_sample(model, sub(TR[tag], smp.next()), GS[tag]).mean(), None)
        eval_fn = VAL_FN[tag]
    else:
        smps = {t: Sampler(TR[t]['n'], SEED * 10 + i, GEN_BATCH_PER) for i, t in enumerate(TAGS)}
        def loss_fn():
            pp = torch.stack([loss_per_sample(model, sub(TR[t], smps[t].next()), GS[t]).mean() for t in TAGS])
            return pp.mean(), pp
        eval_fn = lambda m: 0.5 * (math.log(val_exit_sfg(m)) + math.log(val_mae_fwm(m)))   # scale-free: sum of logs
    hist, info = train_generic(r['name'], model, opt, sched, loss_fn, eval_fn, r['steps'])
    model.eval()
    return model, hist, info
