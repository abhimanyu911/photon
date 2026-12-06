"""Stage: export the median-error SFG test pulse through the chi(2) specialist (intensity and phase),
the example drawn in Fig. 1 of the CLEO summary. Runs on import; nothing is retrained.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (RUN_DIR, dev)
from photon.physics_sfg import (DT_S, FS_PER_UNIT)
from photon.tiles import (GS)
from photon.datasets import (TESTS, sub)
from photon.model import (ours_fields)
from photon.runs import (MODELS)
from photon.evaluation import (RESULTS)

@torch.no_grad()
def export_example(model_name='specSFG_D64', tag='sfg8264', test='in-dist'):
    gs, ds = GS[tag], TESTS[(tag, test)]
    model = MODELS[model_name][1]
    nm = RESULTS[model_name][(tag, test)]['nmse'][:, 0]              # field NMSE of the generated (SFG) wave, per test sample
    i = int(torch.argsort(nm)[len(nm) // 2])                         # the MEDIAN-error sample: typical, not hand-picked
    S = sub(ds, torch.tensor([i], device=dev))
    e0, eg, e1 = ours_fields(model, S, gs)                           # slot 0 out, generated, slot 1 out
    gt = S['O2'][0].to(torch.complex128).cpu().numpy()
    pr = eg[0].to(torch.complex128).cpu().numpy()
    n = gt.shape[0]
    t_ps = (np.arange(n) - n / 2) * DT_S * FS_PER_UNIT / 1000.0
    I_gt, I_pr = np.abs(gt) ** 2, np.abs(pr) ** 2
    keep = np.where(I_gt > 1e-3 * I_gt.max())[0]
    lo, hi = keep[0], keep[-1]
    pad = int(0.15 * (hi - lo + 1)) + 1
    lo, hi = max(0, lo - pad), min(n - 1, hi + pad)
    sl = slice(lo, hi + 1, max(1, (hi - lo + 1) // 1500))
    ph_res = np.angle(pr * np.conj(gt))                              # predicted minus true phase, wrapped to (-pi, pi]; NO global phase removed
    ph_gt = np.unwrap(np.angle(gt[sl]))                              # true phase on the cropped window (rad, unwrapped)
    ex = dict(t_ps=t_ps[sl], It_gt=I_gt[sl] / I_gt.max(), It_pr=I_pr[sl] / I_gt.max(), ph_res=ph_res[sl],
              ph_gt=ph_gt, ph_pr=ph_gt + ph_res[sl], field_gt=gt[sl], field_pr=pr[sl],
              sample_index=np.array(i), field_nmse=np.array(float(nm[i])), field_nmse_mean=np.array(float(nm.mean())))
    m_ = ex['It_gt'] > 0.02
    print(f'   example: {tag} {test} test sample {i} | field NMSE {float(nm[i]):.2e} (median of {len(nm)}; mean {float(nm.mean()):.2e})')
    print(f'   max |residual|: intensity {100 * np.abs(ex["It_pr"] - ex["It_gt"]).max():.2f}% of peak | '
          f'phase {np.abs(ex["ph_res"][m_]).max():.3f} rad (where intensity > 2% of peak)')
    return ex

print('\n================ CLEO FIG. 1: export one real SFG test example ================')
EX = export_example()
np.savez(os.path.join(RUN_DIR, 'fig1_example.npz'), **EX)
print('saved:', os.path.join(RUN_DIR, 'fig1_example.npz'), '| draw it with scripts/make_fig1.py')
