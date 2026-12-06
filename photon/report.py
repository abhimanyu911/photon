"""Stage: the summary tables and verdicts, saved to results.json. Runs on import.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (CFG, RUN_DIR, _jsonable)
from photon.datasets import (CHI3, DATA_MIN, FWM_TEST_V, V3)
from photon.model import (Ours, nparams)
from photon.runs import (MODELS)
from photon.evaluation import (COVERAGE, PHASE, RESULTS)

# =====================================================================================
# 10. Report
# =====================================================================================
gen_names = [n_ for n_ in MODELS if n_.startswith('general_')]
print('\n================ TRAINING ================')
print(f'   data build {DATA_MIN:.1f} min')
for name, (r, model, hist, info) in MODELS.items():
    per = r['steps'] * r['bs'] if r['kind'] == 'spec' else info['steps'] * r['bs']
    seen = f'{info["steps"] * r["bs"] / 1e6:.2f}M samples of {r["tag"]}' if r['kind'] == 'spec' else \
        f'{info["steps"] * r["bs"] / 1e6:.2f}M samples of EACH dataset'
    flag = '   <-- NOT CONVERGED' if 'CAP' in str(info['reason']) else ''
    print(f'   {name:14s} {"loaded" if r.get("loaded") else "trained":7s} params {nparams(model):>9,} | {info["steps"]:6d} steps '
          f'(best {info["best_step"]}) | {seen} | {info["minutes"]:.0f} GPU-min | {info["reason"]}{flag}')
print(f'   two specialists together: {2 * nparams(Ours(CFG["D64"])):,} parameters')

def mean3(x):
    return float(np.mean(list(x.values()))) if isinstance(x, dict) else float(x)

SUMMARY = {'sfg8264': {}, 'fwmP': {}}
print('\n================ SFG (8,264 DCNS data): paper composite metric (A2 | A1 | A3) and complex-field NMSE (A2 | A1 | A3) ================')
for tn in ('in-dist', 'OOD chirp', 'OOD intensity'):
    print(f'-- {tn}')
    rows = {}
    if V3 is not None:
        for lab, key in (('paper-capacity LSTM', 'LSTM (paper capacity)'), ('LSTM+', 'LSTM+'), ('chi(2) specialist, original (v3)', 'ours')):
            if key in V3['composite_mean'][tn]:
                c, n_ = V3['composite_mean'][tn][key], V3['nmse_mean'][tn][key]
                rows[lab] = ([c['A2'], c['A1'], c['A3']], [n_['A2'], n_['A1'], n_['A3']])
    for name in ['specSFG_D64'] + gen_names:
        if name in RESULTS and ('sfg8264', tn) in RESULTS[name]:
            R = RESULTS[name][('sfg8264', tn)]
            lab = 'chi(2) specialist, retrained' if name == 'specSFG_D64' else f'GENERAL chi(N) ({name.split("_")[1]})'
            rows[lab] = (R['metric'].mean(0).tolist(), R['nmse'].mean(0).tolist())
    for lab, (c, n_) in rows.items():
        print(f'   {lab:36s} composite {c[0]:.4f} | {c[1]:.4f} | {c[2]:.4f}    NMSE {n_[0]:.2e} | {n_[1]:.2e} | {n_[2]:.2e}')
    SUMMARY['sfg8264'][tn] = rows

print('\n================ FWM (FusionNet benchmark data): spectral MAE % (mean | idler) and idler field NMSE ================')
for tn in FWM_TEST_V:
    print(f'-- {tn}')
    rows = {}
    if CHI3 is not None:
        for lab, key in (('FusionNet (paper architecture)', '1a_fusionnet_f100'), ('chi(3) specialist, original (1b)', '1b_ours_chi3_scratch_f100'),
                         ('chi(2) representation (3c)', '3c_ours_chi2_scratch_f100')):
            if key in CHI3.get('mae', {}):
                m = CHI3['mae'][key][FWM_TEST_V[tn]]
                nm = CHI3.get('nmse', {}).get(key, {}).get(FWM_TEST_V[tn], {}).get('idler')
                rows[lab] = (mean3(m), m['idler'], nm)
    for name in ['specFWM_D64'] + gen_names:
        if name in RESULTS and ('fwmP', tn) in RESULTS[name]:
            R = RESULTS[name][('fwmP', tn)]
            lab = 'chi(3) specialist, retrained' if name == 'specFWM_D64' else f'GENERAL chi(N) ({name.split("_")[1]})'
            rows[lab] = (R['metric'].mean().item(), R['metric'][:, 2].mean().item(), R['nmse'][:, 2].mean().item())
    for lab, (mm, mi, ni) in rows.items():
        print(f'   {lab:36s} MAE {mm:7.3f} | idler {mi:7.3f}' + ('' if ni is None else f'    idler NMSE {ni:.2e}'))
    SUMMARY['fwmP'][tn] = rows

print('\n================ HEADLINE: does ONE general model beat BOTH specialists? (ratio = general / best specialist; < 1 wins) ================')
VERDICT = {}
for gname in gen_names:
    lab_g = f'GENERAL chi(N) ({gname.split("_")[1]})'
    print(f'-- {gname}')
    for tag, tests_, spec_labs, idx, unit in (('sfg8264', ('in-dist', 'OOD chirp', 'OOD intensity'),
                                               ('chi(2) specialist, original (v3)', 'chi(2) specialist, retrained'), 0, 'composite A2'),
                                              ('fwmP', tuple(FWM_TEST_V), ('chi(3) specialist, original (1b)', 'chi(3) specialist, retrained'), 0, 'mean MAE')):
        for tn in tests_:
            rows = SUMMARY[tag][tn]
            if lab_g not in rows:
                continue
            gv = rows[lab_g][idx][0] if tag == 'sfg8264' else rows[lab_g][idx]
            sv = [(rows[l][idx][0] if tag == 'sfg8264' else rows[l][idx]) for l in spec_labs if l in rows]
            if not sv:
                continue
            best = min(sv)
            VERDICT[(gname, tag, tn)] = gv / best
            print(f'   {tag:8s} {tn:36s} {unit}: general {gv:.4g} vs best specialist {best:.4g}  ->  ratio {gv / best:.2f}  '
                  + ('WIN' if gv < best else 'loss'))
    ind = [VERDICT.get((gname, 'sfg8264', 'in-dist')), VERDICT.get((gname, 'fwmP', 'in-dist'))]
    if all(v is not None for v in ind):
        print(f'   => in-distribution: ' + ('BEATS BOTH SPECIALISTS' if max(ind) < 1 else
                                            f'does not beat both (SFG ratio {ind[0]:.2f}, FWM ratio {ind[1]:.2f})'))

print('\n================ PHASE CHECKS (independent input phase rotations; NMSE vs the expected rotation) ================')
for k, v in PHASE.items():
    print(f'   {k:26s} slot 0 {v[0]:.1e}  generated {v[1]:.1e}  slot 1 {v[2]:.1e}')
print('\n================ OUTPUT-TILE COVERAGE (validation; share of true output energy inside the decoded tiles) ================')
for k, v in COVERAGE.items():
    print(f'   {k:28s} ' + '  '.join(f'{f} mean {a:.5f} min {b:.4f}' for f, (a, b) in zip(('slot 0', 'generated', 'slot 1'), v)))

json.dump(_jsonable(dict(training={n_: v[3] for n_, v in MODELS.items()}, summary=SUMMARY,
                         verdict={' | '.join(k): v for k, v in VERDICT.items()}, phase=PHASE, coverage=COVERAGE)),
          open(os.path.join(RUN_DIR, 'results.json'), 'w'), indent=1)
print(f'\n   results saved to {os.path.join(RUN_DIR, "results.json")}')
