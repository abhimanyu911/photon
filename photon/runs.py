"""Stage: train (or load) the chi(2) specialist, the chi(3) specialist and the general chi(N) model.
Runs on import.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (BAL_DIR, CFG, CFG64_BAL, GEN_BATCH_PER, GEN_CONFIGS, GEN_STEPS, SPEC_BATCH,
    SPEC_STEPS, dev)
from photon.model import (Ours)
from photon.training import (load_final, run_training)

# =====================================================================================
# 8. The runs
# =====================================================================================
MODELS = {}
RUNS = [dict(name='specSFG_D64', kind='spec', tag='sfg8264', cfg=CFG['D64'], steps=SPEC_STEPS, bs=SPEC_BATCH)]
m_bal = Ours(CFG64_BAL).to(dev)
got = load_final('specFair_fwmP_s0', m_bal, BAL_DIR, quiet=True)
if got is not None:
    m_bal.eval()
    MODELS['specFWM_D64'] = (dict(name='specFWM_D64', kind='spec', tag='fwmP', cfg=CFG64_BAL, steps=SPEC_STEPS,
                                  bs=SPEC_BATCH, loaded=True), m_bal, got[0], got[1])
    print('   chi(3) specialist loaded from chiN_balance (specFair_fwmP_s0: same data, same schedule)')
else:
    RUNS.append(dict(name='specFWM_D64', kind='spec', tag='fwmP', cfg=CFG['D64'], steps=SPEC_STEPS, bs=SPEC_BATCH))
for c in GEN_CONFIGS:
    RUNS.append(dict(name=f'general_{c}', kind='general', cfg=CFG[c], steps=GEN_STEPS, bs=GEN_BATCH_PER))
for r in RUNS:
    print(f'\n=== {r["name"]} ===')
    MODELS[r['name']] = (r,) + run_training(r)
