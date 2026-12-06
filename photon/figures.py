"""Stage: the headline figure. Runs on import.
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from photon.settings import (RUN_DIR)
from photon.runs import (MODELS)
from photon.report import (SUMMARY)

# =====================================================================================
# 11. Figures
# =====================================================================================
fig, axes = plt.subplots(1, 3, figsize=(21, 5))
ax = axes[0]
rows = SUMMARY['sfg8264']['in-dist']
labs = list(rows)
ax.bar(range(len(labs)), [rows[l][0][0] for l in labs], color=['grey'] * 2 + ['C0'] * (len(labs) - 2))
ax.set_yscale('log'); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('composite error, SFG output (A2)'); ax.set_title('SFG, 8,264 DCNS data (in-dist)')
ax = axes[1]
rows = SUMMARY['fwmP']['in-dist']
labs = list(rows)
ax.bar(range(len(labs)), [rows[l][0] for l in labs], color=['grey'] + ['C0'] * (len(labs) - 1))
ax.set_yscale('log'); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('spectral MAE (%)'); ax.set_title('FWM, FusionNet benchmark data (in-dist)')
ax = axes[2]
for name, (r, model, hist, info) in MODELS.items():
    if hist.get('step') and not r.get('loaded'):
        ax.plot(hist['step'], hist['val'], label=name)
ax.set_xlabel('optimizer step'); ax.set_ylabel('validation score (lower is better)'); ax.set_title('Convergence')
ax.legend(fontsize=8)
plt.tight_layout(); fig.savefig(os.path.join(RUN_DIR, 'fig_headline.png'), dpi=120); plt.show()
print('figures saved to', RUN_DIR)
