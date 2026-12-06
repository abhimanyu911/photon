"""Run options, output folders and the model settings shared by every stage.

Set PHOTON_BASE_DIR to choose where checkpoints, saved baselines and results live
(default: Google Drive under Colab, ./sparse-rep elsewhere).
"""
import math, time, os, json, gc, itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, '| GPU:', torch.cuda.get_device_name(0) if dev == 'cuda' else '-')
torch.manual_seed(0); np.random.seed(0)

# ----------------------------- run options -----------------------------
SEED = 0
GEN_CONFIGS = ('D128',)        # add 'D96' for a general model with about the two specialists' combined parameter count
GEN_STEPS, GEN_BATCH_PER = 90000, 32
SPEC_STEPS, SPEC_BATCH = 60000, 64
VAL_N_SFG = 300                # SFG validation samples used for checkpoint selection during training
SAFETY_CAP_MIN = 330
CKPT_EVERY_MIN = 10

BASE_DIR = os.environ.get('PHOTON_BASE_DIR')
if not BASE_DIR:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = '/content/drive/MyDrive/sparse-rep'
    except Exception as ex:
        print('Google Drive not available, saving locally instead:', ex)
        BASE_DIR = './sparse-rep'
RUN_DIR = os.path.join(BASE_DIR, 'chiN_story')
V3_DIR = os.path.join(BASE_DIR, 'v8264_varied_params')
CHI3_DIR = os.path.join(BASE_DIR, 'chi3_fusionnet_cep')
BAL_DIR = os.path.join(BASE_DIR, 'chiN_balance')
os.makedirs(RUN_DIR, exist_ok=True)
for d_ in (V3_DIR, CHI3_DIR, BAL_DIR):
    print(f'   {d_}: {"found" if os.path.isdir(d_) else "NOT FOUND"}')
print('checkpoints and results ->', RUN_DIR)

# ----------------------------- shared model settings -----------------------------
NB, KIN = 4, 64
ENC_LAYERS, DEC_LAYERS = 3, 2
ENC_M, DEC_M = 16, 32
E_DESC, RB, RPROD, NMAX = 32, 4, 4, 3
PHYS_DIM, DD = 17, 11
PLACE = dict(KEEP=256, SGRID='seg3', RADIUS=3, ALPHA=0.25)          # walk-off-aware output tiles (chosen last run)
CFG = {'D64': dict(name='D64', D=64, HEADS=4, CS=8, **PLACE),
       'D96': dict(name='D96', D=96, HEADS=6, CS=12, **PLACE),
       'D128': dict(name='D128', D=128, HEADS=8, CS=16, **PLACE)}
CFG64_BAL = dict(name='D64', D=64, HEADS=4, CS=8, KEEP=256, RADIUS=2, SGRID='mid', ALPHA=0.0)   # chiN_balance FWM specialist
LR = {'D64': 1e-3, 'D96': 8e-4, 'D128': 7e-4}
WARMUP, EVAL_EVERY, PATIENCE, MIN_FRAC = 1000, 200, 40, 0.02
SGRIDS = {'mid': None, 'seg3': (0.0, 0.5, 1.0), 'seg5': (0.0, 0.25, 0.5, 0.75, 1.0)}
SGRID_T = {k: (None if v is None else torch.tensor(v, device=dev)) for k, v in SGRIDS.items()}
TAGS = ('sfg8264', 'fwmP')
PID = {'fwmP': 0, 'sfg8264': 1}

def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v if v is None or isinstance(v, (int, float, str, bool)) else str(v)

json.dump(_jsonable(dict(SEED=SEED, GEN_CONFIGS=GEN_CONFIGS, GEN_STEPS=GEN_STEPS, GEN_BATCH_PER=GEN_BATCH_PER,
                         SPEC_STEPS=SPEC_STEPS, SPEC_BATCH=SPEC_BATCH, CFG=CFG, LR=LR, PLACE=PLACE)),
          open(os.path.join(RUN_DIR, 'config.json'), 'w'), indent=1)
