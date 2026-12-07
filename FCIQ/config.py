"""Configuration (paths, hyperparameters, training protocol) and seeding.

Values can be overridden with FCIQ_* environment variables (see README)."""

import os, random
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Config
# -----------------------------
BASEPATH  = os.environ.get("FCIQ_BASEPATH", "results_mmoe")
DATA_GLOB = os.environ.get("FCIQ_GLOB", "FccIQ_Dataset/Lvl_*.csv")

# [R4] Seeds. 50 is the seed of the original paper run -> it is reproduced as the first run.
SEEDS = [int(s) for s in os.environ.get("FCIQ_SEEDS", "50,51,52,53,54").split(",")]
PLOT_SEED = SEEDS[0]           # detailed plots only for this seed
REFERENCE_MODEL = 'mmoe'       # paired tests: every model vs this one

# Model hyperparameters
HIDDEN_SIZE = 256
DROPOUT = 0.3
NUM_TASKS = 4
NUM_CLASSES = 2
NUM_EXPERTS = 4

# Training hyperparameters
BATCH_SIZE = 64
LR = 0.001
WD = 1e-5
EPOCHS = int(os.environ.get("FCIQ_EPOCHS", 300))
PATIENCE = None                # None = original protocol (no early stop). e.g. 30 to save time
N_STEPS = 35
FEATURES = ['RSRP', 'RSRQ', 'SINR']
REG_TARGETS = ['RSRP', 'RSRQ', 'SINR']
UNITS = {'RSRP': 'dBm', 'RSRQ': 'dB', 'SINR': 'dB'}
CLS_TARGET = 'lab_inf'

MODELS_TO_TRAIN = os.environ.get(
    "FCIQ_MODELS", "mmoe,hardsharing,stl,crossstitch,ple,attention").split(",")

# ── [v2] Training protocol — applied IDENTICALLY to every model ──
GRAD_CLIP = 1.0                # max grad-norm (LSTM stability); None = off
USE_SCHEDULER = True           # ReduceLROnPlateau on the selection metric
SCHED_FACTOR, SCHED_PATIENCE = 0.5, 10
# checkpoint selection on VALIDATION: 'total_loss' (original) | 'cls_loss' | 'macro_f1'
SELECT_ON = os.environ.get("FCIQ_SELECT_ON", "macro_f1")
TUNE_THRESHOLD = True          # decision threshold chosen on VALIDATION (never on test)
USE_POS_WEIGHT = os.environ.get("FCIQ_POS_WEIGHT", "0") == "1"   # BCE pos_weight = n_neg/n_pos (train)


PIN_MEMORY = torch.cuda.is_available()
MAPE_MIN_ABS_RATIO = 0.05      # MAPE/SMAPE only if min|y| >= 5% of max|y| and y one-signed




def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
