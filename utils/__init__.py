"""Shared runtime helpers for the LEXICON entry points.

Only symbols used by the current Stage 1 / Stage 2 pipeline live here.
Unused v14-era helpers (argument parser, masking, wandb plotting, custom
schedulers, ...) were moved to legacy/utils_v14/.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

from utils.eval_metrics import Cal_IC_IR, RankIC, calc_ic, run_inference


def freeze(model):
    for param in model.parameters():
        param.requires_grad = False


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_root_dir():
    return Path(__file__).parent.parent
