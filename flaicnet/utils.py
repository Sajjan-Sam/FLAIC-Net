import math
import random

import numpy as np
import torch


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def warmup_cosine(optimizer, epochs, warmup=10):
    """Linear warm-up for `warmup` epochs, then cosine decay towards zero.
    Stepped once per epoch."""
    def factor(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (ep - warmup) / max(epochs - warmup, 1)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def to_uint8_rgb(t):
    return ((t.detach().cpu().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()


def to_uint8_gray(t):
    return ((t[0].detach().cpu().clamp(-1, 1) + 1) * 127.5).byte().numpy()
