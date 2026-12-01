import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)                       # Python built-in random
    np.random.seed(seed)                    # NumPy random
    torch.manual_seed(seed)                 # PyTorch CPU
    torch.cuda.manual_seed_all(seed)        # PyTorch all GPUs
    torch.backends.cudnn.deterministic = False  # Allow faster non-deterministic ops
    torch.backends.cudnn.benchmark = True       # Auto-tune best cuDNN algorithms