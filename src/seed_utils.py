"""
Random seeding and reproducibility utilities.

This module provides tools to ensure deterministic execution and
reproducibility across Python's built-in random module, NumPy and
PyTorch. It includes functions to globally set random seeds, configure
hardware determinism (CUDA and cuDNN algorithms) and initialize random
state generators for PyTorch DataLoaders.
"""


import random

import torch
import numpy as np


def set_seed(
    seed: int = 1,
    determinism: bool = False,
    uninitialized_memory: bool = False
) -> torch._C.Generator:
    """
    Initializes all random state machines for reproducibility and
    creates a `Generator` for dataloaders.

    Args:
        seed (int): The seed number to enforce across all libraries.
        determinism (bool, optional): Set to `True` to enforce strict
            deterministic algorithms for reproducibility. Defaults to
            `False`.
        uninitialized_memory (bool, optional): Set to `True` to fill
            uninitialized memory, provided determinism is enabled as
            well. Defaults to `False`.

    Returns:
        torch.Generator: A random number generator object for data
            loading.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # True for Reproducibility
    torch.use_deterministic_algorithms(determinism, warn_only=True)

    # False for Reproducibility
    torch.backends.cudnn.benchmark = not determinism

    # True for Reproducibility
    torch.backends.cudnn.deterministic = determinism

    # If there is uninitialized memory: True for Reproducibility
    setattr(
        torch.utils.deterministic,
        'fill_uninitialized_memory',
        determinism and uninitialized_memory,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator
