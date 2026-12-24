"""
Random seeding and reproducibility utilities.

This module provides tools to ensure deterministic execution and
reproducibility across Python's built-in random module, NumPy and
PyTorch. It includes functions to globally set random seeds, configure
hardware determinism (CUDA and cuDNN algorithms) and initialize random
state generators for PyTorch DataLoaders. Additionally, it offers a
worker initialization routine to guarantee unique but predictable random
states across multi-process data loading workers.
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


def seed_worker(worker_id: int) -> None:
    """
    Initializes the random seeds for individual `DataLoader` worker
    processes.

    This function ensures that each background worker generates unique
    but deterministic random numbers, preventing identical data
    augmentations across different workers.

    Args:
        worker_id (int): The ID of the worker process (passed
            automatically by the PyTorch `DataLoader`).

    Returns:
        None: This function only initializes the random number
            generators.
    """

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
