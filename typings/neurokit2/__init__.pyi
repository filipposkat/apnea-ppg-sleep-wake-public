"""Type stubs for the PPG and HR functions of neurokit2 module."""

from typing import Any

import numpy as np


def ppg_clean(
    ppg_signal: np.ndarray,
    sampling_rate: int|float,
    method: str = ...
) -> np.ndarray: ...

def ppg_findpeaks(
    ppg_cleaned: np.ndarray,
    sampling_rate: int|float,
    method: str = ...
) -> dict[str, Any]: ...

def signal_rate(
    peaks: np.ndarray,
    sampling_rate: int|float,
    desired_length: int = ...
) -> np.ndarray: ...
