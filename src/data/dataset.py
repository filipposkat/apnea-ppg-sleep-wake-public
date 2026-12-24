"""
PyTorch Dataset utilities and custom samplers for MESA sleep data.

This module provides custom PyTorch `Dataset` implementations for
loading and preprocessing multi-channel physiological signals and sleep
or respiratory labels from HDF5 files. It includes a standard direct-
read dataset, an optimized RAM-caching dataset and a custom batch
sampler designed to localize data loading across limited subsets of
subjects to minimize disk I/O and cache thrashing.
"""


import os
from collections import defaultdict
from typing import cast, Iterator

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import Sampler


class SubjectChunkSampler(Sampler):
    """
    Custom PyTorch `Sampler` that batches data locally by subject
    chunks.

    This sampler organizes indices so that batches are constructed from
    a limited subset (chunk) of subjects at a time. This minimizes
    random disk I/O and RAM cache evictions by ensuring data is loaded
    only from a small number of subjects simultaneously before moving to
    the next chunk in the dataset.

    Attributes:
        batch_size (int): The number of sample/window indices yielded
            per batch.
        chunk_size (int): The number of subjects grouped into a single
            processing chunk.
        shuffle (bool): Whether to shuffle the subject order and the
            internal window order within each chunk.
        generator (torch.Generator | None): The PyTorch random number
            generator used for shuffling.
        num_windows (int): The total number of windows across the entire
            dataset map.
        subject_indices (dict[str, list[int]]): A mapping of subject IDs
            to lists of their corresponding dataset window indices.
        subject_ids (list[str]): A list of unique subject IDs present in
            the dataset.
    """

    def __init__(
        self, 
        window_map: list[tuple[str, int, int]], 
        batch_size: int, 
        chunk_size: int = 10,
        shuffle: bool = True,
        generator: torch.Generator | None = None
    ) -> None:
        """
        Initializes the `SubjectChunkSampler`.

        Parses the dataset's `window_map` to build a localized index
        mapping for every subject.

        Args:
            window_map (list[tuple[str, int, int]]): A list where each
                tuple represents a window containing the subject ID,
                start index and end index.
            batch_size (int): The number of samples/windows per batch.
            chunk_size (int, optional): The number of subjects to load
                and sample from simultaneously. Defaults to `10`.
            shuffle (bool, optional): Whether to randomize the subject
                processing order and window sampling. Defaults to
                `True`.
            generator (torch.Generator | None, optional): An optional
                random number generator for reproducibility. Defaults to
                `None`.
        """

        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.shuffle = shuffle
        self.generator = generator
        self.num_windows = len(window_map)
        
        self.subject_indices: dict[str, list[int]] = defaultdict(list)
        for idx, (subject_id, _, _) in enumerate(window_map):
            self.subject_indices[subject_id].append(idx)
            
        self.subject_ids = list(self.subject_indices.keys())

    def __iter__(self) -> Iterator[list[int]]:
        """
        Yields batches of indices localized to subject chunks.

        If shuffling is enabled, randomizes the order of subjects and
        the order of windows within each chunk before yielding them in
        sizes defined by `batch_size`.

        Yields:
            Iterator[list[int]]: A batch of window indices.
        """

        if self.shuffle:
            if self.generator is None:
                seed = int(torch.empty((), dtype=torch.int64).random_().item())
                generator = torch.Generator().manual_seed(seed)
            else:
                generator = self.generator

            subject_random_indices = torch.randperm(
                len(self.subject_ids),
                generator=generator
            ).tolist()

            shuffled_subjects = [
                self.subject_ids[i]
                for i in subject_random_indices
            ]
        else:
            shuffled_subjects = self.subject_ids

        for i in range(0, len(shuffled_subjects), self.chunk_size):
            chunk_subjects = shuffled_subjects[i : i + self.chunk_size]
            
            chunk_indices = []
            for subject in chunk_subjects:
                chunk_indices.extend(self.subject_indices[subject])
                
            if self.shuffle:
                window_random_indices = torch.randperm(
                    len(chunk_indices),
                    generator=generator
                ).tolist()

                chunk_indices = [
                    chunk_indices[idx]
                    for idx in window_random_indices
                ]
                
            for j in range(0, len(chunk_indices), self.batch_size):
                yield chunk_indices[j : j + self.batch_size]

    def __len__(self) -> int:
        """
        Returns the total number of batches in the sampler.

        Returns:
            int: The total number of batches.
        """

        return self.num_windows // self.batch_size


class MesaDatasetOptimized(Dataset):
    """
    RAM-caching PyTorch `Dataset` for loading MESA subject data.

    This dataset caches entire subjects into RAM upon first access to
    eliminate repeated disk reads during training. Initially all subject
    recordings are mapped into uniform windows. Then, for every window
    call, the dataset checks if the subject is loaded into RAM. If not,
    it loads the entire subject recording from the appropriate HDF5
    file, normalizes the data channels, downsamples the label and
    `'OxStatus'` channels and computes `'OxStatus_weights'`. Finally,
    it slices the specific requested window from the cache and applies
    padding if it is a tail window. The goal of this dataset is to
    minimize `.hdf5` file reads, thus decreasing total runtime. In order
    for this speed-up to be achieved, the dataset needs to be used in
    combination with the [`SubjectChunkSampler`][SubjectChunkSampler]
    class.

    Attributes:
        hdf5_dir (str): Directory containing the subject `.hdf5` files.
        subject_ids (list[str]): List of subject IDs to process.
        norm_stats (dict[str, dict[str, float]]): Normalization
            statistics (median and IQR) used for scaling data channels.
        data_channels (list[str]): Names of the input data channels.
        label_channels (list[str]): Names of the target label channels.
        window_size_sec (float): Size of the extracted windows in
            seconds.
        step_size_sec (float): Stride between consecutive windows in
            seconds. Determines window overlap.
        downsample_factor (int): Factor by which label and `'OxStatus'`
            channels are downsampled to match the model output.
        subject_cache (dict[str, dict[str, np.ndarray]]): In-memory
            dictionary storing loaded and preprocessed subject signals.
        max_cache_size (int): Maximum number of subjects stored in RAM
            simultaneously before old subjects are evicted.
        weight_lookup (np.ndarray): Array mapping `'OxStatus'` values to
            their corresponding loss multipliers.
        window_map (list[tuple[str, int, int]]): Global list of all
            extracted windows `(subject_id, start_idx, end_idx)`.
        fs (float): The sampling frequency of stored subject signals.
        window_size_samples (int): Target length of full-resolution
            data windows in samples.
        step_size_samples (int): Stride between consecutive
            full-resolution data windows in samples.
        downsampled_window_size (int): Target length of downsampled
            label, `'OxStatus'` and weight windows in samples.
    """

    def __init__(
        self,
        hdf5_dir: str,
        subject_ids: list[str],
        norm_stats: dict[str, dict[str, float]],
        data_channels: list[str] = ['Pleth', 'HR_estimated'],
        label_channels: list[str] = ['Sleep_stages', 'Resp_events'],
        ox_status_weights: dict[int, float] | None = None,
        window_size_sec: float = 300,
        step_size_sec: float = 0.9 * 300,
        downsample_factor: int = 30,
        max_cache_size: int = 15,
    ) -> None:
        """
        Initializes the `MesaDatasetOptimized` class.

        Constructs the global window mapping by inspecting the lengths
        and sampling rates of the underlying HDF5 files. Also formulates
        the `'OxStatus'` weight lookup array and calculates the sample
        size of the downsampled windows.

        Args:
            hdf5_dir (str): Directory containing the `.hdf5` files.
            subject_ids (list[str]): List of subject IDs to include.
            norm_stats (dict[str, dict[str, float]]): Median and IQR
                statistics for normalizing data channels.
            data_channels (list[str], optional): List of `.hdf5` file
                data channel names to include. Defaults to `['Pleth',
                'HR_estimated']`.
            label_channels (list[str], optional): List of label channel
                names. Defaults to `['Sleep_stages', 'Resp_events']`.
            ox_status_weights (dict[int, float] | None, optional):
                Mapping from `'OxStatus'` values to sample weights. If
                `None`, applies the default weights `{0: 1.0, 1: 0.2,
                2: 0.0, 3: 0.0}`. Defaults to `None`.
            window_size_sec (float, optional): The length of each window
                in seconds. Defaults to `300`.
            step_size_sec (float, optional): The stride between
                consecutive windows in seconds. Determines how much
                consecutive windows overlap. Defaults to `270.0`.
            downsample_factor (int, optional): The factor to downsample
                labels and `'OxStatus'`. Defaults to `30`.
            max_cache_size (int, optional): Maximum number of subjects
                to cache in RAM. Defaults to `15`.
        """

        self.hdf5_dir = hdf5_dir
        self.subject_ids = subject_ids
        self.norm_stats = norm_stats
        self.data_channels = data_channels
        self.label_channels = label_channels
        self.window_size_sec = window_size_sec
        self.step_size_sec = step_size_sec
        self.downsample_factor = downsample_factor

        self.subject_cache: dict[str, dict[str, np.ndarray]] = {}
        self.max_cache_size = max_cache_size 

        ox_status_weights = ox_status_weights or {
            0: 1.0,  # Good
            1: 0.2,  # Marginal
            2: 0.0,  # Poor
            3: 0.0   # Sensor Off
        }

        max_val = max(ox_status_weights.keys())
        self.weight_lookup = np.zeros(max_val + 1, dtype=np.float32)
        
        for status, weight in ox_status_weights.items():
            self.weight_lookup[status] = weight

        self.window_map: list[tuple[str, int, int]] = []

        for subject_id in self.subject_ids:
            file_path = os.path.join(self.hdf5_dir, f'{subject_id}.hdf5')

            with h5py.File(file_path, 'r', rdcc_nbytes=0) as file:
                reference_signal = cast(
                    h5py.Dataset, file[self.data_channels[0]]
                )
                signal_length = reference_signal.shape[0]
                fs = reference_signal.attrs['fs']

            window_size_samples = int(window_size_sec * fs)
            step_size_samples = int(step_size_sec * fs)

            start_idx = 0
            while start_idx < signal_length:
                end_idx = min(start_idx + window_size_samples, signal_length)
                self.window_map.append((subject_id, start_idx, end_idx))

                if end_idx == signal_length:
                    break

                start_idx += step_size_samples

        self.fs = float(fs)
        self.window_size_samples = window_size_samples
        self.step_size_samples = step_size_samples
        self.downsampled_window_size = (
            window_size_samples // self.downsample_factor
        )

    def _load_subject_to_ram(self, subject_id: str) -> dict[str, np.ndarray]:
        """
        PRIVATE function that loads into RAM and preprocesses all
        required channels for a subject .

        Reads the raw HDF5 signals, applies median/IQR normalization to
        data channels, downsamples label channels and maps `'OxStatus'`
        values to their corresponding `float` weights.

        Args:
            subject_id (str): The ID of the subject to load.

        Returns:
            dict[str, np.ndarray]: A dictionary containing the fully
                preprocessed full-length signals for the subject.
        """

        file_path = os.path.join(self.hdf5_dir, f'{subject_id}.hdf5')
        subject_data: dict[str, np.ndarray] = {}
        
        with h5py.File(file_path, 'r', rdcc_nbytes=0) as file:

            for data_channel in self.data_channels:
                data_signal = cast(h5py.Dataset, file[data_channel])[:]

                data_signal -= self.norm_stats[data_channel]['median']
                data_signal /= self.norm_stats[data_channel]['iqr']

                subject_data[data_channel] = data_signal
                
            for label_channel in self.label_channels:
                label_signal = cast(
                    h5py.Dataset,
                    file[label_channel]
                )[::self.downsample_factor]

                subject_data[label_channel] = label_signal.astype(np.int64)

            ox_status = cast(
                h5py.Dataset,
                file['OxStatus']
            )[::self.downsample_factor].astype(np.int64)

            subject_data['OxStatus'] = ox_status
            subject_data['OxStatus_weights'] = self.weight_lookup[ox_status]
            
        return subject_data

    def __len__(self) -> int:
        """
        Returns the total number of extracted windows in the dataset.

        Returns:
            int: The total number of mapped windows.
        """

        return len(self.window_map)

    def __getitem__(self, idx: int) -> dict[str, str | int | torch.Tensor]:
        """
        Retrieves a preprocessed window of data from the RAM cache.

        If the required subject is not currently in the cache, it is
        loaded from disk, evicting the oldest subject should the cache
        be full. Then it slices the arrays for the specified window and
        pads tail windows using `0.0` for inputs/weights and `-1` for
        labels and `'OxStatus'` to maintain uniform tensor shapes across
        the batch.

        Args:
            idx (int): The global dataset index of the window to
                retrieve.

        Returns:
            dict[str, str | int | torch.Tensor]: A dictionary containing
                the subject ID, start/end indices and the preprocessed
                `Tensor` data for all input, label, `'OxStatus'` and
                weight channels.
        """

        subject_id, start_idx, end_idx = self.window_map[idx]
        
        if subject_id not in self.subject_cache:
            if len(self.subject_cache) >= self.max_cache_size:
                self.subject_cache.pop(next(iter(self.subject_cache)))
                
            self.subject_cache[subject_id] = self._load_subject_to_ram(
                subject_id
            )
            
        cached_subject = self.subject_cache[subject_id]
        
        output_dict: dict[str, str | int | torch.Tensor] = {
            'Subject_ID': subject_id,
            'start_idx': start_idx,
            'end_idx': end_idx
        }

        pad_len = self.window_size_samples - (end_idx - start_idx)

        for data_channel in self.data_channels:
            data_tensor = torch.from_numpy(
                cached_subject[data_channel][start_idx:end_idx]
            )

            if pad_len > 0:
                data_tensor = F.pad(data_tensor, (0, pad_len), value=0.0)

            output_dict[data_channel] = data_tensor

        label_start = start_idx // self.downsample_factor
        label_end = (
            (end_idx + self.downsample_factor - 1) 
            // self.downsample_factor
        )
        label_pad_len = (
            self.downsampled_window_size - (label_end - label_start)
        )

        for label_channel in self.label_channels:
            label_tensor = torch.from_numpy(
                cached_subject[label_channel][label_start:label_end]
            )

            if label_pad_len > 0:
                label_tensor = F.pad(
                    label_tensor,
                    (0, label_pad_len),
                    value=-1
                )

            output_dict[label_channel] = label_tensor
            
        weight_tensor = torch.from_numpy(
            cached_subject['OxStatus_weights'][label_start:label_end]
        )
        ox_status_tensor = torch.from_numpy(
            cached_subject['OxStatus'][label_start:label_end]
        )

        if label_pad_len > 0:
            weight_tensor = F.pad(weight_tensor, (0, label_pad_len), value=0.0)
            ox_status_tensor = F.pad(
                ox_status_tensor,
                (0, label_pad_len),
                value=-1
            )

        output_dict['OxStatus_weights'] = weight_tensor
        output_dict['OxStatus'] = ox_status_tensor

        return output_dict


class MesaDataset(Dataset):
    """
    Direct-read PyTorch `Dataset` for loading MESA subject data.

    This dataset reads directly from disk for every sample access.
    Initially all subject recordings are mapped into uniform windows.
    Then, for every window call, the dataset loads the corresponding
    subject data from the appropriate HDF5 file, performs the necessary
    operations (normalization and padding), downsamples the label and
    `'OxStatus'` channels to match the prediction resolution of the
    model and maps `'OxStatus'` values to `'OxStatus_weights'`.

    Attributes:
        hdf5_dir (str): Directory containing the subject `.hdf5` files.
        subject_ids (list[str]): List of subject IDs to process.
        norm_stats (dict[str, dict[str, float]]): Normalization
            statistics (median and IQR) used for scaling data channels.
        data_channels (list[str]): Names of the input data channels.
        label_channels (list[str]): Names of the target label channels.
        window_size_sec (float): Size of the extracted windows in
            seconds.
        step_size_sec (float): Stride between consecutive windows in
            seconds. Determines window overlap.
        downsample_factor (int): Factor by which label and `'OxStatus'`
            channels are downsampled to match the model output.
        weight_lookup (np.ndarray): Array mapping `'OxStatus'` values to
            their corresponding loss multipliers.
        window_map (list[tuple[str, int, int]]): Global list of all
            extracted windows `(subject_id, start_idx, end_idx)`.
        fs (float): The sampling frequency of stored subject signals.
        window_size_samples (int): Target length of full-resolution
            data windows in samples.
        step_size_samples (int): Stride between consecutive
            full-resolution data windows in samples.
        downsampled_window_size (int): Target length of downsampled
            label, `'OxStatus'` and weight windows in samples.
    """

    def __init__(
        self,
        hdf5_dir: str,
        subject_ids: list[str],
        norm_stats: dict[str, dict[str, float]],
        data_channels: list[str] = ['Pleth', 'HR_estimated'],
        label_channels: list[str] = ['Sleep_stages', 'Resp_events'],
        ox_status_weights: dict[int, float] | None = None,
        window_size_sec: float = 300,
        step_size_sec: float = 0.9 * 300,
        downsample_factor: int = 30
    ) -> None:
        """
        Initializes the `MesaDataset` class.

        Constructs the global window mapping by inspecting the lengths
        and sampling rates of the underlying HDF5 files. Also formulates
        the `'OxStatus'` weight lookup array and calculates the sample
        size of the downsampled windows.

        Args:
            hdf5_dir (str): Directory containing the `.hdf5` files.
            subject_ids (list[str]): List of subject IDs to include.
            norm_stats (dict[str, dict[str, float]]): Median and IQR
                statistics for normalizing data channels.
            data_channels (list[str], optional): List of `.hdf5` file
                data channel names to include. Defaults to `['Pleth',
                'HR_estimated']`.
            label_channels (list[str], optional): List of `.hdf5` file
                label channel names to include. Defaults to
                `['Sleep_stages', 'Resp_events']`.
            ox_status_weights (dict[int, float] | None, optional):
                Mapping from `'OxStatus'` values to sample weights. If
                `None`, applies the default weights `{0: 1.0, 1: 0.2,
                2: 0.0, 3: 0.0}`. Defaults to `None`.
            window_size_sec (float, optional): The length of each window
                in seconds. Defaults to `300`.
            step_size_sec (float, optional): The stride between
                consecutive windows in seconds. Determines how much
                consecutive windows overlap. Defaults to `270.0`.
            downsample_factor (int, optional): The factor to downsample
                labels and `'OxStatus'`. Defaults to `30`.
        """

        self.hdf5_dir = hdf5_dir
        self.subject_ids = subject_ids
        self.norm_stats = norm_stats
        self.data_channels = data_channels
        self.label_channels = label_channels
        self.window_size_sec = window_size_sec
        self.step_size_sec = step_size_sec
        self.downsample_factor = downsample_factor

        ox_status_weights = ox_status_weights or {
            0: 1.0,  # Good
            1: 0.2,  # Marginal
            2: 0.0,  # Poor
            3: 0.0   # Sensor Off
        }

        max_val = max(ox_status_weights.keys())
        self.weight_lookup = np.zeros(max_val + 1, dtype=np.float32)
        for status, weight in ox_status_weights.items():
            self.weight_lookup[status] = weight

        self.window_map: list[tuple[str, int, int]] = []

        for subject_id in self.subject_ids:
            file_path = os.path.join(self.hdf5_dir, f'{subject_id}.hdf5')

            with h5py.File(file_path, 'r', rdcc_nbytes=0) as file:
                reference_signal = cast(
                    h5py.Dataset, file[self.data_channels[0]]
                )
                signal_length = reference_signal.shape[0]
                fs = reference_signal.attrs['fs']

            window_size_samples = int(window_size_sec * fs)
            step_size_samples = int(step_size_sec * fs)

            start_idx = 0
            while start_idx < signal_length:
                end_idx = min(start_idx + window_size_samples, signal_length)
                self.window_map.append((subject_id, start_idx, end_idx))

                if end_idx == signal_length:
                    break

                start_idx += step_size_samples

        self.fs = float(fs)
        self.window_size_samples = window_size_samples
        self.step_size_samples = step_size_samples
        self.downsampled_window_size = (
            window_size_samples // self.downsample_factor
        )

    def __len__(self) -> int:
        """
        Returns the total number of extracted windows in the dataset.

        Returns:
            int: The total number of mapped windows.
        """

        return len(self.window_map)

    def __getitem__(self, idx: int) -> dict[str, str | int | torch.Tensor]:
        """
        Retrieves and preprocesses a specific window from disk.

        Opens the corresponding HDF5 file, extracts the exact window
        slice, applies median/IQR normalization to data channels,
        downsamples the labels and `'OxStatus'` channel and converts
        `'OxStatus'` values into loss multipliers. Smaller tail-end
        windows are padded with `0.0` for inputs/weights and `-1` for
        labels and `'OxStatus'`.

        Args:
            idx (int): The global dataset index of the window to
                retrieve.

        Returns:
            dict[str, str | int | torch.Tensor]: A dictionary containing
                the subject ID, start/end indices and the preprocessed
                `Tensor` data for all input, label, `'OxStatus'` and
                weight channels.
        """

        subject_id, start_idx, end_idx = self.window_map[idx]
        file_path = os.path.join(self.hdf5_dir, f'{subject_id}.hdf5')

        output_dict: dict[str, str | int | torch.Tensor] = {
            'Subject_ID': subject_id,
            'start_idx': start_idx,
            'end_idx': end_idx
        }

        pad_len = self.window_size_samples - (end_idx - start_idx)

        with h5py.File(file_path, 'r', rdcc_nbytes=0) as file:
            for data_channel in self.data_channels:
                data_signal = cast(
                    h5py.Dataset,
                    file[data_channel]
                )[start_idx:end_idx]

                data_signal -= self.norm_stats[data_channel]['median']
                data_signal /= self.norm_stats[data_channel]['iqr']

                data_tensor = torch.from_numpy(data_signal)

                if pad_len > 0:
                    data_tensor = F.pad(data_tensor, (0, pad_len), value=0.0)

                output_dict[data_channel] = data_tensor

            for label_channel in self.label_channels:
                label_signal = cast(
                    h5py.Dataset,
                    file[label_channel]
                )[start_idx:end_idx:self.downsample_factor]

                label_downsampled = np.ascontiguousarray(
                    label_signal, dtype=np.int64
                )

                label_tensor = torch.from_numpy(label_downsampled)

                if pad_len > 0:
                    label_pad_len = (
                        self.downsampled_window_size - label_tensor.shape[0]
                    )
                    label_tensor = F.pad(
                        label_tensor, (0, label_pad_len), value=-1
                    )

                output_dict[label_channel] = label_tensor

            ox_status = cast(
                h5py.Dataset,
                file['OxStatus']
            )[start_idx:end_idx:self.downsample_factor].astype(np.int64)

        ox_status_tensor = torch.from_numpy(ox_status)

        sample_weights = self.weight_lookup[ox_status]
        weight_tensor = torch.from_numpy(sample_weights)

        if pad_len > 0:
            ox_status_pad_len = (
                self.downsampled_window_size - ox_status_tensor.shape[0]
            )
            ox_status_tensor = F.pad(
                ox_status_tensor, (0, ox_status_pad_len), value=-1
            )
            weight_tensor = F.pad(
                weight_tensor, (0, ox_status_pad_len), value=0.0
            )

        output_dict['OxStatus'] = ox_status_tensor
        output_dict['OxStatus_weights'] = weight_tensor

        return output_dict
