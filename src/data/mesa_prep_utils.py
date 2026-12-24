"""
Data preparation pipeline for the MESA dataset.

This module provides tools to transform raw MESA dataset files (EDF
signals and XML annotations) into synchronized, machine-learning-ready
HDF5 datasets. The pipeline handles:
- Pairing available raw EDF and XML files.
- Extracting EDF signals (e.g. PPG and Oximetry Status).
- Extracting HR from PPG signals.
- Patching missing ground-truth HR data using estimated HR.
- Resampling signals to a uniform temporal resolution.
- Parsing and synchronizing sleep stages and respiratory events from
  XML annotations files.
- Trimming leading/trailing signal artifacts and flatlines.
- Exporting the processed multidimensional data to a compressed HDF5
  format.

It includes both underlying utility functions and a high-level 
multiprocessing-enabled function for efficient bulk dataset conversion.
"""


import os
import concurrent.futures
import xml.etree.ElementTree as ET
from typing import Literal

import h5py
import pyedflib
import neurokit2 as nk
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.interpolate import PchipInterpolator, BSpline


InterpMethod = Literal[
    'linear',
    'nearest',
    'nearest-up',
    'zero',
    'slinear',
    'quadratic',
    'cubic',
    'previous',
    'next',
    'pchip'
]

RESP_CLASS_MAPPING = {
    'Central apnea|Central Apnea': 1,
    'Obstructive apnea|Obstructive Apnea': 2,
    'Hypopnea|Hypopnea': 3,
    'SpO2 desaturation|SpO2 desaturation': 4,
    'SpO2 artifact|SpO2 artifact': -1,
    'Unsure|Unsure': -1,
}

SPLINE_ORDER_MAPPING = {'zero': 0, 'slinear': 1, 'quadratic': 2, 'cubic': 3}

EDF_EXTRACTED_CHANNELS = ['Pleth', 'OxStatus', 'HR']

TARGET_SIGNALS = [
    'Pleth',
    'HR',
    'HR_estimated',
    'OxStatus',
    'Sleep_stages',
    'Resp_events'
]


def create_dataset_dataframe(
    edf_dir: str,
    xml_dir: str,
    output_csv_path: str | None = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Scans directories to match MESA dataset EDF and XML files, saving
    the pairs to a CSV.

    This function searches the specified directories for `.edf` and
    `.xml` files, extracts the unique subject ID from the filenames and
    verifies that both the signal (EDF) and annotation (XML) files exist
    for each subject. It then registers these valid pairs into a Pandas
    `DataFrame` and optionally saves it to specified output directory.

    Args:
        edf_dir (str): The directory path containing the `.edf` files.
        xml_dir (str): The directory path containing the `.xml`
            annotation files.
        output_csv_path (str | None, optional): The path to save the
            resulting `.csv` file. Defaults to `None`.
        verbose (bool, optional): Set to `False` for minimal printed
            messages. Defaults to `True`.

    Returns:
        pd.DataFrame: A `DataFrame` containing the matched pairs with
            columns `['Subject_ID', 'EDF_Path', 'XML_Path']`.
    """

    line_len = 68

    p = (print, lambda *args, **kwargs: None)[not verbose]

    edf_files = sorted([
        entry.path for entry in os.scandir(edf_dir)
        if entry.name.endswith('.edf')
    ])
    xml_files = [
        entry.path for entry in os.scandir(xml_dir)
        if entry.name.endswith('.xml')
    ]

    p(' Dataframe Creation '.center(line_len, '='))
    p(f'\nFound {len(edf_files)} EDF files.')
    p(f'Found {len(xml_files)} XML files.\n')

    print('Pairing EDF and XML files...')

    
    valid_pairs = []

    for edf_path in tqdm(edf_files, desc='EDFs paired', ncols=line_len):

        filename = os.path.basename(edf_path)
        subject_id = filename.replace('mesa-sleep-', '').replace('.edf', '')

        xml_name = f'mesa-sleep-{subject_id}-nsrr.xml'
        xml_path = os.path.join(xml_dir, xml_name)

        if os.path.exists(xml_path):

            edf_path = edf_path.replace('\\', '/')
            xml_path = xml_path.replace('\\', '/')

            valid_pairs.append({
                'Subject_ID': subject_id,
                'EDF_path': edf_path,
                'XML_path': xml_path
            })

    df = pd.DataFrame(valid_pairs)
    total_subjects = len(df)
    print(f'\nFound {total_subjects} valid EDF-XML pairs.')
    p('\n' + '='*line_len)

    if output_csv_path:
        df.to_csv(output_csv_path, index=False)

    return df


def extract_edf_signals(
    edf_path: str,
    edf_channels: list[str]
) -> dict[str, tuple[np.ndarray, float]]:
    """
    Extracts the requested channels of an `.edf` file and their
    corresponding sampling frequencies.

    This function opens an EDF recording, verifies that the requested
    channels exist within the file and extracts the physical signal
    arrays along with their corresponding sampling rates.

    Args:
        edf_path (str): The file path to the EDF recording.
        edf_channels (list[str]): A list of edf channel names to
            extract.

    Returns:
        dict[str, tuple[np.ndarray, float]]: A dictionary containing
            the extracted signals and their sampling frequencies.
            The keys are the channel names and the values are tuples
            containing the 1D signal array and its sampling frequency in
            Hz.
    """

    extracted_signals = {}
    n_channels = len(edf_channels)

    with pyedflib.EdfReader(edf_path) as recording:

        signal_labels = recording.getSignalLabels()

        for i in range(n_channels):

            channel = edf_channels[i]
            channel_idx = signal_labels.index(channel)

            signal = recording.readSignal(channel_idx)
            signal_fs = recording.getSampleFrequency(channel_idx)

            extracted_signals[channel] = (signal, signal_fs)

    return extracted_signals


def extract_hr(
    pleth: np.ndarray,
    fs: float,
    output_hr_name: str = 'HR_estimated',
    return_clean_ppg: bool = False
) -> dict[str, tuple[np.ndarray, float]]:
    """
    Filters the input PPG signal and a extracts the Heart Rate (HR)
    signal.

    This function cleans the input PPG signal using a 0.5Hz - 8Hz
    Bandpass Butterworth filter and finds the peaks of the filtered
    signal to extract the HR signal. Optionally, the cleaned PPG signal
    can be returned as well.

    Args:
        pleth (np.ndarray): The 1D PPG signal from which HR is
            extracted.
        fs (float): The sampling frequency of the PPG signal in Hz.
        output_hr_name (str, optional): The dictionary key used for the
            output HR signal. Defaults to `'HR_estimated'`.
        return_clean_ppg (bool, optional): If set to `True`, the
            filtered PPG signal is returned in the dictionary as well.
            Defaults to `False`.

    Returns:
        dict[str, tuple[np.ndarray, float]]: A dictionary containing the
            extracted HR signal and its corresponding fs under the
            specified `output_hr_name` key. If `return_clean_ppg` is set
            `True`, the `dict` also contains the cleaned PPG under the
            key `'Pleth_clean'`.
    """

    pleth_clean = nk.ppg_clean(pleth, sampling_rate=fs, method='elgendi')
    info = nk.ppg_findpeaks(pleth_clean, sampling_rate=fs, method='elgendi')

    hr = nk.signal_rate(
        info['PPG_Peaks'],
        sampling_rate=fs,
        desired_length=len(pleth)
    )
    hr = np.nan_to_num(hr, nan=0.0, copy=False)

    output_signals = {output_hr_name: (hr.astype(np.float32), fs)}

    if return_clean_ppg:
        output_signals['Pleth_clean'] = (pleth_clean.astype(np.float32), fs)

    return output_signals


def resample_signal(
    signal: np.ndarray,
    target_length: int,
    method: InterpMethod = 'previous'
) -> np.ndarray:
    """
    Resamples a 1D signal to match a target length using time-based
    interpolation.

    This function upsamples or downsamples an array to match a target
    length. It supports different interpolation methods to handle both
    discrete categorical labels and continuous physiological data.

    Args:
        signal (np.ndarray): The 1D input array to be resampled.
        target_length (int): The target length of the output array.
        method (InterpMethod, optional): The interpolation technique to
            use. Accepted values include:
            - `'previous'`, `'next'`, `'zero'` `'nearest'`,
              `'nearest-up'`: Step interpolations. Ideal for discrete
              categorical values (e.g. `'OxStatus'`).
            - `'pchip'`: "Piecewise Cubic Hermite Interpolating
              Polynomial" which is a shape-preserving piecewise cubic
              interpolation. Ideal for continuous signals (e.g. HR) as
              it prevents overshoots.
            - `'linear'`, `'slinear'`: Standard 1st-order interpolation.
            - `'quadratic'`, `'cubic'`: 2nd and 3rd-order spline
              interpolations.
            Defaults to `'previous'`.

    Returns:
        np.ndarray: The resampled 1D array.
    """

    interpolator: PchipInterpolator | BSpline

    signal_length = len(signal)

    if signal_length == target_length:
        return signal.copy()

    if method == 'previous':
        indices = np.floor(
            np.linspace(0, signal_length - 1, target_length)
        ).astype(np.int32)
        return signal[indices]
    
    elif method == 'pchip':
        signal_time = np.linspace(0, 1, signal_length)
        target_time = np.linspace(0, 1, target_length)
        
        interpolator = PchipInterpolator(signal_time, signal)
        resampled_signal = interpolator(target_time)
        
        return resampled_signal.astype(signal.dtype)

    elif method == 'next':
        indices = np.ceil(
            np.linspace(0, signal_length - 1, target_length)
        ).astype(np.int32)
        return signal[indices]

    elif method == 'nearest':
        indices = np.round(
            np.linspace(0, signal_length - 1, target_length)
        ).astype(np.int32)
        return signal[indices]

    elif method == 'nearest-up':
        indices = np.floor(
            np.linspace(0, signal_length - 1, target_length) + 0.5
        ).astype(np.int32)
        return signal[indices]

    elif method == 'linear':
        signal_time = np.linspace(0, 1, signal_length)
        target_time = np.linspace(0, 1, target_length)
        resampled_signal = np.interp(target_time, signal_time, signal)
        return resampled_signal.astype(signal.dtype)

    else:
        # Method is 'zero', 'slinear', 'quadratic' or 'cubic'
        from scipy.interpolate import make_interp_spline

        signal_time = np.linspace(0, 1, signal_length)
        target_time = np.linspace(0, 1, target_length)

        k = SPLINE_ORDER_MAPPING.get(method, 1)

        interpolator = make_interp_spline(signal_time, signal, k=k)
        resampled_signal = interpolator(target_time)

        return resampled_signal.astype(signal.dtype)


def resample_and_patch_hr(
    hr_gt: np.ndarray,
    hr_estimated: np.ndarray,
    target_length: int,
    interp_method: InterpMethod = 'pchip'
) -> np.ndarray:
    """
    Resamples the ground-truth HR signal and patches zero gaps using an
    estimated HR signal.

    This function identifies gaps (zeros) in the ground-truth Heart
    Rate signal, temporarily interpolates over them for continuous
    resampling to the target length using
    [`resample_signal()`][resample_signal] and finally replaces the
    original gap locations in the upsampled signal with values from the
    provided estimated HR signal.

    Args:
        hr_gt (np.ndarray): The 1D ground-truth HR signal.
        hr_estimated (np.ndarray): The 1D estimated HR signal. It must
            already match the `target_length`.
        target_length (int): The target length of the output array.
        interp_method (InterpMethod, optional): The interpolation method
            used for resampling the valid HR values. Defaults to
            `'pchip'`.

    Returns:
        np.ndarray: The resampled and patched 1D HR array.
    """

    gap_mask = (hr_gt == 0)

    if gap_mask.all():
        return hr_estimated.copy()

    gap_mask_upsampled = resample_signal(gap_mask, target_length, 'previous')

    valid_indices = np.where(~gap_mask)[0]
    valid_values = hr_gt[~gap_mask]
    all_indices = np.arange(len(hr_gt))
    
    hr_gt_continuous = np.interp(all_indices, valid_indices, valid_values)

    hr_gt_resampled = resample_signal(
        hr_gt_continuous, 
        target_length, 
        interp_method
    )

    hr_gt_resampled[gap_mask_upsampled] = hr_estimated[gap_mask_upsampled]

    return hr_gt_resampled.astype(hr_gt.dtype)


def extract_sleep_stages(
    xml_path: str,
    target_length: int,
    target_fs: float
) -> np.ndarray:
    """
    Parses a MESA dataset XML annotation file and maps Awake/Asleep
    stages to a synchronized temporal array.

    This function reads the scored sleep stages (Awake=0, N1=1, N2=2,
    N3-4=3, REM=5) from an NSRR formatted XML file. It converts the
    start times and durations into array indices based on the provided
    sampling frequency and broadcasts the `'Sleep'` values (`'1'`) into
    a pre-allocated zero-array (all `'Wake'`).

    Args:
        xml_path (str): The file path to the subject's `.xml` annotation
            file.
        target_length (int): The target length of the output array in
            samples.
        target_fs (float): The sampling frequency of the target signal
            in Hz.

    Returns:
        np.ndarray: A 1D NumPy array of shape `(target_length,)` and
            dtype `int8`, where each index corresponds to either
            `'Sleep (1)'` or `'Wake (0)'` at that specific
            timestep.
    """

    sleep_stages = np.zeros(target_length, dtype=np.int8)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    for event in root.findall('ScoredEvents/ScoredEvent'):

        event_type = event.find('EventType')

        if event_type is not None and event_type.text=='Stages|Stages':
            concept = event.find('EventConcept')

            if concept is None or concept.text is None:
                continue

            stage_val = concept.text[-1]

            if stage_val == '0':
                continue

            start_node = event.find('Start')
            duration_node = event.find('Duration')

            if (
                start_node is None
                or start_node.text is None
                or duration_node is None
                or duration_node.text is None
            ):
                continue

            start_time = float(start_node.text)
            duration = float(duration_node.text)

            start_idx = round(target_fs * start_time)
            end_idx = round(target_fs * (start_time+duration))

            sleep_stages[start_idx:end_idx] = 1

    return sleep_stages

    
def extract_resp_event_classes(
    xml_path: str,
    target_length: int,
    target_fs: float
) -> np.ndarray:
    """
    Parses a MESA dataset XML annotation file and maps the respiratory
    event classes to a synchronized temporal array.

    This function reads the scored sleep respiratory events from an NSRR
    formatted XML file. It converts the start times and durations into
    array indices based on the provided sampling frequency and assigns
    the appropriate class `{0: 'Normal Breathing', 1: 'Central Apnea',
    2: 'Obstructive Apnea', 3: 'Hypopnea', 4: 'SpO2 desaturation',
    -1: 'Ignore (Unsure / SpO2 artifact)'}` into a pre-allocated
    zero-array (all `'Normal Breathing (0)'`) with class priority
    `'1' > '2' > '3' > '4' > '-1'`.

    Args:
        xml_path (str): The file path to the subject's `.xml` annotation
            file.
        target_length (int): The target length of the output array in
            samples.
        target_fs (float): The sampling frequency of the target signal
            in Hz.

    Returns:
        np.ndarray: A 1D NumPy array of shape `(target_length,)` and
            dtype `int8`, where each index corresponds to the class at
            that specific timestep.
    """

    resp_event_classes = np.zeros(target_length, dtype=np.int8)

    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    for event in root.findall('ScoredEvents/ScoredEvent'):

        event_type = event.find('EventType')

        if (
            event_type is not None
            and event_type.text=='Respiratory|Respiratory'
        ):
            concept = event.find('EventConcept')

            if concept is None or concept.text is None:
                continue

            resp_event = concept.text
            resp_class = RESP_CLASS_MAPPING.get(resp_event)

            if resp_class is None:
                continue

            start_node = event.find('Start')
            duration_node = event.find('Duration')
            
            if (
                start_node is None
                or start_node.text is None
                or duration_node is None
                or duration_node.text is None
            ):
                continue

            start_time = float(start_node.text)
            duration = float(duration_node.text)

            start_idx = round(target_fs * start_time)
            end_idx = round(target_fs * (start_time+duration))

            current_slice = resp_event_classes[start_idx:end_idx]

            if resp_class != -1:
                mask = (current_slice<=0) | (current_slice>resp_class)
            else:
                mask = (current_slice == 0)

            current_slice[mask] = resp_class

    return resp_event_classes


def trim_signals(
    signals: dict[str, tuple[np.ndarray, float]],
    signal_keys: list[str],
    min_valid_duration: int | float = 5,
    zero_cross_window_duration: float = 1.0
) -> tuple[dict[str, tuple[np.ndarray, float]], float]:
    """
    Trims input signals by removing leading/trailing artifacts and
    zeroes.

    This function finds the valid start and end of the primary signal,
    which are first and last times respectively the signal is not
    flatlined and, if available, the `'OxStatus'` signal is `0`
    (`'Good'`). A rolling window is used to ensure natural signal
    zero-crossings are not falsely flagged as flatlines. Furthermore, to
    ignore momentary blips of good signal in artifact regions, it is
    possible to set a sustained period of valid data to mark the true
    start and end.

    Args:
        signals (dict[str, tuple[np.ndarray, float]]): A dictionary
            containing the to-be-trimmed signals and their sampling
            frequencies.
        signal_keys (list[str]): A list of signal keys. The primary
            signal (index `0`) is used alongside `'OxStatus'`, if
            present, to find boundaries.
        min_valid_duration (float, optional): The continuous duration
            (in seconds) the signal must be valid to be considered the
            true start/end of the recording. Defaults to `5`.
        zero_cross_window_duration (float, optional): The duration in
            seconds of the window used for evaluating signal flatlines.
            Defaults to `1.0`.

    Returns:
        tuple[dict[str, tuple[np.ndarray, float]], float]: A 2-element
            tuple containing the dictionary of trimmed signals (with
            their sampling frequencies) and a float representing the
            trim offset, which is the start time in seconds relative to
            the original recording.
    """

    primary_key = signal_keys[0]
    primary_signal, primary_fs = signals[primary_key]

    non_zero_primary = np.abs(primary_signal) > 1e-4

    zero_cross_window_size = round(primary_fs * zero_cross_window_duration) 
    zero_cross_window = np.ones(zero_cross_window_size)

    primary_valid = np.convolve(
        non_zero_primary.astype(int),
        zero_cross_window,
        mode='same'
    ) > 0

    if 'OxStatus' in signals:
        oxstatus_signal, _ = signals['OxStatus']
        primary_valid = primary_valid & (oxstatus_signal==0)

    target_valid_len = round(min_valid_duration * primary_fs)

    primary_valid_padded = np.concatenate(([False], primary_valid, [False]))
    primary_transitions = np.diff(primary_valid_padded.astype(int))

    valid_starts = np.where(primary_transitions == 1)[0]
    valid_ends = np.where(primary_transitions == -1)[0]

    valid_lengths = valid_ends - valid_starts
    valid_blocks = valid_lengths >= target_valid_len

    if np.any(valid_blocks):
        primary_start_idx = valid_starts[valid_blocks][0]
        primary_end_idx = valid_ends[valid_blocks][-1]
    else:
        # WARNING: No valid blocks found. Defaulting to full signal.
        primary_start_idx = 0
        primary_end_idx = len(primary_signal)

    rec_start_time = primary_start_idx / primary_fs
    rec_end_time = primary_end_idx / primary_fs

    trimmed_signals = {}
    for key in signal_keys:
        signal, signal_fs = signals[key]

        start_idx = round(signal_fs * rec_start_time)
        end_idx = round(signal_fs * rec_end_time)

        trimmed_signals[key] = (signal[start_idx:end_idx].copy(), signal_fs)

    return trimmed_signals, rec_start_time


def signals_to_hdf5(
    file_path: str,
    signals: dict[str, tuple[np.ndarray, float]],
    signal_keys: list[str],
    trim_offset: float,
    compression: str | None = 'gzip',
    compression_opts: int | None = 4,
    chunks: bool | tuple = True
) -> None:
    """
    Saves signal arrays and their sampling frequencies to an HDF5 file.

    This function creates (or overwrites) an HDF5 file, it iterates
    through the provided signal keys, stores each NumPy array as a
    dataset with GZIP compression and attaches the sampling frequency as
    a metadata attribute. Compression and chunking parameters can be
    customized. It also stores the trim offset as a global attribute.

    Args:
        file_path (str): The destination path for the `.hdf5` file.
        signals (dict[str, tuple[np.ndarray, float]]): A dictionary
            containing the signal arrays and their sampling frequencies.
        signal_keys (list[str]): A list of the keys of the signals to
            save.
        trim_offset (float): The temporal offset in seconds representing
            how much of the start of the original EDF recording was
            trimmed.
        compression (str | None, optional): Choice of lossless
            compression filter (e.g., `'gzip'`). See
            ["Lossless compression filters"][h5py-filters] on `h5py`
            documentation for more. Defaults to `'gzip'`.
        compression_opts (int | None, optional): Options/level for the
            compression filter.  See
            ["Lossless compression filters"][h5py-filters] on `h5py`
            documentation for more. Defaults to `4`.
        chunks (bool | tuple, optional): `True` enables auto-chunking
            and a tuple forces a specific chunk size. See
            ["Chunked storage"][h5py-chunks] on `h5py` documentation for
            more. Defaults to `True`.

    Returns:
        None: This functions just creates a `.hdf5` file.

    [h5py-filters]: https://docs.h5py.org/en/stable/high/dataset.html#lossless-compression-filters
    [h5py-chunks]: https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage
    """

    with h5py.File(file_path, 'w') as signal_file:

        signal_file.attrs['trim_offset'] = trim_offset

        for key in signal_keys:
            signal, signal_fs = signals[key]

            signal_dset = signal_file.create_dataset(
                key,
                data=signal,
                compression=compression,
                compression_opts=compression_opts,
                chunks=chunks
            )
            signal_dset.attrs['fs'] = signal_fs


def _process_single_subject(args: tuple) -> tuple[str, bool, str|None]:
    """
    PRIVATE worker function to process a single MESA subject's data.

    Designed as a top-level function compatible with multiprocessing.
    Performs the full data preparation pipeline for a single subject.
    The pipeline includes:
    - Extracting raw EDF signals
      ([`extract_edf_signals()`][extract_edf_signals]).
    - Computing the estimated Heart Rate from the PPG
      ([`extract_hr()`][extract_hr]).
    - Resampling `'OxStatus'` to match the PPG
      ([`resample_signal()`][resample_signal]).
    - Resampling and patching the ground-truth HR
      ([`resample_and_patch_hr()`][resample_and_patch_hr]).
    - Synchronizing the sleep and respiratory annotations
      ([`extract_sleep_stages()`][extract_sleep_stages] and
      [`extract_resp_event_classes()`][extract_resp_event_classes]
      respectively).
    - Trimming the leading and trailing signal artifact
      ([`trim_signals()`][trim_signals]).
    - Exporting the synchronized multidimensional data to an HDF5 file
      ([`signals_to_hdf5()`][signals_to_hdf5]).

    Args:
        args (tuple): A 4-element tuple containing:
            - subject_id (str): The subject's ID string.
            - edf_path (str): The file path to the subject's EDF
              recording.
            - xml_path (str): The file path to the subject's `.xml`
              annotation file.
            - output_dir (str): The target directory to save the output
              `.hdf5` file.

    Returns:
        tuple[str, bool, str | None]: A 3-element tuple containing:
            - subject_id (str): The ID of the processed subject.
            - success (bool): `True` if the processing finished
              successfully, `False` otherwise.
            - error_msg (str | None): The traceback string if an error
              has occurred, else `None`.
    """

    subject_id, edf_path, xml_path, output_dir = args

    try:
        extracted_signals = extract_edf_signals(
            edf_path,
            EDF_EXTRACTED_CHANNELS
        )

        pleth, pleth_fs = extracted_signals['Pleth']
        pleth = pleth.astype(np.float32)
        extracted_signals['Pleth'] = (pleth, pleth_fs)
        pleth_samples = len(pleth)

        hr_estimated = extract_hr(
            pleth,
            pleth_fs,
            output_hr_name='HR_estimated',
            return_clean_ppg=False
        )
        hr_estimated_array, _ = hr_estimated['HR_estimated']
        extracted_signals.update(hr_estimated)

        ox_status, _ = extracted_signals['OxStatus']
        ox_status = ox_status.astype(np.int8)
        ox_status_resampled = resample_signal(
            ox_status,
            pleth_samples,
            'previous'
        )
        extracted_signals['OxStatus'] = (ox_status_resampled, pleth_fs)

        hr_gt, _ = extracted_signals['HR']
        hr_gt = hr_gt.astype(np.float32)
        hr_gt_final = resample_and_patch_hr(
            hr_gt,
            hr_estimated_array,
            target_length=pleth_samples,
            interp_method='pchip'
        )
        extracted_signals['HR'] = (hr_gt_final, pleth_fs)

        sleep_stages = extract_sleep_stages(xml_path, pleth_samples, pleth_fs)
        resp_events = extract_resp_event_classes(
            xml_path,
            pleth_samples,
            pleth_fs
        )

        extracted_signals['Sleep_stages'] = (sleep_stages, pleth_fs)
        extracted_signals['Resp_events'] = (resp_events, pleth_fs)

        trimmed_signals, trim_offset = trim_signals(
            extracted_signals,
            TARGET_SIGNALS,
            min_valid_duration=50
        )

        file_path = os.path.join(output_dir, f'{subject_id}.hdf5')
        signals_to_hdf5(file_path, trimmed_signals, TARGET_SIGNALS, trim_offset)

        return subject_id, True, None

    except Exception as e:

        import traceback
        error_msg = f'{str(e)}\n{traceback.format_exc()}'

        return subject_id, False, error_msg


def mesa_data_prep(
    dataset_df: pd.DataFrame,
    output_dir: str,
    max_workers: int = 1
) -> None:
    """
    Prepares the MESA dataset for the study and saves all the subject
    data in HDF5 files. Offers the option for multiprocessing.

    This function dispatches tasks either sequentially or to a pool of
    worker processes. For each subject, the data preparation pipeline
    is executed and it includes:
    - Extracting raw EDF signals
      ([`extract_edf_signals()`][extract_edf_signals]).
    - Computing the estimated Heart Rate from the PPG
      ([`extract_hr()`][extract_hr]).
    - Resampling `'OxStatus'` to match the PPG
      ([`resample_signal()`][resample_signal]).
    - Resampling and patching the ground-truth HR
      ([`resample_and_patch_hr()`][resample_and_patch_hr]).
    - Synchronizing the sleep and respiratory annotations
      ([`extract_sleep_stages()`][extract_sleep_stages] and
      [`extract_resp_event_classes()`][extract_resp_event_classes]
      respectively).
    - Trimming the leading and trailing signal artifact
      ([`trim_signals()`][trim_signals]).
    - Exporting the synchronized multidimensional data to an HDF5 file
      ([`signals_to_hdf5()`][signals_to_hdf5]).

    Args:
        dataset_df (pd.DataFrame): A `DataFrame` containing subject
            metadata. Has to include `'Subject_ID'`, `'EDF_path'` and
            `'XML_path'` columns.
        output_dir (str): The target directory to save the output
            `.hdf5` files.
        max_workers (int, optional): Number of concurrent CPU workers to
            use. If set to `1` or lower, runs sequentially as a single
            process. Defaults to `1`.

    Returns:
        None: This functions processes and saves the `.hdf5` files to
            disk.
    """

    os.makedirs(output_dir, exist_ok=True)
    print(f'Dataset conversion to hdf5 files... (Workers: {max_workers})')

    tasks = [
        (row['Subject_ID'], row['EDF_path'], row['XML_path'], output_dir)
        for _, row in dataset_df.iterrows()
    ]

    failed_subjects = []

    if max_workers <= 1:
        for task in tqdm(
            tasks,
            total=len(tasks),
            desc='MESA Subjects',
            ncols=68
        ):
            subject_id, success, err = _process_single_subject(task)
            if not success:
                failed_subjects.append((subject_id, err))
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:

            futures = {
                executor.submit(_process_single_subject, task): task[0]
                for task in tasks
            }

            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(tasks),
                desc='MESA Subjects',
                ncols=68
            ):
                subject_id, success, err = future.result()
                if not success:
                    failed_subjects.append((subject_id, err))

    print('\nConversion completed!')

    if failed_subjects:
        print(f'\nWARNING: {len(failed_subjects)} subject process fails.')
        for subject_id, err in failed_subjects:
            print(f'--> Subject {subject_id} error:\n{err}\n')
