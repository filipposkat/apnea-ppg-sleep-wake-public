"""
Inspection and visualization utilities for MESA dataset files.

This module provides tools to parse, summarize and plot data from 
Polysomnography (PSG) recordings and annotation files. It supports
reading raw EDF and XML annotation files, as well as inspecting produced
HDF5 files. These functions allow users to explore signal subject
metadata, tally sleep event annotations and generate stacked multi-panel
matplotlib figures to visually inspect specific time windows of data.
"""


import os
import xml.etree.ElementTree as ET
from typing import cast
from collections import Counter

import pyedflib
import h5py
import numpy as np
import matplotlib.pyplot as plt

from src.formatting_utils import full_time_string


def inspect_PSG_recording(edf_path: str, xml_path: str) -> None:
    """
    Inspects and prints useful info for a Polysomnography (PSG)
    recording.

    This function reads an EDF file to extract signal data (duration,
    channels, sampling rates) and parses an associated XML file to
    extract scoring annotations (event types, concepts, and specific
    respiratory events). The results are printed directly to the
    console.

    Args:
        edf_path (str): The path to the EDF file.
        xml_path (str): The path to the XML file.

    Returns:
        None: This function only prints to standard output.
    """

    line_len = 86
    print(' PSG Recording Inspection '.center(line_len, '='))

    subject_id_str = (
        os.path.basename(edf_path)
        .replace('mesa-sleep-', '')
        .replace('.edf', '')
    )
    print(f'\nMESA subject ID: {subject_id_str}\n')


    print('--- EDF File Inspection ---\n')

    with pyedflib.EdfReader(edf_path) as recording:

        rec_duration = recording.getFileDuration()
        rec_signal_num = recording.signals_in_file

        print(
            f'Recording Duration: {full_time_string(rec_duration)} '
            f'({rec_duration:.3f}s)'
        )
        print(f'Number of Channels: {rec_signal_num}\n')

        secondary_line_len = 73
        print(' Channel Info '.center(secondary_line_len, '-'))
        print(
            f" {'Index':<5} | {'Channel Label':<13} | {'Data Type':<10} "
            f"| {'Sampling Rate (Hz)':<18} | {'Total Samples':<14}"
        )
        print('-' * secondary_line_len)

        for i in range(rec_signal_num):
            signal_label = recording.getLabel(i)
            signal_fs = recording.getSampleFrequency(i)
            signal_sample_num = recording.getNSamples()[i]

            sample_snippet = recording.readSignal(i, start=0, n=1)
            signal_dtype = str(sample_snippet.dtype)

            print(
                f' {i:<5} | {signal_label:<13} | {signal_dtype:<10} '
                f'| {signal_fs:<18.3f} | {signal_sample_num:<14}'
            )


    print('\n\n--- XML File Inspection ---')
    tree = ET.parse(xml_path)
    root = tree.getroot()

    event_types = []
    event_full =[]
    respiratory_events = []

    events = root.findall('ScoredEvents/ScoredEvent')
    for event in events:

        type_node = event.find('EventType')
        event_type = (
            type_node.text
            if type_node is not None and type_node.text is not None
            else 'Unknown'
        )

        concept_node = event.find('EventConcept')
        event_concept = (
            concept_node.text
            if concept_node is not None and concept_node.text is not None
            else 'Unknown'
        )

        event_types.append(event_type)
        event_full.append((event_type, event_concept))

        if 'Respiratory' in event_type:
            start_node = event.find('Start')
            duration_node = event.find('Duration')

            if (start_node is not None and start_node.text is not None and
               duration_node is not None and duration_node.text is not None):
                start = float(start_node.text)
                duration = float(duration_node.text)
                respiratory_events.append((event_concept, start, duration))

    print(f'\nTotal Events encountered: {len(events)}')

    counts = Counter(event_types)
    print('\nEvent Types Encountered:')
    for e_type, count in sorted(counts.items()):
        print(f'  - {e_type:<45}: {count} times')

    counts_full = Counter(event_full)
    print('\nEvents Encountered:')
    for (e_type, concept), count in sorted(counts_full.items()):
        print(f"  - {f'{e_type} => {concept}':<80}: {count} times")

    print('\nFirst 10 Respiratory Events Encountered:')
    if respiratory_events:
        print(f" {'Event':<45} | {'Start (sec)':<11} | {'Duration (sec)':<13}")
        print('-' * 78)
        for concept, start, duration in respiratory_events[:10]:
            print(f' {concept:<45} | {start:<11.1f} | {duration:<13.1f}')
    else:
        print('No respiratory events found.')

    print('\n' + '='*line_len)


def plot_edf_signals(
    edf_path: str,
    edf_channels: list[str],
    start_time: float | int = 0,
    duration: float | int | None = None,
    output_png_path: str | None = None,
    show_plot: bool = False
) -> None:
    """
    Plots a specific time window of specified signals from an EDF file.

    This function extracts the user specified channels from the given
    EDF file and generates a stacked, multi-panel matplotlib figure. It
    automatically calculates the correct sample indices based on each
    signal's sampling frequency. The requested time window is safely
    clipped to the recording's actual duration to prevent out-of-bounds
    array errors.

    Args:
        edf_path (str): The path to the EDF file.
        edf_channels (list[str]): A list of EDF channel names to plot.
        start_time (float | int, optional): The beginning of the plot
            window in seconds. Defaults to `0`.
        duration (float | int | None, optional): The duration of the
            plot window in seconds. When set to `None`, duration equals
            to the recording duration. Defaults to `None`.
        output_png_path (str | None, optional): The path to save the
            plot `.png` file. Defaults to `None`.
        show_plot (bool, optional): Set `True` to view figure on screen
            during execution. Must be set to `False` if the script is
            run remotely. Defaults to `False`.

    Returns:
        None: This function displays a matplotlib plot to the screen and
            does not return any objects.
    """

    with pyedflib.EdfReader(edf_path) as recording:

        signal_labels = recording.getSignalLabels()
        rec_duration = recording.getFileDuration()

        if duration is not None:
            end_time = start_time + duration
        else:
            end_time = rec_duration

        start_time = np.clip(start_time, 0, rec_duration)
        end_time = np.clip(end_time, 0, rec_duration)

        subject_id_str = (
            os.path.basename(edf_path)
            .replace('mesa-sleep-', '')
            .replace('.edf', '')
        )

        n_channels = len(edf_channels)
        fig, axes = plt.subplots(
            n_channels,
            1,
            figsize=(20, 10),
            num='EDF Inspection',
            sharex=True
        )
        fig.suptitle(
            f'MESA subject ID: {subject_id_str} , Duration: '
            f'{full_time_string(rec_duration)} ({rec_duration:.3f}sec)',
            fontsize=16,
            fontweight='bold'
        )

        if n_channels == 1:
            axes = [axes]

        colors = plt.cm.tab10.colors  # type: ignore[attr-defined]

        for i in range(n_channels):

            channel = edf_channels[i]
            ax = axes[i]

            channel_idx = signal_labels.index(channel)
            signal = recording.readSignal(channel_idx)
            signal_fs = recording.getSampleFrequency(channel_idx)

            signal_sample_start = round(start_time * signal_fs)
            signal_sample_end = round(end_time * signal_fs)

            y_signal = signal[signal_sample_start:signal_sample_end + 1]

            time_signal = (
                np.arange(
                    signal_sample_start,
                    signal_sample_start + len(y_signal)
                )
                / signal_fs
            )

            line_color = colors[i % len(colors)]
            ax.plot(
                time_signal,
                y_signal,
                color=line_color
            )
            ax.set_title(
                f'{channel} during {full_time_string(start_time)} '
                f'- {full_time_string(end_time)} '
                f'(Samples: {signal_sample_start} - {signal_sample_end})'
            )
            ax.set_ylabel(channel)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel('Time (Seconds)')
        plt.tight_layout()

        if output_png_path:
            plt.savefig(output_png_path, bbox_inches='tight')
            print(f'EDF signal plot saved to {output_png_path}')

        if not show_plot:
            plt.close()
        else:
            plt.show(block=False)


def inspect_hdf5_file(
    hdf5_path: str,
    start_time: float | int = 0,
    duration: float | int | None = None,
    output_png_path: str | None = None,
    show_plot: bool = False
) -> None:
    """
    Inspects and prints useful info and plots for a subject's .hdf5
    file.

    This function reads an `.hdf5` file of a MESA subject to present its
    contents and the stored signal data. Data includes sampling
    frequencies, total samples and time duration. A specified window of
    all signals is plotted to a figure for further inspection.

    Args:
        hdf5_path (str): The path to the `.hdf5` file.
        start_time (float | int, optional): The beginning of the plot
            window in seconds. Defaults to `0`.
        duration (float | int | None, optional): The duration of the
            plot window in seconds. When set to `None`, duration equals
            to the recording duration. Defaults to `None`.
        output_png_path (str | None,optional): The path to save the plot
            `.png` file. Defaults to `None`.
        show_plot (bool, optional): Set to `True` to view figure on
            screen during execution. Must be set to `False` if the
            script is run remotely. Defaults to `False`.

    Returns:
        None: This function only prints to standard output and presents
            a figure.
    """

    line_len = 86

    print(' HDF5 File Inspection '.center(line_len, '='))

    subject_id_str = os.path.basename(hdf5_path).replace('.hdf5', '')
    print(f'\nMESA subject ID: {subject_id_str}\n')

    with h5py.File(hdf5_path, 'r') as data_file:

        trim_offset = data_file.attrs['trim_offset']

        signal_keys = list(data_file.keys())
        total_signals = len(signal_keys)

        first_signal = data_file[signal_keys[0]]
        total_duration = len(first_signal) / first_signal.attrs['fs']

        if duration is not None:
            end_time = start_time + duration
        else:
            end_time = total_duration

        start_time = np.clip(start_time, 0, total_duration)
        end_time = np.clip(end_time, 0, total_duration)

        true_start = start_time + trim_offset
        true_end = end_time + trim_offset

        print(f'Trim offset: {trim_offset:.3f} sec')
        print(
            f'Plot window (EDF time): {full_time_string(true_start)} '
            f'- {full_time_string(true_end)}\n'
        )

        print(f'Total datasets/signals: {total_signals}\n')

        secondary_line_len = 96

        print(' Dataset/Signal Info '.center(secondary_line_len, '-'))
        print(
            f" {'Index':<5} | {'Dataset Label':^20} | {'Data type':<9} "
            f"| {'Sampling Rate (Hz)':<18} | {'Total Samples':<13} "
            f"| {'Duration (sec)':<15}"
        )
        print('-' * secondary_line_len)

        fig, axes = plt.subplots(
            total_signals,
            1,
            figsize=(20, 10),
            num='HDF5 Inspection',
            sharex=True)
        fig.suptitle(
            f'MESA subject ID: {subject_id_str}, Duration: '
            f'{full_time_string(total_duration)} ({total_duration:.3f}sec)',
            fontsize=16,
            fontweight='bold'
        )

        if total_signals == 1:
            axes = [axes]

        colors = plt.cm.tab10.colors  # type: ignore[attr-defined]

        for i, signal_key in enumerate(data_file):
            signal = cast(h5py.Dataset, data_file[signal_key])
            signal_dtype = str(signal.dtype)
            signal_fs = signal.attrs['fs']
            signal_length = len(signal)
            signal_duration = signal_length / signal_fs

            print(
                f' {i:<5} | {signal_key:<20} | {signal_dtype:<9} '
                f'| {signal_fs:<18.3f} | {signal_length:<13} '
                f'| {signal_duration:<15.3f}'
            )

            ax = axes[i]

            signal_sample_start = round(start_time * signal_fs)
            signal_sample_end = round(end_time * signal_fs)

            y_signal = signal[signal_sample_start:signal_sample_end + 1]

            time_signal = (
                np.arange(
                    signal_sample_start,
                    signal_sample_start + len(y_signal)
                )
                / signal_fs
            ) + trim_offset

            line_color = colors[i % len(colors)]
            ax.plot(
                time_signal,
                y_signal,
                color=line_color
            )
            ax.set_title(
                f'{signal_key} during {full_time_string(true_start)} '
                f'- {full_time_string(true_end)} '
                f'(Samples: {signal_sample_start} - {signal_sample_end})'
            )
            ax.set_ylabel(signal_key)
            ax.grid(True, alpha=0.3)

        print('\n' + line_len*'=')

        axes[-1].set_xlabel('Time (Seconds)')
        plt.tight_layout()

        if output_png_path:
            plt.savefig(output_png_path, bbox_inches='tight')
            print(f'\nHDF5 signal plot saved to {output_png_path}')

        if not show_plot:
            plt.close()
        else:
            plt.show(block=False)
