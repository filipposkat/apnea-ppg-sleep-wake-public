"""
MESA subject data inspection script.

This script enables the visual and textual inspection of the
physiological recordings and annotations of a specific MESA dataset
subject. It uses the underlying inspection utilities to parse both the
raw dataset files and, if specified, the processed HDF5 equivalents.

Pipeline Behavior:
    1. Subject Validation: Reads the dataset CSV to verify the requested 
       subject ID exists and locates the corresponding file paths.
    2. Raw Data Inspection: Parses the raw EDF and XML files to print 
       recording metadata, channel stats, and tallied sleep/respiratory
       events.
    3. EDF Data Visualization: Generates a stacked plot of the requested
       EDF channels over a specified time window.
    4. HDF5 Data Inspection: If specified, opens the HDF5 file of the
       subject to print its internal structure and plot the synchronized
       processed signals. (Skips this step and prints a warning message
       if the subject is not found).

Usage:
    To see all available arguments and their descriptions:
        $ python mesa_inspect.py --help

    Run with default configurations (inspects subject `'0002'`):
        $ python mesa_inspect.py

    Run with custom configurations:
        $ python mesa_inspect.py `
            --subject_id 14 `
            --csv_path custom/my_file.csv `
            --results_dir custom/res_plots_custom_folder `
            --show_plots `
            --edf_channels Pleth HR SpO2 `
            --edf_start_time 120.0 `
            --edf_duration 300.0 `
            --hdf5_dir custom/hdf5s `
            --hdf5_start_time 120.0 `
            --hdf5_duration 300.0 

Raises:
    ValueError: If the requested subject is not found in the subject
        CSV.

Outputs:
    - Standard Output: Extensive textual summaries of signal metadata, 
      scored events and file internal structures.
    - Matplotlib Figures: Multi-panel time-series plots of the raw EDF 
      and processed HDF5 signals.
"""

import os
import argparse

import matplotlib.pyplot as plt
import pandas as pd

import src.data.mesa_inspect_utils as insp
from src.arg_parse_utils import nullable, print_args, AlignedHelpFormatter
from src.formatting_utils import mesa_id_str


def parse_args() -> tuple[argparse.Namespace, str]:
    """
    Parses command-line arguments for the MESA subject inspection
    script.

    This function reads the user's command line configurations for the
    program arguments. This way the same program can be executed for
    different parameter values (or even the default), without editing
    the script.

    Args:
        None: While this function does not possess any input parameters,
            it reads the command-line argument configurations of the
            user. 

    Returns:
        argparse.Namespace: The program arguments and their values.
        str: The name of the program.
    """

    parser = argparse.ArgumentParser(
        description=(
            'Inspects the data (`.edf`, `.xml` and `.hdf5` files) of a '
            'specific MESA subject.'
        ),
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )


    # General
    # ----------------------
    general_group = parser.add_argument_group('General Configurations')

    general_group.add_argument(
        '--subject_id',
        type=int,
        default=2,
        metavar='INT',
        help='The MESA subject ID value of the subject to inspect.'
    )

    general_group.add_argument(
        '--csv_path',
        type=str,
        default='/Data/polysomnography/prep_res/mesa_file_paths.csv',
        metavar='FILE',
        help=(
            'Path of the `.csv` file containing the EDF and XML file paths of '
            'all available MESA subjects.'
        )
    )

    general_group.add_argument(
        '--results_dir',
        type=str,
        default='/Data/polysomnography/prep_res',
        metavar='DIR',
        help=(
            'Directory to save the resulting plots of the subject inspection.'
        )
    )    

    general_group.add_argument(
        '--show_plots',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to print on screen the resulting plots. '
            'Must be set `False`, if the script is running remotely.'
        )
    )
    # ----------------------

    # EDF Inspection
    # ----------------------
    edf_group = parser.add_argument_group('EDF Inspection Configurations')

    edf_group.add_argument(
        '--edf_channels',
        type=str,
        nargs='+',
        default=['Pleth', 'OxStatus', 'HR', 'SpO2'],
        metavar='KEY',
        help='List of the EDF channel names to plot.'
    )

    edf_group.add_argument(
        '--edf_start_time',
        type=float,
        default=0,
        metavar='FLOAT',
        help='The beginning of the EDF inspection window in seconds.'
    )

    edf_group.add_argument(
        '--edf_duration',
        type=float,
        default=None,
        metavar='FLOAT',
        help='The duration of the EDF inspection window in seconds.'
    )
    # ----------------------

    # HDF5 Inspection
    # ----------------------
    hdf5_group = parser.add_argument_group('HDF5 Inspection Configurations')

    hdf5_group.add_argument(
        '--hdf5_dir',
        type=nullable(str),
        default='/Data/polysomnography/hdf5s',
        metavar='DIR',
        help=(
            'Path to the directory containing the dataset `.hdf5` files. '
            'If `None`, disables HDF5 inspection.'
        )
    )

    hdf5_group.add_argument(
        '--hdf5_start_time',
        type=float,
        default=0,
        metavar='FLOAT',
        help='The beginning of the HDF5 inspection window in seconds.'
    )

    hdf5_group.add_argument(
        '--hdf5_duration',
        type=float,
        default=None,
        metavar='FLOAT',
        help='The duration of the HDF5 inspection window in seconds.'
    )
    # ----------------------

    return (parser.parse_args(), parser.prog)


def main() -> None:

    args, prog = parse_args()
    print_args(args, prog)
    print('\n\n')


    dataset_df = pd.read_csv(args.csv_path, dtype={'Subject_ID': str})

    subject_id_str = mesa_id_str(args.subject_id)
    subject_df = dataset_df[dataset_df['Subject_ID'] == subject_id_str]

    if subject_df.empty:
        raise ValueError(
            f"Subject ID '{subject_id_str}' not found in the dataset."
        )

    subject_plot_dir = f'{args.results_dir}/{subject_id_str}'
    os.makedirs(subject_plot_dir, exist_ok=True)

    subject = subject_df.iloc[0]

    edf_path = subject['EDF_path']
    xml_path = subject['XML_path']

    insp.inspect_PSG_recording(edf_path, xml_path)

    print()

    insp.plot_edf_signals(
        edf_path,
        edf_channels=args.edf_channels,
        start_time=args.edf_start_time,
        duration=args.edf_duration,
        output_png_path=f'{subject_plot_dir}/{subject_id_str}_edf_plot.png',
        show_plot=args.show_plots
    )

    if args.hdf5_dir:
        hdf5_file_name = f'{subject_id_str}.hdf5'
        hdf5_path = os.path.join(args.hdf5_dir, hdf5_file_name)
        hdf5_path = hdf5_path.replace('\\', '/')

        print('\n')

        if not os.path.exists(hdf5_path):
            print(f'[WARNING] HDF5 file not found at: {hdf5_path}')
        else:
            insp.inspect_hdf5_file(
                hdf5_path,
                start_time=args.hdf5_start_time,
                duration=args.hdf5_duration,
                output_png_path=(
                    f'{subject_plot_dir}/{subject_id_str}_hdf5_plot.png'
                ),
                show_plot=args.show_plots
            )

    if args.show_plots:
        plt.show()


if __name__ == '__main__':
    main()
