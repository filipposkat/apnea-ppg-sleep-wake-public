"""
MESA dataset preparation script.

This script executes the data preparation pipeline for the MESA dataset.
It uses the underlying utility functions to map raw EDF and XML files,
extract and resample signals, derive and patch missing heart rate data,
parse annotations and export synchronized, machine-learning-ready data
into compressed HDF5 formats, using multiprocessing for bulk conversion
efficiency.

Pipeline Behavior:
    1. Dataset Mapping: Scans the provided EDF and XML directories to
       pair available raw recordings and annotations. Creates a mapping
       dataframe and optionally saves it to a CSV file.
    2. Bulk Processing Execution: Triggers the data preparation pipeline
       across the paired dataset records, utilizing concurrent CPU
       workers for parallel processing.
    3. Signal Processing & Export: For each subject:
       - Extracts the PPG, OxStatus and ground-truth HR signals.
       - Derives an estimated HR from the PPG and patchs missing gaps in
         the ground-truth HR.
       - Resamples all signals to a uniform temporal resolution.
       - Parses and synchronizes sleep stages and respiratory events
         from the XML annotations.
       - Trims leading and trailing signal artifacts and flatlines.
       - Saves the finalized arrays into a compressed HDF5 file.

Usage:
    To see all available arguments and their descriptions:
        $ python mesa_prep.py --help

    Run with default configurations:
        $ python mesa_prep.py

    Run with custom configurations:
        $ python mesa_prep.py `
            --edf_dir custom/edfs `
            --xml_dir custom/xmls `
            --csv_path custom/my_output.csv `
            --hdf5_dir custom/hdf5s `
            --n_workers 2 `
            --no-verbose

Outputs:
    - Standard Output: Pipeline progress bars, dataset mapping details,
      processing logs (suppressed if `--no-verbose` is passed) and
      warnings/tracebacks for any subjects that failed processing.
    - CSV File: If specified, a dataset mapping file containing the file
      paths for all available subject's `.edf` and `.xml` files.
    - HDF5 Files: The fully processed, synchronized and
      machine-learning-ready subject data files, saved in the specified
      output directory.
"""


import argparse

import src.data.mesa_prep_utils as prep
from src.arg_parse_utils import nullable, print_args, AlignedHelpFormatter


def parse_args() -> tuple[argparse.Namespace, str]:
    """
    Parses command-line arguments for the MESA dataset preparation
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
        description='Executes the MESA dataset preparation pipeline.',
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )

    # Data Analysis
    # ----------------------
    path_group = parser.add_argument_group('Path Configurations')

    path_group.add_argument(
        '--edf_dir',
        type=str,
        default='/Data/polysomnography/edfs',
        metavar='DIR',
        help='Path to the directory containing the `.edf` data files.'
    )

    path_group.add_argument(
        '--xml_dir',
        type=str,
        default='/Data/polysomnography/annotations-events-nsrr',
        metavar='DIR',
        help='Path to the directory containing the `.xml` annotation files.'
    )

    path_group.add_argument(
        '--csv_path',
        type=nullable(str),
        default='/Data/polysomnography/prep_res/mesa_file_paths.csv',
        metavar='FILE',
        help='Path to save the subject file paths CSV.'
    )

    path_group.add_argument(
        '--hdf5_dir',
        type=str,
        default='/Data/polysomnography/hdf5s',
        metavar='DIR',
        help='Path to the directory to save the subject `.hdf5` files.'
    )
    # ----------------------

    # Multiprocessing
    # ----------------------
    multi_group = parser.add_argument_group('Multiprocesssing Configurations')

    multi_group.add_argument(
        '--n_workers',
        type=int,
        default=6,
        metavar='INT',
        help=(
            'Number of concurrent CPU workers to use for the data preparation '
            'pipeline. Set to `1` or lower for running a single process.'
        )
    )
    # ----------------------

    # General
    # ----------------------
    general_group = parser.add_argument_group('General Configurations')

    general_group.add_argument(
        '--verbose',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Set `False` for minimal printed messages.'
    )
    # ----------------------

    return (parser.parse_args(), parser.prog)


def main() -> None:

    args, prog = parse_args()

    print_args(args, prog)
    print('\n\n')

    dataset_df = prep.create_dataset_dataframe(
        args.edf_dir,
        args.xml_dir,
        output_csv_path=args.csv_path,
        verbose=args.verbose
    )
    
    print()
    prep.mesa_data_prep(
        dataset_df,
        output_dir=args.hdf5_dir,
        max_workers=args.n_workers
    )


if __name__ == '__main__':
    main()
