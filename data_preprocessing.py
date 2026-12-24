"""
Deep learning data preprocessing script.

This script executes the data preprocessing pipeline for the processed
MESA dataset. It handles the analysis of class distributions, the
creation or augmentation of highly balanced data splits using K-Means
clustering and the calculation of robust normalization statistics
(driven by the DKW inequality) exclusively from high-quality signal
segments.

Pipeline Behavior:
    1. Data Analysis: Either calculates the distributions of sleep
       stages, respiratory events and signal quality metrics across
       all subjects from the dataset, or loads an existing data analysis
       file.
    2. Data Splitting:
       - Creation mode: Applies global K-Means clustering to stratify 
         subjects into balanced training, validation and testing sets,
         followed by training and validation set clustering to extract
         smaller stratifed Optuna subsets.
       - Append Mode: Loads existing train/val/test splits and performs
         independent K-Means clustering on the training and validation
         sets to extract and append the Optuna subsets.
    3. DKW Estimation (optional): Computes the minimum number of random
       samples needed from the training set to approximate the true
       cumulative distribution function within specified confidence and
       error margins.
    4. Filtered Robust Scaling (optional): Extracts the calculated
       number of samples strictly from high-quality signal segments of
       the training set to compute and save robust normalization
       statistics (Median, IQR) for model training.

Usage:
    To see all available arguments and their descriptions:
        $ python data_preprocessing.py --help

    Run with default configurations:
        $ python data_preprocessing.py

    Run with custom configurations:
        $ python data_preprocessing.py `
            --hdf5_dir custom/hdf5s `
            --load_distributions `
            --data_analysis_csv_path custom/class_distributions.csv `
            --no-load_splits `
            --input_data_split_json_path custom/in_splits.csv `
            --output_data_split_json_path custom/out_splits.json `
            --train_ratio 0.6 `
            --val_ratio 0.2 `
            --n_clusters 15 `
            --optuna_train_size 60 `
            --optuna_val_size 20 `
            --optuna_n_clusters 10 `
            --alpha 0.05 `
            --epsilon 0.01 `
            --no-norm_enabled `
            --norm_stats_json_path custom/norm_stats.json `
            --norm_signal_keys HR Pleth `
            --state 2 `
            --no-verbose

Outputs:
    - Standard Output: Pipeline progress logs, the head of the dataset
      distribution dataframe, data split reports, DKW inequality
      calculations and summary statistics (suppressed if --no-verbose
      is passed).
    - CSV File: A data analysis file detailing the class and quality
      distributions for every subject.
    - JSON Files:
      > A data splits file mapping subject IDs to their respective
        train, validation, test, Optuna train and Optuna validation
        sets.
      > A robust statistics file containing the calculated
        normalization parameters (Median, IQR) for the requested
        signals.
"""


import json
import math
import argparse

import pandas as pd

import src.data.data_preprocessing_utils as proc
from src.seed_utils import set_seed
from src.arg_parse_utils import nullable, print_args, AlignedHelpFormatter


def parse_args() -> tuple[argparse.Namespace, str]:
    """
    Parses command-line arguments for the data preprocessing script.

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
        description='Executes the data preprocessing pipeline.',
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )

    # Data Analysis
    # ----------------------
    analysis_group = parser.add_argument_group('Data Analysis Configurations')

    analysis_group.add_argument(
        '--hdf5_dir',
        type=str,
        default='/Data/polysomnography/hdf5s',
        metavar='DIR',
        help='Path to the directory containing the dataset `.hdf5` files.'
    )

    analysis_group.add_argument(
        '--load_distributions',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to load an existing class distributions `.csv` file. '
            'If `False`, then class distribution are calculated '
            'from the provided data.'
        )
    )

    analysis_group.add_argument(
        '--data_analysis_csv_path',
        type=nullable(str),
        default='/Data/polysomnography/prep_res/class_distributions.csv',
        metavar='FILE',
        help=(
            'Path to the data analysis `.csv` file. If `load_distributions` '
            'is set `True`, then this path functions as a path to load the '
            '`.csv` from. If `load_distributions` is set `False`, then this '
            'path functions as a path to save the file to.'
        )
    )
    # ---------------------

    # Data Splitting
    # ----------------------
    split_group = parser.add_argument_group('Data Splitting Configurations')

    split_group.add_argument(
        '--load_splits',
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            'Set `True` to load existing train/val/test splits and only '
            'append the Optuna splits. If `False`, then entirely new splits '
            'are created from scratch.'
        )
    )

    split_group.add_argument(
        '--input_data_split_json_path',
        type=nullable(str),
        default='/Data/polysomnography/prep_res/optimal_data_splits.json',
        metavar='FILE',
        help=(
            'Path to load the existing data splits `.json` file. '
            'Ignored if `load_splits` is set to `False`.'
        )
    )

    split_group.add_argument(
        '--output_data_split_json_path',
        type=nullable(str),
        default='/Data/polysomnography/prep_res/appended_data_splits.json',
        metavar='FILE',
        help='Path to save the final output data splits `.json` file.'
    )

    split_group.add_argument(
        '--train_ratio',
        type=float,
        default=0.39202,
        metavar='FLOAT',
        help=(
            'Portion of the data for the training set. '
            'Ignored if `load_splits` is set `True`.'
        )
    )

    split_group.add_argument(
        '--val_ratio',
        type=float,
        default=0.10117,
        metavar='FLOAT',
        help=(
            'Portion of the data for the validation set.'
            'Ignored if `load_splits` is set `True`.'
        )
    )

    split_group.add_argument(
        '--n_clusters',
        type=int,
        default=10,
        metavar='INT',
        help='Number of clusters for global K-Means clustering.'
    )

    split_group.add_argument(
        '--optuna_train_size',
        type=int,
        default=50,
        metavar='INT',
        help='Number of train set subjects for Optuna.'
    )

    split_group.add_argument(
        '--optuna_val_size',
        type=int,
        default=13,
        metavar='INT',
        help='Number of val set subjects for Optuna.'
    )

    split_group.add_argument(
        '--optuna_n_clusters',
        type=int,
        default=5,
        metavar='INT',
        help='Number of clusters for Optuna Train and Val K-Means clustering.'
    )

    # ----------------------

    # DKW inequality
    # ----------------------
    dkw_group = parser.add_argument_group('DKW Inequality Configurations')

    dkw_group.add_argument(
        '--alpha',
        type=float,
        default=0.01,
        metavar='FLOAT',
        help=(
            'Confidence level `(1 - alpha)` for DKW inequality. '
            'Must be between `0` and `1`.'
        )
    )

    dkw_group.add_argument(
        '--epsilon',
        type=float,
        default=0.001,
        metavar='FLOAT',
        help=(
            'Maximum acceptable error margin for DKW inequality. '
            'Must be between `0` and `1`.'
        )
    )
    # ----------------------

    # Filtered Robust Scaling
    # ----------------------
    norm_group = parser.add_argument_group('Data Normalization Configurations')

    norm_group.add_argument(
        '--norm_enabled',
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            'Set `True` to calculate normalization stats (median and IQR) '
            'of the train set.'
        )
    )

    norm_group.add_argument(
        '--norm_stats_json_path',
        type=nullable(str),
        default='/Data/polysomnography/prep_res/optimal_robust_stats.json',
        metavar='FILE',
        help='Path to save the output `.json` normalization stats file.'
    )

    norm_group.add_argument(
        '--norm_signal_keys',
        type=str,
        nargs='+',
        default=['Pleth', 'HR', 'HR_estimated'],
        metavar='KEY',
        help='List of the signal channel names to normalize.'
    )
    # ----------------------

    # General
    # ----------------------
    general_group = parser.add_argument_group('General Configurations')

    general_group.add_argument(
        '--state',
        type=int,
        default=1,
        metavar='INT',
        help='Seed for reproducibility.'
    )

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

    _ = set_seed(args.state)


    if args.load_distributions:
        distributions_df = pd.read_csv(
            args.data_analysis_csv_path,
            dtype={'Subject_ID': str}
        )
    else:
        distributions_df = proc.analyze_dataset_distribution(
            args.hdf5_dir,
            output_csv_path=args.data_analysis_csv_path,
            verbose=args.verbose
        )


    if args.verbose:
        print()
        print(distributions_df[:5])

    print('\n\n')


    if args.load_splits:
        with open(args.input_data_split_json_path, 'r') as file:
            data_splits = json.load(file)

        final_data_splits = proc.append_optuna_splits(
            data_splits,
            distributions_df,
            optuna_train_size=args.optuna_train_size,
            optuna_val_size=args.optuna_val_size,
            optuna_n_clusters=args.optuna_n_clusters,
            output_json_path=args.output_data_split_json_path,
            random_state=args.state,
            verbose=args.verbose
        )
    else:
        final_data_splits = proc.data_splitting(
            args.hdf5_dir,
            distributions_df,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            optuna_train_size=args.optuna_train_size,
            optuna_val_size=args.optuna_val_size,
            n_clusters=args.n_clusters,
            optuna_n_clusters=args.optuna_n_clusters,
            output_json_path=args.output_data_split_json_path,
            random_state=args.state,
            verbose=args.verbose
        )


    if args.norm_enabled:

        print('\n\n')

        train_ids = final_data_splits['train']
        train_subject_num = len(train_ids)

        total_robust_samples = proc.optimal_n_samples_DKW(
            args.alpha,
            args.epsilon
        )

        samples_per_subject = math.ceil(
            total_robust_samples
            / train_subject_num
        )

        if args.verbose:
            line_len = 60
            print(' DKW Inequality '.center(line_len, '-'))
            print('For:')
            print(
                f' - Confidence margin: {100 * (1-args.alpha):.2f}% '
                f'(alpha = {args.alpha:.4f})'
            )
            print(
                f' - Maximum error margin: epsilon = {100 * args.epsilon:.2f}%'
            )
            print(
                f'\nMinimum samples needed for Robust Scaling: '
                f'n = {total_robust_samples}'
            )
            print(
                f'Train set size: {train_subject_num} => '
                f'Minimum samples per subject needed: {samples_per_subject}'
            )
            print(line_len * '-')

        print('\n\n')

        _ = proc.filtered_robust_scaling_stats(
            args.hdf5_dir,
            train_ids=train_ids,
            signal_keys=args.norm_signal_keys,
            samples_per_subject=samples_per_subject,
            output_json_path=args.norm_stats_json_path,
            random_state=args.state,
            verbose=args.verbose
        )


if __name__ == '__main__':
    main()
