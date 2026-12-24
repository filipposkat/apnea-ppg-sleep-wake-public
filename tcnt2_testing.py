"""
TCnT2 (Respiratory Event Classifier) model testing script.

This script executes the evaluation pipeline of a trained Hybrid
TCN-Transformer architecture aimed for multiclass Respiratory Event
classification (TCnT2) using PPG and Heart Rate signals. It loads the
saved model weights and evaluates performance at the isolated window
level, the reconstructed continuous subject level and the continuous
event level.

Pipeline Behavior:
    1. Configuration & Setup: Parses command-line arguments, loads
       detailed architectural and testing configurations from a
       specified YAML file and configures the execution device and
       determinism.
    2. Data Loading: Instantiates the MESA dataset (standard or
       optimized) and sets up the DataLoader to feed the requested
       evaluation split (test or validation).
    3. Model Initialization: Instantiates the TCnT2 network, loads the
       trained weights from the provided model path and switches the
       loaded model to evaluation mode.
    4. Multi-Level Evaluation: Runs inference across the dataloader, or
       loads saved predictions to compute metrics at three
       granularities:
       - Window Level: Evaluates sample-level predictions directly
         across isolated sliding windows.
       - Subject Level (Sample-Level): Reconstructs full continuous
         subject recordings from overlapping windows before computing
         metrics. Overlapping predictions are resolved by either
         averaging their probabilities or by class priority.
       - Subject Level (Event-Level): Extracts contiguous respiratory
         event intervals from the stitched subject sequences and
         evaluates them via 1D IoU matching and/or ground-truth label
         coverage.
    5. Reporting & Export: Exports window-level and subject-level
       metrics (including hierarchical and enabled event-level
       classification reports) to YAML files, prints formatted
       evaluation reports to the console and saves hierarchical
       confusion matrix heatmaps for all active evaluation levels.

Usage:
    To see all available arguments and their descriptions:
        $ python tcnt2_testing.py --help

    Run with default configurations:
        $ python tcnt2_testing.py

    Run with custom configurations:
        $ python tcnt2_testing.py `
            --tcnt2_model_path custom/TCnT2_best_model.pth `
            --results_dir custom/test_results `
            --predictions_path custom/TCnT2_test_predictions.npz `
            --state 2 `
            --determinism `
            --fill_memory `
            --configs custom/tcnt2_testing_configs.yaml `
            --load_predictions `
            --optimized_dataset `
            --load_val_split `
            --device cuda `
            --show_plots `
            --no-verbose

Outputs:
    - Standard Output: Dataloader batch inspection, model architecture
      summary, evaluation and stitching progress bars and formatted
      window-level, subject-level and event-level evaluation reports.
    - NPZ file: Compressed archive storing sample-level results and
      stitched continuous subject predictions and ground truth labels.
    - YAML files: Window and subject level evaluation reports
      containing overall metrics, sample-level and hierarchical
      classification reports and enabled event-level (1D IoU and/or
      label coverage) classification reports.
    - PNG files: Window-level, subject-level and enabled event-level
      (1D IoU and/or label coverage) figure plots displaying
      hierarchical confusion matrix grids.
"""


import os
import json
import argparse

import torch
import yaml
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchinfo import summary

from src.arg_parse_utils import print_args, AlignedHelpFormatter, nullable
from src.seed_utils import set_seed
from src.models.tcnt import TCnTNetwork
import src.learning.testing_utils as tst
from src.data.dataset import (
    SubjectChunkSampler,
    MesaDataset,
    MesaDatasetOptimized
)


RESP_CLASSES = [
    'Normal Breathing',
    'Central Apnea',
    'Obstructive Apnea',
    'Hypopnea',
    'SpO2 Desaturation'
]


def parse_args() -> tuple[argparse.Namespace, str]:
    """
    Parses command-line arguments for the TCnT2 testing script.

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
            'Executes the testing pipeline of the TCnT2 architecture.'
        ),
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )

    # Path
    # ----------------------
    path_group = parser.add_argument_group('Path Configurations')


    path_group.add_argument(
        '--tcnt2_model_path',
        type=str,
        default='/Data/models/TCnT2/TCnT2_best_model.pth',
        metavar='FILE',
        help='Path to load the TCnT2 model from.'
    )

    path_group.add_argument(
        '--results_dir',
        type=str,
        default='/Data/models/TCnT2/test_results',
        metavar='DIR',
        help='Directory to save the resulting files of the evaluation.'
    )

    path_group.add_argument(
        '--predictions_path',
        type=nullable(str),
        default='/Data/models/TCnT2/test_results/TCnT2_test_predictions.npz',
        metavar='FILE',
        help=(
            'Path to save/load the `.npz` test predictions file. '
            'If set to `None`, no test_predictions are loaded/saved.'
        )
    )
    # ----------------------

    # Random State
    # ----------------------
    random_group = parser.add_argument_group('Random State Configurations')

    random_group.add_argument(
        '--state',
        type=int,
        default=1,
        metavar='INT',
        help='Seed for reproducibility.'
    )

    random_group.add_argument(
        '--determinism',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set to `True` to enforce strict deterministic algorithms '
            'for reproducibility.'
        )
    )

    random_group.add_argument(
        '--fill_memory',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set to `True` to fill uninitialized memory, '
            'provided determinism is enabled as well.'
        )
    ) 
    # ----------------------

    # General
    # ----------------------
    general_group = parser.add_argument_group('General Configurations')

    general_group.add_argument(
        '--configs',
        type=str,
        default='configs/tcnt2_testing_configs.yaml',
        metavar='FILE',
        help='Path to the testing configuration YAML file.'
    )

    general_group.add_argument(
        '--load_predictions',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to skip inference and load saved predictions, '
            'provided `predictions_path` is not set as `None`.'
        )
    )

    general_group.add_argument(
        '--optimized_dataset',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to use optimized dataset that reduces the disk reads '
            'at the cost of training "randomness".'
        )
    )

    general_group.add_argument(
        '--load_val_split',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to load the validation split, instead of the test set.'
        )
    )

    general_group.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cuda',
        help='Device to run the testing on. `cuda` works only if available.'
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
    print('\n')

    if args.load_predictions and not args.predictions_path:
        raise ValueError(
            '--load_predictions requires a valid --predictions_path '
            '(cannot be None).'
        )

    line_len = 42
    print(' Device Configuration '.center(42, '-'))
    print()
    if args.device == 'cuda' and not torch.cuda.is_available():
        print(
            'WARNING: CUDA requested but not available. Falling back to CPU.'
        )
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    print(f'Executing on device: {device}\n')
    print('-'*line_len + '\n\n\n')
    pin_mem_flag = (device.type == 'cuda')
    amp_enabled = pin_mem_flag


    with open(args.configs, 'r') as file:
        cfg = yaml.safe_load(file)

    max_cache_size = cfg['dataset']['max_cache_size']
    chunk_size = cfg['dataset']['sampler']['chunk_size']

    hdf5_dir = cfg['dataset']['paths']['hdf5_dir']
    data_split_json_file = cfg['dataset']['paths']['data_split_json_file']
    norm_stats_json_file = cfg['dataset']['paths']['norm_stats_json_file']

    data_channels = cfg['dataset']['channels']['data_channels']
    label_channels = cfg['dataset']['channels']['label_channels']

    window_size_sec = cfg['dataset']['windows']['window_size_sec']
    step_size_sec = cfg['dataset']['windows']['step_size_sec']
    downsample_factor = cfg['dataset']['windows']['downsample_factor']

    test_batch_size = cfg['dataloader']['test_batch_size']
    n_workers = cfg['dataloader']['n_workers']
    prefetch_factor = cfg['dataloader']['prefetch_factor']

    network_name = cfg['model']['network_name']
    tcn_configs = cfg['model']['tcn_configs']
    tf_configs = cfg['model']['tf_configs']

    class_priorities = cfg['testing']['class_priorities']
    allowed_sleep_stages = cfg['testing']['allowed_sleep_stages']
    allowed_ox_statuses = cfg['testing']['allowed_ox_statuses']
    stitch_mode = cfg['testing']['stitch_mode']
    prob_smooth_window_samples = cfg['testing']['prob_smooth_window_samples']
    metrics_of_interest = cfg['testing']['plot']['metrics_of_interest']

    event_iou_threshold = cfg['testing']['event_iou_threshold']
    event_coverage_threshold = cfg['testing']['event_coverage_threshold']
    event_eval_mode = cfg['testing']['event_eval_mode']

    event_postprocessing_cfg = cfg['testing']['event_postprocessing']
    if event_postprocessing_cfg['postprocessing_enabled']:
        event_gap_merge_seconds = (
            event_postprocessing_cfg['event_gap_merge_seconds']
        )
        event_bridge_any_label = (
            event_postprocessing_cfg['event_bridge_any_label']
        )
        event_min_duration_seconds = (
            event_postprocessing_cfg['event_min_duration_seconds']
        )
        event_min_duration_labels = (
            event_postprocessing_cfg['event_min_duration_labels']
        )
    else:
        event_gap_merge_seconds = None
        event_bridge_any_label = False
        event_min_duration_seconds = None
        event_min_duration_labels = None


    with open(data_split_json_file, 'r') as file:
        data_splits = json.load(file)
    
    with open(norm_stats_json_file, 'r') as file:
        norm_stats = json.load(file)

    os.makedirs(args.results_dir, exist_ok=True)

    if args.load_val_split:
        test_subjects = data_splits['val']
    else:
        test_subjects = data_splits['test']

    hr_channel_name = (
        'HR_estimated'
        if 'HR_estimated' in data_channels
        else 'HR'
    )


    _ = set_seed(
        seed=args.state,
        determinism=args.determinism,
        uninitialized_memory=args.fill_memory
    )


    persistent_workers = bool(n_workers)

    test_dataset: torch.utils.data.Dataset

    if args.optimized_dataset:
        test_dataset = MesaDatasetOptimized(
            hdf5_dir,
            test_subjects,
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor,
            max_cache_size=max_cache_size
        )

        test_sampler = SubjectChunkSampler(
            window_map=test_dataset.window_map,
            batch_size=test_batch_size,
            chunk_size=chunk_size,
            shuffle=False
        )

        test_loader = DataLoader(
            dataset=test_dataset,
            batch_sampler=test_sampler,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            persistent_workers=persistent_workers
        )
    else:
        test_dataset = MesaDataset(
            hdf5_dir,
            test_subjects,
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor
        )

        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            persistent_workers=persistent_workers
        )

    event_sampling_rate_hz = test_dataset.fs / downsample_factor


    if args.verbose:
    
        overlap_sec = window_size_sec - step_size_sec
        overlap_percent = overlap_sec / window_size_sec

        line_len = 75
        print(' Dataset/Dataloader Info '.center(line_len,'='))
        print(
            f'\nTotal {window_size_sec:.3f}sec ({overlap_sec:.3f}sec '
            f'=> {overlap_percent:.2%} overlap) Windows available:'
        )
        print(f' - Test   -> {len(test_dataset):>8}\n')

        secondary_line_len = 50        
        print('-' * secondary_line_len)
        print('Test Dataloader Batch Inspection'.center(secondary_line_len))
        print('-' * secondary_line_len)

        for batch in test_loader:

            print(f" Subjects in batch: {batch['Subject_ID']}")
            print(f" Start indices:     {batch['start_idx'].tolist()}") 
            print(f" End indices:       {batch['end_idx'].tolist()}")
            print('-' * secondary_line_len)
            print(f" {'Name':^16} | {'Shapes':^29} ")
            print('-' * secondary_line_len)

            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    print(f' {key:<16} | {value.shape}')

            print('-' * secondary_line_len)
            break

        del batch, key, value

        print('\n' + '='*line_len + '\n\n')


    tcnt2_input_size = (test_batch_size, 2, test_dataset.window_size_samples)
    tcnt2 = TCnTNetwork(2, len(RESP_CLASSES), tcn_configs, tf_configs)
    tcnt2 = tcnt2.to(device)

    print(f"Loading best weights from '{args.tcnt2_model_path}'...")
    tcnt2.load_state_dict(
        torch.load(
            args.tcnt2_model_path,
            map_location=device,
            weights_only=True
        )
    )
    tcnt2.eval()

    if args.verbose:
        print(f'\nTCnT2 input size = {tcnt2_input_size}\n')

        line_len = 100
        print('=' * line_len)
        print(f'{network_name} Model Summary'.center(line_len))
        summary(tcnt2, tcnt2_input_size)


    print('\n\n')
    line_len = 109

    if args.load_predictions:
        print(f"Loading saved predictions from '{args.predictions_path}'...\n")
        
        print(f' {network_name} Evaluation '.center(line_len, '='))

        window_results, subject_results = tst.evaluate_saved_predictions(
            predictions_path=args.predictions_path,
            class_names=RESP_CLASSES,
            class_priorities=class_priorities,
            event_eval_mode=event_eval_mode,
            event_iou_threshold=event_iou_threshold,
            event_coverage_threshold=event_coverage_threshold,
            event_sampling_rate_hz=event_sampling_rate_hz,
            event_gap_merge_seconds=event_gap_merge_seconds,
            event_bridge_any_label=event_bridge_any_label,
            event_min_duration_seconds=event_min_duration_seconds,
            event_min_duration_labels=event_min_duration_labels,
            hierarchical=True
        )
    else:
        print(f' {network_name} Evaluation '.center(line_len, '='))

        window_results, subject_results = tst.evaluate_tcnt2(
            dataloader=test_loader,
            model=tcnt2,
            device=device,
            class_names=RESP_CLASSES,
            hr_channel_name=hr_channel_name,
            downsample_factor=downsample_factor,
            amp_enabled=amp_enabled,
            stitch_mode=stitch_mode,
            prob_smooth_window_samples=prob_smooth_window_samples,
            class_priorities=class_priorities,
            allowed_sleep_stages=allowed_sleep_stages,
            allowed_ox_statuses=allowed_ox_statuses,
            event_iou_threshold=event_iou_threshold,
            event_coverage_threshold=event_coverage_threshold,
            event_eval_mode=event_eval_mode,
            event_sampling_rate_hz=event_sampling_rate_hz,
            event_gap_merge_seconds=event_gap_merge_seconds,
            event_bridge_any_label=event_bridge_any_label,
            event_min_duration_seconds=event_min_duration_seconds,
            event_min_duration_labels=event_min_duration_labels,
            hierarchical=True,
            save_predictions_path=args.predictions_path
        )

    print()

    tst.export_evaluation_metrics_yaml(
        results=window_results,
        output_yaml_path=f'{args.results_dir}/TCnT2_test_window_metrics.yaml',
        class_names=RESP_CLASSES,
        metrics_of_interest=metrics_of_interest,
        hierarchical=True
    )

    tst.export_evaluation_metrics_yaml(
        results=subject_results,
        output_yaml_path=f'{args.results_dir}/TCnT2_test_subject_metrics.yaml',
        class_names=RESP_CLASSES,
        metrics_of_interest=metrics_of_interest,
        hierarchical=True
    )

    print()

    tst.print_evaluation_report(
        results=window_results, 
        network_name=f'{network_name} - Window Level',
        class_names=RESP_CLASSES,
        metrics_of_interest=metrics_of_interest,
        hierarchical=True,
        cm_png_path=f'{args.results_dir}/TCnT2_test_window_cm.png',
        show_plot=args.show_plots
    )

    print()
    
    tst.print_evaluation_report(
        results=subject_results, 
        network_name=f'{network_name} - Subject Level', 
        class_names=RESP_CLASSES,
        metrics_of_interest=metrics_of_interest,
        hierarchical=True,
        cm_png_path=f'{args.results_dir}/TCnT2_test_subject_cm.png',
        event_iou_cm_png_path=(
            f'{args.results_dir}/TCnT2_test_subject_event_iou_cm.png'
        ),
        event_coverage_cm_png_path=(
            f'{args.results_dir}/TCnT2_test_subject_event_coverage_cm.png'
        ),
        show_plot=args.show_plots
    )

    print('\n' + '='*line_len)

    if args.show_plots:
        plt.show()


if __name__=='__main__':
    main()
