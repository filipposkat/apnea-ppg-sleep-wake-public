"""
TCnT2 (Respiratory Event Classifier) hyperparameter tuning script.

This script executes the automated hyperparameter optimization pipeline
of the Hybrid TCN-Transformer architecture aimed for multi-class
Respiratory Event classification (TCnT2) using Heart Rate and PPG
signals. The pipeline uses the Optuna framework and it handles the
sampling of network architectures, loss functions, optimizers and
learning rate schedulers to discover the optimal configuration for the
Resp event classification.

Pipeline Behavior:
    1. Configuration & Setup: Parses command-line arguments, loads the
       search space boundaries, sampler/pruner settings and general
       configurations from a specified YAML file and configures the
       hardware execution device and determinism.
    2. Data Loading: Instantiates the MESA datasets (standard or 
       optimized) and sets up the DataLoaders to feed the requested
       Optuna train/val splits.
    3. Loss Parameter Calculation: Calculates the alpha parameters for
       the masked and weighted variant of Focal Loss criterion based on
       the Optuna training set's class sizes.
    4. Study Initialization: Connects to a local `SQLite` database to
       initialize or resume an Optuna Study. If resuming, prints a
       formatted history table of all past completed, pruned or failed
       trials.
    5. Study Execution: Launches the optimization process. For each
       trial, hyperparameters are sampled accordingly and passed into a
       custom objective function that manages the training loop, loss
       calculations, early pruning of unpromising trials and strict
       memory garbage collection to prevent out-of-memory crashes.
    6. Evaluation & Export: Upon study completion, extracts the absolute
       best trial to print its configuration, metrics, classification
       report and confusion matrix. Generates interactive HTML plots
       (optimization history, parallel coordinates, parameter
       importance) and exports the winning parameters to a YAML file.

Usage:
    To see all available arguments and their descriptions:
        $ python tcnt2_tuning.py --help

    Run with default configurations:
        $ python tcnt2_tuning.py

    Run with custom configurations:
        $ python tcnt2_tuning.py `
            --db_path custom/tcnt2_optuna.db `
            --study_dir custom/optuna `
            --state 2 `
            --determinism `
            --fill_memory `
            --configs custom/tcnt2_optuna_configs.yaml `
            --device cpu `
            --mode resume `
            --optimized_dataset `
            --show_plots `
            --no-verbose

Outputs:
    - Standard Output: Dataloader batch inspection, Masked Weighted
      Focal Loss parameter calculations, past trial history, real-time
      metrics per epoch and trial and the final summary report.
    - SQLite Database `.db` file: A file that stores multiple studies,
      tracks all trial parameters and scores, enabling study pausing,
      resuming and parallel execution.
    - PNG file: A formatted confusion matrix plot for the absolute
      best-performing trial.
    - HTML files: Optuna-generated HTML interactive visualizations of
      the optimization history, parallel coordinates and parameter
      importances.
    - YAML File: A summary report containing the exact hyperparameter
      values and validation metrics of the best trial.
"""


import os
import json
import argparse

import torch
import yaml
import optuna
import pandas as pd
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import src.learning.training_utils as trn
import src.learning.tuning_utils as tune
from src.seed_utils import set_seed
from src.arg_parse_utils import print_args, AlignedHelpFormatter
from src.data.dataset import MesaDataset
from src.models.tcnt import TCnTNetwork
from src.learning.loss import (
    calculate_alpha_parameters,
    MaskedWeightedFocalLoss
)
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
    Parses command-line arguments for the TCnT2 tuning script.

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
            'Executes the Optuna tuning pipeline of the TCnT2 architecture.'
        ),
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )

    # Path
    # ----------------------
    path_group = parser.add_argument_group('Path Configurations')

    path_group.add_argument(
        '--db_path',
        type=str,
        default='/Data/models/TCnT2/optuna/tcnt2_optuna.db',
        metavar='FILE',
        help='Path to save the SQLite database for Optuna.'
    )

    path_group.add_argument(
        '--study_dir',
        type=str,
        default='/Data/models/TCnT2/optuna',
        metavar='DIR',
        help='Directory to save study resulting files.'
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
        default='configs/tcnt2_optuna_configs.yaml',
        metavar='FILE',
        help=(
            'Path to the Optuna hyperparameter tuning '
            'configuration YAML file.'
        )
    )

    general_group.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cuda',
        help='Device to run the tuning on. `cuda` works only if available.'
    )

    general_group.add_argument(
        '--mode',
        type=str,
        choices=['new', 'resume', 'resume_add'],
        default='new',
        help=(
            'Execution mode. '
            '[`new`: Deletes existing study and restarts.] '
            '[`resume`: Resumes study until it reaches '
            'the initial `n_trials`.] '
            '[`resume_add`: Resumes study and adds `n_trials` more trials.]'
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
    data_analysis_csv_file = cfg['dataset']['paths']['data_analysis_csv_file']

    data_channels = cfg['dataset']['channels']['data_channels']
    label_channels = cfg['dataset']['channels']['label_channels']

    ox_status_weights = cfg['dataset']['ox_status_weights']

    window_size_sec = cfg['dataset']['windows']['window_size_sec']
    step_size_sec = cfg['dataset']['windows']['step_size_sec']
    downsample_factor = cfg['dataset']['windows']['downsample_factor']

    train_batch_size = cfg['dataloader']['train_batch_size']
    val_batch_size = cfg['dataloader']['val_batch_size']
    n_workers = cfg['dataloader']['n_workers']
    prefetch_factor = cfg['dataloader']['prefetch_factor']

    network_name = cfg['model']['network_name']
    base_tcn_configs = cfg['model']['tcn_configs']
    base_tf_configs = cfg['model']['tf_configs']
    base_loss_configs = cfg['model']['loss']
    base_optimizer_configs = cfg['model']['optimizer']
    base_optimizer_configs['betas'] = tuple(base_optimizer_configs['betas'])
    base_scheduler_configs = cfg['model']['scheduler']

    epochs = cfg['model']['train_params']['epochs']
    max_grad_norm = cfg['model']['train_params']['max_grad_norm']
    monitor_metric = cfg['model']['train_params']['monitor_metric']

    study_name = cfg['optuna']['study_name']
    n_trials = cfg['optuna']['n_trials']
    direction = cfg['optuna']['direction']
    sampler_configs = cfg['optuna']['samplers']['tpe'].copy()
    pruner_configs = cfg['optuna']['pruners']['median'].copy()
    suggested_params = cfg['optuna']['search_space']


    with open(data_split_json_file, 'r') as file:
        data_splits = json.load(file)
    
    with open(norm_stats_json_file, 'r') as file:
        norm_stats = json.load(file)
    
    distributions_df = pd.read_csv(
        data_analysis_csv_file,
        dtype={'Subject_ID': str}
    )

    hr_channel_name = (
        'HR_estimated'
        if 'HR_estimated' in data_channels
        else 'HR'
    )

    optuna_train_subjects = data_splits['optuna_train']

    if os.path.dirname(args.db_path):
        os.makedirs(os.path.dirname(args.db_path), exist_ok=True)
    storage_path = f'sqlite:///{args.db_path}'

    study_dir = f'{args.study_dir}/{study_name}'
    os.makedirs(study_dir, exist_ok=True)

    p = (print, lambda *args, **kwargs: None)[not args.verbose]


    data_generator = set_seed(
        seed=args.state,
        determinism=args.determinism,
        uninitialized_memory=args.fill_memory
    )


    persistent_workers = bool(n_workers)

    train_dataset: torch.utils.data.Dataset
    val_dataset: torch.utils.data.Dataset

    if args.optimized_dataset:
        train_dataset = MesaDatasetOptimized(
            hdf5_dir,
            optuna_train_subjects,
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            ox_status_weights=ox_status_weights,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor,
            max_cache_size=max_cache_size
        )

        val_dataset = MesaDatasetOptimized(
            hdf5_dir,
            data_splits['optuna_val'],
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            ox_status_weights=ox_status_weights,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor,
            max_cache_size=max_cache_size
        )

        train_sampler = SubjectChunkSampler(
            window_map=train_dataset.window_map,
            batch_size=train_batch_size,
            chunk_size=chunk_size,
            shuffle=True,
            generator=data_generator
        )

        val_sampler = SubjectChunkSampler(
            window_map=val_dataset.window_map,
            batch_size=val_batch_size,
            chunk_size=chunk_size,
            shuffle=False
        )
    
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            persistent_workers=persistent_workers
        )

        val_loader = DataLoader(
            dataset=val_dataset,
            batch_sampler=val_sampler,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            persistent_workers=persistent_workers
        )
    else:
        train_dataset = MesaDataset(
            hdf5_dir,
            optuna_train_subjects,
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            ox_status_weights=ox_status_weights,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor
        )

        val_dataset = MesaDataset(
            hdf5_dir,
            data_splits['optuna_val'],
            norm_stats,
            data_channels=data_channels,
            label_channels=label_channels,
            ox_status_weights=ox_status_weights,
            window_size_sec=window_size_sec,
            step_size_sec=step_size_sec,
            downsample_factor=downsample_factor
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            # worker_init_fn=seed_worker,
            generator=data_generator,
            persistent_workers=persistent_workers
        )

        val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            num_workers=n_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_mem_flag,
            persistent_workers=persistent_workers
        )


    if args.verbose:

        overlap_sec = window_size_sec - step_size_sec
        overlap_percent = overlap_sec / window_size_sec

        line_len = 75
        print(' Dataset/Dataloader Info '.center(line_len,'='))
        print(
            f'\nTotal {window_size_sec:.3f}sec ({overlap_sec:.3f}sec '
            f'=> {overlap_percent:.2%} overlap) Windows available:'
        )
        print(f' - Train -> {len(train_dataset):>8}')
        print(f' - Val   -> {len(val_dataset):>8}\n')

        secondary_line_len = 50        
        print('-' * secondary_line_len)
        print('Train Dataloader Batch Inspection'.center(secondary_line_len))
        print('-' * secondary_line_len)

        rng_state_snapshot = data_generator.get_state()

        for batch in train_loader:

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

        data_generator.set_state(rng_state_snapshot)
        del batch, key, value, rng_state_snapshot

        print('\n' + '='*line_len + '\n\n')


    line_len = 74
    p(' Focal Loss Parameter Calculation '.center(line_len, '='))
    p('Calculating Resp Event Classification Alpha parameters...')
    alpha = calculate_alpha_parameters(
        train_subjects=optuna_train_subjects,
        distributions_df=distributions_df,
        classes=RESP_CLASSES,
        use_sqrt_freqs=True,
        verbose=args.verbose
    )
    base_loss_configs.update({'alpha': alpha})
    p('\n' + '='*line_len + '\n\n')


    line_len = 74
    print(' Optuna Hyperparameter Optimization '.center(line_len, '='))
    print()

    sampler_configs.pop('cls', None)
    pruner_configs.pop('cls', None)

    sampler = optuna.samplers.TPESampler(**sampler_configs, seed=args.state)
    pruner = optuna.pruners.MedianPruner(**pruner_configs)

    if args.mode == 'new':
        try:
            optuna.delete_study(study_name=study_name, storage=storage_path)
            print(
                f"[Mode 'new']: Restarting '{study_name}' study.\n"
                f'Deleted existing study at {args.db_path}.'
            )
        except KeyError:
            pass

    study = optuna.create_study(
        storage=storage_path,
        sampler=sampler,
        pruner=pruner,
        study_name=study_name,
        direction=direction,
        load_if_exists=True
    )

    print(f'\nSampler: {study.sampler.__class__.__name__}')
    for config, value in sampler_configs.items():
        print(f' - {config}: {value}')
    print(f'\nPruner: {study.pruner.__class__.__name__}')
    for config, value in pruner_configs.items():
        print(f' - {config}: {value}')

    print()

    
    completed_trials = len(study.trials)
    
    if args.mode == 'resume':
        trials_left = max(0, n_trials - completed_trials)
        print(
            f"[Mode 'resume']: {completed_trials}/{n_trials} trials already "
            'executed.\n'
            f'Resuming study from trial: {completed_trials}'
        )
    else:
        trials_left = n_trials
        print(
            "[Mode 'new'/'resume_add'] "
            f'{completed_trials}/{completed_trials + n_trials} trials already '
            'executed.\n'
            f'Resuming study from trial: {completed_trials}'
        )

    if completed_trials > 0 and args.mode != 'new':
        secondary_line_len = 109
        print('\n\n' + '='*secondary_line_len)
        print(' Past Trials '.center(secondary_line_len))
        print('=' * secondary_line_len)
        print(f" {'Trial':^7} | {'State':^10} | {monitor_metric:^12} | Params")
        print('-' * secondary_line_len)

        for past_trial in study.trials:

            if past_trial.state.name in ['COMPLETE', 'PRUNED', 'FAIL']:
                score = (
                    f'{past_trial.value:.4f}'
                    if past_trial.value is not None
                    else '---'
                )
                
                params_str = ', '.join([
                    f'{parameter}: {value}'
                    for parameter, value in past_trial.params.items()
                ])

                print(
                    f' {past_trial.number:>7} | '
                    f'{past_trial.state.name:^10} | '
                    f'{score:>12} | '
                    f'{params_str}'
                )
        print('='*secondary_line_len + '\n')

    if trials_left > 0:
        study.optimize(
            lambda trial: tune.tuning_objective(
                trial=trial,
                suggested_params_space=suggested_params,
                train_loader=train_loader,
                val_loader=val_loader,
                n_inputs=2,
                model_class=TCnTNetwork,
                base_tcn_cfg=base_tcn_configs,
                base_tf_cfg=base_tf_configs,
                loss_fn_class=MaskedWeightedFocalLoss,
                base_loss_fn_cfg=base_loss_configs,
                optimizer_class=optim.AdamW,
                base_optimizer_cfg=base_optimizer_configs,
                scheduler_class=optim.lr_scheduler.OneCycleLR,
                base_scheduler_cfg=base_scheduler_configs,
                train_loop_fn=trn.train_loop_tcnt2,
                val_loop_fn=trn.val_loop_tcnt2,
                device=device,
                class_names=RESP_CLASSES,
                epochs=epochs,
                hr_channel_name=hr_channel_name,
                max_grad_norm=max_grad_norm,
                monitor_metric=monitor_metric,
                monitor_mode=direction,
                amp_enabled=amp_enabled
            ),
            n_trials=trials_left,
            # catch=(Exception,),
            gc_after_trial=True,
            show_progress_bar=False
        )

    print()

    tune.print_study_summary(
        study=study,
        monitor_metric=monitor_metric,
        monitor_mode=direction,
        class_names=RESP_CLASSES,
        study_name=study_name,
        model_name=network_name,
        hierarchical=True,
        cm_png_path=f'{study_dir}/best_trial_val_confusion_matrix.png',
        show_plot=args.show_plots
    )

    print()

    tune.generate_optuna_plots(
        study=study,
        study_name=study_name,
        save_dir=study_dir,
        monitor_metric=monitor_metric
    )

    print('\n' + '='*line_len)

    tune.export_best_params_yaml(
        study=study,
        monitor_metric=monitor_metric,
        monitor_mode=direction,
        save_path=f'{study_dir}/study_best_metrics.yaml'
    )

    if args.show_plots:
        plt.show()


if __name__ == '__main__':
    main()
