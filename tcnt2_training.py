"""
TCnT2 (Respiratory Event Classifier) model training script.

This script executes the complete training, validation and evaluation
pipeline of the Hybrid TCN-Transformer architecture aimed for
multi-class Respiratory Event classification (TCnT2) using Heart Rate
and PPG signals. It orchestrates everything from data loading and loss
weighting to model training and comprehensive performance visualization.

Pipeline Behavior:
    1. Configuration & Setup: Parses command-line arguments, loads
       detailed architectural and hyperparameter configurations from a
       specified YAML file and configures the execution device and
       determinism.
    2. Data Loading: Instantiates the MESA datasets (standard or 
       optimized) and sets up the DataLoaders to feed the requested
       train/val splits (or Optuna subsets).
    3. Model Initialization: Instantiates the TCnT2 network and
       calculates the alpha parameters for the masked and weighted
       variant of Focal Loss criterion based on the training set's
       class sizes.
    4. Model Training: Delegates training execution to the fitting
       function, managing epoch loops, Automatic Mixed Precision (AMP),
       gradient clipping, `OneCycleLR` scheduling, checkpointing and
       early stopping.
    5. Evaluation & Export: Restores the best-performing model weights,
       exports validation metrics and classification reports to a YAML
       file and generates comprehensive plots for the learning rate
       schedule, training history curves and the final confusion matrix.

Usage:
    To see all available arguments and their descriptions:
        $ python tcnt2_training.py --help

    Run with default configurations:
        $ python tcnt2_training.py

    Run with custom configurations:
        $ python tcnt2_training.py `
            --output_lr_path custom/TCnT2_lr.png `
            --best_model_path custom/TCnT2_best_model.pth `
            --latest_checkpoint_path custom/TCnT2_latest_check.pth `
            --output_curves_path custom/TCnT2_learning_curves.png `
            --output_cm_path custom/TCnT2_val_confusion_matrix.png `
            --output_metrics_yaml_path custom/TCnT2_best_metrics.yaml `
            --state 2 `
            --determinism `
            --fill_memory `
            --configs custom/tcnt2_training_configs.yaml `
            --tuning_enabled `
            --optimized_dataset `
            --resume `
            --device cpu `
            --show_plots `
            --no-verbose

Outputs:
    - Standard Output: Dataloader batch inspection, model architecture
      summary, Masked Weighted Focal Loss parameter calculations,
      epoch-by-epoch training progress and the final classification
      report.
    - Model Checkpoint `.pth` files: The `state_dict` of the
      best-performing epoch and the latest checkpoint for resuming.
    - PNG files: Figure plots for the learning rate schedule, historical
      learning curves (loss and metrics) and a formatted confusion
      matrix.
    - YAML File: A metrics report containing the best epoch's evaluation
      scores and comprehensive classification report.
"""


import json
import copy
import argparse

import torch
import yaml
import pandas as pd
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LRScheduler

import src.learning.training_utils as trn
from src.seed_utils import set_seed
from src.arg_parse_utils import print_args, AlignedHelpFormatter
from src.data.dataset import MesaDataset
from src.models.tcnt import TCnTNetwork
from torchinfo import summary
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
    Parses command-line arguments for the TCnT2 training script.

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
            'Executes the training pipeline of the TCnT2 architecture.'
        ),
        formatter_class=AlignedHelpFormatter,
        usage="%(prog)s [options]"
    )

    # Path
    # ----------------------
    path_group = parser.add_argument_group('Path Configurations')

    path_group.add_argument(
        '--output_lr_path',
        type=str,
        default='/Data/models/TCnT2/val_results/TCnT2_lr.png',
        metavar='FILE',
        help='Path to save the learning rate scheduling `.png` of TCnT2 model.'
    )  

    path_group.add_argument(
        '--best_model_path',
        type=str,
        default='/Data/models/TCnT2/TCnT2_best_model.pth',
        metavar='FILE',
        help='Path to save the best TCnT2 model.'
    )

    path_group.add_argument(
        '--latest_checkpoint_path',
        type=str,
        default='/Data/models/TCnT2/TCnT2_latest_checkpoint.pth',
        metavar='FILE',
        help='Path to save the latest checkpoint of TCnT2 model.'
    )

    path_group.add_argument(
        '--output_curves_path',
        type=str,
        default='/Data/models/TCnT2/val_results/TCnT2_learning_curves.png',
        metavar='FILE',
        help='Path to save the learning curves `.png` of TCnT2 model.'
    )

    path_group.add_argument(
        '--output_cm_path',
        type=str,
        default=(
            '/Data/models/TCnT2/val_results/TCnT2_val_confusion_matrix.png'
        ),
        metavar='FILE',
        help=(
            'Path to save the validation confusion matrix `.png` '
            'of the best TCnT2 model.'
        )
    )

    path_group.add_argument(
        '--output_metrics_yaml_path',
        type=str,
        default='/Data/models/TCnT2/val_results/TCnT2_best_metrics.yaml',
        metavar='FILE',
        help='Path to save the best metrics YAML file.'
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
        default='configs/tcnt2_training_configs.yaml',
        metavar='FILE',
        help='Path to the experiment configuration YAML file.'
    )

    general_group.add_argument(
        '--tuning_enabled',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Set `True` to run on reduced dataset.'
    )

    general_group.add_argument(
        '--optimized_dataset',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set to `True` use optimized dataset that reduces the disk reads '
            'at the cost of training "randomness".'
        )
    )

    general_group.add_argument(
        '--resume',
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            'Set `True` to resume training from '
            'checkpoint of `latest_checkpoint_path`.'
        )
    )

    general_group.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda'],
        default='cuda',
        help='Device to run the training on. `cuda` works only if available.'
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
    tcn_configs = cfg['model']['tcn_configs']
    tf_configs = cfg['model']['tf_configs']

    gamma = cfg['model']['loss']['gamma']

    use_scheduler = cfg['model']['scheduler']['use_scheduler']
    pct_start = cfg['model']['scheduler']['pct_start']

    lr_max = cfg['model']['optimizer']['lr_max']
    weight_decay = cfg['model']['optimizer']['weight_decay']
    betas = tuple(cfg['model']['optimizer']['betas'])

    epochs = cfg['model']['train_params']['epochs']
    patience = cfg['model']['train_params']['patience']
    min_delta = cfg['model']['train_params']['min_delta']
    max_grad_norm = cfg['model']['train_params']['max_grad_norm']
    monitor_metric = cfg['model']['train_params']['monitor_metric']
    monitor_mode = cfg['model']['train_params']['monitor_mode']
    checkpoint_period = cfg['model']['train_params']['checkpoint_period']

    metrics_of_interest = cfg['model']['plot']['metrics_of_interest']


    with open(data_split_json_file, 'r') as file:
        data_splits = json.load(file)
    
    with open(norm_stats_json_file, 'r') as file:
        norm_stats = json.load(file)
    
    distributions_df = pd.read_csv(
        data_analysis_csv_file,
        dtype={'Subject_ID': str}
    )

    if args.tuning_enabled:
        train_split = data_splits['optuna_train']
        val_split = data_splits['optuna_val']
    else:
        train_split = data_splits['train']
        val_split = data_splits['val']

    hr_channel_name = (
        'HR_estimated'
        if 'HR_estimated' in data_channels
        else 'HR'
    )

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
            train_split,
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
            val_split,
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
            train_split,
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
            val_split,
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


    tcnt2_input_size = (train_batch_size, 2, train_dataset.window_size_samples)
    tcnt2 = TCnTNetwork(2, len(RESP_CLASSES), tcn_configs, tf_configs)
    tcnt2 = tcnt2.to(device)

    if args.verbose:
        print(f'\nTCnT2 input size = {tcnt2_input_size}\n')

        line_len = 100
        print('=' * line_len)
        print(f'{network_name} Model Summary'.center(line_len))
        fork_devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=fork_devices):
            summary(tcnt2, tcnt2_input_size)


    line_len = 74
    p('\n')
    p(' Focal Loss Parameter Calculation '.center(line_len, '='))
    p('\nCalculating Resp Event Classification Alpha parameters...')
    alpha = calculate_alpha_parameters(
        train_subjects=train_split,
        distributions_df=distributions_df,
        classes=RESP_CLASSES,
        use_sqrt_freqs=True,
        verbose=args.verbose
    )
    p('\n' + '='*line_len + '\n\n')


    loss = MaskedWeightedFocalLoss(
        alpha=alpha,
        gamma=gamma
    )
    loss = loss.to(device)

    optimizer = optim.AdamW(
        tcnt2.parameters(),
        lr=lr_max,
        weight_decay=weight_decay,
        betas=betas
    )

    scheduler: LRScheduler | None = None
    if use_scheduler:
        steps_per_epoch = len(train_loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr_max,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=pct_start
        )

        initial_scheduler_state = copy.deepcopy(scheduler.state_dict())


    initial_optimizer_state = copy.deepcopy(optimizer.state_dict())

    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    history = trn.fit_model(
        model=tcnt2,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss,
        optimizer=optimizer,
        device=device,
        train_loop_fn=trn.train_loop_tcnt2,
        val_loop_fn=trn.val_loop_tcnt2,
        network_name=network_name,
        class_names=RESP_CLASSES,
        hr_channel_name = hr_channel_name,
        epochs=epochs,
        patience=patience,
        min_delta=min_delta,
        scheduler=scheduler,
        max_grad_norm=max_grad_norm,
        best_model_path=args.best_model_path,
        latest_checkpoint_path=args.latest_checkpoint_path,
        checkpoint_period=checkpoint_period,
        monitor_metric=monitor_metric,
        monitor_mode=monitor_mode,
        amp_enabled=amp_enabled,
        scaler=scaler,
        resume=args.resume
    )

    trn.export_best_metrics_yaml(
        history=history,
        monitor_metric=monitor_metric,
        monitor_mode=monitor_mode,
        output_yaml_path=args.output_metrics_yaml_path,
        metrics_of_interest=metrics_of_interest
    )


    print('\n')

    optimizer.load_state_dict(initial_optimizer_state)

    if scheduler is not None:
        scheduler.load_state_dict(initial_scheduler_state)

        trn.plot_lr_schedule(
            scheduler,
            epochs,
            steps_per_epoch,
            network_name=network_name,
            output_png_path=args.output_lr_path,
            show_plot=args.show_plots
        )
    
    print('\n')

    metrics_to_plot = [
        metric
        for metric in metrics_of_interest
        if metric != 'val_loss'
    ]

    trn.plot_training_history(
        history,
        network_name=network_name,
        metrics_to_plot=metrics_to_plot,
        output_png_path=args.output_curves_path,
        show_plot=args.show_plots
    )

    print()
    trn.print_best_model_metrics(
        history,
        network_name=network_name,
        class_names=RESP_CLASSES,
        monitor_metric=monitor_metric,
        monitor_mode=monitor_mode,
        metrics_of_interest=metrics_of_interest,
        hierarchical=True,
        cm_png_path=args.output_cm_path,
        show_plot=args.show_plots
    )

    if args.show_plots:
        plt.show()


if __name__ == '__main__':
    main()
