"""
Hyperparameter tuning utilities for PyTorch models using Optuna.

This module provides tools for conducting automated hyperparameter
optimization using the Optuna framework. It includes functions to
recursively sample complex nested search spaces, a core objective
function that integrates PyTorch training loops with Optuna pruning and
comprehensive post-study evaluation utilities for printing summaries,
generating interactive HTML plots and exporting optimal parameters to
YAML files.
"""


import gc
import os
import yaml
import copy
import time
from typing import Callable, Type

import optuna
import torch
import numpy as np
import optuna.visualization as vis
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
    MulticlassCohenKappa,
    MulticlassConfusionMatrix,
    MulticlassStatScores
)

from src.learning.training_utils import (
    plot_confusion_matrix,
    print_classification_report
)


def sample_search_space(trial: optuna.Trial, space_configs: dict) -> dict:
    """
    Recursively walks through a nested YAML search space dictionary and
    samples hyperparameter values.

    Args:
        trial (optuna.Trial): The current Optuna trial object used for
            suggesting hyperparameters.
        space_configs (dict): A nested dictionary defining the parameter
            search space and distributions (e.g. `{lr: {type: 'float',
            low: 5.0e-5, high: 3.0e-3, log: true}}`).

    Returns:
        dict: A flattened dictionary containing the sampled
            hyperparameter names and their trial values.
    """
    space_sample = {}
    for param, configs in space_configs.items():
        if isinstance(configs, dict):
            if 'type' in configs:
                cfgs = configs.copy()
                param_type = cfgs.pop('type')
                suggest_fn = getattr(trial, f'suggest_{param_type}')
                space_sample[param] = suggest_fn(param, **cfgs)
            else:
                space_sample[param] = sample_search_space(trial, configs)
        else:
            space_sample[param] = configs

    return space_sample


def tuning_objective(
    trial: optuna.Trial,
    suggested_params_space: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_inputs: int,
    model_class: Type[torch.nn.Module],
    base_tcn_cfg: dict,
    base_tf_cfg: dict,
    loss_fn_class: Type[torch.nn.Module],
    base_loss_fn_cfg: dict,
    optimizer_class: Type[torch.optim.Optimizer],
    base_optimizer_cfg: dict,
    scheduler_class: Type[torch.optim.lr_scheduler.OneCycleLR] | None,
    base_scheduler_cfg: dict,
    train_loop_fn: Callable,
    val_loop_fn: Callable,
    device: torch.device,
    class_names: list[str],
    epochs: int,
    hr_channel_name: str = 'HR_estimated',
    max_grad_norm: float | None = 1.0,
    monitor_metric: str = 'val_f1_macro',
    monitor_mode: str = 'maximize',
    amp_enabled: bool = True
) -> float:
    """
    Executes a complete training and validation pipeline for a single
    Optuna trial.

    This function instantiates the model, loss criterion, optimizer and
    scheduler using the trial's sampled (by
    [`sample_search_space()`][sample_search_space]) hyperparameters. It
    executes the training and validation loops across the specified
    number of epochs, evaluates the monitored metric, logs validation
    metrics including the confusion matrix and a classification report
    as user attributes and halts unpromising trials via Optuna's pruning
    mechanism. After each trial, an aggressive memory cleanup (garbage
    collection and CUDA cache clearing) is executed to prevent
    Out-Of-Memory (OOM) errors during extensive sweeps.

    Args:
        trial (optuna.Trial): The current Optuna trial object.
        suggested_params_space (dict): The nested dictionary defining
            the search space to sample from.
        train_loader (DataLoader): The training data loader.
        val_loader (DataLoader): The validation data loader.
        n_inputs (int): The number of input channels for the model.
        model_class (Type[torch.nn.Module]): The uninstantiated PyTorch
            model class. Must be modeled after
            [`TCnTNetwork`][tcnt.TCnTNetwork].
        base_tcn_cfg (dict): The base configuration dictionary for the
            TCN component.
        base_tf_cfg (dict): The base configuration dictionary for the
            Transformer component.
        loss_fn_class (Type[torch.nn.Module]): The uninstantiated loss
            function class.
        base_loss_fn_cfg (dict): The base configuration dictionary for
            the loss function.
        optimizer_class (Type[torch.optim.Optimizer]): The
            uninstantiated optimizer class.
        base_optimizer_cfg (dict): The base configuration dictionary for
            the optimizer.
        scheduler_class (Type[LRScheduler] | None): The uninstantiated
            learning rate scheduler class. If `None`, then no scheduler
            is used.
        base_scheduler_cfg (dict): The base configuration dictionary for
            the scheduler.
        train_loop_fn (Callable): The specific training loop function to
            execute per epoch. Must be modeled after
            [`train_loop_tcnt1()`][training_utils.train_loop_tcnt1] or
            [`train_loop_tcnt2()`][training_utils.train_loop_tcnt2].
        val_loop_fn (Callable): The specific validation loop function to
            execute per epoch. Must be modeled after
            [`val_loop_tcnt1()`][training_utils.val_loop_tcnt1] or
            [`val_loop_tcnt2()`][training_utils.val_loop_tcnt2].
        device (torch.device): The device (CPU/GPU) to run the trial on.
        class_names (list[str]): The string labels of the target
            classes.
        epochs (int): The total number of epochs to train the trial.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel. Defaults to `'HR_estimated'`.
        max_grad_norm (float | None, optional): The maximum allowed norm
            for gradient clipping. If `None`, clipping is disabled.
            Defaults to `1.0`.
        monitor_metric (str, optional): The metric key used to evaluate
            and prune the trial. Defaults to `'val_f1_macro'`.
        monitor_mode (str, optional): The optimization direction
            (`'maximize'` or `'minimize'`). Defaults to `'maximize'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision (AMP). Defaults to `True`.

    Raises:
        optuna.TrialPruned: If the trial is unpromising or encounters a
            `NaN` loss.

    Returns:
        float: The absolute best score achieved for the monitored metric
            during this specific trial.
    """

    line_len = 134

    num_classes = len(class_names)

    sampled_params = sample_search_space(trial, suggested_params_space)

    if 'max_grad_norm' in sampled_params:
        max_grad_norm = sampled_params.pop('max_grad_norm')

    tcn_cfg = copy.deepcopy(base_tcn_cfg)
    tcn_cfg.update(sampled_params.get('tcn_configs', {}))
    if 'tcn_dropout' in tcn_cfg:
        tcn_cfg['dropout'] = tcn_cfg.pop('tcn_dropout')

    tf_cfg = copy.deepcopy(base_tf_cfg)
    tf_cfg.update(sampled_params.get('tf_configs', {}))
    if 'tf_dropout' in tf_cfg:
        tf_cfg['dropout'] = tf_cfg.pop('tf_dropout')

    model = model_class(
        n_inputs=n_inputs,
        n_classes=num_classes,
        tcn_kwargs=tcn_cfg,
        transformer_kwargs=tf_cfg
    ).to(device)

    loss_fn_cfg = copy.deepcopy(base_loss_fn_cfg)
    loss_fn_cfg.update(sampled_params.get('loss', {}))
    loss_fn = loss_fn_class(**loss_fn_cfg).to(device)

    optimizer_cfg = copy.deepcopy(base_optimizer_cfg)
    optimizer_cfg.update(sampled_params.get('optimizer', {}))
    optimizer = optimizer_class(model.parameters(), **optimizer_cfg)

    scheduler: LRScheduler | None = None
    if scheduler_class is not None:
        scheduler_cfg = copy.deepcopy(base_scheduler_cfg)
        scheduler_cfg.update(sampled_params.get('scheduler', {}))
        scheduler = scheduler_class(
            optimizer,
            max_lr=optimizer_cfg['lr'],
            steps_per_epoch=len(train_loader),
            epochs=epochs,
            **scheduler_cfg
        )

    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    metrics = MetricCollection({
        'accuracy': MulticlassAccuracy(
            num_classes=num_classes,
            average='micro',
            ignore_index=-1
        ),
        'f1_macro': MulticlassF1Score(
            num_classes=num_classes,
            average='macro',
            ignore_index=-1
        ),
        'kappa': MulticlassCohenKappa(
            num_classes=num_classes,
            ignore_index=-1
        ),
        'precision_per_class': MulticlassPrecision(
            num_classes=num_classes,
            average=None,
            ignore_index=-1
        ),
        'recall_per_class': MulticlassRecall(
            num_classes=num_classes,
            average=None,
            ignore_index=-1
        ),
        'f1_per_class': MulticlassF1Score(
            num_classes=num_classes,
            average=None,
            ignore_index=-1
        ),
        'stats': MulticlassStatScores(
            num_classes=num_classes,
            average=None,
            ignore_index=-1
        )
    }).to(device)

    cm_metric = MulticlassConfusionMatrix(
        num_classes=num_classes,
        ignore_index=-1
    ).to(device)


    best_score = float('-inf') if monitor_mode == 'maximize' else float('inf')

    print('\n'+ '='*line_len)
    print(f' Trial {trial.number} '.center(line_len))
    print('=' * line_len)
    print(f'\nParams: {trial.params}\n')
    print('-' * line_len)
    print(
        f" {'Epoch':^7} | {'Train Loss':^12} | {'Val Loss':^12} "
        f"| {'Accuracy':^9} | {'Kappa':^9} | {'F1 Macro':^9} | {'lr':^10}"
        f"| {'Time':^8} | {'Status':^32}"
    )
    print('-' * line_len)

    try:
        for epoch in range(1, epochs + 1):

            start_time = time.time()
            current_lr = optimizer.param_groups[0]['lr']
            
            train_loss = train_loop_fn(
                dataloader=train_loader,
                model=model,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                max_grad_norm=max_grad_norm,
                device=device,
                hr_channel_name=hr_channel_name,
                amp_enabled=amp_enabled,
                scaler=scaler
            )

            val_metrics = val_loop_fn(
                dataloader=val_loader,
                model=model,
                loss_fn=loss_fn,
                device=device,
                metrics=metrics,
                cm_metric=cm_metric,
                hr_channel_name=hr_channel_name,
                amp_enabled=amp_enabled,
                class_names=class_names
            )

            val_loss = val_metrics['loss']

            metrics_dict = {
                'val_loss': val_loss,
                'val_acc': val_metrics['accuracy'],
                'val_kappa': val_metrics['kappa'],
                'val_f1_macro': val_metrics['f1_macro']
            }

            epoch_mins, epoch_secs = divmod(time.time() - start_time, 60)
            time_str = f'{int(epoch_mins)}m {int(epoch_secs)}s'

            current_score = metrics_dict[monitor_metric]

            is_nan_loss = not (
                np.isfinite(val_loss)
                and np.isfinite(current_score)
            )

            status = ''
            prune_flag = False

            if is_nan_loss:
                status = 'NAN LOSS => PRUNED!'
            else:
                if monitor_mode == 'maximize':
                    is_best = current_score > best_score
                else:
                    is_best = current_score < best_score

                if is_best:
                    best_score = current_score
                    status = f'{monitor_metric} improved => Saved Best'

                    trial.set_user_attr('best_step', epoch)
                    trial.set_user_attr(
                        f'best_{monitor_metric}',
                        metrics_dict[monitor_metric]
                    )
                    trial.set_user_attr('best_step_metrics', metrics_dict)
                    trial.set_user_attr(
                        'classification_report',
                        val_metrics['classification_report']
                    )
                    trial.set_user_attr(
                        'confusion_matrix',
                        val_metrics['confusion_matrix'].tolist()
                    )

                trial.report(current_score, epoch)
                prune_flag = trial.should_prune()

                if prune_flag:
                    status = "PRUNED!"

            print(
                f' {epoch:>3}/{epochs:<3} | {train_loss:>12.4f} '
                f"| {metrics_dict['val_loss']:>12.4f} "
                f"| {metrics_dict['val_acc']:>9.4f} "
                f"| {metrics_dict['val_kappa']:>9.4f} "
                f"| {metrics_dict['val_f1_macro']:>9.4f} "
                f'| {current_lr:>10.2e} | {time_str:>8} | {status}'
            )
            
            if prune_flag or is_nan_loss:
                print('-'*line_len + '\n')
                raise optuna.TrialPruned()

        print('-'*line_len + '\n')

        return best_score
    
    finally:
        del model, optimizer, scheduler, loss_fn, scaler, metrics, cm_metric
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def print_study_summary(
    study: optuna.Study,
    monitor_metric: str,
    monitor_mode: str,
    class_names: list[str],
    study_name: str,
    model_name: str = 'Model',
    hierarchical: bool = False,
    cm_png_path: str | None = None,
    show_plot: bool = True
) -> None:
    """
    Prints a comprehensive summary of a completed Optuna study.

    Extracts the best trial from the study, prints its winning
    hyperparameters, displays the validation metrics and leverages the
    logged user attributes to output the best epoch's classification
    report and confusion matrix plot. The confusion matrix is plotted
    using [`plot_confusion_matrix()`][plot_confusion_matrix] and the
    classification report printed by
    [`print_classification_report()`][print_classification_report].

    Args:
        study (optuna.Study): The completed Optuna study object.
        monitor_metric (str): The metric that was optimized during the
            study.
        monitor_mode (str): The optimization direction (`'maximize'` or
            `'minimize'`).
        class_names (list[str]): The string labels of the target
            classes.
        study_name (str): The identifier string for the study.
        model_name (str, optional): A name for the model to display in
            the printout. Defaults to `'Model'`.
        hierarchical (bool, optional): If set `True` and the confusion
            matrix is 5x5, generates a 2x2 subplot grid showcasing
            5-class, 4-class, 3-class and 2-class merged matrices.
            Defaults to `False`.
        cm_png_path (str | None, optional): Path to save the generated
            confusion matrix plot. Defaults to `None`.
        show_plot (bool, optional): Set `True` to display the confusion
            matrix plot on screen. Defaults to `True`.

    Returns:
        None: This function only prints to standard output and presents
            a figure.
    """

    line_len = 60

    print(f' {study_name} Summary '.center(line_len, '='))

    best_trial = study.best_trial
    best_step = best_trial.user_attrs['best_step']
    best_metrics = best_trial.user_attrs['best_step_metrics']
    class_report = best_trial.user_attrs['classification_report']
    cm = np.array(best_trial.user_attrs['confusion_matrix'])

    print(
        f'\nBest {model_name} performance: '
        f'Trial {best_trial.number} (Step: {best_step})'
    )

    print(f"\nWinning Parameters:")
    for parameter, value in best_trial.params.items():
        print(f' - {parameter:<15}: {value}')

    print(f'\nMonitor metric: {monitor_metric}')
    print(f'Monitor mode:   {monitor_mode}\n')
    print(f"Val Loss      : {best_metrics['val_loss']:.4f}")
    print(f"Val Acc       : {best_metrics['val_acc']:.4f}")
    print(f"Val Kappa     : {best_metrics['val_kappa']:.4f}")
    print(f"Val F1 Macro  : {best_metrics['val_f1_macro']:.4f}")

    print('\n--- Confusion Matrix ---')
    print(cm)
    print()
    plot_confusion_matrix(
        cm=cm,
        network_name=f'{study_name} Best Trial',
        class_names=class_names,
        hierarchical=hierarchical,
        output_png_path=cm_png_path,
        show_plot=show_plot
    )

    print('\n--- Classification Report ---\n')
    print_classification_report(class_report)
    
    print('\n' + '='*line_len)


def generate_optuna_plots(
    study: optuna.Study,
    study_name: str,
    save_dir: str,
    monitor_metric: str = 'Objective Value'
) -> None:
    """
    Generates and saves interactive HTML plots for an Optuna study.

    Creates optimization history, parallel coordinate and parameter
    importance visualizations using Optuna's native plotting tools and
    exports them as interactive HTML files to the designated directory.

    Args:
        study (optuna.Study): The completed Optuna study object.
        study_name (str): The identifier string for the study which is
            used to prefix the output file names.
        save_dir (str): The directory path to save the HTML files.
        monitor_metric (str, optional): The metric that was optimized
            during the study to display on the plot axes. Defaults to
            `'Objective Value'`.

    Returns:
        None: This function only exports the `.html` plot files.
    """
  
    print(f"Generating '{study_name}' study plots...")
    
    os.makedirs(save_dir, exist_ok=True)

    fig_history = vis.plot_optimization_history(
        study,
        target_name=monitor_metric
    )
    fig_history.write_html(
        os.path.join(save_dir, f'{study_name}_optimization_history.html')
    )

    fig_parallel = vis.plot_parallel_coordinate(
        study,
        target_name=monitor_metric
    )
    fig_parallel.write_html(
        os.path.join(save_dir, f'{study_name}_parallel_coordinate.html')
    )

    fig_importances = vis.plot_param_importances(
        study,
        target_name=monitor_metric
    )
    fig_importances.write_html(
        os.path.join(save_dir, f'{study_name}_param_importances.html')
    )

    print(f'Interactive HTML plots successfully saved to: {save_dir}')


def export_best_params_yaml(
    study: optuna.Study,
    monitor_metric: str,
    monitor_mode: str,
    save_path: str
)-> None:
    """
    Exports the best hyperparameters and evaluation metrics of an Optuna
    study to a YAML file.

    Extracts the hyperparameters, the metrics and general information of
    the best performing trial and saves them in a structured `.yaml`
    file for experiment logging.

    Args:
        study (optuna.Study): The completed Optuna study object.
        monitor_metric (str): The metric that was optimized
            during the study.
        monitor_mode (str): The optimization direction (`'maximize'` or
            `'minimize'`).
        save_path (str): The destination file path for the exported
            YAML.

    Raises:
        ValueError: If the study contains no completed trials.

    Returns:
        None: This function only exports the summary `.yaml` file.
    """

    complete_trials = [
        t
        for t in study.trials 
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if len(complete_trials) == 0:
        raise ValueError(
            '[Error] No finished trials detected. Unable to export parameters'
        )

    best_trial = study.best_trial
    
    export_data = {
        'study_name': study.study_name,
        'best_trial_number': best_trial.number,
        'monitor_metric': monitor_metric,
        'direction': monitor_mode,
        f'best_{monitor_metric}': best_trial.value,
        'best_metrics': best_trial.user_attrs['best_step_metrics'],
        'best_parameters': best_trial.params
    }

    with open(save_path, 'w') as file:
        yaml.dump(export_data, file, default_flow_style=False, sort_keys=False)
        
    print(f'Best parameters successfully exported to: {save_path}')
