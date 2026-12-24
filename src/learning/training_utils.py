"""
Training, validation and evaluation utilities for the model training
pipeline.

This module provides specialized training and validation loops for two
Hybrid TCN-Transformer (TCnT) networks (see
[`TCnTNetwork`][models.tcnt.TCnTNetwork] for detailed architecture), one
that receives single-channel inputs for Sleep/Wake classification and
one that receives multi-channel inputs for respiratory event
classification. It includes a comprehensive model fitting orchestrator
that manages early stopping, checkpointing, metric tracking and
automatic resumption of interrupted runs. Additionally, it offers tools
to visualize training histories, plot sample-level and event-level
confusion matrices, simulate learning rate schedules and export final
performance metrics.
"""


import time
import yaml
import os
import itertools
import copy
import warnings
import seaborn as sns
from typing import cast, Callable, Literal

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LRScheduler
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
from tqdm import tqdm

from src.learning.early_stopping import EarlyStopping


MetricValue = float | torch.Tensor | dict | str
HistoryDict = dict[str, list[MetricValue]]
EventEvalMode = Literal['iou', 'coverage']


def train_loop_tcnt1(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    hr_channel_name: str = 'HR_estimated',
    amp_enabled: bool = True,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: LRScheduler | None = None,
    max_grad_norm: float | None = 1.0
) -> float:
    """
    Executes a single training epoch for the TCnT1 (Sleep/Wake
    classifier) model.

    Processes the HR input of batches from the training dataloader,
    computes the forward pass using Automatic Mixed Precision (AMP) if
    enabled, calculates the loss and performs backpropagation with
    optional gradient clipping.

    Args:
        dataloader (DataLoader): The training data loader.
        model (torch.nn.Module): The PyTorch model to train.
        loss_fn (torch.nn.Module): The loss function criterion.
        optimizer (torch.optim.Optimizer): The optimization algorithm.
        device (torch.device): The device (CPU/GPU) to run the loop on.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel in the batch. Defaults to
            `'HR_estimated'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision for the forward pass. Defaults to `True`.
        scaler (torch.amp.GradScaler | None, optional): The gradient
            scaler used for AMP. Defaults to `None`.
        scheduler (LRScheduler | None, optional): The learning rate
            scheduler to step after each batch. Defaults to `None`.
        max_grad_norm (float | None, optional): The maximum allowed norm
            for gradient clipping. If `None`, clipping is disabled.
            Defaults to `1.0`.

    Returns:
        float: The average training loss for the epoch.
    """

    model.train()
    total_windows = 0
    train_loss = 0.0

    pbar = tqdm(
        dataloader, 
        desc='Epoch Training progress', 
        leave=False, 
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    for batch in pbar:

        hr = batch[hr_channel_name].to(device, non_blocking=True)
        X = hr.unsqueeze(1)

        batch_size = X.size(0)

        labels = batch['Sleep_stages'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled
        ):
            logits = model(X)
            logits_transposed = logits.transpose(1, 2)
            loss = loss_fn(logits_transposed, labels)

        train_loss += loss.item() * batch_size
        total_windows += batch_size

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm
                )

            optimizer.step()

        if scheduler is not None:
            scheduler.step()

    return train_loss / total_windows


def val_loop_tcnt1(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    metrics: MetricCollection,
    cm_metric: MulticlassConfusionMatrix,
    hr_channel_name: str = 'HR_estimated',
    amp_enabled: bool = True,
    class_names: list[str] = ['Wake', 'Sleep']
) -> dict[str, float | dict]:
    """
    Executes a single validation epoch for the TCnT1 (Sleep/Wake
    classifier) model.

    Evaluates the model using the Heart Rate input of the validation set
    without computing gradients. Computes the forward pass using
    Automatic Mixed Precision (AMP) if enabled, calculates the loss and
    then computes classification metrics including accuracy, macro F1,
    Cohen's kappa and the confusion matrix across all valid windows.

    Args:
        dataloader (DataLoader): The validation data loader.
        model (torch.nn.Module): The PyTorch model to evaluate.
        loss_fn (torch.nn.Module): The loss function criterion.
        device (torch.device): The device (CPU/GPU) to run the loop on.
        metrics (MetricCollection): TorchMetrics collection for general
            classification metrics.
        cm_metric (MulticlassConfusionMatrix): TorchMetrics object for
            computing the confusion matrix.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel in the batch. Defaults to
            `'HR_estimated'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision for the forward pass. Defaults to `True`.
        class_names (list[str], optional): A list of string labels
            representing the target classes. Defaults to `['Wake',
            'Sleep']`.

    Returns:
        dict[str, float | dict]: A dictionary containing the loss, the
            computed metrics (accuracy, macro F1, Cohen's kappa), the
            classification report and the confusion matrix array.
    """
    
    model.eval()
    total_windows = 0
    val_loss = 0.0

    metrics.reset()
    cm_metric.reset()

    pbar = tqdm(
        dataloader, 
        desc='Epoch Validation progress', 
        leave=False, 
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    with torch.no_grad():
        for batch in pbar:
            hr = batch[hr_channel_name].to(device, non_blocking=True)
            X = hr.unsqueeze(1)

            batch_size = X.size(0)

            labels = batch['Sleep_stages'].to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                logits = model(X)
                logits_transposed = logits.transpose(1, 2)
                loss = loss_fn(logits_transposed, labels)

            val_loss += loss.item() * batch_size
            total_windows += batch_size

            preds = torch.argmax(logits, dim=-1)

            metrics.update(preds, labels)
            cm_metric.update(preds, labels)

    results = metrics.compute()
    cm = cm_metric.compute().cpu().numpy()

    class_report = {}
    support_stats = results['stats']

    for i, class_name in enumerate(class_names):
        class_report[class_name] = {
            'precision': results['precision_per_class'][i].item(),
            'recall': results['recall_per_class'][i].item(),
            'f1-score': results['f1_per_class'][i].item(),
            'support': int(support_stats[i, 4].item())
        }

    class_report['accuracy'] = results['accuracy'].item()
    class_report['macro avg'] = {
        'f1-score': results['f1_macro'].item()
    }

    epoch_loss = val_loss / total_windows

    return {
        'loss': epoch_loss,
        'accuracy': results['accuracy'].item(),
        'f1_macro': results['f1_macro'].item(),
        'kappa': results['kappa'].item(),
        'classification_report': class_report,
        'confusion_matrix': cm
    }


def train_loop_tcnt2(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    hr_channel_name: str = 'HR_estimated',
    amp_enabled: bool = True,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: LRScheduler | None = None,
    max_grad_norm: float | None = 1.0
) -> float:
    """
    Executes a single training epoch for the TCnT2 (Respiratory Event
    classifier) model.

    Processes multi-channel inputs (PPG and HR) of batches
    from the training dataloader, calculates the forward pass using
    Automatic Mixed Precision (AMP) if enabled, computes a custom loss
    (modeled after
    [`MaskedWeightedFocalLoss`][loss.MaskedWeightedFocalLoss]) utilizing
    sample weights (`'OxStatus_weights'`) and sleep stage masking
    (Sleep/Wake) and finally performs backpropagation with optional
    gradient clipping.

    Args:
        dataloader (DataLoader): The training data loader.
        model (torch.nn.Module): The PyTorch model to train.
        loss_fn (torch.nn.Module): The custom weighted loss function
            criterion.
        optimizer (torch.optim.Optimizer): The optimization algorithm.
        device (torch.device): The device (CPU/GPU) to run the loop on.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel in the batch. Defaults to
            `'HR_estimated'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision for the forward pass. Defaults to `True`.
        scaler (torch.amp.GradScaler | None, optional): The gradient
            scaler used for AMP. Defaults to `None`.
        scheduler (LRScheduler | None, optional): The learning rate
            scheduler to step after each batch. Defaults to `None`.
        max_grad_norm (float | None, optional): The maximum allowed norm
            for gradient clipping. If `None`, clipping is disabled.
            Defaults to `1.0`.

    Returns:
        float: The average training loss for the epoch.
    """

    model.train()
    total_windows = 0
    train_loss = 0.0

    pbar = tqdm(
        dataloader, 
        desc='Epoch Training progress', 
        leave=False, 
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    for batch in pbar:

        pleth = batch['Pleth'].to(device, non_blocking=True)
        hr = batch[hr_channel_name].to(device, non_blocking=True)
        X = torch.stack((pleth, hr), dim=1)

        batch_size = X.size(0)

        labels = batch['Resp_events'].to(device, non_blocking=True)
        ox_weights = batch['OxStatus_weights'].to(device, non_blocking=True)
        sleep_stages = batch['Sleep_stages'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled
        ):
            logits = model(X)
            logits_transposed = logits.transpose(1, 2)
            loss = loss_fn(logits_transposed, labels, ox_weights, sleep_stages)

        train_loss += loss.item() * batch_size
        total_windows += batch_size

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_grad_norm
                )

            optimizer.step()

        if scheduler is not None:
            scheduler.step()

    return train_loss / total_windows


def val_loop_tcnt2(
    dataloader: DataLoader,
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    metrics: MetricCollection,
    cm_metric: MulticlassConfusionMatrix,
    hr_channel_name: str = 'HR_estimated',
    amp_enabled: bool = True,
    class_names: list[str] = [
        'Normal Breathing',
        'Central Apnea',
        'Obstructive Apnea',
        'Hypopnea',
        'SpO2 Desaturation'
    ]
) -> dict[str, float | dict]:
    """
    Executes a single validation epoch for the TCnT2 (Respiratory Event
    classifier) model.

    Evaluates the model using the PPG and the HR inputs of the
    validation set without computing gradients. Calculates the forward
    pass using Automatic Mixed Precision (AMP) if enabled, computes a
    custom loss (modeled after
    [`MaskedWeightedFocalLoss`][loss.MaskedWeightedFocalLoss]) utilizing
    sample weights (`'OxStatus_weights'`) and sleep stage masking
    (Sleep/Wake) and finally, before computing the validation metrics
    (accuracy, macro F1, Cohen's kappa, confusion matrix), applies
    strict masking to exclude ignore indices, awake periods and
    low-quality oximetry segments (`OxStatus_weights == 0.0`). 

    Args:
        dataloader (DataLoader): The validation data loader.
        model (torch.nn.Module): The PyTorch model to evaluate.
        loss_fn (torch.nn.Module): The loss function criterion.
        device (torch.device): The device (CPU/GPU) to run the loop on.
        metrics (MetricCollection): TorchMetrics collection for general
            classification metrics.
        cm_metric (MulticlassConfusionMatrix): TorchMetrics object for
            computing the confusion matrix.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel in the batch. Defaults to
            `'HR_estimated'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision for the forward pass. Defaults to `True`.
        class_names (list[str], optional): A list of string labels
            representing the target classes. Defaults to
            `['Normal Breathing', 'Central Apnea', 'Obstructive Apnea',
            'Hypopnea', 'SpO2 Desaturation']`.

    Returns:
        dict[str, float | dict]: A dictionary containing the loss, the
            computed metrics (accuracy, macro F1, Cohen's kappa), the
            classification report and the confusion matrix array.
    """

    model.eval()
    val_loss = 0.0
    total_windows = 0
    total_valid_samples = 0

    metrics.reset()
    cm_metric.reset()

    pbar = tqdm(
        dataloader, 
        desc='Epoch Validation progress', 
        leave=False, 
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    with torch.no_grad():
        for batch in pbar:

            pleth = batch['Pleth'].to(device, non_blocking=True)
            hr = batch[hr_channel_name].to(device, non_blocking=True)
            X = torch.stack((pleth, hr), dim=1)
            
            batch_size = X.size(0)

            labels = batch['Resp_events'].to(device, non_blocking=True)
            ox_weights = batch['OxStatus_weights'].to(
                device,
                non_blocking=True
            )
            sleep_stages = batch['Sleep_stages'].to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                logits = model(X)
                logits_transposed = logits.transpose(1, 2)
                loss = loss_fn(
                    logits_transposed,
                    labels,
                    ox_weights,
                    sleep_stages
                )

            val_loss += loss.item() * batch_size
            total_windows += batch_size

            preds = torch.argmax(logits, dim=-1)

            valid_mask = (
                (labels != loss_fn.ignore_index)
                & (sleep_stages != loss_fn.awake_class_idx)
                & (ox_weights > 0)  # ox_weights == 1.0 for strict
            )

            labels[~valid_mask] = -1

            metrics.update(preds, labels)
            cm_metric.update(preds, labels)

            total_valid_samples += valid_mask.sum().item()

    if total_valid_samples == 0:
        raise ValueError(
            'CRITICAL: Validation set contains ZERO valid windows.'
        )

    results = metrics.compute()
    cm = cm_metric.compute().cpu().numpy()

    class_report = {}

    support_stats = results['stats']

    for i, class_name in enumerate(class_names):
        class_report[class_name] = {
            'precision': results['precision_per_class'][i].item(),
            'recall': results['recall_per_class'][i].item(),
            'f1-score': results['f1_per_class'][i].item(),
            'support': int(support_stats[i, 4].item())
        }

    class_report['accuracy'] = results['accuracy'].item()
    class_report['macro avg'] = {
        'f1-score': results['f1_macro'].item()
    }

    epoch_loss = val_loss / total_windows

    return {
        'loss': epoch_loss,
        'accuracy': results['accuracy'].item(),
        'f1_macro': results['f1_macro'].item(),
        'kappa': results['kappa'].item(),
        'classification_report': class_report,
        'confusion_matrix': cm
    }


def fit_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train_loop_fn: Callable,
    val_loop_fn: Callable,
    network_name: str,
    class_names: list[str],
    hr_channel_name: str = 'HR_estimated',
    epochs: int = 150,
    patience: int = 30,
    min_delta: float = 1e-4,
    scheduler: LRScheduler | None = None,
    max_grad_norm: float | None = 1.0,
    best_model_path: str = 'best_model.pth',
    latest_checkpoint_path: str = 'latest_checkpoint.pth',
    checkpoint_period: int = 1,
    monitor_metric: str = 'val_f1_macro',
    monitor_mode: str = 'maximize',
    amp_enabled: bool = True,
    scaler: torch.amp.GradScaler | None = None,
    resume: bool = False
) -> HistoryDict:
    """
    Manages and monitors the training and validation of a model over
    multiple epochs.

    This function manages the entire training pipeline. It handles model
    checkpointing, early stopping based on a monitored validation metric
    (see [`EarlyStopping`][EarlyStopping] for more), tracking
    performance across epochs, saving the best performing model and
    resuming from previously saved checkpoints in the event of an
    interruption.

    Args:
        model (torch.nn.Module): The PyTorch model to train.
        train_loader (DataLoader): The training data loader.
        val_loader (DataLoader): The validation data loader.
        loss_fn (torch.nn.Module): The loss function criterion.
        optimizer (torch.optim.Optimizer): The optimization algorithm.
        device (torch.device): The device (CPU/GPU) to train on.
        train_loop_fn (Callable): The specific training loop function to
            execute per epoch.
        val_loop_fn (Callable): The specific validation loop function to
            execute per epoch.
        network_name (str): A string identifier for the model (used for
            display formatting).
        class_names (list[str]): The string labels of the target
            classes.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel. Defaults to `'HR_estimated'`.
        epochs (int, optional): The maximum number of training epochs.
            Defaults to `150`.
        patience (int, optional): The number of epochs to wait for an
            improvement of the `monitor_metric` before triggering an
            early stop. Defaults to `30`.
        min_delta (float, optional): Minimum `monitor_metric` change
            required to qualify as an improvement. Defaults to `1e-4`.
        scheduler (LRScheduler | None, optional): The learning rate
            scheduler. Defaults to `None`.
        max_grad_norm (float | None, optional): The maximum allowed norm
            for gradient clipping. If `None`, clipping is disabled.
            Defaults to `1.0`.
        best_model_path (str, optional): Path to save the weights of the
            best performing model. Defaults to `'best_model.pth'`.
        latest_checkpoint_path (str, optional): Path to save the most
            recent state dictionary for resuming. Defaults to
            `'latest_checkpoint.pth'`.
        checkpoint_period (int, optional): Frequency (in epochs) of
            saving the latest checkpoint. Defaults to `1`.
        monitor_metric (str, optional): The metric string key used for
            early stopping and best model tracking. Defaults to
            `'val_f1_macro'`.
        monitor_mode (str, optional): The optimization direction for the
            monitored metric (`'maximize'` or `'minimize'`). Defaults to
            `'maximize'`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision (AMP) for training and validation. Defaults to
            `True`.
        scaler (torch.amp.GradScaler | None, optional): The AMP gradient
            scaler. Defaults to `None`.
        resume (bool, optional): If `True`, attempts to load and resume
            training from `latest_checkpoint_path`. Defaults to `False`.

    Returns:
        HistoryDict: A dictionary tracking the history of training
            across all completed epochs. The history includes:
            - `'train_loss'`-> Training loss
            - `'val_loss'`-> Validation loss
            - `'val_acc'`-> Validation accuracy
            - `'val_f1_macro'`-> Validation macro F1 score
            - `'val_kappa'`-> Validation Cohen's kappa
            - `'val_class_report'`-> Validation classifiaction report
            - `'val_cm'`-> Validation confusion matrix
            - `'lr'`-> Learning rate
            - `'time'`-> Completion time
            - `'status'`-> Status (e.g. NaN loss, improvement, wait)
    """

    num_classes = len(class_names)

    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
        best_model_path=best_model_path,
        mode=monitor_mode
    )

    history: HistoryDict = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1_macro': [],
        'val_kappa': [],
        'val_class_report':[],
        'val_cm': [],
        'lr': [],
        'time': [],
        'status': []
    }

    start_epoch = 1

    if resume and os.path.exists(latest_checkpoint_path):
        print(
            f"- Resuming interrupted training of '{latest_checkpoint_path}'."
        )
        checkpoint = torch.load(
            latest_checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
          scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        early_stopping.best_score = checkpoint['early_stopping_best_score']
        early_stopping.counter = checkpoint['early_stopping_counter']
        history = checkpoint['history']

        start_epoch = checkpoint['epoch'] + 1

        for key in history.keys():
            history[key] = history[key][:start_epoch - 1]

        print(
            '- Successfully restored state. '
            f'Resuming from Epoch {start_epoch}.\n'
        )

    display_title = f'Training {network_name}'
    line_len = 134

    print('=' * line_len)
    print(display_title.center(line_len))
    print('=' * line_len)
    print(
        f" {'Epoch':^7} | {'Train Loss':^12} | {'Val Loss':^12} "
        f"| {'Accuracy':^9} | {'Kappa':^9} | {'F1 Macro':^9} | {'lr':^10} "
        f"| {'Time':^8} | {'Status':^32}"
    )
    print('-' * line_len)

    if start_epoch > 1:
        for i in range(start_epoch - 1):
            t_loss = history['train_loss'][i]
            v_loss = history['val_loss'][i]
            v_acc = history['val_acc'][i]
            v_kappa = history['val_kappa'][i]
            v_f1 = history['val_f1_macro'][i]
            
            lr = history.get('lr', ['-'] * (start_epoch - 1))[i]
            time_val = history.get('time', ['-'] * (start_epoch - 1))[i]
            status_val = history.get(
                'status',
                ['Reconstructed'] * (start_epoch - 1)
            )[i]

            lr_str = f'{lr:>10.2e}' if isinstance(lr, float) else f'{lr:>10}'

            print(
                f' {i+1:>3}/{epochs:<3} | {t_loss:>12.4f} | {v_loss:>12.4f} '
                f'| {v_acc:>9.4f} | {v_kappa:>9.4f} | {v_f1:>9.4f} | {lr_str} '
                f'| {time_val:>8} | {status_val:<32}'
            )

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


    if early_stopping.counter >= patience:
        stopped_epoch = start_epoch - 1 
        
        latest_state = {
            'epoch': stopped_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': (
                scheduler.state_dict() if scheduler else None
            ),
            'early_stopping_best_score': early_stopping.best_score,
            'early_stopping_counter': early_stopping.counter,
            'history': history
        }
        
        print('-' * line_len)
        print(
            f'Early stopping triggered at epoch {stopped_epoch}. '
            f'Best {monitor_metric}: {early_stopping.best_score:.4f}'
        )
        torch.save(latest_state, latest_checkpoint_path)
        
        start_epoch = epochs + 1


    for epoch in range(start_epoch, epochs + 1):

        start_time = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss = train_loop_fn(
            train_loader,
            model,
            loss_fn,
            optimizer,
            device,
            hr_channel_name=hr_channel_name,
            max_grad_norm=max_grad_norm,
            amp_enabled=amp_enabled,
            scaler=scaler,
            scheduler=scheduler
        )

        val_metrics = val_loop_fn(
            val_loader,
            model,
            loss_fn,
            device,
            metrics,
            cm_metric,
            hr_channel_name=hr_channel_name,
            amp_enabled=amp_enabled,
            class_names=class_names
        )

        val_loss = val_metrics['loss']
        val_acc = val_metrics['accuracy']
        val_kappa = val_metrics['kappa']
        val_f1_macro = val_metrics['f1_macro']
        val_class_report = val_metrics['classification_report']
        val_cm = val_metrics['confusion_matrix']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_kappa'].append(val_kappa)
        history['val_f1_macro'].append(val_f1_macro)
        history['val_class_report'].append(val_class_report)
        history['val_cm'].append(val_cm)

        metrics_dict = {
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_kappa': val_kappa,
            'val_f1_macro': val_f1_macro
        }

        current_score = metrics_dict[monitor_metric]

        is_nan_loss = not (
            np.isfinite(val_loss)
            and np.isfinite(current_score)
        )

        status = ''

        if is_nan_loss:
            status = 'NAN LOSS => RUN TERMINATED!'
        else:
            is_best = early_stopping(current_score, model)
            status = (
                f'{monitor_metric} improved => Saved Best'
                if is_best else f'Wait ({early_stopping.counter}/{patience})'
            )

        epoch_mins, epoch_secs = divmod(time.time() - start_time, 60)
        time_str = f'{int(epoch_mins)}m {int(epoch_secs)}s'

        history['lr'].append(current_lr)
        history['time'].append(time_str)
        history['status'].append(status)

        print(
            f' {epoch:>3}/{epochs:<3} | {train_loss:>12.4f} '
            f'| {val_loss:>12.4f} | {val_acc:>9.4f} | {val_kappa:>9.4f} '
            f'| {val_f1_macro:>9.4f} | {current_lr:>10.2e} | {time_str:>8} '
            f'| {status:<32}'
        )

        if is_nan_loss:
            print('-' * line_len)
            print(f'Training aborted early: {status}\n')
            break

        latest_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': (
                scheduler.state_dict()
                if scheduler else None
            ),
            'early_stopping_best_score': early_stopping.best_score,
            'early_stopping_counter': early_stopping.counter,
            'history': history
        }

        if epoch%checkpoint_period == 0 or epoch == epochs:
            torch.save(latest_state, latest_checkpoint_path)

        if early_stopping.early_stop:
            print('-' * line_len)
            print(
                f'Early stopping triggered at epoch {epoch}. '
                f'Best {monitor_metric}: {early_stopping.best_score:.4f}'
            )
            torch.save(latest_state, latest_checkpoint_path)
            break

    print('-' * line_len)
    print('TRAINING COMPLETE!')

    try:
        best_idx = history[monitor_metric].index(early_stopping.best_score)
    except ValueError:
        best_idx = 0
        
    history['best_index'] = [best_idx]

    if os.path.exists(best_model_path):
        print(f"Loading best weights from '{best_model_path}'...")
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        print(
            f"[Error] '{best_model_path}' not found. "
            'Returning model in its current state.'
        )

    return history


def plot_training_history(
    history: dict[str, list],
    network_name: str,
    metrics_to_plot: list[str] = ['val_acc', 'val_kappa', 'val_f1_macro'],
    output_png_path: str | None = None,
    show_plot: bool = True
) -> None:
    """
    Plots the training and validation history across epochs.

    Generates a two-panel `matplotlib` figure displaying the loss
    progression on the left subplot and the tracked validation metrics
    on the right.

    Args:
        history (dict[str, list]): The dictionary containing the
            per-epoch progress of metrics returned by
            [`fit_model()`][fit_model].
        network_name (str): The name of the network to display in the
            figure title.
        metrics_to_plot (list[str], optional): The list of string metric
            keys of `history` to plot on the right panel. Defaults to
            `['val_acc', 'val_kappa', 'val_f1_macro']`.
        output_png_path (str | None, optional): Path to save the
            resulting figure as a `.png`. Defaults to `None`.
        show_plot (bool, optional): If set `True`, shows plot on screen.
            Defaults to `True`.
    
    Returns:
        None: This function only presents the figure.
    """
    
    marker_cycler = itertools.cycle(['o', '^', 'd', 'v', 'p', '*'])
    colors = sns.color_palette('husl', n_colors=max(len(metrics_to_plot), 6))

    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(network_name, fontsize=16, fontweight='bold')

    ax1.plot(
        epochs,
        history['train_loss'],
        label='Train Loss',
        marker='o'
    )
    ax1.plot(
        epochs,
        history['val_loss'],
        label='Val Loss',
        marker='s'
    )
    ax1.set_title('Loss over Epochs')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True)
    ax1.legend()

    for i, metric in enumerate(metrics_to_plot):

        if metric in history:
            label_name = metric.replace('_', ' ').title()

            color = colors[i % len(colors)]

            ax2.plot(
                epochs,
                history[metric],
                label=label_name,
                marker=next(marker_cycler),
                color=color
            )

    ax2.set_title('Validation Metrics')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Score')
    ax2.set_ylim([0, 1.05])
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()

    if output_png_path:
        plt.savefig(output_png_path)
        print(f'Plot saved to {output_png_path}')

    if not show_plot:
        plt.close()
    else:
        plt.show(block=False)


def get_sample_hierarchical_mappings(
    class_names: list[str]
) -> list[tuple[dict[int, int], int, list[str], str]]:
    """
    Returns progressive class-merging definitions for a 5x5 sample-level
    respiratory event confusion matrix.

    Constructs the 4-stage hierarchical class groupings used for
    detailed classification reports and to build a 2x2 subplot grid of
    sample-level confusion matrices (ordered left-to-right,
    top-to-bottom):

    1. 5-Class (Original): Unmerged classes (`Normal Breathing`,
       `Central Apnea`, `Obstructive Apnea`, `Hypopnea`, `SpO2
       Desaturation`).
    2. 4-Class: Merges `SpO2 Desaturation` into `Normal Breathing` as
       `'Normal & Desaturation'`.
    3. 3-Class: Additionally merges `Central Apnea` and `Obstructive
       Apnea` into `'Apnea'`.
    4. 2-Class: Additionally merges `Hypopnea` with `'Apnea'` into
       `'Apnea & Hypopnea'`.

    Args:
        class_names (list[str]): Ordered list of the 5 original
            sample-level class names.

    Returns:
        list[tuple[dict[int, int], int, list[str], str]]: A 4-element
            list of tuples, where each tuple contains:
            - An old-to-new class index mapping dictionary.
            - The resulting number of merged classes.
            - The list of merged class label strings.
            - The title string.
    """

    return [
        (
            {0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
            5,
            class_names,
            '5-Class (Original)'
        ),
        (
            {0: 0, 1: 1, 2: 2, 3: 3, 4: 0},
            4,
            [
                'Normal & Desaturation',
                class_names[1],
                class_names[2],
                class_names[3]
            ],
            '4-Class (Normal & Desaturation Combined)'
        ),
        (
            {0: 0, 1: 1, 2: 1, 3: 2, 4: 0},
            3,
            ['Normal & Desaturation', 'Apnea', class_names[3]],
            '3-Class (Apneas Combined)'
        ),
        (
            {0: 0, 1: 1, 2: 1, 3: 1, 4: 0},
            2,
            ['Normal & Desaturation', 'Apnea & Hypopnea'],
            '2-Class (All Events Combined)'
        )
    ]


def merge_confusion_matrix(
    cm: np.ndarray,
    mapping: dict[int, int],
    new_size: int
) -> np.ndarray:
    """
    Aggregates a confusion matrix into a smaller matrix using an
    old-to-new class mapping.

    Allocates a new square array of shape `(new_size, new_size)` and
    accumulates each cell of `cm` into the new array based on the
    provided `mapping`. Used for producing reduced-granularity
    sample-level confusion matrices.

    Args:
        cm (np.ndarray): The original square confusion matrix array.
        mapping (dict[int, int]): Dictionary mapping each original class
            index to its target merged class index.
        new_size (int): The number of classes in the resulting merged
            confusion matrix.

    Returns:
        np.ndarray: The aggregated confusion matrix of shape `(new_size,
            new_size)`.
    """

    new_cm = np.zeros((new_size, new_size), dtype=cm.dtype)
    
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            new_cm[mapping[i], mapping[j]] += cm[i, j]

    return new_cm


def _get_title_with_metrics(
    cm: np.ndarray,
    base_title: str,
    is_event_cm: bool = False,
    event_eval_mode: EventEvalMode = 'iou'
) -> str:
    """
    PRIVATE helper function for formatting plot titles of confusion
    matrices.

    Calculates performance metrics directly from a confusion matrix
    array and appends them on a figure title provided by
    [`_draw_cm_heatmap()`][_draw_cm_heatmap]:

    - Sample-level (`is_event_cm=False`): Computes overall Accuracy and
      Macro F1 across all classes.
    - Event-level IoU (`is_event_cm=True`, `event_eval_mode='iou'`):
      Excludes class index `num_classes-1` (background) and computes
      Micro F1 and Macro F1 strictly across event classes.
    - Event-level coverage (`is_event_cm=True`,
      `event_eval_mode='coverage'`): Excludes class index
      `num_classes-1` and computes Micro Recall and Macro Recall across
      event classes (or a single Event Recall when only one event class
      is present).

    Args:
        cm (np.ndarray): The raw confusion matrix array.
        base_title (str): The initial title of the plot.
        is_event_cm (bool, optional): A flag of whether the confusion
            matrix represents event-level (`True`) or sample-level
            (`False`) classifications. Defaults to `False`.
        event_eval_mode (EventEvalMode, optional): The event evaluation
            mode used when `is_event_cm=True`. Ignored for sample-level
            matrices. Defaults to `'iou'`.

    Returns:
        str: The combined title string with calculated metrics.
    """

    n_classes = cm.shape[0]
    end_idx = n_classes - 1 if is_event_cm else n_classes

    if is_event_cm and event_eval_mode == 'coverage':
        recalls = []
        total_tp, total_positives = 0, 0

        for i in range(end_idx):
            tp = cm[i, i]
            positives = np.sum(cm[i, :])
            total_tp += tp
            total_positives += positives
            recalls.append(tp / positives if positives > 0 else 0.0)

        micro_recall = (
            total_tp / total_positives if total_positives > 0 else 0.0
        )

        if end_idx == 1:
            metric_str = f'Event Recall: {micro_recall:.2%}'
        else:
            macro_recall = np.mean(recalls) if recalls else 0.0
            metric_str = (
                f'Micro Recall: {micro_recall:.2%} | '
                f'Macro Recall: {macro_recall:.2%}'
            )

        return f'{base_title}\n{metric_str}'

    f1_scores = []
    total_tp, total_fp, total_fn = 0, 0, 0

    for i in range(end_idx):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = (
            2 * (precision * recall) / (precision+recall)
            if (precision+recall) > 0
            else 0.0
        )
        f1_scores.append(f1)

    macro_f1 = np.mean(f1_scores) if f1_scores else 0.0

    if is_event_cm:
        denom = 2*total_tp + total_fp + total_fn
        micro_f1 = (2 * total_tp / denom) if denom > 0 else 0.0
        if end_idx == 1:
            metric_str = f'Event F1: {micro_f1:.2%}'
        else:
            metric_str = f'Micro F1: {micro_f1:.2%} | Macro F1: {macro_f1:.2%}'
    else:
        total_samples = np.sum(cm)
        accuracy = np.trace(cm) / total_samples if total_samples > 0 else 0.0
        metric_str = f'Accuracy: {accuracy:.2%} | Macro F1: {macro_f1:.2%}'

    return f'{base_title}\n{metric_str}'


def _draw_cm_heatmap(
    cm: np.ndarray,
    class_names: list[str],
    ax: plt.Axes,
    title: str,
    is_event_cm: bool = False,
    event_eval_mode: EventEvalMode = 'iou'
) -> None:
    """
    PRIVATE helper function for drawing a confusion matrix heatmap.

    Formats a plot title with summary metrics via
    [`_get_title_with_metrics()`][_get_title_with_metrics], computes
    row-normalized percentages alongside raw counts for each cell and
    draws a Seaborn heatmap onto the `matplotlib` `Axes` object provided
    by [`plot_confusion_matrix()`][plot_confusion_matrix]. When
    `is_event_cm=True` and `event_eval_mode='coverage'`, omits the
    unused background row (`num_classes-1`) so only true event rows are
    plotted. 

    Args:
        cm (np.ndarray): The raw confusion matrix array to plot.
        class_names (list[str]): The class label strings for the axes
            ticks of the plot.
        ax (plt.Axes): The `matplotlib` `Axes` on which to draw the
            heatmap.
        title (str): The base title of the heatmap plot.
        is_event_cm (bool, optional): If `True`, configures title metric
            calculations and row slicing for an event-level confusion
            matrix where index `num_classes-1` represents
            background/misses. Defaults to `False`.
        event_eval_mode (EventEvalMode, optional): The event evaluation
            mode used when `is_event_cm=True`. `'iou'` plots the full
            square matrix, while `'coverage'` drops row `num_classes-1`
            and displays recall metrics. Ignored if `is_event_cm=False`.
            Defaults to `'iou'`.

    Returns:
        None: This function only renders the heatmap onto the provided
            `Axes` object.
    """
    
    full_title = _get_title_with_metrics(
        cm,
        title,
        is_event_cm=is_event_cm,
        event_eval_mode=event_eval_mode
    )

    if is_event_cm and event_eval_mode == 'coverage':
        plot_cm = cm[:-1, :]
        y_labels = class_names[:-1]
        x_labels = class_names
    else:
        plot_cm = cm
        y_labels = class_names
        x_labels = class_names

    row_sums = plot_cm.sum(axis=1, keepdims=True)
    cm_percentages = np.divide(
        plot_cm.astype(float),
        row_sums,
        out=np.zeros_like(plot_cm, dtype=float),
        where=row_sums != 0
    )

    annot_labels = np.empty_like(plot_cm, dtype=object)
    for i in range(plot_cm.shape[0]):
        for j in range(plot_cm.shape[1]):
            annot_labels[i, j] = (
                f'{cm_percentages[i, j]:.2%}\n{int(plot_cm[i, j]):,}'
            )

    sns.heatmap(
        cm_percentages,
        annot=annot_labels,
        annot_kws={'size': 10},
        fmt='',
        cmap='Blues',
        xticklabels=x_labels,
        yticklabels=y_labels,
        cbar=True,
        square=True,
        ax=ax
    )

    ax.set_title(full_title, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=10, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)


def plot_confusion_matrix(
    cm: np.ndarray,
    network_name: str,
    class_names: list[str],
    output_png_path: str | None = None,
    is_event_cm: bool = False,
    event_eval_mode: EventEvalMode = 'iou',
    hierarchical: bool = False,
    hierarchical_event_cms: (
        list[tuple[np.ndarray, list[str], str]] | None
    ) = None,
    show_plot: bool = True
) -> None:
    """
    Plots a standardized multiclass confusion matrix heatmap, with
    support for hierarchical class merging and event-level evaluation.

    Generates a Seaborn heatmap displaying both the raw counts and the
    row-normalized percentages (based on true labels) for each cell,
    with summary metrics displayed in the title:
    
    - Sample-level (`is_event_cm=False`): Accuracy and Macro F1.
    - Event-level IoU (`is_event_cm=True`, `event_eval_mode='iou'`):
      Background-excluded Micro F1 and Macro F1 (or a single Event F1
      for a single event class).
    - Event-level coverage (`is_event_cm=True`,
      `event_eval_mode='coverage'`): Background-excluded Micro Recall
      and Macro Recall (or a single Event Recall for a single event
      class), with the unused background row (`0`) omitted from the
      heatmap.

    When `hierarchical=True`, renders a 2x2 grid of subplots (reading
    left-to-right, top-to-bottom):

    - Sample-level (`is_event_cm=False` and 5x5 `cm`): Constructs
      5-class, 4-class, 3-class and 2-class progressively merged
      matrices via
      [`get_sample_hierarchical_mappings()`][get_sample_hierarchical_mappings]
      and [`merge_confusion_matrix()`][merge_confusion_matrix].
    - Event-level (`is_event_cm=True`): Renders the precomputed
      `(sub_cm, sub_names, title)` panels supplied via
      `hierarchical_event_cms` (falling back to a single matrix plot if
      `hierarchical_event_cms` is `None` or empty).

    Args:
        cm (np.ndarray): The raw confusion matrix array.
        network_name (str): The name of the network to display in the
            figure title.
        class_names (list[str]): The string labels of the target
            classes.
        output_png_path (str | None, optional): Path to save the
            resulting figure as a `.png`. Defaults to `None`.
        is_event_cm (bool, optional): Whether the confusion matrix
            represents event-level (`True`) or sample-level (`False`)
            classifications. When `True`, treats the last class index
            (`num_classes - 1`) as background/misses. Defaults to
            `False`.
        event_eval_mode (EventEvalMode, optional): The event evaluation
            mode used when `is_event_cm=True`(`'iou'` or `'coverage'`).
            Ignored if `is_event_cm=False`. Defaults to `'iou'`.
        hierarchical (bool, optional): If `True` and cm is 5x5,
            generates a 2x2 subplot grid showcasing progressively merged
            confusion matrices. Defaults to `False`.
        hierarchical_event_cms (list[tuple[np.ndarray, list[str], str]] | None, optional):
            Precomputed list of `(sub_cm, sub_names, title)` tuples
            used to populate the 2x2 subplot grid when `hierarchical`
            and `is_event_cm` are both `True`. Defaults to `None`.
        show_plot (bool, optional): If set `True`, the plot is shown on
            screen. Defaults to `True`.

    Returns:
        None: This function only presents and/or saves the figure.
    """
    
    panels: list[tuple[np.ndarray, list[str], str]] | None = None

    if hierarchical:
        if is_event_cm:
            panels = hierarchical_event_cms
        elif cm.shape[0] == 5:
            panels = [
                (
                    merge_confusion_matrix(cm, mapping, new_size),
                    mapped_names,
                    title
                )
                for mapping, new_size, mapped_names, title
                in get_sample_hierarchical_mappings(class_names)
            ]

    if panels:
        fig, axes = plt.subplots(2, 2, figsize=(17, 15))

        for ax, (sub_cm, sub_names, title) in zip(axes.flatten(), panels):
            _draw_cm_heatmap(
                sub_cm,
                sub_names,
                ax,
                title,
                is_event_cm=is_event_cm,
                event_eval_mode=event_eval_mode
            )

        fig.suptitle(
            f'{network_name} Confusion Matrices',
            fontsize=16,
            fontweight='bold'
        )
        plt.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=6.0, w_pad=2.0)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))

        _draw_cm_heatmap(
            cm,
            class_names,
            ax,
            f'{network_name} Confusion Matrix',
            is_event_cm=is_event_cm,
            event_eval_mode=event_eval_mode
        )

        plt.tight_layout()

    if output_png_path:
        plt.savefig(output_png_path, bbox_inches='tight')
        print(f'Confusion matrix plots saved to {output_png_path}')

    if not show_plot:
        plt.close()
    else:
        plt.show(block=False)


def print_classification_report(
    class_report: dict[str, float | dict[str, float]]
) -> None:
    """
    Prints a formatted classification report to the console.

    Parses a structured classification report dictionary and prints
    precision, recall, F1-score and support counts for each individual
    class, followed by overall accuracy and any available macro or
    weighted averages.

    Args:
        class_report (dict[str, float | dict[str, float]]): The
            structured classification report dictionary mapping class
            names and averaging keys to metric dictionaries, plus an
            optional `'accuracy'` float entry.

    Returns:
        None: This function only prints to standard output.
    """

    averaging_keys = ('macro avg', 'weighted avg')
    total_support = 0
    col_width = max(17, max((len(k) for k in class_report), default=17))

    print(
        f"{'':<{col_width}} {'precision':>10} {'recall':>10} "
        f"{'f1-score':>10} {'support':>10}\n"
    )

    for key, value in class_report.items():
        if isinstance(value, dict) and key not in averaging_keys:
            support = int(value['support'])
            total_support += support
            print(
                f"{key:<{col_width}} {value['precision']:>10.4f} "
                f"{value['recall']:>10.4f} {value['f1-score']:>10.4f} "
                f'{support:>10}'
            )

    print()

    if 'accuracy' in class_report:
        print(
            f"{'accuracy':<{col_width}} {'':>10} {'':>10} "
            f"{class_report['accuracy']:>10.4f} {total_support:>10}"
        )

    for key in averaging_keys:
        if key in class_report:
            value = cast(dict[str, float], class_report[key])

            precision = (
                f"{value['precision']:>10.4f}"
                if 'precision' in value else f"{'':>10}"
            )
            recall = (
                f"{value['recall']:>10.4f}"
                if 'recall' in value else f"{'':>10}"
            )
            f1 = (
                f"{value['f1-score']:>10.4f}"
                if 'f1-score' in value else f"{'':>10}"
            )
            support = (
                int(value['support'])
                if 'support' in value
                else total_support
            )

            print(
                f'{key:<{col_width}} {precision} {recall} {f1} {support:>10}'
            )


def print_best_model_metrics(
    history: dict,
    network_name: str,
    class_names: list[str],
    monitor_metric: str,
    monitor_mode: str,
    metrics_of_interest: list[str] = [
        'val_loss',
        'val_acc',
        'val_kappa',
        'val_f1_macro'
    ],
    hierarchical: bool = False,
    cm_png_path: str | None = None,
    show_plot: bool = True
) -> None:
    """
    Fetches and prints the evaluation metrics of the best-performing
    epoch of a model training session.

    Looks up in the `history` dictionary (see [`fit_model()`][fit_model]
    for details) the stored index of the best epoch based on the
    monitored metric, prints out the corresponding scores of specified
    metrics, displays its classification report using
    [`print_classification_report()`][print_classification_report] and
    generates its confusion matrix plot through
    [`plot_confusion_matrix()`][plot_confusion_matrix].

    Args:
        history (dict): The history dictionary returned by
            `fit_model()`.
        network_name (str): The name of trained network for the prints
            and figure titles.
        class_names (list[str]): The labels of the classification
            targets.
        monitor_metric (str): The specific metric that was used to
            determine the best epoch.
        monitor_mode (str): The optimization direction (`'maximize'` or
            `'minimize'`).
        metrics_of_interest (list[str], optional): The keys of specific
            historical metrics to print. Defaults to `['val_loss',
            'val_acc', 'val_kappa', 'val_f1_macro']`.
        hierarchical (bool, optional): If `True` and the confusion
            matrix is 5x5, generates a 2x2 subplot grid showcasing
            5-class, 4-class, 3-class and 2-class merged matrices.
            Defaults to `False`.
        cm_png_path (str | None, optional): Path to save the generated
            confusion matrix plot. Defaults to `None`.
        show_plot (bool, optional): If set `True`, the confusion matrix
            plot is shown on screen. Defaults to `True`.

    Returns:
        None: This function only prints to standard output and presents
            the figures.
    """

    line_len = 70

    best_idx = history['best_index'][0]

    best_epoch = best_idx + 1
    best_cm = history['val_cm'][best_idx]
    best_class_report = history['val_class_report'][best_idx]

    print_msg = f'Best {network_name} performance (Epoch {best_epoch})'

    print('=' * line_len)
    print(print_msg.center(line_len))
    print('=' * line_len)
    print(f'\nMonitor metric: {monitor_metric}')
    print(f'Monitor mode:   {monitor_mode}\n')

    for metric in metrics_of_interest:
        if metric in history:
            display_name = metric.replace('_', ' ').title()
            score = history[metric][best_idx]
            print(f'{display_name:<20}: {score:.4f}')
        else:
            print(f'{metric:<20}: [Not found in history]')

    print('\n\n--- Confusion Matrix ---\n')
    print(best_cm)
    print()
    plot_confusion_matrix(
        cm=best_cm,
        network_name=network_name,
        class_names=class_names,
        hierarchical=hierarchical,
        output_png_path=cm_png_path,
        show_plot=show_plot
    )

    print('\n\n--- Classification Report ---\n')
    print_classification_report(best_class_report)

    print('\n' + '='*line_len)


def plot_lr_schedule(
    scheduler: LRScheduler,
    epochs: int, 
    steps_per_epoch: int,
    network_name: str,
    output_png_path: str | None = None,
    show_plot: bool = True
) -> None:
    """
    Simulates and plots the learning rate schedule over the total
    training steps.

    Temporarily advances the provided scheduler through all theoretical
    training steps to log the exact learning rate at each step and plots
    the curve. In the end, both the optimizer and the scheduler are
    reset to their initial states.

    Args:
        scheduler (LRScheduler): The PyTorch learning rate scheduler.
        epochs (int): The maximum number of training epochs.
        steps_per_epoch (int): The number of batches per training epoch.
        network_name (str): The name of the network for the plot title.
        output_png_path (str | None, optional): Path to save the
            generated lr schedule plot. Defaults to `None`.
        show_plot (bool, optional): If set `True`, the plot is displayed
            on the screen. Defaults to `True`.

    Returns:
        None: This function presents the figure.
    """
    
    optimizer = scheduler.optimizer
    
    initial_opt_state = copy.deepcopy(optimizer.state_dict())
    initial_sch_state = copy.deepcopy(scheduler.state_dict())
    
    lrs: list[float] = []
    total_steps = epochs * steps_per_epoch
    
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        
        for _ in range(total_steps):
            lrs.append(float(scheduler.get_last_lr()[0]))

            scheduler.step()
        
    x_epochs = [step / steps_per_epoch for step in range(total_steps)]
    
    optimizer.load_state_dict(initial_opt_state)
    scheduler.load_state_dict(initial_sch_state)
    
    plt.figure(figsize=(8, 5))
    plt.plot(x_epochs, lrs)
    plt.title(f'{network_name} Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.grid(True)

    if output_png_path:
        plt.savefig(output_png_path)
        print(f'Learning Rate plot saved to {output_png_path}')

    if not show_plot:
        plt.close()
    else:
        plt.show(block=False)


def export_best_metrics_yaml(
    history: dict,
    monitor_metric: str,
    monitor_mode: str,
    output_yaml_path: str,
    metrics_of_interest: list[str] = [
        'val_loss',
        'val_acc',
        'val_kappa',
        'val_f1_macro'
    ]
) -> None:
    """
    Exports the best-epoch evaluation metrics of a model training
    session to a YAML file.

    Extracts from the output `history` dictionary of
    [`fit_model()`][fit_model] the scores of specified metrics and the
    complete classification report of the best training epoch and saves
    them in a YAML file for experiment logging.

    Args:
        history (dict): The complete `history` dictionary of
            `fit_model()`.
        monitor_metric (str): The specific metric that was used to
            determine the best epoch.
        monitor_mode (str): The optimization direction (`'maximize'` or
            `'minimize'`).
        output_yaml_path (str): The destination file path for the
            exported `.yaml` file.
        metrics_of_interest (list[str], optional): The specific
            historical metrics to include in the output. Defaults to
            `['val_loss', 'val_acc', 'val_kappa', 'val_f1_macro']`.

    Returns:
        None: This function only exports the best-metrics `.yaml` file. 
    """
    
    scores = history[monitor_metric]
    best_idx = history['best_index'][0]
        
    best_metrics = {}
    for metric in metrics_of_interest:
        if metric in history:
            best_metrics[metric] = float(history[metric][best_idx])
            
    export_data = {
        'best_epoch': best_idx + 1,
        'monitor_metric': monitor_metric,
        'direction': monitor_mode,
        f'best_{monitor_metric}': float(scores[best_idx]),
        'best_metrics': best_metrics
    }

    export_data['best_class_report'] = history['val_class_report'][best_idx]

    with open(output_yaml_path, 'w') as file:
        yaml.dump(export_data, file, default_flow_style=False, sort_keys=False)
        
    print(f'Best metrics successfully exported to: {output_yaml_path}')
