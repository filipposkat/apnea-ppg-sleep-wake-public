"""
Early stopping utility for model training.

This module provides an `EarlyStopping` class that monitors a specified
validation metric during training. It automatically saves the best model
weights and triggers a training halt if the metric stops improving for a
defined number of consecutive epochs, preventing overfitting and saving
computational resources.
"""


import torch


class EarlyStopping:
    """
    Tracks validation metrics to halt training when improvement ceases.

    This class keeps track of the best observed metric score and
    compares incoming scores against it. If the model fails to improve
    by a minimum delta for a set number of consecutive epochs, it flags
    that training should be stopped. It also handles saving the state
    dictionary of the best-performing model.

    Attributes:
        patience (int): The number of epochs to wait for an improvement
            before triggering a stop.
        min_delta (float): The minimum change in the monitored score
            to qualify as an improvement.
        best_model_path (str): The file path where the best model
            weights are saved.
        mode (str): The optimization direction (`'minimize'` or
            `'maximize'`).
        counter (int): The current number of consecutive epochs without
            improvement.
        early_stop (bool): A flag indicating whether the training loop
            should be terminated.
        best_score (float): The best metric score achieved so far.
    """


    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
        best_model_path: str = 'best_model.pth',
        mode: str = 'maximize'
    ) -> None:
        """
        Initializes the `EarlyStopping` tracker.

        Sets up the tracking parameters and initializes the best score
        to positive or negative infinity based on the specified
        optimization mode.

        Args:
            patience (int, optional): The maximum amount of consecutive
                epochs to wait for a validation metric improvement,
                before triggering early stopping. Defaults to `7`.
            min_delta (float, optional): The minimum change in the
                monitored metric to qualify as an improvement. Defaults
                to `1e-4`.
            best_model_path (str, optional): The file path to save the
                model's state dictionary. Defaults to `'best_model.pth'`.
            mode (str, optional): The optimization mode. Use
                `'maximize'` for tracking the maximum score and use
                `'minimize'` for tracking the minimum. Defaults to
                `'maximize'`.
        """

        self.patience = patience
        self.min_delta = min_delta
        self.best_model_path = best_model_path
        self.mode = mode
        self.counter = 0
        self.early_stop = False

        self.best_score = (
            float('inf')
            if mode == 'minimize'
            else float('-inf')
        )

    def __call__(self, current_score: float, model: torch.nn.Module) -> bool:
        """
        Evaluates the current score and updates stopping criteria.

        Compares the provided `current_score` against the tracked
        `best_score` while accounting for the `min_delta`. If the score
        improves, the counter is reset and the current model weights
        are saved to disk. Otherwise, the counter increments and the
        `early_stop` flag is flipped to `True` if patience is exceeded.

        Args:
            current_score (float): The metric score from the evaluation
                of the current epoch.
            model (torch.nn.Module): The current PyTorch model being
                trained.

        Returns:
            bool: `True` if the current score improved and the model
                was saved, `False` otherwise.
        """

        if self.mode == 'minimize':
            is_better = current_score <= (self.best_score - self.min_delta)
        else:
            is_better = current_score >= (self.best_score + self.min_delta)

        if is_better:
            self.best_score = current_score
            self.counter = 0
            torch.save(model.state_dict(), self.best_model_path)
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False
