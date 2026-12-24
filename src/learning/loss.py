"""
Custom loss functions and weighting utilities.

This module provides implementations of the Focal Loss [1] criterion to
address severe class imbalance and bias towards easy examples during
model training. It includes a standard focal loss module, a specialized
masked variant tailored for loss calculation in respiratory event
classification in sleep studies and a utility function to dynamically
calculate class weights from a dataset's class distributions.

[1] T. Lin, P. Goyal, R. Girshick, K. He and P. Dollar, "Focal Loss
    for Dense Object Detection," in 2017 IEEE International Conference
    on Computer Vision (ICCV), Venice, Italy, 2017, pp. 2999-3007, doi:
    10.1109/ICCV.2017.324.
"""


import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    r"""
    Implements the Focal Loss function for handling class imbalance.

    This criterion dynamically scales the standard cross-entropy loss
    based on prediction confidence. It heavily penalizes hard examples
    while down-weighting the contibution of easily-classified ones using
    the $\gamma$ focusing parameter.

    Focal Loss is calculated as:

    $$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
    
    where $p_t$ is the model's estimated probability for the true class
    and $\alpha_t$ is a class specific weighting factor.

    It also supports an `ignore_index` to exclude specific target
    values.

    Attributes:
        gamma (float): The focusing parameter that reduces the loss
            contribution of easily-classified examples.
        ignore_index (int): The target value that is ignored and does
            not contribute to the input gradient.
        reduction (str): Specifies the reduction to apply to the output.
        alpha (torch.Tensor | float): The balancing parameter for each
            class frequency.
    """
    alpha: torch.Tensor | float

    def __init__(
        self,
        alpha: torch.Tensor | float = 1.0,
        gamma: float = 5.0,
        ignore_index: int = -1,
        reduction: str = 'mean'
    ) -> None:
        """
        Initializes the `FocalLoss` module.

        Configures the focal parameters and registers the `alpha`
        weights as a persistent PyTorch buffer, if provided as a
        `Tensor`, ensuring they are properly moved across hardware
        devices.

        Args:
            alpha (torch.Tensor | float, optional): Weighting factors
                for each class to balance frequencies. If a single
                `float` is provided, then all classes are balanced by
                the same factor. Defaults to `1.0`.
            gamma (float, optional): The focusing parameter that reduces
                the influence of easy examples on loss. Defaults to
                `5.0`.
            ignore_index (int, optional): The target class index to
                ignore during loss computation. Defaults to `-1`.
            reduction (str, optional): The reduction method applied to
                output (`'mean'`,`'none'` or `'sum'`). Defaults to
                `'mean'`.
        """
        super().__init__()

        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

        if isinstance(alpha, torch.Tensor):
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = alpha

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the focal loss between predictions and targets.

        Calculates the unreduced cross-entropy loss, derives the raw
        probabilities and applies the focus factor `gamma` and `alpha`
        weights before performing the specified reduction.

        Args:
            preds (torch.Tensor): The model's raw output logits.
            targets (torch.Tensor): The ground truth target labels.

        Returns:
            torch.Tensor: The computed focal loss.
        """
        preds = preds.float()

        ce_loss = F.cross_entropy(
            preds,
            targets,
            reduction='none',
            ignore_index=self.ignore_index
        )
        pt = torch.exp(-ce_loss)

        alpha_t: torch.Tensor | float
        if isinstance(self.alpha, torch.Tensor):
            safe_targets = torch.where(
                targets == self.ignore_index,
                0,
                targets
            )
            alpha_t = self.alpha[safe_targets]
        else:
            alpha_t = self.alpha

        focal_weight = (1.0 - pt).clamp(min=1e-6) ** self.gamma
        focal_loss = alpha_t * focal_weight * ce_loss

        if self.reduction == 'mean':
            valid_mask = (targets != self.ignore_index).float()
            return focal_loss.sum() / valid_mask.sum().clamp(min=1e-6)
        elif self.reduction == 'none':
            return focal_loss
        else:
            return focal_loss.sum()


class MaskedWeightedFocalLoss(nn.Module):
    """
    A Focal Loss variant applying masking and sample weights, aimed for
    loss calculation in respiratory event classification of PSG
    (Polysomnography) data.

    This loss function computes an unreduced focal loss (see
    [`FocalLoss`][FocalLoss] for details) and applies binary masks
    to exclude specific temporal regions, such as the awake stage in
    sleep data. It also applies external, sample-specific weights based
    on the OxStatus signal of the PSG before normalizing the final loss
    sum, in order to reduce the influence of noisy, untrustworthy
    regions.

    Attributes:
        focal (FocalLoss): The underlying focal loss module initialized
            with no reduction.
        awake_class_idx (int): The class index representing the awake
            stage, which is masked out of the loss.
        ignore_index (int): The target value that is ignored and does
            not contribute to the input gradient.
    """

    def __init__(
        self,
        alpha: torch.Tensor | float = 1.0,
        gamma: float = 5.0,
        awake_class_idx: int = 0,
        ignore_index: int = -1
    ) -> None:
        """
        Initializes the `MaskedWeightedFocalLoss` module.

        Sets up the underlying `FocalLoss` criterion with no reduction,
        enabling application of sample-wise weights and masks during
        the forward pass.

        Args:
            alpha (torch.Tensor | float, optional): Weighting factors
                for each class to balance frequencies. If a single
                `float` is provided, then all classes are balanced by
                the same factor. Defaults to `1.0`.
            gamma (float, optional): The focusing parameter that reduces
                the influence of easy examples on loss. Defaults to
                `5.0`.
            awake_class_idx (int, optional): The target class index
                corresponding to the awake class to be masked out.
                Defaults to `0`.
            ignore_index (int, optional): The target class index to
                ignore during loss computation. Defaults to `-1`.
        """
        super().__init__()

        self.focal = FocalLoss(
            alpha=alpha,
            gamma=gamma,
            ignore_index=ignore_index,
            reduction='none'
        )
        self.awake_class_idx = awake_class_idx
        self.ignore_index = ignore_index

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        ox_weights: torch.Tensor,
        sleep_stages: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the masked and weighted focal loss between predictions
        and targets.

        Generates a combined mask from the sleep stages and target
        validity, scales it by the provided OxStatus weights and applies
        the effective weighting to the raw focal loss before normalizing
        by the total valid weight sum.

        Args:
            preds (torch.Tensor): The model's raw output logits.
            targets (torch.Tensor): The ground truth target labels.
            ox_weights (torch.Tensor): The OxStatus sample weights.
            sleep_stages (torch.Tensor): The sample sleep stage labels. 

        Returns:
            torch.Tensor: The computed masked and weighted loss.
        """
        sleep_mask = (sleep_stages != self.awake_class_idx).float()
        target_valid_mask = (targets != self.ignore_index).float()

        final_mask = sleep_mask * target_valid_mask
        effective_weights = ox_weights * final_mask
        weight_sum = effective_weights.sum()

        if weight_sum == 0:
            return (preds * 0).sum()

        raw_loss = self.focal(preds, targets)
        weighted_loss = raw_loss * effective_weights

        return weighted_loss.sum() / weight_sum


def calculate_alpha_parameters(
    train_subjects: list[str],
    distributions_df: pd.DataFrame,
    classes: list[str],
    use_sqrt_freqs: bool = True,
    verbose: bool = True
) -> torch.Tensor:
    """
    Calculates the alpha class weighting tensor from dataset's class
    distributions.

    This function extracts the duration and percentage distributions of
    each class from a pandas `DataFrame` for a specific subset of
    training subjects. It computes the inverse frequencies (optionally
    smoothed with a square root) and normalizes them to generate the
    `alpha` weighting factors for the focal loss function.

    Args:
        train_subjects (list[str]): A list of MESA subject IDs to
            include in the frequency calculation. Only the train set
            subjects should be used for the calculation.
        distributions_df (pd.DataFrame): The pandas `DataFrame`
            containing class durations and percentages per subject.
        classes (list[str]): A list of the class names to calculate
            weights for.
        use_sqrt_freqs (bool, optional): If `True`, applies a square
            root to the frequencies before inversion to smooth extreme
            weights. Defaults to `True`.
        verbose (bool, optional): If `True`, prints a formatted table of
            the computed alpha values. Defaults to `True`.

    Returns:
        torch.Tensor: A 1D tensor containing the normalized `alpha`
            weight for each class.
    """

    if distributions_df.index.name != 'Subject_ID':
        df = distributions_df.set_index('Subject_ID')
    else:
        df = distributions_df

    train_distributions_df = df.loc[train_subjects]
    train_durations = train_distributions_df['Duration_sec']
    total_duration = train_durations.sum()

    class_freqs = [
        (train_distributions_df[f'{class_} %'] * train_durations).sum()
        / total_duration
        for class_ in classes
    ]
    class_freqs_tensor = (
        torch.tensor(class_freqs, dtype=torch.float32).clamp(min=1e-2)
    )

    if use_sqrt_freqs:
        inverse_class_freqs = 1.0 / torch.sqrt(class_freqs_tensor)
    else:
        inverse_class_freqs = 1.0 / class_freqs_tensor

    alpha_tensor = inverse_class_freqs/inverse_class_freqs.sum() * len(classes)

    if verbose:
        line_len = 52
        print('-' * line_len)
        print('Alpha Parameters'.center(line_len))
        print('-' * line_len)
        print(f" {'Class Name':^22} | {'Alpha Value':^25} ")
        print('-' * line_len)
        for class_, alpha_val in zip(classes, alpha_tensor.tolist()):
            print(f' {class_:<22} | {alpha_val:>25.4f} ')
        print('-' * line_len)

    return alpha_tensor
