"""
Testing utilities for PyTorch models.

This module provides comprehensive functions and tools for evaluating
the performance of the TCnT1 Sleep/Wake classifier, the TCnT2
Respiratory Event classifier and the fully integrated two-stage system
that combines both networks. All architectures are evaluated both on
isolated windows and on reconstructed continuous subjects. For the case
of respiratory event models, continuous subject predictions are
additionally evaluated at event level using 1D IoU matching and/or
ground truth label coverage, with optional hierarchical class merging.
The module also supports caching stitched subject predictions and
sample-level results to compressed `.npz` archives for fast
re-evaluation without rerunning model inference, along with
post-evaluation tools for printing formatted sample and event level
metric reports, generating confusion matrix plots and exporting testing
statistics to YAML files.
"""


import os
import yaml
from collections.abc import Sequence
from typing import Literal, cast, get_args

import torch
import numpy as np
from tqdm import tqdm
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
    get_sample_hierarchical_mappings,
    merge_confusion_matrix,
    plot_confusion_matrix,
    print_classification_report
)


ActiveEventEvalMode = Literal['iou', 'coverage', 'both']
EventEvalMode = Literal['iou', 'coverage', 'both', 'none'] | None
FusionMode = Literal['hard_mask', 'soft_fusion']


class EventEvaluator:
    """
    Evaluates continuous event-level predictions using 1D IoU matching
    and/or ground-truth label coverage.

    Supports two complementary event-level evaluation strategies that
    can be executed individually or simultaneously in a single pass:
    - `'iou'`: Extracts continuous predicted and ground-truth event
      intervals and performs greedy one-to-one matching via a sweep-line
      overlap search based on 1D IoU.
    - `'coverage'`: Inspects every ground-truth event interval and
      checks whether the predicted samples within that interval match
      the true class (or another event class) for at least
      `event_coverage_threshold` of the event's duration.

    Attributes:
        num_classes (int): The total number of prediction classes,
            including background at index `0`.
        class_names (list[str]): The string labels corresponding to all
            class indices.
        eval_mode (ActiveEventEvalMode): The active event evaluation
            mode(s) (`'iou'`, `'coverage'`, or `'both'`).
        event_iou_threshold (float): Minimum 1D IoU threshold required
            for a valid one-to-one event match in `'iou'` mode.
        event_coverage_threshold (float): Minimum fraction of a
            ground truth event's duration that must be predicted as a
            class to count as a hit (or misclassification) in
            `'coverage'` mode.
        hierarchical (bool): Whether parallel child evaluators are
            maintained for progressively merged 5-class respiratory
            event hierarchies.
        iou_cm (np.ndarray | None): Confusion matrix of shape
            `(num_classes, num_classes)` for IoU evaluation (with
            background at index `0`), or `None` if disabled.
        coverage_cm (np.ndarray | None): Confusion matrix of shape
            `(num_classes, num_classes)` for coverage evaluation
            (with row `0` unused and column `0` recording misses), or
            `None` if disabled.
    """

    def __init__(
        self,
        class_names: list[str],
        eval_mode: ActiveEventEvalMode = 'both',
        event_iou_threshold: float = 0.50,
        event_coverage_threshold: float = 0.50,
        sampling_rate_hz: float | None = None,
        gap_merge_seconds: float | None = None,
        bridge_any_label: bool = False,
        min_event_duration_seconds: float | None = None,
        min_event_duration_labels: Sequence[int] | None = None,
        class_priorities: list[int] | None = None,
        hierarchical: bool = False
    ) -> None:
        """
        Initializes the `EventEvaluator` class.

        Sets up the internal confusion matrices, event priority ordering
        and, when `hierarchical=True` for a 5-class problem, child
        evaluators for progressively merged event hierarchies.

        Args:
            class_names (list[str]): The string labels corresponding to
                all class indices. Index `0` represents background class
                (no event) and indices `1` through `len(class_names) -
                1` represent the event classes. Must contain at least
                `2` class names.
            eval_mode (EventEvalMode, optional): Event evaluation
                mode(s) to run (`'iou'`, `'coverage'` or `'both'`).
                Defaults to `'both'`.
            event_iou_threshold (float, optional): Minimum 1D IoU
                required to count a predicted event as matching a ground
                truth event in `'iou'` mode. Defaults to `0.50`.
            event_coverage_threshold (float, optional): Minimum fraction
                of a ground truth event's samples required to assign a
                predicted event class in `'coverage'` mode. Defaults to
                `0.50`.
            class_priorities (list[int] | None, optional): An ordered
                list of class indices from highest priority (index `0`)
                to lowest priority, used for tie-breaking in
                `'coverage'` mode. If `None`, ties are broken by
                ascending class index. Defaults to `None`.
            hierarchical (bool, optional): If `True` and
                `len(class_names) == 5`, instantiates child evaluators
                for 3-event, 2-event, and 1-event respiratory groupings.
                Defaults to `False`.

        Raises:
            ValueError: If `eval_mode` is invalid, `len(class_names) <
                2`, or `class_priorities` does not contain all unique
                event classes `1...(num_classes - 1)`.
        """

        if eval_mode not in ('iou', 'coverage', 'both'):
            raise ValueError(
                f"Invalid eval_mode '{eval_mode}'. "
                "Expected 'iou', 'coverage' or 'both'."
            )

        num_classes = len(class_names)
        if num_classes < 2:
            raise ValueError(
                'Number of classes must be at least 2 '
                f'(background + >=1 event class), got {num_classes}.'
            )

        gap_samples, min_duration_samples = _validate_postprocess_params(
            sampling_rate_hz,
            gap_merge_seconds,
            min_event_duration_seconds
        )

        self.num_classes = num_classes
        self.class_names = class_names
        self.eval_mode = eval_mode
        self.event_iou_threshold = event_iou_threshold
        self.event_coverage_threshold = event_coverage_threshold
        self.hierarchical = hierarchical

        self.sampling_rate_hz = sampling_rate_hz
        self.gap_merge_seconds = gap_merge_seconds
        self.bridge_any_label = bridge_any_label
        self.min_event_duration_seconds = min_event_duration_seconds
        self.min_event_duration_labels: tuple[int, ...] | None = (
            tuple(sorted({
                int(c)
                for c in min_event_duration_labels
                if 0 < c < num_classes
            }))
            if min_event_duration_labels is not None
            else None
        )

        self._postprocess_enabled = (
            gap_samples is not None or min_duration_samples is not None
        )

        self._run_iou = eval_mode in ('iou', 'both')
        self._run_coverage = eval_mode in ('coverage', 'both')

        self.iou_cm: np.ndarray | None = (
            np.zeros((num_classes, num_classes), dtype=np.int64)
            if self._run_iou
            else None
        )
        self.coverage_cm: np.ndarray | None = (
            np.zeros((num_classes, num_classes), dtype=np.int64)
            if self._run_coverage
            else None
        )

        if class_priorities is not None:
            order = [c for c in class_priorities if 0 < c < num_classes]
            if len(order) != num_classes - 1:
                raise ValueError(
                    'class_priorities must contain all event classes '
                    f'1...{num_classes - 1}.'
                )
            self._event_priority_order = np.array(order, dtype=np.int64)
        else:
            self._event_priority_order = np.arange(
                1,
                num_classes,
                dtype=np.int64
            )

        self._sub_evaluators: (
            list[tuple[str, np.ndarray, 'EventEvaluator']]
        ) = []
        if hierarchical and num_classes == 5:
            self._build_hierarchical_evaluators()

    def _build_hierarchical_evaluators(self) -> None:
        """
        PRIVATE helper that initializes child `EventEvaluator` instances
        and lookup tables for progressively merged respiratory event
        hierarchies.

        Constructs three reduced-granularity respiratory event levels
        from the 5-class taxonomy:

        1. `'3 Events (Apneas Combined)'`: Merges `'Central Apnea'`
           (`1`) and `'Obstructive Apnea'` (`2`) into `'Apnea'`.
        2. `'2 Events (Apneas & Hypopneas Combined)'`: Merges `'Central
           Apnea'` (`1`), `'Obstructive Apnea'` (`2`) and `Hypopnea`
           (`3`) into `'Apnea & Hypopnea'`.
        3. `'1 Event (All Events Combined)'`: Merges all event classes
           (`1`–`4`) into `'Respiratory Event'`.

        For each level, builds a 1D index lookup table that preserves
        `-1` ignore markers, derives new class priorities preserving the
        relative order of the initial priorities, instantiates a
        non-hierarchical child [`EventEvaluator`][EventEvaluator] and
        finally stores all the above into self._sub_evaluators.

        Returns:
            None: This function only populates `self._sub_evaluators`.
        """

        hierarchy_mappings = [
            (
                '3 Events (Apneas Combined)',
                {0: 0, 1: 1, 2: 1, 3: 2, 4: 3},
                [
                    self.class_names[0],
                    'Apnea',
                    self.class_names[3],
                    self.class_names[4]
                ]
            ),
            (
                '2 Events (Apneas & Hypopneas Combined)',
                {0: 0, 1: 1, 2: 1, 3: 1, 4: 2},
                [self.class_names[0], 'Apnea & Hypopnea', self.class_names[4]]
            ),
            (
                '1 Event (All Events Combined)',
                {0: 0, 1: 1, 2: 1, 3: 1, 4: 1},
                [self.class_names[0], 'Respiratory Event']
            )
        ]

        for sub_title, sub_mapping, sub_mapped_names in hierarchy_mappings:
            sub_lut = np.array(
                [-1] + [sub_mapping[idx] for idx in range(self.num_classes)],
                dtype=np.int64
            )
            
            seen_classes = set()
            sub_priorities = []

            for class_ in self._event_priority_order.tolist():
                mapped_class = sub_mapping[class_]
                if mapped_class not in seen_classes:
                    seen_classes.add(mapped_class)
                    sub_priorities.append(mapped_class)

            sub_min_duration_labels = (
                tuple(sorted({
                    sub_mapping[c]
                    for c in self.min_event_duration_labels
                }))
                if self.min_event_duration_labels is not None
                else None
            )

            sub_evaluator = EventEvaluator(
                class_names=sub_mapped_names,
                eval_mode=self.eval_mode,
                event_iou_threshold=self.event_iou_threshold,
                event_coverage_threshold=self.event_coverage_threshold,
                class_priorities=sub_priorities,
                hierarchical=False,
                sampling_rate_hz=self.sampling_rate_hz,
                gap_merge_seconds=self.gap_merge_seconds,
                bridge_any_label=self.bridge_any_label,
                min_event_duration_seconds=self.min_event_duration_seconds,
                min_event_duration_labels=sub_min_duration_labels
            )
            self._sub_evaluators.append((sub_title, sub_lut, sub_evaluator))

    @staticmethod
    def _extract_events(
        sequence: np.ndarray
    ) -> tuple[list[int], list[int], list[int]]:
        """
        PRIVATE static helper that extracts continuous event intervals
        from a 1D label sequence.

        Identifies runs of identical consecutive class labels and
        filters out background (`0`) and ignore (`-1`) segments, keeping
        only event intervals with class index greater than `0`.

        Args:
            sequence (np.ndarray): A 1D integer array of sequential
                class labels.

        Returns:
            tuple[list[int], list[int], list[int]]: A 3-element tuple
                containing lists of interval start indices (inclusive),
                end indices (exclusive) and corresponding event class
                indices.
        """

        if sequence.size == 0:
            return [], [], []

        changes = np.flatnonzero(sequence[:-1] != sequence[1:]) + 1
        starts = np.empty(changes.size + 1, dtype=np.int64)
        ends = np.empty(changes.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = changes
        ends[:-1] = changes
        ends[-1] = sequence.size

        classes = sequence[starts]
        event_mask = classes > 0

        return (
            starts[event_mask].tolist(),
            ends[event_mask].tolist(),
            classes[event_mask].tolist()
        )

    def _update_coverage(
        self,
        preds_np: np.ndarray,
        true_starts: list[int],
        true_ends: list[int],
        true_classes: list[int]
    ) -> None:
        """
        PRIVATE helper that updates `self.coverage_cm` by checking
        sample-level prediction coverage over each ground-truth event.

        Args:
            preds_np (np.ndarray): A 1D array of continuous subject
                predictions.
            true_starts (list[int]): Inclusive start indices of ground
                truth event intervals.
            true_ends (list[int]): Exclusive end indices of ground truth
                event intervals.
            true_classes (list[int]): Class indices of ground truth
                events.

        Returns:
            None: This function only updates `self.coverage_cm`.
        """

        if not true_starts:
            return

        cm = cast(np.ndarray, self.coverage_cm)
        event_priority = self._event_priority_order

        for true_start, true_end, true_class in zip(
            true_starts,
            true_ends,
            true_classes
        ):
            true_length = true_end - true_start
            pred_counts = np.bincount(
                preds_np[true_start:true_end],
                minlength=self.num_classes
            )

            best_pred = event_priority[np.argmax(pred_counts[event_priority])]
            pred_class = (
                best_pred
                if (
                    pred_counts[best_pred] / true_length
                    >= self.event_coverage_threshold
                )
                else 0
            )

            cm[true_class, pred_class] += 1

    def _update_iou(
        self,
        valid_preds_np: np.ndarray,
        true_starts: list[int],
        true_ends: list[int],
        true_classes: list[int]
    ) -> None:
        """
        PRIVATE helper that updates `self.iou_cm` using greedy
        one-to-one 1D IoU matching.

        Extracts continuous predicted event intervals using
        [`_extract_events()`][_extract_events] and locates all
        overlapping pairs whose 1D IoU meets `event_iou_threshold` using
        a two-pointer sweep-line pass. Candidate pairs are greedily
        matched one-to-one in descending order of IoU. Unmatched
        ground-truth events are recorded as misses in column `0` and
        unmatched predicted events are recorded as false alarms in row
        `0`.

        Args:
            valid_preds_np (np.ndarray): A 1D array of continuous
                subject predictions with ignored positions masked as
                `-1`.
            true_starts (list[int]): Inclusive start indices of ground
                truth event intervals.
            true_ends (list[int]): Exclusive end indices of ground
                truth event intervals.
            true_classes (list[int]): Class indices of ground truth
                events.

        Returns:
            None: This function only updates `self.iou_cm`.
        """

        cm = cast(np.ndarray, self.iou_cm)

        pred_starts, pred_ends, pred_classes = self._extract_events(
            valid_preds_np
        )

        n_true = len(true_starts)
        n_pred = len(pred_starts)

        if n_true == 0 and n_pred == 0:
            return
        if n_true == 0:
            for pred_class in pred_classes:
                cm[0, pred_class] += 1
            return
        if n_pred == 0:
            for true_class in true_classes:
                cm[true_class, 0] += 1
            return

        valid_overlaps: list[tuple[float, bool, int, int]] = []
        active_pred_event = 0

        for true_event in range(n_true):
            true_start = true_starts[true_event]
            true_end = true_ends[true_event]
            true_class = true_classes[true_event]

            while (
                active_pred_event < n_pred
                and pred_ends[active_pred_event] <= true_start
            ):
                active_pred_event += 1

            pred_event = active_pred_event

            while pred_event < n_pred and pred_starts[pred_event] < true_end:
                pred_start = pred_starts[pred_event]
                pred_end = pred_ends[pred_event]
                pred_class = pred_classes[pred_event]

                intersection = (
                    min(true_end, pred_end) - max(true_start, pred_start)
                )
                union = (
                    (true_end - true_start)
                    + (pred_end - pred_start)
                    - intersection
                )
                iou = intersection / union

                if iou >= self.event_iou_threshold:
                    valid_overlaps.append(
                        (iou, true_class == pred_class, true_event, pred_event)
                    )

                pred_event += 1

        valid_overlaps.sort(key=lambda x: (x[0], x[1]), reverse=True)
        matched_trues = [False] * n_true
        matched_preds = [False] * n_pred

        for _, _, true_event, pred_event in valid_overlaps:
            if not matched_trues[true_event] and not matched_preds[pred_event]:
                matched_trues[true_event] = True
                matched_preds[pred_event] = True
                cm[true_classes[true_event], pred_classes[pred_event]] += 1

        # Missed Events
        for matched_true, true_class in zip(matched_trues, true_classes):
            if not matched_true:
                cm[true_class, 0] += 1

        # False Alarms
        for matched_pred, pred_class in zip(matched_preds, pred_classes):
            if not matched_pred:
                cm[0, pred_class] += 1

    def update(
        self,
        preds: torch.Tensor | np.ndarray,
        labels: torch.Tensor | np.ndarray
    ) -> None:
        """
        Updates the enabled event-level confusion matrices with a single
        continuous subject sequence.

        Extracts contiguous ground truth event intervals from the input
        labels and dispatches them to each active evaluation strategy:

        - `'coverage'`: Checks sample-level prediction coverage over
          each ground truth event against `event_coverage_threshold`
          (breaking ties via `class_priorities`) and updates
          `self.coverage_cm`.
        - `'iou'`: Masks predictions at ignored ground truth indices
          (`-1`), extracts predicted event intervals and performs greedy
          one-to-one 1D IoU matching against `event_iou_threshold` to
          update `self.iou_cm`.

        When `self.hierarchical` is enabled, also maps the predictions
        and labels through each child evaluator's lookup table and
        updates all hierarchical child evaluators.

        Args:
            preds (torch.Tensor | np.ndarray): A 1D tensor or array of
                continuous subject predictions.
            labels (torch.Tensor | np.ndarray): A 1D tensor or array of
                continuous subject ground-truth labels with ignore
                positions marked as `-1`.

        Returns:
            None: This function only updates the enabled confusion
                matrices.
        """

        labels_np = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else np.asarray(labels)
        )
        preds_np = (
            preds.detach().cpu().numpy()
            if isinstance(preds, torch.Tensor)
            else np.asarray(preds)
        )

        true_starts, true_ends, true_classes = self._extract_events(labels_np)

        valid_preds_np = np.where(labels_np != -1, preds_np, -1)
        if self._postprocess_enabled:
            cleaned_preds_np = postprocess_event_predictions(
                valid_preds_np,
                sampling_rate_hz=self.sampling_rate_hz,
                gap_merge_seconds=self.gap_merge_seconds,
                bridge_any_label=self.bridge_any_label,
                min_event_duration_seconds=self.min_event_duration_seconds,
                min_event_duration_labels=self.min_event_duration_labels
            )
        else:
            cleaned_preds_np = valid_preds_np

        if self._run_coverage:
            self._update_coverage(
                cleaned_preds_np,
                true_starts,
                true_ends,
                true_classes
            )

        if self._run_iou:
            self._update_iou(
                cleaned_preds_np,
                true_starts,
                true_ends,
                true_classes
            )

        if self._sub_evaluators:
            preds_shifted = preds_np.astype(np.int64, copy=False) + 1
            labels_shifted = labels_np.astype(np.int64, copy=False) + 1

            for _, sub_lut, sub_evaluator in self._sub_evaluators:
                sub_evaluator.update(
                    sub_lut[preds_shifted],
                    sub_lut[labels_shifted]
                )

    def _reorder_cm_background_last(self, cm: np.ndarray) -> np.ndarray:
        """
        PRIVATE helper that moves background (index `0`) to the final
        row and column so event true positives lie on the main top-left
        diagonal.

        Args:
            cm (np.ndarray): Square event-level confusion matrix of
                shape `(num_classes, num_classes)` with background at
                index `0`.

        Returns:
            np.ndarray: Reordered confusion matrix of shape
                `(num_classes, num_classes)` where indices `0` through
                `num_classes - 2` correspond to event classes and index
                `num_classes - 1` corresponds to background/misses.
        """
        
        order = list(range(1, self.num_classes)) + [0]
        return cm[np.ix_(order, order)]

    def _compute_coverage_report(self) -> tuple[dict, np.ndarray]:
        """
        PRIVATE helper that computes coverage-based event metrics from
        `self.coverage_cm`.

        Reorders `self.coverage_cm` via
        [`_reorder_cm_background_last()`][_reorder_cm_background_last]
        so missed events occupy the final column, then derives
        per-class conditional precision, recall, F1-score, hits,
        misses, misclassified event counts, true event counts and
        predictions-on-events counts across all event classes, along
        with macro-averaged precision, recall and F1-score and
        micro-averaged recall. Background false positives are excluded
        from precision and F1.

        Returns:
            tuple[dict, np.ndarray]: A 2-element tuple containing the
                structured coverage classification report dictionary and
                the reordered coverage confusion matrix with missed
                events in the final row and column.
        """

        cm = self._reorder_cm_background_last(cast(np.ndarray, self.coverage_cm))
        num_event_classes = self.num_classes - 1

        report: dict = {}
        macro_precision, macro_recall, macro_f1 = 0.0, 0.0, 0.0
        total_tp, total_true = 0, 0

        for c in range(num_event_classes):
            true_positives = int(cm[c, c])
            positives = int(cm[c, :].sum())
            preds_on_events = int(cm[:, c].sum())
            misses = int(cm[c, -1])
            misclassified = positives - true_positives - misses

            precision = (
                true_positives / preds_on_events
                if preds_on_events > 0
                else 0.0
            )
            recall = true_positives / positives if positives > 0 else 0.0

            f1 = (
                2 * (precision * recall) / (precision+recall)
                if (precision+recall) > 0
                else 0.0
            )

            macro_precision += precision
            macro_recall += recall
            macro_f1 += f1

            total_tp += true_positives
            total_true += positives

            report[self.class_names[c + 1]] = {
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'hits': true_positives,
                'misses': misses,
                'misclassified': misclassified,
                'true_events': positives,
                'preds_on_events': preds_on_events
            }

        if num_event_classes > 0:
            report['macro avg'] = {
                'precision': macro_precision / num_event_classes,
                'recall': macro_recall / num_event_classes,
                'f1-score': macro_f1 / num_event_classes
            }
            report['micro avg'] = {
                'recall': total_tp / total_true if total_true > 0 else 0.0
            }

        return report, cm

    def _compute_iou_report(self) -> tuple[dict, np.ndarray]:
        """
        PRIVATE helper that computes 1D IoU event-level classification
        metrics from `self.iou_cm`.

        Reorders `self.iou_cm` via
        [`_reorder_cm_background_last()`][_reorder_cm_background_last]
        so background (`'No Event'`) occupies the final row and column,
        then derives per-class precision, recall, F1-score, hits,
        misses, false alarms and true and predicted event counts for all
        event classes, along with both macro-averaged and micro-averaged
        precision, recall and F1-score.

        Returns:
            tuple[dict, np.ndarray]: A 2-element tuple containing the
                structured 1D IoU event classification report dictionary
                and the reordered IoU confusion matrix with `'No Event'`
                in the final row and column.
        """

        cm = self._reorder_cm_background_last(cast(np.ndarray, self.iou_cm))
        num_event_classes = self.num_classes - 1

        report: dict = {}
        macro_precision, macro_recall, macro_f1 = 0.0, 0.0, 0.0
        total_tp, total_true, total_pred = 0, 0, 0

        for c in range(num_event_classes):
            true_positives = int(cm[c, c])
            positives = int(cm[c, :].sum())
            predicted_positives = int(cm[:, c].sum())
            misses = int(cm[c, -1])
            false_alarms = int(cm[-1, c])

            precision = (
                true_positives / predicted_positives
                if predicted_positives > 0
                else 0.0
            )
            recall = true_positives / positives if positives > 0 else 0.0

            f1 = (
                2 * (precision * recall) / (precision+recall)
                if (precision+recall) > 0
                else 0.0
            )

            macro_precision += precision
            macro_recall += recall
            macro_f1 += f1

            total_tp += true_positives
            total_true += positives
            total_pred += predicted_positives

            report[self.class_names[c + 1]] = {
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'hits': true_positives,
                'misses': misses,
                'false_alarms': false_alarms,
                'true_events': positives,
                'pred_events': predicted_positives
            }

        if num_event_classes > 0:
            micro_precision = total_tp / total_pred if total_pred > 0 else 0.0
            micro_recall = total_tp / total_true if total_true > 0 else 0.0
            micro_f1 = (
                2 * (micro_precision * micro_recall)
                / (micro_precision+micro_recall)
                if (micro_precision+micro_recall) > 0
                else 0.0
            )

            report['macro avg'] = {
                'precision': macro_precision / num_event_classes,
                'recall': macro_recall / num_event_classes,
                'f1-score': macro_f1 / num_event_classes
            }
            report['micro avg'] = {
                'precision': micro_precision,
                'recall': micro_recall,
                'f1-score': micro_f1
            }

        return report, cm

    def compute(self) -> dict:
        """
        Computes final event-level reports and confusion matrices for
        all enabled evaluation modeshierarchical levels.

        Evaluates the accumulated confusion matrices according to
        `eval_mode` (reordering background/misses to the final row and
        column) and, if `self.hierarchical` is active, recursively
        collects the corresponding reports and matrices from each child
        evaluator.

        Returns:
            dict: A dictionary populated with the enabled mode outputs:
                - `'event_iou_threshold'`,
                  `'event_iou_classification_report'` and
                  `'event_iou_confusion_matrix'` when `eval_mode` is
                  `'iou'` or `'both'`.
                - `'event_coverage_threshold'`,
                  `'event_coverage_classification_report'` and
                  `'event_coverage_confusion_matrix'` when `eval_mode`
                  is `'coverage'` or `'both'`.
                - `'event_iou_hierarchical'` and/or
                  `'event_coverage_hierarchical'` when `hierarchical` is
                  active, each containing a list of dictionaries with
                  keys `'title'`, `'class_names'`, `'confusion_matrix'`
                  and `'classification_report'`.
        """

        results: dict = {}

        results['event_postprocessing'] = {
            'enabled': self._postprocess_enabled,
            'sampling_rate_hz': self.sampling_rate_hz,
            'gap_merge_seconds': self.gap_merge_seconds,
            'bridge_any_label': self.bridge_any_label,
            'min_event_duration_seconds': self.min_event_duration_seconds,
            'min_event_duration_labels': (
                list(self.min_event_duration_labels)
                if self.min_event_duration_labels is not None
                else None
            )
        }

        if self._run_iou:
            iou_report, iou_cm = self._compute_iou_report()
            results['event_iou_threshold'] = self.event_iou_threshold
            results['event_iou_classification_report'] = iou_report
            results['event_iou_confusion_matrix'] = iou_cm

        if self._run_coverage:
            cov_report, cov_cm = self._compute_coverage_report()
            results['event_coverage_threshold'] = (
                self.event_coverage_threshold
            )
            results['event_coverage_classification_report'] = cov_report
            results['event_coverage_confusion_matrix'] = cov_cm

        if self._sub_evaluators:
            iou_hier = []
            coverage_hier = []

            for title, _, sub_evaluator in self._sub_evaluators:
                sub_results = sub_evaluator.compute()

                if self._run_iou:
                    iou_hier.append({
                        'title': title,
                        'class_names': (
                            sub_evaluator.class_names[1:]
                            + ['No Event']
                        ),
                        'confusion_matrix': (
                            sub_results['event_iou_confusion_matrix']
                        ),
                        'classification_report': (
                            sub_results['event_iou_classification_report']
                        )
                    })

                if self._run_coverage:
                    coverage_hier.append({
                        'title': title,
                        'class_names': (
                            sub_evaluator.class_names[1:]
                            + ['Missed']
                        ),
                        'confusion_matrix': (
                            sub_results['event_coverage_confusion_matrix']
                        ),
                        'classification_report': (
                            sub_results['event_coverage_classification_report']
                        )
                    })

            if self._run_iou:
                results['event_iou_hierarchical'] = iou_hier

            if self._run_coverage:
                results['event_coverage_hierarchical'] = coverage_hier

        return results


class SubjectStitcher:
    """
    Reconstructs continuous, subject-level predictions from segmented
    model output windows.

    This class maintains global timeline tensors for a single subject
    and stitches overlapping predicted windows back together while
    preserving temporal alignment. In `'average'` mode, overlapping
    class probabilities are accumulated before deriving the final
    prediction. In `'priority'` mode, overlapping predictions are
    resolved based on a predefined class priority.

    Attributes:
        num_classes (int): The total number of prediction classes.
        downsample_factor (int): The ratio of the model's prediction
            resolution to the input signal resolution.
        stitch_mode (Literal['average', 'priority']): The strategy used
            to resolve overlapping window predictions.
        predicted_mask (torch.Tensor): A 1D boolean tensor indicating
            whether each global index received at least one valid
            prediction.
        labels (torch.Tensor): A 1D tensor storing the ground-truth
            labels for each global index.
        max_idx (int): The highest valid global prediction index
            encountered so far, or `-1` if no valid samples have been
            added.
        probs (torch.Tensor): A 2D tensor accumulating class probability
            sums across overlapping windows (only instantiated if
            `stitch_mode == 'average'`).
        preds (torch.Tensor): A 1D tensor storing the current highest
            priority predictions (only instantiated if `stitch_mode ==
            'priority'`).
        priority_scores (torch.Tensor): A 1D tensor mapping class
            indices to their integer priority value (only instantiated
            if `stitch_mode == 'priority'`).
    """

    def __init__(
        self, 
        num_classes: int, 
        downsample_factor: int = 30,
        stitch_mode: Literal['average', 'priority'] = 'average',
        prob_smooth_window_samples: int | None = None,
        class_priorities: list[int] | None = None,
        estimated_subject_pred_len: int = 400000
    ) -> None:
        """
        Initializes the `SubjectStitcher` class.

        Pre-allocates the global timeline tensors and configures the
        stitching buffers based on the selected `stitch_mode`.

        Args:
            num_classes (int): The total number of prediction classes.
            downsample_factor (int, optional): The ratio of the model's
                prediction resolution to the input signal resolution.
                Defaults to `30`.
            stitch_mode (Literal['average', 'priority'], optional): The
                stitching strategy to employ to resolve overlapping
                window predictions. Defaults to `'average'`.
            class_priorities (list[int] | None, optional): An ordered
                list of class indices from highest priority (index 0) to
                lowest priority. Mandatory if `stitch_mode ==
                'priority'`. Defaults to `None`.
            estimated_subject_pred_len (int, optional): The initial
                estimated subject prediction size for pre-allocating
                the global tensors. Tensors will dynamically expand if
                this size is exceeded. Defaults to `400000`.

        Raises:
            ValueError: If `stitch_mode` is set to `'priority'` but
                `class_priorities` is not provided.
        """

        self.num_classes = num_classes
        self.downsample_factor = downsample_factor
        self.stitch_mode = stitch_mode
        self.prob_smooth_window_samples = _normalize_prob_smooth_window(
            prob_smooth_window_samples,
            stitch_mode
        )

        self.predicted_mask = torch.zeros(
            estimated_subject_pred_len,
            dtype=torch.bool
        )
        self.labels = torch.full(
            (estimated_subject_pred_len,),
            -1,
            dtype=torch.long
        )
        self.max_idx = -1

        if self.stitch_mode == 'average':
            self.probs = torch.zeros(
                (estimated_subject_pred_len, self.num_classes),
                dtype=torch.float32
            )
        elif self.stitch_mode == 'priority':
            if class_priorities is None:
                raise ValueError(
                    '[Error] class_priorities must be provided '
                    "when mode is 'priority'."
                )
            self.preds = torch.full(
                (estimated_subject_pred_len,),
                -1,
                dtype=torch.long
            )

            self.priority_scores = torch.zeros(num_classes, dtype=torch.long)
            for i, c in enumerate(reversed(class_priorities)):
                self.priority_scores[c] = i + 1

    def add_window(
        self, 
        start_idx: int, 
        end_idx: int, 
        probs: torch.Tensor, 
        labels: torch.Tensor,
        valid_mask: torch.Tensor | None = None
    ) -> None:
        """
        Incorporates a single predicted window into the global subject
        arrays.

        Maps valid samples in the window to their global temporal
        indices. If the segment exceeds the currently allocated tensor
        size, the tensors are padded. Based on the `stitch_mode`,
        overlapping predictions either accumulate or overwrite existing
        predictions based on the class priorities.

        Args:
            start_idx (int): The starting index of the window relative
                to the original before-downsampling signal.
            end_idx (int): The ending index of the window relative to
                the original before-downsampling signal.
            probs (torch.Tensor): A 2D tensor of predicted probabilities
                for the current window.
            labels (torch.Tensor): A 1D tensor of ground truth labels
                for the current window.
            valid_mask (torch.Tensor | None, optional): A boolean mask
                indicating which samples in the window are valid. If
                `None`, it defaults to masking out `ignore_index` labels
                (`-1`). Defaults to `None`.
        """

        if valid_mask is not None:
            valid = valid_mask.cpu()
        else:
            valid = (labels != -1).cpu()
            
        if not valid.any():
            return

        probs = probs.cpu()
        labels = labels.cpu()
        
        prediction_start = start_idx // self.downsample_factor
        prediction_end = end_idx // self.downsample_factor

        if prediction_end > self.predicted_mask.shape[0]:
            pad_size = prediction_end - self.predicted_mask.shape[0] + 30720
            self.predicted_mask = torch.cat(
                [self.predicted_mask, torch.zeros(pad_size, dtype=torch.bool)]
            )
            self.labels = torch.cat(
                [self.labels, torch.full((pad_size,), -1, dtype=torch.long)]
            )
            
            if self.stitch_mode == 'average':
                self.probs = torch.cat(
                    [
                        self.probs,
                        torch.zeros(
                            (pad_size, self.num_classes),
                            dtype=torch.float32
                        )
                    ]
                )
            else:
                self.preds = torch.cat(
                    [self.preds, torch.full((pad_size,), -1, dtype=torch.long)]
                )

        valid_indices = torch.where(valid)[0]
        global_indices = prediction_start + valid_indices
        self.max_idx = max(self.max_idx, int(global_indices[-1]))

        if self.stitch_mode == 'average':
            self.probs[global_indices] += probs[valid_indices]
        elif self.stitch_mode == 'priority':
            window_preds = torch.argmax(probs[valid_indices], dim=-1)

            current_preds = self.preds[global_indices]
            safe_current_preds = torch.clamp(current_preds, min=0)
            current_priorities = self.priority_scores[safe_current_preds]
            current_priorities[current_preds == -1] = 0 
            
            new_priorities = self.priority_scores[window_preds]
            update_mask = new_priorities > current_priorities
            preds_to_update = global_indices[update_mask]

            self.preds[preds_to_update] = window_preds[update_mask]

        self.predicted_mask[global_indices] = True
        self.labels[global_indices] = labels[valid_indices]

    @staticmethod
    def _smooth_probabilities(
        scores: torch.Tensor,
        valid_mask: torch.Tensor,
        window_size: int
    ) -> torch.Tensor:
        """
        Applies a centered moving average over each contiguous valid
        segment of `scores` `(T, C)` in O(T) time via prefix sums,
        dividing edge positions by the actual count of valid neighbors
        so probabilities remain properly normalized and never bleed
        across invalid gaps.
        """

        padding = window_size // 2

        padded_mask = torch.zeros(
            valid_mask.numel() + 2,
            dtype=torch.bool,
            device=valid_mask.device
        )
        padded_mask[1:-1] = valid_mask
        diffs = torch.nonzero(
            padded_mask[:-1] != padded_mask[1:],
            as_tuple=False
        ).squeeze(-1)

        seg_starts = diffs[0::2].tolist()
        seg_ends = diffs[1::2].tolist()

        smoothed = scores.clone()
        for seg_start, seg_end in zip(seg_starts, seg_ends):
            seg_len = seg_end - seg_start
            if seg_len <= 1:
                continue

            seg = scores[seg_start:seg_end]

            prefix = torch.zeros(
                (seg_len + 1, seg.shape[1]),
                dtype=torch.float64,
                device=scores.device
            )
            torch.cumsum(seg, dim=0, dtype=torch.float64, out=prefix[1:])

            idx = torch.arange(seg_len, device=scores.device)
            left = (idx - padding).clamp_min(0)
            right = (idx + padding + 1).clamp_max(seg_len)

            num = prefix[right] - prefix[left]
            den = (right - left).to(torch.float64).unsqueeze(1)
            smoothed[seg_start:seg_end] = (num / den).to(scores.dtype)

        return smoothed

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the final stitched predictions and trims the tensors.

        Truncates the pre-allocated tensors down to the maximum global
        index encountered. If operating in `'average'` mode, `argmax` is
        applied to the probability sums to extract the final prediction.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A 2-element tuple
                containing the 1D tensor of final stitched predictions
                and the 1D tensor of ground-truth labels.
        """

        if self.max_idx < 0:
            return (
                torch.tensor([], dtype=torch.long),
                torch.tensor([], dtype=torch.long)
            )

        end = self.max_idx + 1
        valid_final = self.predicted_mask[:end]
        labels_final = self.labels[:end]
        preds_final = torch.zeros((end,), dtype=torch.long)

        if self.stitch_mode == 'average':
            if self.prob_smooth_window_samples is not None:
                scores_final = torch.zeros(
                    (end, self.num_classes),
                    dtype=torch.float32
                )
                raw_probs = self.probs[:end][valid_final]
                access_counts = (
                    raw_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                )
                scores_final[valid_final] = raw_probs / access_counts

                scores_final = self._smooth_probabilities(
                    scores_final,
                    valid_final,
                    self.prob_smooth_window_samples
                )

                preds_final[valid_final] = torch.argmax(
                    scores_final[valid_final],
                    dim=-1
                )
            else:
                preds_final[valid_final] = torch.argmax(
                    self.probs[:end][valid_final],
                    dim=-1
                )
        else:
            preds_final[valid_final] = self.preds[:end][valid_final]

        return preds_final, labels_final


def _normalize_event_eval_mode(
    event_eval_mode: EventEvalMode
) -> ActiveEventEvalMode | None:
    """
    Normalizes an `EventEvalMode` valiable.

    Normalizes `event_eval_mode`, treating both `None` and `'none'`
    (case-insensitive) as disabled while validating active modes.

    Args:
        event_eval_mode (EventEvalMode): The raw event evaluation mode
            setting (`'iou'`, `'coverage'`, `'both'`, `'none'`, or
            `None`).

    Returns:
        ActiveEventEvalMode | None: The normalized lowercase active mode
            (`'iou'`, `'coverage'`, or `'both'`), or `None` if event
            evaluation is disabled.

    Raises:
        ValueError: If `event_eval_mode` is not one of `'iou'`,
            `'coverage'`, `'both'`, `'none'`, or `None`.
    """

    if event_eval_mode is None:
        return None
    
    if isinstance(event_eval_mode, str):
        mode = event_eval_mode.strip().lower()

        if mode == 'none':
            return None
        
        if mode in ('iou', 'coverage', 'both'):
            return cast(ActiveEventEvalMode, mode)

    raise ValueError(
        f"Invalid event_eval_mode '{event_eval_mode}'. "
        "Expected 'iou', 'coverage', 'both', 'none' or None."
    )


def _normalize_prob_smooth_window(
    prob_smooth_window_samples: int | None,
    stitch_mode: Literal['average', 'priority']
) -> int | None:
    """
    Validates `prob_smooth_window`. Returns `None` when disabled
    (`None` or `1`), or an odd integer `>= 3` when active.
    """

    if prob_smooth_window_samples is None or prob_smooth_window_samples == 1:
        return None

    if prob_smooth_window_samples < 3 or prob_smooth_window_samples%2 == 0:
        raise ValueError(
            f'Invalid prob_smooth_window={prob_smooth_window_samples}. '
            'Expected None, 1 (disabled), or an odd integer >= 3.'
        )

    if stitch_mode == 'priority':
        raise ValueError(
            "prob_smooth_window cannot be used with stitch_mode='priority'. "
            "Use stitch_mode='average' or set prob_smooth_window=None."
        )

    return prob_smooth_window_samples


def _validate_postprocess_params(
    sampling_rate_hz: float | None,
    gap_merge_seconds: float | None,
    min_event_duration_seconds: float | None
) -> tuple[int | None, int | None]:
    """
    Validates event post-processing durations and converts them into
    integer sample counts at prediction resolution.
    """

    if gap_merge_seconds is not None and gap_merge_seconds < 0:
        raise ValueError(
            f'gap_merge_seconds must be >= 0 or None, got {gap_merge_seconds}.'
        )
    if (
        min_event_duration_seconds is not None
        and min_event_duration_seconds < 0
    ):
        raise ValueError(
            'min_event_duration_seconds must be >= 0 or None, '
            f'got {min_event_duration_seconds}.'
        )

    uses_time = (
        (gap_merge_seconds is not None and gap_merge_seconds > 0)
        or (
            min_event_duration_seconds is not None
            and min_event_duration_seconds > 0
        )
    )
    if not uses_time:
        return None, None

    if sampling_rate_hz is None or sampling_rate_hz <= 0:
        raise ValueError(
            'sampling_rate_hz (> 0, at prediction resolution) is required '
            'when gap_merge_seconds or min_event_duration_seconds is > 0.'
        )

    gap_samples = (
        int(round(gap_merge_seconds * sampling_rate_hz))
        if gap_merge_seconds is not None and gap_merge_seconds > 0
        else None
    )
    min_duration_samples = (
        int(round(min_event_duration_seconds * sampling_rate_hz))
        if min_event_duration_seconds is not None and min_event_duration_seconds > 0
        else None
    )

    return gap_samples, min_duration_samples


def postprocess_event_predictions(
    preds: np.ndarray,
    sampling_rate_hz: float | None = None,
    gap_merge_seconds: float | None = None,
    bridge_any_label: bool = False,
    min_event_duration_seconds: float | None = None,
    min_event_duration_labels: Sequence[int] | None = None
) -> np.ndarray:
    """
    Cleans a 1D discrete prediction sequence for continuous event
    extraction in both deployment and evaluation.

    Processes each contiguous valid (`!= -1`) segment independently so
    bridging never crosses ignored regions (e.g., wakefulness or excluded
    oximetry). Within each segment:
    1. Gap bridging: merges short gaps up to `gap_merge_seconds` flanked
       by the same event class (`> 0`). When `bridge_any_label=False`,
       only background (`0`) gaps are bridged; when `True`, any short
       interior non-`-1` run(s) strictly flanked by the same event
       class are bridged.
    2. Minimum duration filter: converts remaining event runs shorter
       than `min_event_duration_seconds` (for labels in
       `min_event_duration_labels`, or all event classes `> 0` if `None`)
       to background (`0`).

    Args:
        preds (np.ndarray): 1D integer array of predictions (`0` =
            background, `> 0` = event classes, `-1` = ignored).
        sampling_rate_hz (float | None, optional): Sampling rate of
            `preds` in Hz (prediction resolution, not raw signal Hz).
            Required if either duration parameter is `> 0`.
        gap_merge_seconds (float | None, optional): Maximum gap length
            (seconds) to bridge between identical event labels.
        bridge_any_label (bool, optional): If `True`, bridges any short
            interior class run(s) flanked by the same event class; if
            `False`, bridges only background (`0`) gaps.
        min_event_duration_seconds (float | None, optional): Minimum
            valid duration (seconds) for retained event runs.
        min_event_duration_labels (Sequence[int] | None, optional):
            Event class indices (`> 0`) subject to the minimum duration
            filter. If `None`, applies to all event classes `> 0`.

    Returns:
        np.ndarray: Cleaned copy of `preds` with `-1` masks preserved.
    """

    preds_np = np.asarray(preds)
    if preds_np.ndim != 1:
        raise ValueError(
            f'preds must be a 1D array, got shape {preds_np.shape}.'
        )

    gap_samples, min_duration_samples = _validate_postprocess_params(
        sampling_rate_hz,
        gap_merge_seconds,
        min_event_duration_seconds
    )

    cleaned_preds = preds_np.copy()
    if (
        cleaned_preds.size == 0
        or (gap_samples is None and min_duration_samples is None)
    ):
        return cleaned_preds

    valid_mask = cleaned_preds != -1
    if not valid_mask.any():
        return cleaned_preds

    target_labels = (
        {int(c) for c in min_event_duration_labels if c > 0}
        if min_event_duration_labels is not None
        else None
    )

    valid_mask_padded = np.zeros(valid_mask.size + 2, dtype=bool)
    valid_mask_padded[1:-1] = valid_mask

    valid_mask_diffs = np.flatnonzero(
        valid_mask_padded[:-1] != valid_mask_padded[1:]
    )
    valid_chunk_starts = valid_mask_diffs[0::2]
    valid_chunk_ends = valid_mask_diffs[1::2]

    for valid_chunk_start, valid_chunk_end in zip(
        valid_chunk_starts.tolist(),
        valid_chunk_ends.tolist()
    ):
        valid_chunk = cleaned_preds[valid_chunk_start:valid_chunk_end]

        seg_changes = np.flatnonzero(valid_chunk[:-1] != valid_chunk[1:]) + 1
        seg_starts = np.empty(seg_changes.size + 1, dtype=np.int64)
        seg_ends = np.empty(seg_changes.size + 1, dtype=np.int64)
        seg_starts[0] = 0
        seg_starts[1:] = seg_changes
        seg_ends[:-1] = seg_changes
        seg_ends[-1] = valid_chunk.size
        seg_labels = valid_chunk[seg_starts]

        segments = [
            [int(seg_start), int(seg_end), int(seg_label)]
            for seg_start, seg_end, seg_label
            in zip(seg_starts.tolist(), seg_ends.tolist(), seg_labels.tolist())
        ]


        if gap_samples is not None and len(segments) >= 3:
            merged_segs = []
            i = 0
            n_segments = len(segments)

            while i < n_segments:
                seg_start, seg_end, seg_label = segments[i]
                if seg_label > 0:
                    while True:
                        if bridge_any_label:
                            match_idx = None
                            j = i + 1
                            while (
                                j < n_segments
                                and (segments[j][0]-seg_end) <= gap_samples
                            ):
                                if segments[j][2] == seg_label:
                                    match_idx = j
                                    break
                                j += 1
                            if match_idx is not None:
                                seg_end = segments[match_idx][1]
                                i = match_idx
                                continue
                        else:
                            if (
                                i+2 < n_segments
                                and segments[i+1][2] == 0
                                and segments[i+2][2] == seg_label
                                and (segments[i+1][1] - segments[i+1][0]) <= gap_samples
                            ):
                                seg_end = segments[i + 2][1]
                                i += 2
                                continue
                        break

                merged_segs.append([seg_start, seg_end, seg_label])
                i += 1

            segments = merged_segs


        if min_duration_samples is not None:
            for segment in segments:
                seg_start, seg_end, seg_label = segment
                if (
                    seg_label > 0
                    and (target_labels is None or seg_label in target_labels)
                    and (seg_end-seg_start) < min_duration_samples
                ):
                    segment[2] = 0

        for seg_start, seg_end, seg_label in segments:
            valid_chunk[seg_start:seg_end] = seg_label

    return cleaned_preds


def build_metric_collection(
    num_classes: int,
    device: torch.device,
    ignore_index: int | None = -1
) -> tuple[MetricCollection, MulticlassConfusionMatrix]:
    """
    Constructs the standard PyTorch metric objects for model evaluation.

    Instantiates a TorchMetrics `MetricCollection` containing standard
    multiclass metrics (Accuracy, Macro F1, Cohen's Kappa, Precision,
    Recall) alongside an independent `MulticlassConfusionMatrix` object,
    all initialized on the specified hardware device.

    Args:
        num_classes (int): The total number of prediction classes.
        device (torch.device): The hardware device (CPU/GPU) where the
            metrics will reside.
        ignore_index (int | None, optional): The target value that
            should be ignored during metric computation. Defaults to
            `-1`.

    Returns:
        tuple[MetricCollection, MulticlassConfusionMatrix]: A 2-element
            tuple containing the metric collection and the confusion
            matrix objects.
    """

    metrics = MetricCollection({
        'accuracy': MulticlassAccuracy(
            num_classes=num_classes,
            average='micro',
            ignore_index=ignore_index
        ),
        'f1_macro': MulticlassF1Score(
            num_classes=num_classes,
            average='macro',
            ignore_index=ignore_index
        ),
        'kappa': MulticlassCohenKappa(
            num_classes=num_classes,
            ignore_index=ignore_index
        ),
        'precision_per_class': MulticlassPrecision(
            num_classes=num_classes,
            average=None,
            ignore_index=ignore_index
        ),
        'recall_per_class': MulticlassRecall(
            num_classes=num_classes,
            average=None,
            ignore_index=ignore_index
        ),
        'f1_per_class': MulticlassF1Score(
            num_classes=num_classes,
            average=None,
            ignore_index=ignore_index
        ),
        'stats': MulticlassStatScores(
            num_classes=num_classes,
            average=None,
            ignore_index=ignore_index
        )
    }).to(device)
    
    cm_metric = MulticlassConfusionMatrix(
        num_classes=num_classes,
        ignore_index=ignore_index
    ).to(device)

    return metrics, cm_metric


def compute_metrics(
    metrics: MetricCollection,
    cm_metric: MulticlassConfusionMatrix,
    class_names: list[str]
) -> dict:
    """
    Computes final metric scores and structures them into a report.

    Extracts the numerical results from the updated TorchMetrics
    objects, formats per-class statistics (precision, recall, F1-score,
    support) into a structured classification report dictionary and
    isolates the global metrics (accuracy, macro F1, kappa) and the
    confusion matrix array.

    Args:
        metrics (MetricCollection): The populated metric collection
            object.
        cm_metric (MulticlassConfusionMatrix): The populated confusion
            matrix object.
        class_names (list[str]): The string labels corresponding to the
            target classes.

    Returns:
        dict: A structured dictionary containing the isolated global
            metrics, the nested classification report and the confusion
            matrix NumPy array.
    """
    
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
    class_report['macro avg'] = {'f1-score': results['f1_macro'].item()}

    return {
        'accuracy': results['accuracy'].item(),
        'f1_macro': results['f1_macro'].item(),
        'kappa': results['kappa'].item(),
        'classification_report': class_report,
        'confusion_matrix': cm
    }


def save_predictions(
    save_path: str,
    window_results: dict,
    subject_results: dict,
    subject_ids: list[str],
    preds: list[np.ndarray],
    labels: list[np.ndarray]
) -> None:
    """
    Saves sample-level results and stitched subject predictions and
    labels to a single compressed `.npz` file.

    Creates any missing parent directories, flattens the per-subject
    prediction and ground-truth label arrays into contiguous 1D arrays
    while storing their original sequence lengths and writes them
    alongside `window_results`, `subject_results` and `subject_ids`
    using `np.savez_compressed()`. The saved archive can later be
    reloaded by
    [`evaluate_saved_predictions()`][evaluate_saved_predictions] to
    recompute event-level metrics without re-running model inference.

    Args:
        save_path (str): Destination file path for the compressed `.npz`
            archive.
        window_results (dict): Computed isolated window-level metrics
            dictionary.
        subject_results (dict): Computed continuous subject-level sample
            metrics dictionary.
        subject_ids (list[str]): Ordered list of subject ids
            corresponding to each sequence in `preds` and `labels`.
        preds (list[np.ndarray]): List of 1D integer arrays containing
            stitched continuous predictions for each subject.
        labels (list[np.ndarray]): List of 1D integer arrays containing
            aligned ground truth labels for each subject.

    Returns:
        None: This function only writes the `.npz` file to disk.
    """

    parent_dir = os.path.dirname(save_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    lengths = np.array([len(pred) for pred in preds], dtype=np.int64)
    preds_flat = (
        np.concatenate(preds)
        if preds
        else np.empty(0, dtype=np.int8)
    )
    labels_flat = (
        np.concatenate(labels)
        if labels
        else np.empty(0, dtype=np.int8)
    )

    np.savez_compressed(
        save_path,
        window_results=np.array(window_results, dtype=object),
        subject_results=np.array(subject_results, dtype=object),
        subject_ids=np.array(subject_ids),
        lengths=lengths,
        preds=preds_flat,
        labels=labels_flat
    )


def evaluate_tcnt1(
    dataloader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    class_names: list[str],
    hr_channel_name: str = 'HR_estimated',
    downsample_factor: int = 30,
    amp_enabled: bool = True,
    stitch_mode: Literal['average', 'priority'] = 'average',
    prob_smooth_window_samples: int | None = None,
    class_priorities: list[int] | None = None,
    save_predictions_path: str | None = None
) -> tuple[dict, dict]:
    """
    Evaluates the TCnT1 (Sleep/Wake classifier) model both on
    independent test windows and reconstructed continuous test subjects.

    Processes the TCnT1 test dataset sequentially, computing predictions
    using Automatic Mixed Precision (AMP) if enabled. Updates isolated
    window metrics directly, while simultaneously dispatching window
    outputs to per-subject [`SubjectStitcher`][SubjectStitcher]
    instances. Once all batches are processed, the stitchers finalize
    the continuous subject arrays to compute stitched performance
    metrics and, if `save_predictions_path` is provided, save the
    results and stitched predictions/labels via
    [`save_predictions()`][save_predictions].

    Args:
        dataloader (DataLoader): The testing data loader.
        model (torch.nn.Module): The trained TCnT1 (Sleep/Wake
            classifier) model to evaluate.
        device (torch.device): The device (CPU/GPU) to run the testing
            on.
        class_names (list[str]): The string labels of the target
            classes.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel. Defaults to `'HR_estimated'`.
        downsample_factor (int, optional): The ratio of the model's
            prediction resolution to the input signal resolution.
            Defaults to `30`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision. Defaults to `True`.
        stitch_mode (Literal['average', 'priority'], optional): The
            method used to stitch overlapping predictions. Defaults to
            `'average'`.
        class_priorities (list[int] | None, optional): An ordered list
            of class indices from highest priority (index `0`) to lowest
            priority. Mandatory if `stitch_mode == 'priority'`. Defaults
            to `None`.
        save_predictions_path (str | None, optional): File path to save
            the sample-level results and stitched subject predictions
            and labels as a compressed `.npz` file. If `None`,
            predictions are not saved. Defaults to `None`.

    Returns:
        tuple[dict, dict]: A 2-element tuple containing the computed
            metrics dictionary for the isolated windows, followed by the
            metrics dictionary for the stitched continuous subjects.
    """

    num_classes = len(class_names)
    normalized_smooth_window = _normalize_prob_smooth_window(
        prob_smooth_window_samples,
        stitch_mode
    )
    
    model.eval()

    window_metrics, window_cm_metric = build_metric_collection(
        num_classes,
        device
    )

    pbar = tqdm(
        dataloader, 
        desc='Model Evaluation progress', 
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    stitchers = {}

    with torch.no_grad():
        for batch in pbar:
            hr = batch[hr_channel_name].to(device, non_blocking=True)
            X = hr.unsqueeze(1)
            labels = batch['Sleep_stages'].to(device, non_blocking=True)
            
            subject_ids = batch['Subject_ID']
            start_indices = batch['start_idx']
            end_indices = batch['end_idx']

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                logits = model(X)
            
            preds = torch.argmax(logits, dim=-1)

            window_metrics.update(preds, labels)
            window_cm_metric.update(preds, labels)

            probs = torch.softmax(logits, dim=-1)

            
            for i in range(len(subject_ids)):

                subject_id = subject_ids[i]
                if subject_id not in stitchers:
                    stitchers[subject_id] = SubjectStitcher(
                        num_classes,
                        downsample_factor,
                        stitch_mode,
                        normalized_smooth_window,
                        class_priorities
                    )
                
                stitchers[subject_id].add_window(
                   start_idx=start_indices[i].item(),
                    end_idx=end_indices[i].item(),
                    probs=probs[i],
                    labels=labels[i]
                )
 
    window_results = compute_metrics(
        window_metrics,
        window_cm_metric,
        class_names
    )

    print('\nFinalizing Subject-Level Stitching...')
    subject_metrics = window_metrics.clone().cpu()
    subject_cm_metric = cast(
        MulticlassConfusionMatrix, window_cm_metric.clone().cpu()
    )
    subject_metrics.reset()
    subject_cm_metric.reset()

    saved_ids = []
    saved_preds = []
    saved_labels = []

    subject_ids = list(stitchers.keys())
    pbar = tqdm(
        subject_ids,
        desc='Subject Stitching progress',
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} '
            'Subjects [{elapsed}<{remaining}]'
        )
    )

    for subject_id in pbar:
        stitcher = stitchers.pop(subject_id)
        subject_preds, subject_labels = stitcher.finalize()
        del stitcher
        if subject_labels.numel() > 0:
            subject_metrics.update(subject_preds, subject_labels)
            subject_cm_metric.update(subject_preds, subject_labels)

            if save_predictions_path:
                saved_ids.append(str(subject_id))
                saved_preds.append(subject_preds.numpy().astype(np.int8))
                saved_labels.append(subject_labels.numpy().astype(np.int8))

    subject_results = compute_metrics(
        subject_metrics,
        subject_cm_metric,
        class_names
    )

    subject_results['prob_smooth_window_samples'] = normalized_smooth_window

    if save_predictions_path:
        save_predictions(
            save_predictions_path,
            window_results,
            subject_results,
            saved_ids,
            saved_preds,
            saved_labels
        )

    return window_results, subject_results


def evaluate_tcnt2(
    dataloader: DataLoader,
    model: torch.nn.Module,
    device: torch.device,
    class_names: list[str],
    hr_channel_name: str = 'HR_estimated',
    downsample_factor: int = 30,
    amp_enabled: bool = True,
    stitch_mode: Literal['average', 'priority'] = 'average',
    prob_smooth_window_samples: int | None = None,
    class_priorities: list[int] | None = None,
    allowed_sleep_stages: list[int] | None = [1],
    allowed_ox_statuses: list[int] | None = [0, 1],
    event_eval_mode: EventEvalMode = None,
    event_iou_threshold: float = 0.50,
    event_coverage_threshold: float = 0.50,
    event_sampling_rate_hz: float | None = None,
    event_gap_merge_seconds: float | None = None,
    event_bridge_any_label: bool = False,
    event_min_duration_seconds: float | None = None,
    event_min_duration_labels: Sequence[int] | None = None,
    hierarchical: bool = False,
    save_predictions_path: str | None = None
) -> tuple[dict, dict]:
    """
    Evaluates the TCnT2 (Respiratory Event classifier) model both on
    independent test windows and reconstructed continuous test subjects.

    Processes the TCnT2 test dataset sequentially, computing predictions
    using Automatic Mixed Precision (AMP) if enabled, and applies
    masking to exclude ignored indices (`-1`), sleep stages outside
    `allowed_sleep_stages` and oximetry segments outside
    `allowed_ox_statuses`. Updates isolated window metrics directly,
    while simultaneously dispatching window outputs to per-subject
    [`SubjectStitcher`][SubjectStitcher] instances. Once all batches are
    processed, the stitchers finalize the continuous subject arrays to
    compute subject-level sample metrics and, if `event_eval_mode` is
    enabled, event-level metrics (1D IoU and/or label coverage,
    optionally across hierarchical class merges) via
    [`EventEvaluator`][EventEvaluator]. If `save_predictions_path` is
    provided, the sample-level results and stitched subject sequences
    are cached via [`save_predictions()`][save_predictions] before
    appending the event-level results.

    Args:
        dataloader (DataLoader): The testing data loader.
        model (torch.nn.Module): The trained TCnT2 (Respiratory Event
            classifier) model to evaluate.
        device (torch.device): The device (CPU/GPU) to run the testing
            on.
        class_names (list[str]): The string labels of the target
            classes.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel. Defaults to `'HR_estimated'`.
        downsample_factor (int, optional): The ratio of the model's
            prediction resolution to the input signal resolution.
            Defaults to `30`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision. Defaults to `True`.
        stitch_mode (Literal['average', 'priority'], optional): The
            method used to stitch overlapping predictions. Defaults to
            `'average'`.
        class_priorities (list[int] | None, optional): An ordered list
            of class indices from highest priority (index `0`) to lowest
            priority. Used for tie-breaking in coverage-based event
            evaluation and also mandatory if `stitch_mode ==
            'priority'`. Defaults to `None`.
        allowed_sleep_stages (list[int] | None, optional): List of valid
            `'Sleep_stages'` values to retain during evaluation. Samples
            with other sleep stages are masked out. Set to `None` to
            include all sleep stages. Defaults to `[1]`.
        allowed_ox_statuses (list[int] | None, optional): List of valid
            `'OxStatus'` values to retain during evaluation. Samples
            with other statuses are masked out. Set to `None` to include
            all oximetry statuses. Defaults to `[0, 1]`.
        event_eval_mode (EventEvalMode, optional): Event evaluation
            strategy to run (`'iou'`, `'coverage'`, `'both'`, `'none'`,
            or `None`). Defaults to `None`.
        event_iou_threshold (float, optional): Minimum 1D IoU required
            by [`EventEvaluator`][EventEvaluator] to match a predicted
            event with a ground-truth event in `'iou'` mode. Defaults to
            `0.50`.
        event_coverage_threshold (float, optional): Minimum fraction of
            a ground-truth event's samples required by
            [`EventEvaluator`][EventEvaluator] to assign a predicted
            event class in `'coverage'` mode. Defaults to `0.50`.
        hierarchical (bool, optional): If `True` and `len(class_names)
            == 5`, enables hierarchical event-level evaluation in
            [`EventEvaluator`][EventEvaluator]. Defaults to `False`.
        save_predictions_path (str | None, optional): File path to save
            the sample-level results and stitched subject predictions
            and labels as a compressed `.npz` file. If `None`,
            predictions are not saved. Defaults to `None`.

    Returns:
        tuple[dict, dict]: A 2-element tuple containing the computed
            metrics dictionary for the isolated windows, followed by the
            metrics dictionary for the stitched continuous subjects
            augmented with the enabled event-level reports and confusion
            matrices.

    Raises:
        ValueError: If `allowed_sleep_stages` or `allowed_ox_statuses`
            is an empty list or if `event_eval_mode` is invalid.
    """

    normalized_event_mode = _normalize_event_eval_mode(event_eval_mode)
    normalized_smooth_window = _normalize_prob_smooth_window(
        prob_smooth_window_samples,
        stitch_mode
    )

    num_classes = len(class_names)

    allowed_sleep_tensor: torch.Tensor | None = None
    if allowed_sleep_stages is not None:
        if len(allowed_sleep_stages) == 0:
            raise ValueError(
                'allowed_sleep_stages cannot be empty. '
                'Set to None to include both Sleep and Awake stages.'
            )
        
        allowed_sleep_tensor = torch.tensor(
            allowed_sleep_stages,
            device=device,
            dtype=torch.long
        )

    allowed_ox_tensor: torch.Tensor | None = None
    if allowed_ox_statuses is not None:
        if len(allowed_ox_statuses) == 0:
            raise ValueError(
                'allowed_ox_statuses cannot be empty. '
                'Set to None to include all OxStatus values.'
            )
        
        allowed_ox_tensor = torch.tensor(
            allowed_ox_statuses,
            device=device,
            dtype=torch.long
        )

    if normalized_event_mode is not None:
        _validate_postprocess_params(
            event_sampling_rate_hz,
            event_gap_merge_seconds,
            event_min_duration_seconds
        )

    model.eval()

    window_metrics, window_cm_metric = build_metric_collection(
        num_classes,
        device
    )

    pbar = tqdm(
        dataloader, 
        desc='Model Evaluation progress', 
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    stitchers = {}

    with torch.no_grad():
        for batch in pbar:
            pleth = batch['Pleth'].to(device, non_blocking=True)
            hr = batch[hr_channel_name].to(device, non_blocking=True)
            X = torch.stack((pleth, hr), dim=1)
            
            labels = batch['Resp_events'].to(device, non_blocking=True).clone()
            
            subject_ids = batch['Subject_ID']
            start_indices = batch['start_idx']
            end_indices = batch['end_idx']

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                logits = model(X)
            
            preds = torch.argmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)
            
            valid_mask = (labels != -1)

            if allowed_sleep_tensor is not None:
                sleep_stages = batch['Sleep_stages'].to(device, non_blocking=True)
                valid_mask &= torch.isin(sleep_stages, allowed_sleep_tensor)

            if allowed_ox_tensor is not None:
                ox_status = batch['OxStatus'].to(device, non_blocking=True)
                valid_mask &= torch.isin(ox_status, allowed_ox_tensor)
            
            labels[~valid_mask] = -1

            window_metrics.update(preds, labels)
            window_cm_metric.update(preds, labels)

            for i in range(len(subject_ids)):
                subject_id = subject_ids[i]
                if subject_id not in stitchers:
                    stitchers[subject_id] = SubjectStitcher(
                        num_classes,
                        downsample_factor,
                        stitch_mode,
                        normalized_smooth_window,
                        class_priorities
                    )
                
                stitchers[subject_id].add_window(
                    start_idx=start_indices[i].item(),
                    end_idx=end_indices[i].item(),
                    probs=probs[i],
                    labels=labels[i],
                    valid_mask=valid_mask[i]
                )

    window_results = compute_metrics(
        window_metrics,
        window_cm_metric,
        class_names
    )

    print('\nFinalizing Subject-Level Stitching...')
    subject_metrics = window_metrics.clone().cpu()
    subject_cm_metric = cast(
        MulticlassConfusionMatrix, window_cm_metric.clone().cpu()
    )
    subject_metrics.reset()
    subject_cm_metric.reset()

    event_evaluator = (
        EventEvaluator(
            class_names,
            eval_mode=normalized_event_mode,
            event_iou_threshold=event_iou_threshold,
            event_coverage_threshold=event_coverage_threshold,
            sampling_rate_hz=event_sampling_rate_hz,
            gap_merge_seconds=event_gap_merge_seconds,
            bridge_any_label=event_bridge_any_label,
            min_event_duration_seconds=event_min_duration_seconds,
            min_event_duration_labels=event_min_duration_labels,
            class_priorities=class_priorities,
            hierarchical=hierarchical
        )
        if normalized_event_mode is not None
        else None
    )

    saved_ids = []
    saved_preds = []
    saved_labels = []

    subject_ids = list(stitchers.keys())
    pbar = tqdm(
        subject_ids, 
        desc='Subject Stitching progress',
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} '
            'Subjects [{elapsed}<{remaining}]'
        )
    )

    for subject_id in pbar:
        stitcher = stitchers.pop(subject_id)
        subject_preds, subject_labels = stitcher.finalize()
        del stitcher
        if subject_labels.numel() > 0:
            subject_metrics.update(subject_preds, subject_labels)
            subject_cm_metric.update(subject_preds, subject_labels)
            if event_evaluator is not None:
                event_evaluator.update(subject_preds, subject_labels)

            if save_predictions_path:
                saved_ids.append(str(subject_id))
                saved_preds.append(subject_preds.numpy().astype(np.int8))
                saved_labels.append(subject_labels.numpy().astype(np.int8))

    subject_results = compute_metrics(
        subject_metrics,
        subject_cm_metric,
        class_names
    )

    subject_results['prob_smooth_window_samples'] = normalized_smooth_window

    if save_predictions_path:
        save_predictions(
            save_predictions_path,
            window_results,
            subject_results,
            saved_ids,
            saved_preds,
            saved_labels
        )

    if event_evaluator is not None:
        subject_results.update(event_evaluator.compute())

    return window_results, subject_results


def evaluate_system(
    dataloader: DataLoader,
    model_tcnt1: torch.nn.Module,
    model_tcnt2: torch.nn.Module,
    device: torch.device,
    class_names: list[str],
    hr_channel_name: str = 'HR_estimated',
    downsample_factor: int = 30,
    amp_enabled: bool = True,
    stitch_mode: Literal['average', 'priority'] = 'average',
    prob_smooth_window_samples: int | None = None,
    class_priorities: list[int] | None = None,
    fusion_mode: FusionMode = 'hard_mask',
    allowed_sleep_stages: list[int] | None = [1],
    allowed_ox_statuses: list[int] | None = [0, 1],
    event_eval_mode: EventEvalMode = None,
    event_iou_threshold: float = 0.50,
    event_coverage_threshold: float = 0.50,
    event_sampling_rate_hz: float | None = None,
    event_gap_merge_seconds: float | None = None,
    event_bridge_any_label: bool = False,
    event_min_duration_seconds: float | None = None,
    event_min_duration_labels: Sequence[int] | None = None,
    hierarchical: bool = False,
    save_predictions_path: str | None = None
) -> tuple[dict, dict]:
    """
    Evaluates the fully integrated two-stage system (TCnT1 Sleep/Wake
    classifier + TCnT2 Respiratory Event classifier) both on independent
    test windows and reconstructed continuous test subjects.

    Runs TCnT1 on the Heart Rate channel and TCnT2 on the PPG and Heart
    Rate channels (using Automatic Mixed Precision if enabled) and
    combines their outputs according to `fusion_mode`:
    - `'hard_mask'`: Uses TCnT1's discrete sleep/wake predictions to
      mask out samples outside `allowed_sleep_stages`
    - `'soft_fusion'`: Combines TCnT1 sleep/wake probabilities with
      TCnT2 respiratory event probabilities into a 4-class distribution
      by folding awake probability and TCnT2's normal breathing and
      SpO2 desaturation probabilities into class `0` (`Normal State`)
      and scaling the apnea and hypopnea probabilities by sleep
      probability. Ground-truth SpO2 Desaturation (`4`) and Wake
      (`Sleep_stages == 0`) samples are remapped to class `0` and
      `allowed_sleep_stages` filters against ground-truth
      `Sleep_stages`.

    In both modes, ignored indices (`-1`) and oximetry segments outside
    `allowed_ox_statuses` are excluded. Once all batches are processed,
    the stitchers finalize the continuous subject arrays to compute
    subject-level sample metrics and, if `event_eval_mode` is enabled,
    event-level metrics (1D IoU and/or label coverage, optionally across
    hierarchical class merges) via [`EventEvaluator`][EventEvaluator].
    If `save_predictions_path` is provided, the sample-level results and
    stitched subject sequences are cached via
    [`save_predictions()`][save_predictions] before appending the
    event-level results.
    
    Args:
        dataloader (DataLoader): The testing data loader.
        model_tcnt1 (torch.nn.Module): The trained TCnT1 (Sleep/Wake
            classifier) model to evaluate.
        model_tcnt2 (torch.nn.Module): The trained TCnT2 (Respiratory
            Event classifier) model to evaluate.
        device (torch.device): The device (CPU/GPU) to run the testing
            on.
        class_names (list[str]): The string labels of the target
            classes.
        hr_channel_name (str, optional): The dictionary key for the
            Heart Rate channel. Defaults to `'HR_estimated'`.
        downsample_factor (int, optional): The ratio of the model's
            prediction resolution to the input signal resolution.
            Defaults to `30`.
        amp_enabled (bool, optional): Set `True` to use Automatic Mixed
            Precision. Defaults to `True`.
        stitch_mode (Literal['average', 'priority'], optional): The
            method used to stitch overlapping predictions. Defaults to
            `'average'`.
        class_priorities (list[int] | None, optional): An ordered list
            of class indices from highest priority (index `0`) to lowest
            priority. Used for tie-breaking in coverage-based event
            evaluation and also mandatory if `stitch_mode ==
            'priority'`. Defaults to `None`.
        fusion_mode (FusionMode, optional): Strategy used to combine
            TCnT1 and TCnT2 outputs (`'hard_mask'` or `'soft_fusion'`).
            Defaults to `'hard_mask'`.
        allowed_sleep_stages (list[int] | None, optional): List of valid
            `'Sleep_stages'` values to retain during evaluation. Samples
            with other sleep stages are masked out. Set to `None` to
            include all sleep stages. Defaults to `[1]`.
        allowed_ox_statuses (list[int] | None, optional): List of valid
            `'OxStatus'` values to retain during evaluation. Samples
            with other statuses are masked out. Set to `None` to include
            all oximetry statuses. Defaults to `[0, 1]`.
        event_eval_mode (EventEvalMode, optional): Event evaluation
            strategy to run (`'iou'`, `'coverage'`, `'both'`, `'none'`,
            or `None`). Defaults to `None`.
        event_iou_threshold (float, optional): Minimum 1D IoU required
            by [`EventEvaluator`][EventEvaluator] to match a predicted
            event with a ground-truth event in `'iou'` mode. Defaults to
            `0.50`.
        event_coverage_threshold (float, optional): Minimum fraction of
            a ground-truth event's samples required by
            [`EventEvaluator`][EventEvaluator] to assign a predicted
            event class in `'coverage'` mode. Defaults to `0.50`.
        hierarchical (bool, optional): If `True` and `len(class_names)
            == 5`, enables hierarchical event-level evaluation in
            [`EventEvaluator`][EventEvaluator]. Defaults to `False`.
        save_predictions_path (str | None, optional): File path to save
            the sample-level results and stitched subject predictions
            and labels as a compressed `.npz` file. If `None`,
            predictions are not saved. Defaults to `None`.

    Returns:
        tuple[dict, dict]: A 2-element tuple containing the computed
            metrics dictionary for the isolated windows, followed by the
            metrics dictionary for the stitched continuous subjects
            augmented with the enabled event-level reports and confusion
            matrices.

    Raises:
        ValueError: If `fusion_mode` is invalid, if `fusion_mode ==
            'soft_fusion'` with `len(class_names) != 4`, if
            `allowed_sleep_stages` or `allowed_ox_statuses` is an empty
            list, or if `event_eval_mode` is invalid.
    """

    normalized_event_mode = _normalize_event_eval_mode(event_eval_mode)
    normalized_smooth_window = _normalize_prob_smooth_window(
        prob_smooth_window_samples,
        stitch_mode
    )

    num_classes = len(class_names)

    valid_fusion_modes = get_args(FusionMode)
    if fusion_mode not in valid_fusion_modes:
        raise ValueError(
            f"Invalid fusion_mode '{fusion_mode}'. "
            f"Expected one of {valid_fusion_modes}."
        )

    if fusion_mode == 'soft_fusion' and num_classes != 4:
        raise ValueError(
            "fusion_mode='soft_fusion' produces 4 classes "
            f'but got {num_classes} class_names.'
        )

    allowed_sleep_tensor: torch.Tensor | None = None
    if allowed_sleep_stages is not None:
        if len(allowed_sleep_stages) == 0:
            raise ValueError(
                'allowed_sleep_stages cannot be empty. '
                'Set to None to include both Sleep and Awake stages.'
            )
        
        allowed_sleep_tensor = torch.tensor(
            allowed_sleep_stages,
            device=device,
            dtype=torch.long
        )

    allowed_ox_tensor: torch.Tensor | None = None
    if allowed_ox_statuses is not None:
        if len(allowed_ox_statuses) == 0:
            raise ValueError(
                'allowed_ox_statuses cannot be empty. '
                'Set to None to include all OxStatus values.'
            )
        
        allowed_ox_tensor = torch.tensor(
            allowed_ox_statuses,
            device=device,
            dtype=torch.long
        )

    if normalized_event_mode is not None:
        _validate_postprocess_params(
            event_sampling_rate_hz,
            event_gap_merge_seconds,
            event_min_duration_seconds
        )

    if class_priorities is not None:
        class_priorities = [
            c
            for c in class_priorities
            if 0 <= c < num_classes
        ]

    model_tcnt1.eval()
    model_tcnt2.eval()

    window_metrics, window_cm_metric = build_metric_collection(
        num_classes,
        device
    )

    pbar = tqdm(
        dataloader, 
        desc='System Evaluation progress',
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} Batches [{elapsed}<{remaining}]'
        )
    )

    stitchers = {}

    with torch.no_grad():
        for batch in pbar:
            pleth = batch['Pleth'].to(device, non_blocking=True)
            hr = batch[hr_channel_name].to(device, non_blocking=True)
            
            labels = batch['Resp_events'].to(device, non_blocking=True).clone()
            
            subject_ids = batch['Subject_ID']
            start_indices = batch['start_idx']
            end_indices = batch['end_idx']

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled
            ):
                X1 = hr.unsqueeze(1)
                logits1 = model_tcnt1(X1)
                
                X2 = torch.stack((pleth, hr), dim=1)
                logits2 = model_tcnt2(X2)

            probs1 = torch.softmax(logits1.float(), dim=-1)
            probs2 = torch.softmax(logits2.float(), dim=-1)

            if fusion_mode == 'hard_mask':
                preds1 = torch.argmax(probs1, dim=-1)
                probs = probs2
                preds = torch.argmax(probs, dim=-1)
            
                valid_mask = (labels != -1)

                if allowed_sleep_tensor is not None:
                    valid_mask &= torch.isin(preds1, allowed_sleep_tensor)
            else:
                sleep_stages = batch['Sleep_stages'].to(
                    device,
                    non_blocking=True
                )

                p_awake = probs1[..., 0]
                p_sleep = 1 - p_awake

                p_normal = (
                    p_awake
                    + p_sleep*(probs2[..., 0] + probs2[..., 4])
                )
                p_apneas = p_sleep.unsqueeze(-1) * probs2[..., 1:4]

                probs = torch.cat([p_normal.unsqueeze(-1), p_apneas], dim=-1)
                preds = torch.argmax(probs, dim=-1)

                labels[labels == 4] = 0
                labels[(sleep_stages==0) & (labels!=-1)] = 0

                valid_mask = (labels != -1)
                
                if allowed_sleep_tensor is not None:
                    valid_mask &= torch.isin(
                        sleep_stages,
                        allowed_sleep_tensor
                    )

            if allowed_ox_tensor is not None:
                ox_status = batch['OxStatus'].to(device, non_blocking=True)
                valid_mask &= torch.isin(ox_status, allowed_ox_tensor)
            
            labels[~valid_mask] = -1

            window_metrics.update(preds, labels)
            window_cm_metric.update(preds, labels)

            for i in range(len(subject_ids)):
                subject_id = subject_ids[i]
                if subject_id not in stitchers:
                    stitchers[subject_id] = SubjectStitcher(
                        num_classes,
                        downsample_factor,
                        stitch_mode,
                        normalized_smooth_window,
                        class_priorities
                    )
                
                stitchers[subject_id].add_window(
                    start_idx=start_indices[i].item(),
                    end_idx=end_indices[i].item(),
                    probs=probs[i],
                    labels=labels[i],
                    valid_mask=valid_mask[i]
                )

    window_results = compute_metrics(
        window_metrics,
        window_cm_metric,
        class_names
    )

    print('\nFinalizing Subject-Level Stitching...')
    subject_metrics = window_metrics.clone().cpu()
    subject_cm_metric = cast(
        MulticlassConfusionMatrix, window_cm_metric.clone().cpu()
    )
    subject_metrics.reset()
    subject_cm_metric.reset()

    event_evaluator = (
        EventEvaluator(
            class_names,
            eval_mode=normalized_event_mode,
            event_iou_threshold=event_iou_threshold,
            event_coverage_threshold=event_coverage_threshold,
            sampling_rate_hz=event_sampling_rate_hz,
            gap_merge_seconds=event_gap_merge_seconds,
            bridge_any_label=event_bridge_any_label,
            min_event_duration_seconds=event_min_duration_seconds,
            min_event_duration_labels=event_min_duration_labels,
            class_priorities=class_priorities,
            hierarchical=hierarchical
        )
        if normalized_event_mode is not None
        else None
    )

    saved_ids = []
    saved_preds = []
    saved_labels = []

    subject_ids = list(stitchers.keys())
    pbar = tqdm(
        subject_ids,
        desc='Subject Stitching progress',
        leave=True,
        ncols=122,
        bar_format=(
            '{l_bar}{bar}| {n_fmt}/{total_fmt} '
            'Subjects [{elapsed}<{remaining}]'
        )
    )

    for subject_id in pbar:
        stitcher = stitchers.pop(subject_id)
        subject_preds, subject_labels = stitcher.finalize()
        del stitcher
        if subject_labels.numel() > 0:
            subject_metrics.update(subject_preds, subject_labels)
            subject_cm_metric.update(subject_preds, subject_labels)
            if event_evaluator is not None:
                event_evaluator.update(subject_preds, subject_labels)

            if save_predictions_path:
                saved_ids.append(str(subject_id))
                saved_preds.append(subject_preds.numpy().astype(np.int8))
                saved_labels.append(subject_labels.numpy().astype(np.int8))

    subject_results = compute_metrics(
        subject_metrics,
        subject_cm_metric,
        class_names
    )

    subject_results['prob_smooth_window_samples'] = normalized_smooth_window

    if save_predictions_path:
        save_predictions(
            save_predictions_path,
            window_results,
            subject_results,
            saved_ids,
            saved_preds,
            saved_labels
        )

    if event_evaluator is not None:
        subject_results.update(event_evaluator.compute())

    return window_results, subject_results


def evaluate_saved_predictions(
    predictions_path: str,
    class_names: list[str],
    class_priorities: list[int] | None = None,
    event_eval_mode: EventEvalMode = None,
    event_iou_threshold: float = 0.50,
    event_coverage_threshold: float = 0.50,
    event_sampling_rate_hz: float | None = None,
    event_gap_merge_seconds: float | None = None,
    event_bridge_any_label: bool = False,
    event_min_duration_seconds: float | None = None,
    event_min_duration_labels: Sequence[int] | None = None,
    hierarchical: bool = False
) -> tuple[dict, dict]:
    """
    Loads cached `.npz` test predictions and optionally computes
    event-level metrics without running model inference or stitching.

    Reads a compressed `.npz` archive created by
    [`save_predictions()`][save_predictions] to restore the stored
    isolated window-level and continuous subject-level sample metrics.
    When `event_eval_mode` resolves to an active mode (`'iou'`,
    `'coverage'`, or `'both'`), reconstructs each subject's continuous
    prediction and label sequence from the flattened arrays using the
    stored sequence lengths and passes them through
    [`EventEvaluator`][EventEvaluator] to append fresh event-level
    classification reports and confusion matrices, including
    hierarchical levels when `hierarchical=True`, under the requested
    thresholds and evaluation mode.

    Args:
        predictions_path (str): Path to the saved `.npz` archive
            produced by [`save_predictions()`][save_predictions].
        class_names (list[str]): The string labels of the target
            classes.
        class_priorities (list[int] | None, optional): An ordered list
            of class indices from highest priority (index `0`) to lowest
            priority, used for tie-breaking in coverage-based event
            evaluation. Defaults to `None`.
        event_eval_mode (EventEvalMode, optional): Event evaluation
            strategy to run (`'iou'`, `'coverage'`, `'both'`, `'none'`,
            or `None`). When `None` or `'none'`, skips event-level
            evaluation and returns only the cached sample-level metrics.
            Defaults to `None`.
        event_iou_threshold (float, optional): Minimum 1D IoU required
            by [`EventEvaluator`][EventEvaluator] to match a predicted
            event with a ground-truth event in `'iou'` mode. Defaults to
            `0.50`.
        event_coverage_threshold (float, optional): Minimum fraction of
            a ground-truth event's samples required by
            [`EventEvaluator`][EventEvaluator] to assign a predicted
            event class in `'coverage'` mode. Defaults to `0.50`.
        hierarchical (bool, optional): If `True` and `len(class_names)
            == 5`, enables hierarchical event-level evaluation in
            [`EventEvaluator`][EventEvaluator]. Defaults to `False`.

    Returns:
        tuple[dict, dict]: A 2-element tuple containing the restored
            window-level metrics dictionary and the subject-level
            metrics dictionary, augmented with event-level reports and
            confusion matrices when `event_eval_mode` is active.

    Raises:
        ValueError: If `event_eval_mode` is invalid.
    """

    normalized_event_mode = _normalize_event_eval_mode(event_eval_mode)

    with np.load(predictions_path, allow_pickle=True) as data:
        window_results = data['window_results'].item()
        subject_results = data['subject_results'].item()

        if normalized_event_mode is not None:
            preds_flat = data['preds']
            labels_flat = data['labels']
            lengths = data['lengths']

            event_evaluator = EventEvaluator(
                class_names,
                eval_mode=normalized_event_mode,
                event_iou_threshold=event_iou_threshold,
                event_coverage_threshold=event_coverage_threshold,
                sampling_rate_hz=event_sampling_rate_hz,
                gap_merge_seconds=event_gap_merge_seconds,
                bridge_any_label=event_bridge_any_label,
                min_event_duration_seconds=event_min_duration_seconds,
                min_event_duration_labels=event_min_duration_labels,
                class_priorities=class_priorities,
                hierarchical=hierarchical
            )

            offset = 0
            pbar = tqdm(
                lengths,
                desc='Event Evaluation progress',
                leave=True,
                ncols=122,
                bar_format=(
                    '{l_bar}{bar}| {n_fmt}/{total_fmt} '
                    'Subjects [{elapsed}<{remaining}]'
                )
            )

            for length in pbar:
                end = offset + int(length)
                event_evaluator.update(
                    preds_flat[offset:end],
                    labels_flat[offset:end]
                )
                offset = end

            subject_results.update(event_evaluator.compute())

    return window_results, subject_results


def compute_sample_metrics_from_cm(
    cm: np.ndarray,
    class_names: list[str]
) -> dict:
    """
    Derives metrics from a sample-level confusion matrix.

    Computes overall micro accuracy, Cohen's kappa, macro-averaged
    F1-score and per-class precision, recall, F1-score and support
    counts directly from the counts of the inpu confusion matrix.

    Args:
        cm (np.ndarray): Sample-level confusion matrix.
        class_names (list[str]): Ordered list of string labels
            corresponding to the classes of `cm`.

    Returns:
        dict: A dictionary containing `'accuracy'`, `'f1_macro'`,
            `'kappa'` and the nested `'classification_report'`
            dictionary.
    """

    cm = np.asarray(cm, dtype=np.int64)
    total = int(cm.sum())
    true_positives = np.diag(cm)
    support = cm.sum(axis=1)
    pred_positives = cm.sum(axis=0)

    accuracy = float(true_positives.sum() / total) if total > 0 else 0.0

    classification_report: dict = {}
    f1_scores = []

    for i, class_name in enumerate(class_names):
        precision = (
            float(true_positives[i] / pred_positives[i])
            if pred_positives[i] > 0
            else 0.0
        )
        recall = (
            float(true_positives[i] / support[i])
            if support[i] > 0
            else 0.0
        )

        f1 = (
            float(2.0 * precision * recall / (precision+recall))
            if (precision+recall) > 0
            else 0.0
        )
        f1_scores.append(f1)

        classification_report[class_name] = {
            'precision': precision,
            'recall': recall,
            'f1-score': f1,
            'support': int(support[i])
        }

    f1_macro = float(np.mean(f1_scores)) if f1_scores else 0.0

    if total > 0:
        pe = float(np.sum(support * pred_positives) / (total * total))
        kappa = (
            float((accuracy - pe) / (1.0 - pe))
            if (1.0 - pe) != 0.0
            else 0.0
        )
    else:
        kappa = 0.0

    classification_report['accuracy'] = accuracy
    classification_report['macro avg'] = {'f1-score': f1_macro}

    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'kappa': kappa,
        'classification_report': classification_report
    }


def print_event_coverage_report(
    event_report: dict[str, dict[str, float]]
) -> None:
    """
    Prints a formatted coverage-based event classification report to the
    console.

    Parses the structured `'event_coverage_classification_report'`
    dictionary produced by
    [`EventEvaluator.compute()`][EventEvaluator.compute] and prints
    conditional precision, recall, F1-score and event counts (hits,
    misses, misclassifications, true events and prediction on true
    events) for each event class, followed by macro-averaged scores and
    micro-averaged recall with aggregate event counts. Precision and F1
    are calculated with background false positives excluded.

    Args:
        event_report (dict[str, dict[str, float]]): The structured
            coverage-based event classification report dictionary.

    Returns:
        None: This function only prints to standard output.
    """

    col_width = max(17, max((len(k) for k in event_report), default=17))

    averaging_keys = ('macro avg', 'micro avg')
    total_hits = 0
    total_misses = 0
    total_misclass = 0
    total_true = 0
    total_pred = 0

    print(
        f"{'':<{col_width}} {'precision*':>10} {'recall':>10} "
        f"{'f1-score*':>10} {'hits':>10} {'misses':>10} {'misclass':>10} "
        f"{'true':>10} {'pred_on_events':>15} \n"
    )

    for key, value in event_report.items():
        if key not in averaging_keys:
            hits = int(value['hits'])
            misses = int(value['misses'])
            misclass = int(value['misclassified'])
            true_events = int(value['true_events'])
            preds_on_events = int(value['preds_on_events'])

            total_hits += hits
            total_misses += misses
            total_misclass += misclass
            total_true += true_events
            total_pred += preds_on_events

            print(
                f"{key:<{col_width}} {value['precision']:>10.4f} "
                f"{value['recall']:>10.4f} {value['f1-score']:>10.4f} "
                f'{hits:>10} {misses:>10} {misclass:>10} {true_events:>10} '
                f'{preds_on_events:>15}'
            )

    print()

    if 'macro avg' in event_report:
        macro_metrics = event_report['macro avg']
        print(
            f"{'macro avg':<17} {macro_metrics['precision']:>10.4f} "
            f"{macro_metrics['recall']:>10.4f} "
            f"{macro_metrics['f1-score']:>10.4f} "
        )

    if 'micro avg' in event_report:
        print(
            f"{'micro recall':<{col_width}} {'':>10} "
            f"{event_report['micro avg']['recall']:>10.4f} {'':>10} "
            f'{total_hits:>10} {total_misses:>10} '
            f'{total_misclass:>10} {total_true:>10} {total_pred:>15}'
        )

    print('\n* Background False Positives excluded.')


def print_event_iou_report(event_report: dict[str, dict[str, float]]) -> None:
    """
    Prints a formatted 1D IoU event classification report to the
    console.

    Parses the structured `'event_iou_classification_report'` dictionary
    produced by [`EventEvaluator.compute()`][EventEvaluator.compute] and
    prints precision, recall, F1-score and event counts (hits, misses,
    false alarms, true and predicted events) for each event
    class, followed by macro-averaged scores and micro-averaged scores
    with aggregate event counts.

    Args:
        event_report (dict[str, dict[str, float]]): The structured
            1D IoU event classification report dictionary.

    Returns:
        None: This function only prints to standard output.
    """

    col_width = max(17, max((len(k) for k in event_report), default=17))
    
    averaging_keys = ('macro avg', 'micro avg')
    total_hits = 0
    total_misses = 0
    total_false_alarms = 0
    total_true = 0
    total_pred = 0

    print(
        f"{'':<{col_width}} {'precision':>10} {'recall':>10} {'f1-score':>10} "
        f"{'hits':>10} {'misses':>10} {'f-alarms':>10} "
        f"{'true':>10} {'pred':>10}\n"
    )

    for key, value in event_report.items():
        if key not in averaging_keys:
            hits = int(value['hits'])
            misses = int(value['misses'])
            false_alarms = int(value['false_alarms'])
            true_events = int(value['true_events'])
            pred_events = int(value['pred_events'])

            total_hits += hits
            total_misses += misses
            total_false_alarms += false_alarms
            total_true += true_events
            total_pred += pred_events

            print(
                f"{key:<{col_width}} {value['precision']:>10.4f} "
                f"{value['recall']:>10.4f} {value['f1-score']:>10.4f} "
                f'{hits:>10} {misses:>10} {false_alarms:>10} '
                f'{true_events:>10} {pred_events:>10}'
            )

    print()

    if 'macro avg' in event_report:
        macro_metrics = event_report['macro avg']

        print(
            f"{'macro avg':<{col_width}} {macro_metrics['precision']:>10.4f} "
            f"{macro_metrics['recall']:>10.4f} "
            f"{macro_metrics['f1-score']:>10.4f}"
        )

    if 'micro avg' in event_report:
        micro_metrics = event_report['micro avg']

        print(
            f"{'micro avg':<{col_width}} {micro_metrics['precision']:>10.4f} "
            f"{micro_metrics['recall']:>10.4f} "
            f"{micro_metrics['f1-score']:>10.4f} "
            f'{total_hits:>10} {total_misses:>10} {total_false_alarms:>10} '
            f'{total_true:>10} {total_pred:>10}'
        )


def print_evaluation_report(
    results: dict,
    network_name: str,
    class_names: list[str],
    metrics_of_interest: list[str] = ['accuracy', 'kappa', 'f1_macro'],
    hierarchical: bool = False,
    cm_png_path: str | None = None,
    event_iou_cm_png_path: str | None = None,
    event_coverage_cm_png_path: str | None = None,
    show_plot: bool = True
) -> None:
    """
    Prints a comprehensive evaluation report to the console and
    generates confusion matrix plots.

    Parses a computed evaluation results dictionary to display overall
    metrics, plot the sample-level confusion matrix via
    [`plot_confusion_matrix()`][plot_confusion_matrix] and print the
    structured classification report via
    [`print_classification_report()`][print_classification_report].
    When `hierarchical=True` on a 5-class sample-level matrix, also
    prints metrics and classification reports for each progressively
    merged class grouping using
    [`get_sample_hierarchical_mappings()`][get_sample_hierarchical_mappings],
    [`merge_confusion_matrix()`][merge_confusion_matrix] and
    [`compute_sample_metrics_from_cm()`][compute_sample_metrics_from_cm].

    When 1D IoU and/or label coverage event-level results are present,
    plots their respective event-level confusion matrices (as 2x2
    hierarchical grids if `hierarchical=True` and hierarchical event
    results are available) and prints the corresponding reports via
    [`print_event_iou_report()`][print_event_iou_report] and
    [`print_event_coverage_report()`][print_event_coverage_report].

    Args:
        results (dict): The computed results dictionary returned by an
            evaluation function such as
            [`evaluate_tcnt1()`][evaluate_tcnt1],
            [`evaluate_tcnt2()`][evaluate_tcnt2],
            [`evaluate_system()`][evaluate_system], or
            [`evaluate_saved_predictions()`][evaluate_saved_predictions].
        network_name (str): The identifier string of the evaluated model
            for the prints and figure titles.
        class_names (list[str]): The labels of the prediction targets.
        metrics_of_interest (list[str], optional): The list of specific
            evaluation metrics to print. Defaults to `['accuracy',
            'kappa', 'f1_macro']`.
        hierarchical (bool, optional): If `True`, generates 2x2 subplot
            grids and prints classification reports across progressively
            merged sample-level and (for 5x5 matrices) event-level class
            groupings. Defaults to `False`.
        cm_png_path (str | None, optional): Path to save the generated
            sample-level confusion matrix plot. Defaults to `None`.
        event_iou_cm_png_path (str | None, optional): Path to save the
            generated 1D IoU event-level confusion matrix plot. Defaults
            to `None`.
        event_coverage_cm_png_path (str | None, optional): Path to save
            the generated label-coverage event-level confusion matrix
            plot. Defaults to `None`.
        show_plot (bool, optional): If set `True`, the confusion matrix
            plots are shown on screen. Defaults to `True`.

    Returns:
        None: This function only prints to standard output and/or
            presents and saves the figures.
    """
    
    line_len = 100
    secondary_line_len = 70

    print('=' * line_len)
    print(f'{network_name} Evaluation'.center(line_len))
    print('=' * line_len + '\n')

    for metric in metrics_of_interest:
        if metric in results:
            display_name = metric.replace('_', ' ').title()
            score = results[metric]
            print(f'{display_name:<20}: {score:.4f}')
        else:
            print(f'{metric:<20}: [Not found in results]')

    if 'prob_smooth_window_samples' in results:
        print(
            '\nProbability Smoothing Window Samples: '
            f"{results['prob_smooth_window_samples']}"
        )

    if 'event_postprocessing' in results:
        print(f"\nEvent post-processing: {results['event_postprocessing']}")


    cm = results['confusion_matrix']

    print('\n\n--- Confusion Matrix ---\n')
    print(cm)
    print()
    plot_confusion_matrix(
        cm=cm,
        network_name=network_name,
        class_names=class_names,
        output_png_path=cm_png_path,
        is_event_cm=False,
        hierarchical=hierarchical,
        show_plot=show_plot
    )

    print('\n\n--- Classification Report ---\n')
    print_classification_report(results['classification_report'])

    if hierarchical and cm.shape[0] == 5:
        print()
        print(f' Hierarchical Class Merging '.center(secondary_line_len,'='))

        for mapping, new_size, mapped_names, title in (
            get_sample_hierarchical_mappings(class_names)[1:]
        ):
            merged_cm = merge_confusion_matrix(cm, mapping, new_size)
            merged_metrics = compute_sample_metrics_from_cm(
                merged_cm,
                mapped_names
            )

            print(f'\n\n--- Classification Report: {title} ---\n')
            for metric in metrics_of_interest:
                if metric in merged_metrics:
                    display_name = metric.replace('_', ' ').title()
                    score = merged_metrics[metric]
                    print(f'{display_name:<20}: {score:.4f}')
            print()
            print_classification_report(merged_metrics['classification_report'])

        print('\n\n' + '='*secondary_line_len + '\n')


    if 'event_iou_confusion_matrix' in results:
        iou_cm = results['event_iou_confusion_matrix']
        iou_class_names = class_names[1:] + ['No Event']
        iou_thresh = results['event_iou_threshold']
        iou_tag = (
            f'1D IoU >= {iou_thresh:.2f}'
            if iou_thresh is not None
            else '1D IoU'
        )

        iou_panels = None
        if hierarchical and 'event_iou_hierarchical' in results:
            iou_panels = (
                [(iou_cm, iou_class_names, '4 Events (Original)')]
                + [
                    (
                        level['confusion_matrix'],
                        level['class_names'],
                        level['title']
                    )
                    for level in results['event_iou_hierarchical']
                ]
            )

        print()
        print(f' IoU Event Evaluation '.center(secondary_line_len,'='))

        print(f'\n\n--- Event-Level Confusion Matrix ({iou_tag}) ---\n')
        print(iou_cm)
        print()
        plot_confusion_matrix(
            cm=iou_cm,
            network_name=f'{network_name} (Event-Level {iou_tag})',
            class_names=iou_class_names,
            output_png_path=event_iou_cm_png_path,
            is_event_cm=True,
            event_eval_mode='iou',
            hierarchical=hierarchical,
            hierarchical_event_cms=iou_panels,
            show_plot=show_plot
        )

        print(f'\n\n--- Event-Level Classification Report ({iou_tag}) ---\n')
        print_event_iou_report(results['event_iou_classification_report'])

        if hierarchical and 'event_iou_hierarchical' in results:
            for level in results['event_iou_hierarchical']:
                print(
                    f'\n\n--- Event-Level Classification Report '
                    f"({iou_tag}): {level['title']} ---\n"
                )
                print_event_iou_report(level['classification_report'])

        print('\n\n' + '=' * secondary_line_len + '\n')


    if 'event_coverage_confusion_matrix' in results:
        cov_cm = results['event_coverage_confusion_matrix']
        cov_class_names = class_names[1:] + ['Missed']
        cov_thresh = results['event_coverage_threshold']
        cov_tag = (
            f'Label Coverage >= {cov_thresh:.2f}'
            if cov_thresh is not None
            else 'Label Coverage'
        )

        cov_panels = None
        if hierarchical and 'event_coverage_hierarchical' in results:
            cov_panels = (
                [(cov_cm, cov_class_names, '4 Events (Original)')]
                + [
                    (
                        level['confusion_matrix'],
                        level['class_names'],
                        level['title']
                    )
                    for level in results['event_coverage_hierarchical']
                ]
            )

        print()
        print(
            f' Label Coverage Event Evaluation '.center(secondary_line_len,'=')
        )

        print(f'\n\n--- Event-Level Confusion Matrix ({cov_tag}) ---\n')
        print(cov_cm[:-1, :])
        print()
        plot_confusion_matrix(
            cm=cov_cm,
            network_name=f'{network_name} (Event-Level {cov_tag})',
            class_names=cov_class_names,
            output_png_path=event_coverage_cm_png_path,
            is_event_cm=True,
            event_eval_mode='coverage',
            hierarchical=hierarchical,
            hierarchical_event_cms=cov_panels,
            show_plot=show_plot
        )

        print(f'\n\n--- Event-Level Classification Report ({cov_tag}) ---\n')
        print_event_coverage_report(
            results['event_coverage_classification_report']
        )

        if hierarchical and 'event_coverage_hierarchical' in results:
            for level in results['event_coverage_hierarchical']:
                print(
                    f'\n\n--- Event-Level Classification Report '
                    f"({cov_tag}): {level['title']} ---\n"
                )
                print_event_coverage_report(level['classification_report'])

        print('\n\n' + '=' * secondary_line_len + '\n')

    print('\n' + '=' * line_len)


def export_evaluation_metrics_yaml(
    results: dict,
    output_yaml_path: str,
    class_names: list[str],
    metrics_of_interest: list[str] = ['accuracy', 'kappa', 'f1_macro'],
    hierarchical: bool = False
) -> None:
    """
    Exports a computed evaluation metrics dictionary to a YAML file.

    Extracts the specified overall evaluation metrics, the structured
    sample-level classification report and, when present, the
    event-level classification reports
    (`'event_iou_classification_report'` and/or
    `'event_coverage_classification_report'`) from a testing results
    dictionary and writes them to a YAML file for experiment logging.
    When `hierarchical=True`, also exports merged sample-level
    classification reports (for 5x5 confusion matrices) and any
    precomputed hierarchical event-level classification reports.

    Args:
        results (dict): The computed results dictionary returned by
            evaluation functions such as
            [`evaluate_tcnt1()`][evaluate_tcnt1],
            [`evaluate_tcnt2()`][evaluate_tcnt2],
            [`evaluate_system()`][evaluate_system], or
            [`evaluate_saved_predictions()`][evaluate_saved_predictions].
        output_yaml_path (str): The destination path for the exported
            `.yaml` file.
        class_names (list[str]): The string labels of the target
            classes, used when deriving hierarchical sample-level
            reports.
        metrics_of_interest (list[str], optional): The list of specific
            evaluation metrics to extract and export. Defaults to
            `['accuracy', 'kappa', 'f1_macro']`.
        hierarchical (bool, optional): If `True`, includes progressively
            merged sample-level reports (for 5x5 matrices) and
            hierarchical event-level reports in the exported YAML file.
            Defaults to `False`.

    Returns:
        None: This function only exports the metrics `.yaml` file.
    """
    
    export_data = {}

    metrics_dict = {
        metric: results[metric]
        for metric in metrics_of_interest
        if metric in results
    }

    export_data['overall_metrics'] = metrics_dict

    if 'prob_smooth_window_samples' in results:
        export_data['prob_smooth_window_samples'] = (
            results['prob_smooth_window_samples']
        )
    
    if 'event_postprocessing' in results:
        export_data['event_postprocessing'] = results['event_postprocessing']

    export_data['classification_report'] = results['classification_report']

    cm = results['confusion_matrix']

    if hierarchical and cm.shape[0] == 5:
        hier_reports = {}
        
        for mapping, new_size, mapped_names, title in (
            get_sample_hierarchical_mappings(class_names)[1:]
        ):
            merged_cm = merge_confusion_matrix(cm, mapping, new_size)
            merged_metrics = compute_sample_metrics_from_cm(
                merged_cm,
                mapped_names
            )

            hier_reports[title] = {
                'overall_metrics': {
                    metric: merged_metrics[metric]
                    for metric in metrics_of_interest
                    if metric in merged_metrics
                },
                'classification_report': merged_metrics['classification_report']
            }
        export_data['hierarchical_classification_reports'] = hier_reports

    if 'event_iou_classification_report' in results:
  
        export_data['event_iou_threshold'] = results['event_iou_threshold']
        export_data['event_iou_classification_report'] = results[
            'event_iou_classification_report'
        ]

        if hierarchical and 'event_iou_hierarchical' in results:
            export_data['hierarchical_event_iou_reports'] = {
                level['title']: level['classification_report']
                for level in results['event_iou_hierarchical']
            }

    if 'event_coverage_classification_report' in results:
        export_data['event_coverage_threshold'] = (
            results['event_coverage_threshold']
        )
        export_data['event_coverage_classification_report'] = results[
            'event_coverage_classification_report'
        ]
        
        if hierarchical and 'event_coverage_hierarchical' in results:
            export_data['hierarchical_event_coverage_reports'] = {
                level['title']: level['classification_report']
                for level in results['event_coverage_hierarchical']
            }

    with open(output_yaml_path, 'w') as file:
        yaml.dump(export_data, file, default_flow_style=False, sort_keys=False)

    print(f'Evaluation metrics successfully exported to: {output_yaml_path}')
