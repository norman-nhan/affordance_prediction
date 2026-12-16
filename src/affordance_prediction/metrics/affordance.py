import numpy as np
import torch

from ..datasets import AFFORDANCE_TYPES


# Section 4.1 of 3D AffordanceNet.
AIOU_THRESHOLDS = np.arange(100, dtype=np.float32) / 100


def _shape_metrics(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return AP, ROC-AUC, and threshold-averaged IoU for one shape."""
    order = np.argsort(probabilities)[::-1]
    scores = probabilities[order]
    true_positives = np.r_[0, np.cumsum(labels[order])]
    positives = true_positives[-1]
    negatives = scores.size - positives

    # PR and ROC curves change only after including every point tied at a score.
    cutoffs = np.r_[np.flatnonzero(scores[:-1] != scores[1:]) + 1, scores.size]
    hits = true_positives[cutoffs]
    ap = np.dot(np.diff(hits, prepend=0), hits / cutoffs) / positives if positives else np.nan
    auc = np.nan
    if positives and negatives:
        false_positives = cutoffs - hits
        auc = np.dot(np.diff(false_positives, prepend=0), hits + np.r_[0, hits[:-1]])
        auc = auc / (2 * positives * negatives)

    predicted_counts = scores.size - np.searchsorted(scores[::-1], AIOU_THRESHOLDS)
    intersections = true_positives[predicted_counts]
    unions = positives + predicted_counts - intersections
    ious = intersections / np.maximum(unions, 1)
    return ap, auc, ious.mean()


class MultiAffordanceMetrics:
    """Average shape scores within each affordance, then weight affordances equally."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        size = len(AFFORDANCE_TYPES)
        self.intersection = np.zeros(size, dtype=np.int64)
        self.union = np.zeros(size, dtype=np.int64)
        self.squared_error = np.zeros(size)
        self.points = np.zeros(size, dtype=np.int64)
        self.shape_totals = np.zeros((size, 3))
        self.shape_counts = np.zeros((size, 3), dtype=np.int64)

    @torch.no_grad()
    def update(
        self, logits: torch.Tensor, targets: torch.Tensor,
        head_indices: torch.Tensor | None = None,
    ) -> None:
        probabilities = logits.float().sigmoid().cpu().numpy()
        scores = targets.float().cpu().numpy()
        heads = head_indices.cpu().numpy() if head_indices is not None else None

        for index in range(len(AFFORDANCE_TYPES)):
            if heads is None:
                predicted, expected = probabilities[..., index], scores[..., index]
            else:
                rows = heads == index
                predicted, expected = probabilities[rows], scores[rows]

            positives = expected >= 0.5
            predictions = predicted >= self.threshold
            self.intersection[index] += (predictions & positives).sum()
            self.union[index] += (predictions | positives).sum()
            self.squared_error[index] += np.square(predicted - expected).sum(dtype=np.float64)
            self.points[index] += expected.size

            for shape_scores, shape_labels in zip(predicted, positives):
                values = np.asarray(_shape_metrics(shape_scores, shape_labels))
                valid = np.isfinite(values)
                self.shape_totals[index, valid] += values[valid]
                self.shape_counts[index, valid] += 1

    def compute(self) -> dict[str, float]:
        iou = self.intersection / np.maximum(self.union, 1)
        mse = self.squared_error / np.maximum(self.points, 1)
        per_affordance = np.divide(
            self.shape_totals, self.shape_counts,
            out=np.full_like(self.shape_totals, np.nan),
            where=self.shape_counts > 0,
        )
        valid_affordance_counts = (self.shape_counts > 0).sum(axis=0)
        affordance_means = np.divide(
            np.nansum(per_affordance, axis=0), valid_affordance_counts,
            out=np.full(3, np.nan), where=valid_affordance_counts > 0,
        )
        result = {
            "mean_iou": float(iou.mean()),
            "mean_mse": float(mse.mean()),
            "mse": float(mse.sum()),
            "map": float(affordance_means[0]),
            "auc": float(affordance_means[1]),
            "aiou": float(affordance_means[2]),
        }
        for index, name in enumerate(AFFORDANCE_TYPES):
            result[f"{name}_iou"] = float(iou[index])
            result[f"{name}_mse"] = float(mse[index])
            for metric, value in zip(("ap", "auc", "aiou"), per_affordance[index]):
                result[f"{name}_{metric}"] = float(value)
        return result
