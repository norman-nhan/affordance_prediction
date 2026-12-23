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


def _pairwise_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """IoU between every pair of binary point masks, including empty masks."""
    intersection = first @ second.T
    union = first.sum(dim=1, keepdim=True) + second.sum(dim=1) - intersection
    return torch.where(union == 0, 1.0, intersection / union.clamp_min(1))


class LASOMetrics:
    """Average shape scores within each affordance, then weight affordances equally.

    With eval_cvae=True, each update compares K predictions with M annotations
    of one object and additionally calculates GED, pairwise IoU and diversity.
    With eval_cvae=False, logits and targets contain matching masks.
    """

    def __init__(self, threshold: float = 0.5, eval_cvae: bool = False):
        self.threshold = threshold
        self.eval_cvae = eval_cvae
        size = len(AFFORDANCE_TYPES)
        self.intersection = np.zeros(size, dtype=np.int64)
        self.union = np.zeros(size, dtype=np.int64)
        self.squared_error = np.zeros(size)
        self.points = np.zeros(size, dtype=np.int64)
        self.shape_totals = np.zeros((size, 3))
        self.shape_counts = np.zeros((size, 3), dtype=np.int64)
        self.cvae_totals = dict.fromkeys(
            ("ged", "avg_pairwise_iou", "sample_diversity", "label_diversity"), 0.0
        )
        self.objects = 0

    @torch.no_grad()
    def update(
        self, logits: torch.Tensor, targets: torch.Tensor,
        head_indices: torch.Tensor | None = None,
    ) -> None:
        probabilities = logits.float().sigmoid().cpu()
        targets = targets.float().cpu()
        if self.eval_cvae:
            predicted = (probabilities >= self.threshold).double()
            expected = (targets >= 0.5).double()
            overlap = _pairwise_iou(predicted, expected).mean().item()
            sample_diversity = (1 - _pairwise_iou(predicted, predicted)).mean().item()
            label_diversity = (1 - _pairwise_iou(expected, expected)).mean().item()
            ged = 2 * (1 - overlap) - sample_diversity - label_diversity
            self.cvae_totals["ged"] += max(ged, 0.0)
            self.cvae_totals["avg_pairwise_iou"] += overlap
            self.cvae_totals["sample_diversity"] += sample_diversity
            self.cvae_totals["label_diversity"] += label_diversity
            self.objects += 1
            mean_logits = probabilities.mean(dim=0).logit()
            probabilities = mean_logits.expand_as(targets).sigmoid()

        probabilities = probabilities.numpy()
        scores = targets.numpy()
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
        if self.eval_cvae:
            result.update({name: total / self.objects for name, total in self.cvae_totals.items()})
        return result
