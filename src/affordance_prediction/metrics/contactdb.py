import numpy as np
import torch

from .laso import _shape_metrics, _pairwise_iou


class ContactDBMetrics:
    """Score each participant's contact map on its observed vertices.
    
    Parameters
    ----------
    eval_cvae: bool
        Calculate GED, pairwise IoU and diversity across predicted and reference maps.
    """

    def __init__(self, threshold: float = 0.5, eval_cvae: bool = False):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold
        self.eval_cvae = eval_cvae
        self.scores = []
        self.cvae_metric_scores = []

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor,
               valid_mask: torch.Tensor | None = None) -> None:
        """Compare K predictions with M participant maps on aligned points."""
        
        probabilities = logits.float().sigmoid().cpu()
        targets = targets.float().cpu()
        valid = torch.ones_like(targets, dtype=torch.bool) if valid_mask is None else valid_mask.bool().cpu()
        if valid.shape != targets.shape:
            raise ValueError("valid_mask must match targets")

        mean_probability = probabilities.mean(dim=0)
        for target, observed in zip(targets, valid):
            if not observed.any():
                continue
            prediction = mean_probability[observed].numpy()
            expected = target[observed].numpy()
            positive = expected >= self.threshold
            predicted = prediction >= self.threshold
            iou = (predicted & positive).sum() / max((predicted | positive).sum(), 1)
            mse = np.square(prediction - expected).mean()
            ap, auc, aiou = _shape_metrics(prediction, positive)
            self.scores.append((iou, mse, ap, auc, aiou))

        if not self.eval_cvae:
            return
        common = valid.all(dim=0)
        if not common.any():
            return
        predicted = (probabilities[:, common] >= self.threshold).double()
        expected = (targets[:, common] >= self.threshold).double()
        overlap = _pairwise_iou(predicted, expected).mean().item()
        sample_diversity = (1 - _pairwise_iou(predicted, predicted)).mean().item()
        label_diversity = (1 - _pairwise_iou(expected, expected)).mean().item()
        ged = max(2 * (1 - overlap) - sample_diversity - label_diversity, 0.0)
        self.cvae_metric_scores.append((ged, overlap, sample_diversity, label_diversity))

    def compute(self) -> dict[str, float]:
        names = ("mean_iou", "mse", "map", "auc", "aiou")
        cvae_metric_names = ("ged", "avg_pairwise_iou", "sample_diversity", "label_diversity")
        result = {}
        groups = [(names, self.scores)]
        if self.eval_cvae:
            groups.append((cvae_metric_names, self.cvae_metric_scores))
        for keys, rows in groups:
            values = np.asarray(rows, dtype=float).reshape(-1, len(keys))
            for key, column in zip(keys, values.T):
                finite = column[np.isfinite(column)]
                result[key] = float(finite.mean()) if finite.size else float("nan")
        result["mean_mse"] = result["mse"]
        if self.eval_cvae:
            result["num_evaluated_objects"] = len(self.cvae_metric_scores)
        return result
