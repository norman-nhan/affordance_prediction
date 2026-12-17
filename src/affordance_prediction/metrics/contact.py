import torch

from ..datasets import AFFORDANCE_TYPES
from .affordance import AffordanceMetrics


def _pairwise_iou(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """IoU between every pair of binary point masks, including empty masks."""
    intersection = first @ second.T
    union = first.sum(dim=1, keepdim=True) + second.sum(dim=1) - intersection
    return torch.where(union == 0, 1.0, intersection / union.clamp_min(1))


class ContactMetrics:
    """Affordance scores and distribution metrics for sampled contact maps.

    GED follows Equation 1 of Bhat et al. (arXiv:2207.12872), using
    empirical expectations over all pairs, including self-pairs.
    Each update describes one object with all its reference annotations.
    """

    def __init__(self, threshold: float = 0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold
        self.affordance_metrics = AffordanceMetrics(threshold)
        self.totals = dict.fromkeys(
            ("ged", "avg_pairwise_iou", "sample_diversity", "label_diversity"), 0.0
        )
        self.objects = 0

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        affordance_indices: torch.Tensor,
    ) -> None:
        """Accumulate K sampled logits and M reference masks of the same object.

        logits: (K, N) or (K, N, 1), with K >= 1.
        targets: (M, N) or (M, N, 1), with M >= 1.
        affordance_indices: (M,), identifying the reference affordance types.
        All masks must use the same N points in the same order.

        K is number of predictions
        M is number of affordance (e.g: grasp, wrap_grasp)
        """
        if logits.ndim == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        if targets.ndim == 3 and targets.shape[-1] == 1:
            targets = targets.squeeze(-1)
        if (
            logits.ndim != 2 or targets.ndim != 2
            or logits.shape[1] != targets.shape[1]
            or logits.numel() == 0 or targets.numel() == 0
        ):
            raise ValueError("Expected nonempty logits (K, N) and targets (M, N)")
        if affordance_indices.shape != (targets.shape[0],):
            raise ValueError("Expected one affordance index per reference mask")
        if not torch.isin(affordance_indices, torch.arange(
            len(AFFORDANCE_TYPES), device=affordance_indices.device
        )).all():
            raise ValueError("Invalid reference affordance index")

        probabilities = logits.float().sigmoid().cpu()
        targets = targets.float().cpu()
        predicted = (probabilities >= self.threshold).double()
        expected = (targets >= 0.5).double()

        overlap = _pairwise_iou(predicted, expected).mean().item()
        sample_diversity = (1 - _pairwise_iou(predicted, predicted)).mean().item()
        label_diversity = (1 - _pairwise_iou(expected, expected)).mean().item()
        ged = 2 * (1 - overlap) - sample_diversity - label_diversity

        # Compare the mean predictive probability map against each reference.
        mean_logits = probabilities.mean(dim=0).logit()
        self.affordance_metrics.update(
            mean_logits.expand_as(targets), targets, affordance_indices
        )

        self.totals["ged"] += max(ged, 0.0)
        self.totals["avg_pairwise_iou"] += overlap
        self.totals["sample_diversity"] += sample_diversity
        self.totals["label_diversity"] += label_diversity
        self.objects += 1

    def compute(self) -> dict[str, float]:
        if self.objects == 0:
            raise ValueError("Cannot compute ContactMetrics without any objects")
        result = self.affordance_metrics.compute()
        result.update({name: total / self.objects for name, total in self.totals.items()})
        return result
