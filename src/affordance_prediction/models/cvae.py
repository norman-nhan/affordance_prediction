"""Compatibility exports for the three affordance CVAE architectures.

The model definitions retain their historical module paths so existing strict
checkpoints continue to load. Their shared implementation lives under
``easy_handover.modules.cvae``.
"""

from models.dual_encoder_human_affordance_cvae import DualEncoderHumanAffordanceCVAE
from models.ema_human_affordance_cvae import EMAHumanAffordanceCVAE
from models.human_affordance_cvae import HumanAffordanceCVAE

__all__ = [
    "HumanAffordanceCVAE",
    "DualEncoderHumanAffordanceCVAE",
    "EMAHumanAffordanceCVAE",
]
