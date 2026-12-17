from .affordance_net import AffordanceNet
from .contact_cvae import ContactCVAE
# from .cvae import (
#     DualEncoderHumanAffordanceCVAE,
#     EMAHumanAffordanceCVAE,
#     HumanAffordanceCVAE,
# )

MODEL_REGISTRY = {
    "affordance_net": AffordanceNet,
    "contact_cvae": ContactCVAE,
    # "cvae": HumanAffordanceCVAE,
    # "dual_encoder_cvae": DualEncoderHumanAffordanceCVAE,
    # "ema_cvae": EMAHumanAffordanceCVAE,
}


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {name}. "
            f"Available models: {list(MODEL_REGISTRY)}"
        )

    return MODEL_REGISTRY[name](**kwargs)
