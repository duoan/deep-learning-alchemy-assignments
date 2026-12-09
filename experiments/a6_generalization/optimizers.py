"""AdamW and the course Hyperball update; SAM's two passes are in training.py."""

from optimizers import Hyperball, build_optimizer


def build(model, config):
    if config.optimizer == "hyperball":
        if config.wd != 0:
            raise ValueError("Hyperball uses WD0; tune its LR independently.")
        return Hyperball(model, config.lr)
    if config.optimizer not in ("adamw", "sam"):
        raise ValueError("Add exploratory optimizers here.")
    wd = 0.0 if config.adaptation == "toward_initialization" else config.wd
    return build_optimizer(model, "adamw", config.lr, wd, beta1=0.9, beta2=0.95)
