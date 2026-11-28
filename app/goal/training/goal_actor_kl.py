"""Reject an actor update when its post-step KL exceeds the rollout limit."""
from copy import deepcopy
from collections.abc import Callable, Sequence
import math

import torch


def guarded_actor_step(parameters: Sequence[torch.nn.Parameter], optimizer: torch.optim.Optimizer,
                       measure_kl: Callable[[], torch.Tensor], limit: float) -> tuple[bool, float]:
    before = [parameter.detach().clone() for parameter in parameters]
    adam_before = deepcopy(optimizer.state_dict())
    accepted = False
    try:
        optimizer.step()
        with torch.no_grad():
            measured = float(measure_kl())
        accepted = math.isfinite(measured) and measured <= limit
    finally:
        if not accepted:
            with torch.no_grad():
                for parameter, prior in zip(parameters, before, strict=True):
                    parameter.copy_(prior)
                optimizer.load_state_dict(adam_before)
    if not math.isfinite(measured):
        raise FloatingPointError('Nonfinite post-update actor KL; candidate step restored')
    return accepted, measured
