"""Regression coverage for post-update KL rejection and Adam rollback."""
from copy import deepcopy
import unittest

import torch
from torch.distributions import Normal, kl_divergence

from app.goal.training.goal_actor_kl import guarded_actor_step


class ActorKLLimitTest(unittest.TestCase):
    def test_rejected_update_preserves_next_adam_step(self) -> None:
        parameters = [torch.nn.Parameter(torch.zeros(2)) for _ in range(2)]
        mean, log_std = parameters
        adam = torch.optim.Adam(parameters, lr=.001)

        def set_gradient(items: list[torch.nn.Parameter]) -> None:
            for param in items:
                param.grad = torch.ones_like(param)

        set_gradient(parameters)
        adam.step()
        control = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
        control_adam = torch.optim.Adam(control)
        control_adam.load_state_dict(deepcopy(adam.state_dict()))
        reference = Normal(mean.detach().clone(), log_std.detach().exp())
        adam.param_groups[0]['lr'] = .5
        set_gradient(parameters)
        accepted, attempted = guarded_actor_step(
            parameters, adam, lambda: kl_divergence(reference, Normal(mean, log_std.exp())).sum(), .03)
        self.assertFalse(accepted)
        self.assertGreater(attempted, .03)
        for actual, expected in zip(parameters, control, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        adam.param_groups[0]['lr'] = .001
        set_gradient(parameters)
        set_gradient(control)
        accepted, measured = guarded_actor_step(
            parameters, adam, lambda: kl_divergence(reference, Normal(mean, log_std.exp())).sum(), .03)
        self.assertTrue(accepted)
        self.assertLessEqual(measured, .03)
        control_adam.step()
        for actual, expected in zip(parameters, control, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
