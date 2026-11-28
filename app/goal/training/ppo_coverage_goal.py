"""Bounded actor-initialized PPO for single-state versus fixed mixed starts."""
import argparse
from pathlib import Path

from app.goal.coverage_goal import CoverageGoalSetup
from .ppo_goal import PPOSettings, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--source-checkpoint', type=Path, required=True)
    parser.add_argument('--source-state', type=Path, required=True)
    parser.add_argument('--arm', choices=('near', 'mixed'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=420.)
    parser.add_argument('--iterations', type=int, default=256)
    parser.add_argument('--guarded-actor', action='store_true', help='Use lr=3e-6 and a post-update actor KL limit of 0.03')
    args = parser.parse_args()
    train(args.output, PPOSettings(seed=args.seed, initial_std=.15, lr=3e-6 if args.guarded_actor else 3e-4),
          args.iterations, args.max_seconds, work_cost=0., actor_kl_limit=.03 if args.guarded_actor else None,
          local=CoverageGoalSetup(args.pool, args.source_checkpoint, args.source_state, args.arm))


if __name__ == '__main__':
    main()
