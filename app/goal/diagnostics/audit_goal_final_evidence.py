"""Replay registered historical evidence without collecting training data or saving policies."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from app.goal.braking_task import FiniteLocalGoalTask
from .diagnose_goal_d0 import measured_step
from app.goal.free_body import FreeBody, ROOT
from app.training.mlp_policy import MLPPolicy


def sha(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def replay(folder: Path, deadline: float) -> dict:
    initial = torch.load(folder/'initial.pt', map_location='cpu', weights_only=True)
    following = torch.load(folder/'rollout_2_policy.pt', map_location='cpu', weights_only=True)
    with np.load(folder/'rollout_1.npz') as source:
        data = {key: torch.from_numpy(source[key].copy()).cuda() for key in
                ('observation', 'action', 'old_logp', 'mean', 'log_std', 'advantage', 'category')}
    generator = torch.Generator(device='cuda:0')
    generator.set_state(initial['cuda_rng'][0])
    old_std = data['log_std'].exp().clamp(.05, 1.5)
    for mean, recorded in zip(data['mean'], data['action']):
        sampled = torch.normal(mean, old_std.expand_as(mean), generator=generator)
        assert torch.equal(sampled, recorded), 'Sampling RNG mismatch'
    obs, act = data['observation'].reshape(-1, 69), data['action'].reshape(-1, 18)
    old_mean, old_logp = data['mean'].reshape(-1, 18), data['old_logp'].flatten()
    advantage = data['advantage'].flatten()
    advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)
    categories = data['category'].flatten()
    batches = [mb for _ in range(2) for mb in
               torch.randperm(len(obs), generator=generator, device='cuda').split(256)]
    variants = []
    for lr, guarded in ((3e-4, False), (3e-5, True), (3e-6, True)):
        policy = MLPPolicy(69, 18, device='cuda')
        policy.load_state_dict(initial['policy'])
        log_std = torch.nn.Parameter(initial['log_std'].cuda().clone())
        parameters = [*policy.parameters(), log_std]
        optimizer = torch.optim.Adam(parameters, lr=lr, foreach=False)
        optimizer.load_state_dict(initial['optimizer'])
        for group in optimizer.param_groups:
            group['lr'] = lr

        @torch.no_grad()
        def divergence() -> dict:
            new_mean, _ = policy(obs)
            new_std = log_std.exp().clamp(.05, 1.5)
            per_state = (torch.log(new_std/old_std)
                         +(old_std.square()+(old_mean-new_mean).square())/(2*new_std.square())-.5).sum(-1)
            return {'all': float(per_state.mean()), **{
                str(category): float(per_state[categories == category].mean())
                for category in torch.unique(categories).tolist()}}

        steps = []
        for mb in batches:
            if time.monotonic() >= deadline:
                raise TimeoutError('Registered evidence budget exhausted')
            before = (copy.deepcopy(policy.state_dict()), log_std.detach().clone(),
                      copy.deepcopy(optimizer.state_dict())) if guarded else None
            mean, _ = policy(obs[mb])
            distribution = torch.distributions.Normal(mean, log_std.exp().clamp(.05, 1.5))
            logratio = distribution.log_prob(act[mb]).sum(-1)-old_logp[mb]
            ratio = logratio.exp()
            pre_kl = float(((ratio-1)-logratio).mean().detach())
            loss = -torch.minimum(ratio*advantage[mb], ratio.clamp(.8, 1.2)*advantage[mb]).mean()
            loss -= .001*distribution.entropy().sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5., foreach=False)
            optimizer.step()
            after = divergence()
            rejected = guarded and max(after.values()) > .03
            if rejected:
                policy.load_state_dict(before[0])
                with torch.no_grad():
                    log_std.copy_(before[1])
                optimizer.load_state_dict(before[2])
            steps.append(dict(pre_step_sample_kl=pre_kl, attempted_post_step_analytic_kl=after,
                              rejected=rejected))
            if rejected or (not guarded and pre_kl > .03):
                break
        row = dict(lr=lr, guarded=guarded, steps=steps, final_analytic_kl=divergence())
        if not guarded:
            row['next_checkpoint_max_error'] = max(
                float((value.detach().cpu()-following['policy'][name]).abs().max())
                for name, value in policy.state_dict().items())
            row['next_log_std_max_error'] = float((log_std.detach().cpu()-following['log_std']).abs().max())
            assert row['next_checkpoint_max_error'] < 1e-5
            assert row['next_log_std_max_error'] < 1e-5
        variants.append(row)
    return dict(run=folder.name, sources={name: sha(folder/name) for name in
                ('initial.pt', 'rollout_1.npz', 'rollout_2_policy.pt')}, variants=variants)


def physical_replay(output: Path, deadline: float) -> dict:
    screen = ROOT/'runs/local_goal_factorial_20261116/screen'
    trace_path = screen/'eval_iid_zero_1402_native/trace.npz'
    fork_path = ROOT/'runs/goal_braking_20261117/diagnostic/forks/fork_1402_145.npz'
    body = FreeBody()
    task = FiniteLocalGoalTask(body, screen/'reset.npz')
    with np.load(trace_path) as z:
        prefix = z['raw_action'][:145].copy()
    rows, observations, actions, positions, velocities = [], [], [], [], []
    fork_error = None
    for step in range(250):
        if time.monotonic() >= deadline:
            raise TimeoutError('Registered evidence budget exhausted')
        action = prefix[step] if step < 145 else np.zeros(18)
        observations.append(task.observation())
        actions.append(action)
        measurement = measured_step(body, action)
        result = task.evaluate(body.center, body.velocity, measurement['work_j'])
        positions.append(body.data.qpos.copy())
        velocities.append(body.data.qvel.copy())
        rows.append(dict(time=task.target_elapsed, distance=task.previous_distance,
                         speed=float(np.linalg.norm(body.velocity[:2])), dwell=task.dwell,
                         reward=result.reward, progress=result.progress, work_j=result.work_j,
                         penetration=measurement['max_penetration_m'],
                         joint_limit_error=measurement['max_limit_error_rad'],
                         reason=measurement['reason'] or result.reason))
        if step == 144:
            with np.load(fork_path) as z:
                fork_error = {key: float(np.max(np.abs(actual-z[key]))) for key, actual in
                              (('qpos', body.data.qpos), ('qvel', body.data.qvel),
                               ('elapsed', task.target_elapsed), ('dwell', task.dwell),
                               ('target', task.target), ('origin', task.origin))}
            assert max(fork_error.values()) < 1e-8, fork_error
        if measurement['reason'] or task.done:
            break
    np.savez_compressed(output/'continuous_trace.npz', observation=np.asarray(observations),
                        action=np.asarray(actions), qpos=np.asarray(positions), qvel=np.asarray(velocities),
                        **{key: np.asarray([row[key] for row in rows]) for key in rows[0]})
    return dict(sources={str(path.relative_to(ROOT)).replace('\\', '/'): sha(path)
                         for path in (screen/'reset.npz', trace_path, fork_path)},
                fork_error=fork_error, final=rows[-1], steps=len(rows),
                work_j=sum(row['work_j'] for row in rows),
                raw_return=sum(row['reward'] for row in rows),
                zero_cost_return=sum(row['progress'] for row in rows)+int(result.reached),
                max_penetration_m=max(row['penetration'] for row in rows),
                max_joint_limit_error_rad=max(row['joint_limit_error'] for row in rows),
                trace_sha256=sha(output/'continuous_trace.npz'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/final_route_audit_20261127')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = time.monotonic()
    deadline = started+600
    root = ROOT/'runs/approach_holding_20261117/learning'
    updates = [replay(root/f'{arm}_{seed}', deadline) for arm in ('near', 'mixed')
               for seed in (1401, 1402, 1403)]
    result = dict(schema='final_route_evidence_v1', updates=updates,
                  physical=physical_replay(args.output, deadline),
                  elapsed_seconds=time.monotonic()-started, script_sha256=sha(Path(__file__)))
    (args.output/'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
