"""Fit a braking head and a distance classifier while preserving a source approach actor."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
from torch import nn
from app.goal.braking_task import FiniteLocalGoalEnv


from .learn_goal_teacher import Condition, conditions, rollout
from app.goal.local_goal import LocalGoalSetup, load_local_policy
from app.training.mlp_policy import MLPPolicy
from app.goal.evidence import file_sha256, write_json


class BrakingStudent(nn.Module):
    def __init__(self, approach: MLPPolicy, scale: torch.Tensor, threshold: float) -> None:
        super().__init__()
        self.approach = approach
        self.register_buffer('braking_scale', scale)
        self.threshold = threshold

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action, features = self.approach(observation)
        distance = torch.linalg.vector_norm(observation[..., :3], dim=-1, keepdim=True)
        braking = (observation[..., 12:30]*self.braking_scale).clamp(-8., 8.)
        return torch.where(distance <= self.threshold, braking, action), features


def supervised_fit(data: Path, report: dict) -> tuple[float, torch.Tensor, list[str]]:
    before, after, observations, commands, digests = [], [], [], [], []
    teacher = report['teacher_choice']
    if teacher != 'damping':
        raise ValueError('The proportional head requires damping demonstrations')
    for row in report['teacher_rows'][teacher]:
        if not row['passed']:
            continue
        path = data/teacher/f"trajectory_{row['index']:02d}.npz"
        digest = file_sha256(path)
        if digest != row['trace_sha256']:
            raise ValueError(f'Teacher trace hash mismatch: {path.name}')
        with np.load(path) as trace:
            braking = trace['braking']
            obs = trace['observation']
            distance = np.linalg.norm(obs[:, :3].astype(float), axis=1)
            before.extend(distance[~braking]); after.extend(distance[braking])
            observations.append(obs[braking, 12:30].astype(float))
            commands.append(trace['executed_action'][braking])
        digests.append(digest)
    left, right = max(after), min(before)
    if not left < right:
        raise ValueError('Successful demonstrations do not separate by current distance')
    x, y = np.concatenate(observations), np.concatenate(commands)
    unbounded = np.abs(y) < 8
    denom = (x*x*unbounded).sum(0)
    if np.any(denom <= 1e-12):
        raise ValueError('Insufficient unsaturated examples for a joint')
    scale = (x*y*unbounded).sum(0)/denom
    return float((left+right)/2), torch.from_numpy(scale.astype(np.float32)), digests


@torch.inference_mode()
def cuda_rollout(policy: nn.Module, state: Path, condition: Condition, deadline: float) -> tuple[dict, dict]:
    env = FiniteLocalGoalEnv(1, 1704, LocalGoalSetup(state, 0.))
    root = env.body.model.jnt_dofadr[np.flatnonzero(env.body.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]]
    env.qvel[0, root:root+2] += torch.tensor([condition.velocity_x, condition.velocity_y], device='cuda')
    env.refresh()
    env.target[0, 1] += condition.goal_y
    env.previous_distance[:] = torch.linalg.vector_norm(env.target-env.center[:, :2], dim=-1)
    observation = env.observation()
    distance = [float(env.previous_distance[0])]
    speed = [float(env.velocity[0, :2].norm())]
    qpos, qvel = [env.qpos[0].cpu().numpy().copy()], [env.qvel[0].cpu().numpy().copy()]
    observations, actions, executed, work, dwell = [], [], [], [], []
    peak_penetration = peak_limit = 0.
    reason = 'timeout'
    ranges = torch.as_tensor(env.body.ranges, device='cuda', dtype=env.qpos.dtype)
    for _ in range(250):
        if time.monotonic() >= deadline:
            reason = 'budget'
            break
        raw = policy(observation)[0]
        observations.append(observation[0].cpu().numpy().copy())
        actions.append(raw[0].cpu().numpy().copy())
        try:
            observation, result = env.step(raw)
        except (RuntimeError, ValueError) as error:
            reason = str(error)
            break
        executed.append(env.actions[0].cpu().numpy().copy())
        qpos.append(env.qpos[0].cpu().numpy().copy()); qvel.append(env.qvel[0].cpu().numpy().copy())
        distance.append(float(env.previous_distance[0])); speed.append(float(env.velocity[0, :2].norm()))
        work.append(float(result.work_j[0])); dwell.append(float(env.dwell_steps[0])*.02)
        angles = env.qpos[0, env.qadr]
        peak_penetration = max(peak_penetration, float(env.peak_penetration[0]))
        peak_limit = max(peak_limit, float(torch.maximum(ranges[:, 0]-angles, angles-ranges[:, 1]).max()))
        if peak_penetration > .030 or peak_limit > .15:
            reason = 'physical_guard'
            break
        if env.done[0]:
            reason = ('complete' if result.reached[0] else 'timeout' if result.timeout[0]
                      else 'arena' if result.arena[0] else 'numerical')
            break
    report = dict(reason=reason, safe=reason in ('complete', 'timeout'), passed=reason == 'complete',
                  steps=len(executed), end_seconds=len(executed)*.02, max_penetration_m=peak_penetration,
                  max_limit_error_rad=peak_limit, work_j=sum(work) if np.isfinite(work).all() else None,
                  minimum_distance_m=min(distance) if np.isfinite(distance).all() else None,
                  max_dwell_seconds=max(dwell, default=0.))
    arrays = dict(observation=observations, raw_action=actions, executed_action=executed, qpos=qpos, qvel=qvel,
                  distance_m=distance, speed_m_s=speed, work_j=work, dwell_seconds=dwell)
    return report, {k: np.asarray(v) for k, v in arrays.items()}


def run(screen: Path, data: Path, output: Path, max_seconds: float) -> dict:
    torch.set_num_threads(1)
    deadline = time.monotonic()+max_seconds
    source_path, state = screen/'iid_zero_1402/last.pt', screen/'reset.npz'
    source, context = load_local_policy(source_path, state)
    report_path = data/'summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if (context.rho != 0. or file_sha256(source_path) != report['provenance']['source_sha256']
            or file_sha256(state) != report['provenance']['reset_sha256']):
        raise ValueError('Training source and demonstration provenance differ')
    output.mkdir(parents=True, exist_ok=False)
    test = [Condition(), *conditions(1704, 12)]
    prereg = dict(source_sha256=file_sha256(source_path), reset_sha256=file_sha256(state),
                  demonstration_summary_sha256=file_sha256(report_path), script_sha256=file_sha256(Path(__file__)),
                  conditions=[vars(c) for c in test], max_seconds=max_seconds)
    write_json(output/'preregistration.json', prereg)
    threshold, scale, digests = supervised_fit(data, report)
    student = BrakingStudent(source, scale, threshold).eval()
    checkpoint = output/'student.pt'
    torch.save(dict(schema='finite_goal_braking_student_v1', binding=prereg, threshold_m=threshold,
                    demonstrations_sha256=digests, state_dict=student.state_dict()), checkpoint)
    rows = {}
    for backend in ('native', 'cuda'):
        rows[backend] = {}
        for name, policy in (('student', student), ('source', source)):
            policy.to('cuda' if backend == 'cuda' else 'cpu')
            found = []
            for i, case in enumerate(test):
                result, trace = (rollout(policy, state, case, deadline) if backend == 'native'
                                 else cuda_rollout(policy, state, case, deadline))
                file = output/f'{backend}_{name}_{i:02d}.npz'
                np.savez_compressed(file, **trace)
                found.append(dict(**result, trace_sha256=file_sha256(file)))
                if result['reason'] == 'budget':
                    break
            rows[backend][name] = found
            write_json(output/'progress.json', rows)
            print(f'{backend}/{name}: original={found[0]["passed"]}, holdout={sum(r["passed"] for r in found[1:])}/12', flush=True)
    passed = all(len(values['student']) == 13 and values['student'][0]['passed']
                 and sum(row['passed'] for row in values['student'][1:]) >= 10
                 and all(row['safe'] for row in values['student']) for values in rows.values())
    result = dict(branch='both_backends_pass' if passed else 'local_scope_only', results=rows,
                  threshold_m=threshold, braking_scales=scale.tolist(), successful_teacher_trajectories=len(digests),
                  checkpoint_sha256=file_sha256(checkpoint), preregistration_sha256=file_sha256(output/'preregistration.json'))
    write_json(output/'summary.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=1200.)
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 1200:
        parser.error('Budget must be in (0, 1200] seconds')
    run(args.screen, args.data, args.output, args.max_seconds)


if __name__ == '__main__':
    main()
