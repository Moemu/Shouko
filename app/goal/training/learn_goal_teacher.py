"""Collect finite-task demonstrations and fit an independently acting MLP."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from app.goal.braking_task import FiniteLocalGoalTask
from app.goal.diagnostics.diagnose_goal_d0 import measured_step
from app.goal.free_body import FreeBody
from app.goal.goal_checkpoint import goal_contract
from app.goal.local_goal import load_local_policy
from app.training.mlp_policy import MLPPolicy
from app.goal.evidence import file_sha256, write_json


@dataclass(frozen=True)
class Condition:
    goal_y: float = 0.
    velocity_x: float = 0.
    velocity_y: float = 0.


def conditions(seed: int, count: int) -> list[Condition]:
    offsets = np.random.default_rng(seed).uniform(-1, 1, (count, 3))*[.02, .01, .01]
    return [Condition(*map(float, row)) for row in offsets]


@torch.inference_mode()
def rollout(actor: MLPPolicy, state: Path, condition: Condition, deadline: float,
            teacher: str = '') -> tuple[dict, dict[str, np.ndarray]]:
    body = FreeBody()
    task = FiniteLocalGoalTask(body, state)
    root = body.model.jnt_dofadr[np.flatnonzero(body.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]]
    body.data.qvel[root:root+2] += [condition.velocity_x, condition.velocity_y]
    body.refresh()
    task.target[1] += condition.goal_y
    task.previous_distance = float(np.linalg.norm(task.target-body.center[:2]))
    distance = [task.previous_distance]
    speed = [float(np.linalg.norm(body.velocity[:2]))]
    obs, action, executed, phase, work, dwell = [], [], [], [], [], []
    qpos, qvel = [body.data.qpos.copy()], [body.data.qvel.copy()]
    switch = None
    penetration = limit_error = 0.
    reason = 'timeout'
    for step in range(250):
        if time.monotonic() >= deadline:
            reason = 'budget'
            break
        observation = task.observation()
        if teacher and switch is None and distance[-1] <= (.344 if teacher == 'damping' else .31):
            switch = step
        if switch is None:
            raw = actor(torch.from_numpy(observation)[None])[0][0].numpy()
        elif teacher == 'damping':
            raw = (body.data.qpos[body.qadr]-body.home)/body.action_scale
        else:
            raw = np.zeros(18, dtype=np.float32)
        if not np.isfinite(raw).all():
            reason = 'nonfinite_action'
            break
        sample = measured_step(body, raw)
        penetration = max(penetration, sample['max_penetration_m'])
        limit_error = max(limit_error, sample['max_limit_error_rad'])
        obs.append(observation)
        action.append(raw.copy())
        executed.append(body.action.copy())
        phase.append(switch is not None)
        work.append(sample['work_j'])
        qpos.append(body.data.qpos.copy()); qvel.append(body.data.qvel.copy())
        distance.append(float(np.linalg.norm(task.target-body.center[:2])))
        speed.append(float(np.linalg.norm(body.velocity[:2])))
        if sample['reason']:
            dwell.append(task.dwell)
            reason = sample['reason']
            break
        result = task.evaluate(body.center, body.velocity, sample['work_j'])
        dwell.append(task.dwell)
        if task.done:
            reason = result.reason
            break
    finite = np.isfinite(distance).all() and np.isfinite(speed).all()
    report = dict(condition=asdict(condition), teacher=teacher or None, passed=reason == 'complete',
                  safe=reason in ('complete', 'timeout'), reason=reason, steps=len(obs), switch_step=switch,
                  minimum_distance_m=min(distance) if finite else None, end_seconds=task.target_elapsed,
                  max_dwell_seconds=max(dwell, default=0.), work_j=float(sum(work)) if np.isfinite(work).all() else None,
                  max_penetration_m=penetration, max_limit_error_rad=limit_error)
    arrays = dict(observation=obs, raw_action=action, executed_action=executed, braking=phase,
                  distance_m=distance, speed_m_s=speed, qpos=qpos, qvel=qvel, work_j=work, dwell_seconds=dwell)
    return report, {k: np.asarray(v) for k, v in arrays.items()}


def score(rows: list[dict]) -> tuple:
    original = rows[0]
    return (original['passed'], sum(row['passed'] for row in rows), original['safe'],
            original['max_dwell_seconds'], -(original['minimum_distance_m'] or 2.))


def run(screen: Path, output: Path, max_seconds: float) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(1702)
    rng = np.random.default_rng(1702)
    deadline = time.monotonic()+max_seconds
    state = screen/'reset.npz'
    checkpoint = screen/'iid_zero_1402/last.pt'
    source, context = load_local_policy(checkpoint, state)
    if context.rho != 0.:
        raise ValueError('The source actor must use rho=0')
    output.mkdir(parents=True, exist_ok=False)
    dev = [Condition(), *conditions(1701, 32)]
    holdout = conditions(1703, 12)
    provenance = dict(source_sha256=file_sha256(checkpoint), reset_sha256=file_sha256(state),
                      runner_sha256=file_sha256(Path(__file__)), max_seconds=max_seconds,
                      development=[asdict(c) for c in dev], holdout=[asdict(c) for c in holdout])
    write_json(output/'preregistration.json', provenance)
    collected, candidates = {}, {}
    for teacher in ('damping', 'zero'):
        directory = output/teacher
        directory.mkdir()
        rows, traces = [], []
        for i, condition in enumerate(dev):
            row, trace = rollout(source, state, condition, deadline, teacher)
            path = directory/f'trajectory_{i:02d}.npz'
            np.savez_compressed(path, **trace)
            row.update(index=i, trace_sha256=file_sha256(path))
            rows.append(row)
            if row['passed']:
                traces.append(trace)
            write_json(directory/'progress.json', dict(rows=rows))
            if row['reason'] == 'budget':
                break
        collected[teacher], candidates[teacher] = rows, traces
        print(f'{teacher}: original={rows[0]["passed"]}, completed={len(traces)}/{len(rows)}', flush=True)
    teacher = max(collected, key=lambda kind: (collected[kind][0]['passed'], len(candidates[kind]), kind == 'damping'))
    report = dict(provenance=provenance, teacher_rows=collected, teacher_choice=teacher,
                  updates=0, evaluations=[], branch='teacher_unavailable')
    if not collected[teacher][0]['passed'] or time.monotonic() >= deadline:
        write_json(output/'summary.json', report)
        return report

    traces = candidates[teacher]
    obs = torch.from_numpy(np.concatenate([x['observation'] for x in traces]))
    actions = torch.from_numpy(np.concatenate([x['executed_action'] for x in traces]).astype(np.float32))
    braking = np.concatenate([x['braking'] for x in traces])
    phase = (np.flatnonzero(~braking), np.flatnonzero(braking))
    if not all(len(x) for x in phase):
        raise ValueError('Expected successful complete trajectories with both action phases')
    student = MLPPolicy(69, 18, device='cpu')
    student.load_state_dict(source.state_dict())
    checks = [dev[i] for i in (0, 1, 2, 3, 4)]
    best = None
    candidate = output/'student.pt'
    body_contract = asdict(goal_contract(FreeBody()))
    for stage, rate in (('readout', .001), ('full', .0001)):
        if stage == 'full' and candidate.exists():
            student.load_state_dict(torch.load(candidate, weights_only=True)['policy'])
        for parameter in student.parameters():
            parameter.requires_grad_(stage == 'full')
        student.readout.requires_grad_(True)
        opt = torch.optim.Adam((p for p in student.parameters() if p.requires_grad), lr=rate)
        for step in range(1, 3001):
            if time.monotonic() >= deadline:
                break
            ids = np.concatenate([rng.choice(p, 64) for p in phase])
            prediction, _ = student(obs[ids])
            loss = (prediction-actions[ids]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite supervised objective')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            report['updates'] += 1
            if step % 250:
                continue
            rows = [rollout(student, state, condition, deadline)[0] for condition in checks]
            report['evaluations'].append(dict(stage=stage, step=step, loss=float(loss.detach()), rows=rows))
            current = score(rows)
            if best is None or current > best:
                best = current
                report['selected'] = dict(stage=stage, step=step, rows=rows)
                torch.save(dict(schema='finite_goal_teacher_student_v1', contract=body_contract,
                                provenance=dict(source_sha256=provenance['source_sha256'], reset_sha256=provenance['reset_sha256'],
                                                teacher=teacher, stage=stage, step=step), policy=student.state_dict()), candidate)
            write_json(output/'progress.json', report)
            print(f'{stage}/{step}: passed={sum(row["passed"] for row in rows)}/{len(rows)}, original={rows[0]["passed"]}', flush=True)
    report['branch'] = 'student_not_qualified'
    if candidate.exists() and time.monotonic() < deadline:
        report['student_sha256'] = file_sha256(candidate)
        student.load_state_dict(torch.load(candidate, weights_only=True)['policy'])
        rows = []
        for i, condition in enumerate([Condition(), *holdout]):
            row, trace = rollout(student, state, condition, deadline)
            file = output/f'frozen_{i:02d}.npz'
            np.savez_compressed(file, **trace)
            rows.append(dict(**row, trace_sha256=file_sha256(file)))
        report['frozen'] = rows
        if rows[0]['passed'] and sum(r['passed'] for r in rows[1:]) >= 10 and all(r['safe'] for r in rows):
            report['branch'] = 'native_local_pass'
    write_json(output/'summary.json', report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=7200.)
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 7200:
        parser.error('Budget must be in (0, 7200] seconds')
    report = run(args.screen, args.output, args.max_seconds)
    print(report['branch'], flush=True)


if __name__ == '__main__':
    main()
