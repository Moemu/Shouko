"""Check short damping at startup on the finite goal task."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from app.goal.training.calibrate_goal_braking_student import CalibratedStudent


from app.goal.training.fit_goal_braking_student import cuda_rollout
from app.goal.training.learn_goal_teacher import Condition, conditions, rollout
from app.goal.local_goal import load_local_policy
from app.goal.evidence import file_sha256, write_json


class SettlingStudent(CalibratedStudent):
    def __init__(self, approach, scale: torch.Tensor, threshold: float, gain: float, settle_seconds: float) -> None:
        super().__init__(approach, scale, threshold, gain)
        self.settle_seconds = settle_seconds

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.settle_seconds == 0.:
            return super().forward(observation)
        reference = observation.clone()
        time_remaining = observation[..., 68:69]
        offset = self.settle_seconds/5.
        reference[..., 68:69] = (time_remaining+offset).clamp_max(1.)
        action, features = super().forward(reference)
        damping = (observation[..., 12:30]*self.braking_scale).clamp(-8., 8.)
        return torch.where(time_remaining > 1.-offset+1e-6, damping, action), features


def count_success(rows: list[dict]) -> int:
    return sum(row['passed'] for row in rows)


def qualify(rows: list[dict], length: int) -> bool:
    return len(rows) == length and rows[0]['passed'] and all(row['safe'] for row in rows)


def run(screen: Path, calibration: Path, output: Path, max_seconds: float) -> dict:
    torch.set_num_threads(1)
    end = time.monotonic()+max_seconds
    source_path = screen/'iid_zero_1402/last.pt'
    state = screen/'reset.npz'
    parent = calibration/'student.pt'
    report = json.loads((calibration/'summary.json').read_text(encoding='utf-8'))
    if file_sha256(parent) != report['checkpoint_sha256']:
        raise ValueError('Calibration checkpoint SHA-256 mismatch')
    saved = torch.load(parent, weights_only=True, map_location='cpu')
    if saved['schema'] != 'calibrated_goal_braking_student_v1':
        raise ValueError('Expected a frozen calibrated student')
    source, context = load_local_policy(source_path, state)
    body = saved['state_dict']
    if context.rho != 0. or any(not torch.equal(tensor, body[f'approach.{name}'])
                                for name, tensor in source.state_dict().items()):
        raise ValueError('Source approach actor differs from the fixed student')
    scale = body['braking_scale']
    threshold = float(saved['threshold_m'])
    original_gain = float(saved['gain'])
    menu = [(delay, gain) for delay in (0., .04, .10, .20, .30) for gain in (.98, 1.)]
    development = [Condition(), *conditions(1708, 8)]
    holdout = [Condition(), *conditions(1709, 12)]
    output.mkdir(parents=True, exist_ok=False)
    prereg = output/'preregistration.json'
    write_json(prereg, dict(menu=menu, state_sha256=file_sha256(state), parent_sha256=file_sha256(parent),
                           source_sha256=file_sha256(source_path), script_sha256=file_sha256(Path(__file__)),
                           max_seconds=max_seconds, threshold_m=threshold, development=[vars(c) for c in development],
                           holdout=[vars(c) for c in holdout]))

    def evaluate(delay: float, gain: float, backend: str, deck: list[Condition], label: str = '') -> list[dict]:
        policy = SettlingStudent(source, scale.clone(), threshold, gain, delay).eval()
        policy.to('cpu' if backend == 'native' else 'cuda')
        rows = []
        for i, condition in enumerate(deck):
            if time.monotonic() >= end:
                break
            result, trace = (rollout(policy, state, condition, end) if backend == 'native'
                             else cuda_rollout(policy, state, condition, end))
            if label:
                path = output/f'{label}_{backend}_{i:02d}.npz'
                np.savez_compressed(path, **trace)
                result['trace_sha256'] = file_sha256(path)
            rows.append(result)
        policy.to('cpu')
        return rows

    candidates = []
    for delay, gain in menu:
        rows = evaluate(delay, gain, 'native', development)
        candidates.append(dict(delay_seconds=delay, gain=gain, native=rows))
        print(f'native delay={delay:.2f} gain={gain:.2f}: {count_success(rows)}/{len(rows)}', flush=True)
        write_json(output/'progress.json', dict(candidates=candidates))

    def preference(case: dict) -> tuple:
        return -case['delay_seconds'], -abs(case['gain']-original_gain)

    shortlist = sorted((x for x in candidates if qualify(x['native'], 9)),
                       key=lambda x: (count_success(x['native']), *preference(x)), reverse=True)[:3]
    for case in shortlist:
        case['cuda'] = evaluate(case['delay_seconds'], case['gain'], 'cuda', development)
        print(f'cuda delay={case["delay_seconds"]:.2f} gain={case["gain"]:.2f}: {count_success(case["cuda"])}/9', flush=True)
        write_json(output/'progress.json', dict(candidates=candidates))
    qualified = [x for x in shortlist if qualify(x['cuda'], 9)]
    result = dict(candidates=candidates, preregistration_sha256=file_sha256(prereg), branch='no_development_candidate')
    if qualified:
        select = max(qualified, key=lambda x: (min(count_success(x['native']), count_success(x['cuda'])),
                                              count_success(x['native'])+count_success(x['cuda']), *preference(x)))
        path = output/'student.pt'
        torch.save(dict(schema='finite_goal_start_settling_v1', parent_sha256=file_sha256(parent),
                        threshold_m=threshold, delay_seconds=select['delay_seconds'], gain=select['gain'],
                        state_dict=body), path)
        result.update(chosen=select, checkpoint_sha256=file_sha256(path), holdout={})
        for backend in ('native', 'cuda'):
            result['holdout'][backend] = {
                'student': evaluate(select['delay_seconds'], select['gain'], backend, holdout, 'student'),
                'calibrated': evaluate(0., original_gain, backend, holdout, 'calibrated'),
            }
            print(backend, {k: count_success(v) for k, v in result['holdout'][backend].items()}, flush=True)
        result['branch'] = ('both_backends_pass' if all(qualify(v['student'], 13) and count_success(v['student'][1:]) >= 10
                                                       for v in result['holdout'].values()) else 'local_scope_only')
    write_json(output/'summary.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'calibration', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=1200.)
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 1200:
        parser.error('Budget must be in (0, 1200] seconds')
    run(args.screen, args.calibration, args.output, args.max_seconds)


if __name__ == '__main__':
    main()
