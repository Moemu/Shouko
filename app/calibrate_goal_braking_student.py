"""Select a braking student on a frozen development set, then evaluate one candidate."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .diagnose_goal_d0 import write_json
from .evaluate_goal import file_sha256
from .fit_goal_braking_student import BrakingStudent, cuda_rollout, supervised_fit
from .learn_goal_teacher import Condition, conditions, rollout
from .local_goal import load_local_policy
from .mlp_policy import MLPPolicy


class CalibratedStudent(BrakingStudent):
    def __init__(self, approach: MLPPolicy, scale: torch.Tensor, threshold: float, gain: float) -> None:
        super().__init__(approach, scale, threshold)
        self.gain = gain

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action, features = super().forward(observation)
        approach = torch.linalg.vector_norm(observation[..., :3], dim=-1, keepdim=True) > self.threshold
        return torch.where(approach, action*self.gain, action), features


def run(screen: Path, fit: Path, output: Path, max_seconds: float) -> dict:
    torch.set_num_threads(1)
    deadline = time.monotonic()+max_seconds
    report = json.loads((fit/'summary.json').read_text(encoding='utf-8'))
    checkpoint = fit/'student.pt'
    if file_sha256(checkpoint) != report['checkpoint_sha256']:
        raise ValueError('Source braking student mismatch')
    state = screen/'reset.npz'
    source_file = screen/'iid_zero_1402/last.pt'
    source, context = load_local_policy(source_file, state)
    binding_path = fit/'preregistration.json'
    if file_sha256(binding_path) != report['preregistration_sha256']:
        raise ValueError('Source braking student binding mismatch')
    binding = json.loads(binding_path.read_text(encoding='utf-8'))
    if (context.rho != 0. or file_sha256(state) != binding['reset_sha256']
            or file_sha256(source_file) != binding['source_sha256']):
        raise ValueError('Source actor or reset mismatch')
    summary = fit.parent/'summary.json'
    if file_sha256(summary) != binding['demonstration_summary_sha256']:
        raise ValueError('Source demonstrations changed')
    base, scale, _ = supervised_fit(fit.parent, json.loads(summary.read_text(encoding='utf-8')))
    base = float(base)
    if base != report['threshold_m'] or scale.tolist() != report['braking_scales']:
        raise ValueError('Recomputed braking head differs from the frozen candidate')
    candidates = [(g, t) for g in (.98, 1., 1.02) for t in (.32, .335, base, .36, .38)]
    dev = [Condition(), *conditions(1706, 8)]
    test = [Condition(), *conditions(1705, 12)]
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(candidates=candidates, development=[vars(x) for x in dev], holdout=[vars(x) for x in test],
                    source_sha256=report['checkpoint_sha256'], script_sha256=file_sha256(Path(__file__)), max_seconds=max_seconds)
    write_json(output/'preregistration.json', manifest)

    def evaluate(candidate: dict, backend: str, deck: list[Condition], save: bool = False) -> list[dict]:
        device = 'cpu' if backend == 'native' else 'cuda'
        policy = CalibratedStudent(source, scale.clone(), candidate['threshold_m'], candidate['gain']).to(device).eval()
        results = []
        for i, condition in enumerate(deck):
            if time.monotonic() >= deadline:
                break
            row, trace = (rollout(policy, state, condition, deadline) if backend == 'native'
                          else cuda_rollout(policy, state, condition, deadline))
            if save:
                path = output/f'{backend}_{i:02d}.npz'
                np.savez_compressed(path, **trace)
                row['trace_sha256'] = file_sha256(path)
            results.append(row)
        policy.to('cpu')
        return results

    def count(rows: list[dict]) -> int:
        return sum(row['passed'] for row in rows)

    def complete(rows: list[dict], size: int) -> bool:
        return len(rows) == size and all(r['safe'] for r in rows) and rows[0]['passed']

    def tie(candidate: dict) -> tuple[float, float]:
        return -abs(candidate['gain']-1.), -abs(candidate['threshold_m']-base)

    measured = []
    for gain, threshold in candidates:
        candidate = dict(gain=gain, threshold_m=threshold)
        candidate['native'] = evaluate(candidate, 'native', dev)
        measured.append(candidate)
        write_json(output/'progress.json', dict(measured=measured))
        print(f'native gain={gain:.2f} threshold={threshold:.5f}, {count(candidate["native"])}/{len(dev)}', flush=True)
    eligible = sorted((x for x in measured if complete(x['native'], len(dev))),
                      key=lambda x: (count(x['native']), *tie(x)), reverse=True)[:3]
    for candidate in eligible:
        candidate['cuda'] = evaluate(candidate, 'cuda', dev)
        write_json(output/'progress.json', dict(measured=measured))
        print(f'cuda gain={candidate["gain"]:.2f} threshold={candidate["threshold_m"]:.5f}, {count(candidate["cuda"])}/{len(dev)}', flush=True)
    remaining = [x for x in eligible if complete(x['cuda'], len(dev))]
    result = dict(branch='no_development_candidate', measured=measured,
                  preregistration_sha256=file_sha256(output/'preregistration.json'))
    if remaining:
        chosen = max(remaining, key=lambda x: (min(count(x['native']), count(x['cuda'])),
                                               count(x['native'])+count(x['cuda']), *tie(x)))
        weight = output/'student.pt'
        student = CalibratedStudent(source, scale, chosen['threshold_m'], chosen['gain'])
        torch.save(dict(schema='calibrated_goal_braking_student_v1', parent=report['checkpoint_sha256'],
                        gain=chosen['gain'], threshold_m=chosen['threshold_m'], state_dict=student.state_dict()), weight)
        torch.load(weight, weights_only=True, map_location='cpu')
        result.update(selected=chosen, checkpoint_sha256=file_sha256(weight), frozen={})
        for backend in ('native', 'cuda'):
            rows = evaluate(chosen, backend, test, save=True)
            result['frozen'][backend] = rows
            print(f'{backend} frozen {count(rows)}/{len(test)}, original={bool(rows and rows[0]["passed"])}', flush=True)
        result['branch'] = 'both_backends_pass' if all(complete(rows, 13) and count(rows[1:]) >= 10
                                                     for rows in result['frozen'].values()) else 'local_scope_only'
    write_json(output/'summary.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=1200.)
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 1200:
        parser.error('Budget must be in (0, 1200] seconds')
    run(args.screen, args.fit, args.output, args.max_seconds)


if __name__ == '__main__':
    main()
