"""Fit a frozen full-connectome readout to successful finite-goal demonstrations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from app.goal.diagnostics.check_goal_start_settling import SettlingStudent, count_success, qualify


from .fit_goal_braking_student import cuda_rollout
from app.goal.free_body import FreeBody
from app.connectome.full_brain import ConnectomePolicy
from app.goal.goal_checkpoint import goal_contract
from .learn_goal_teacher import Condition, conditions, rollout
from app.goal.local_goal import load_local_policy
from app.goal.evidence import file_sha256, write_json


@torch.inference_mode()
def run(screen: Path, settling: Path, output: Path, max_seconds: float) -> dict:
    torch.set_num_threads(1)
    started = time.monotonic()
    deadline = started+max_seconds
    actor_path, state = screen/'iid_zero_1402/last.pt', screen/'reset.npz'
    checkpoint = settling/'student.pt'
    audit_path = settling/'verification.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    binding = json.loads((settling/'preregistration.json').read_text(encoding='utf-8'))
    if (not audit['qualified'] or audit['checkpoint_sha256'] != file_sha256(checkpoint)
            or audit['summary_sha256'] != file_sha256(settling/'summary.json')
            or binding['state_sha256'] != file_sha256(state) or binding['source_sha256'] != file_sha256(actor_path)):
        raise ValueError('Teacher does not match the verified finite-goal result')
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    source, context = load_local_policy(actor_path, state)
    if saved['schema'] != 'finite_goal_start_settling_v1' or context.rho != 0.:
        raise ValueError('Unexpected teacher policy protocol')
    teacher = SettlingStudent(source, saved['state_dict']['braking_scale'], saved['threshold_m'],
                              saved['gain'], saved['delay_seconds']).eval()
    teacher.load_state_dict(saved['state_dict'])
    development = [Condition(), *conditions(1708, 8)]
    holdout = [Condition(), *conditions(1711, 12)]
    output.mkdir(parents=True, exist_ok=False)
    prereg = output/'preregistration.json'
    write_json(prereg, dict(teacher_sha256=file_sha256(checkpoint), teacher_verification_sha256=file_sha256(audit_path),
                           source_sha256=file_sha256(actor_path), state_sha256=file_sha256(state),
                           script_sha256=file_sha256(Path(__file__)), max_seconds=max_seconds,
                           ridge=[.001, .01, .1], batch=32, seed=1710, neural_steps=4,
                           development=[vars(x) for x in development], holdout=[vars(x) for x in holdout]))
    demos, inputs, targets = {}, [], []
    for backend in ('native', 'cuda'):
        demos[backend] = []
        teacher.to('cpu' if backend == 'native' else 'cuda')
        for i, case in enumerate(development):
            row, trace = (rollout(teacher, state, case, deadline) if backend == 'native'
                          else cuda_rollout(teacher, state, case, deadline))
            path = output/f'demo_{backend}_{i:02d}.npz'
            np.savez_compressed(path, **trace)
            demos[backend].append(dict(**row, trace_sha256=file_sha256(path)))
            if row['passed']:
                inputs.append(trace['observation'])
                targets.append(trace['executed_action'])
        print(f'{backend}: {count_success(demos[backend])} complete demonstrations', flush=True)
    if not inputs or time.monotonic() >= deadline:
        result = dict(branch='demonstrations_unavailable', demos=demos, preregistration_sha256=file_sha256(prereg))
        write_json(output/'summary.json', result)
        return result
    teacher.to('cpu')
    x = torch.from_numpy(np.concatenate(inputs)).float()
    y = torch.from_numpy(np.concatenate(targets)).double()
    torch.manual_seed(1710)
    model = ConnectomePolicy(69, 18, neural_steps=4, device='cuda').eval()
    model.set_observation_stats(x.cuda())
    batches = []
    for values in x.split(32):
        if time.monotonic() >= deadline:
            raise TimeoutError('Feature extraction exceeded the experiment budget')
        _, activity = model(values.cuda())
        batches.append(model.normalizer(activity[model.outputs].T).cpu().double())
    features = torch.cat(batches)
    if not bool(torch.isfinite(features).all()):
        raise FloatingPointError('Frozen full-graph features are nonfinite')
    mean, scale = features.mean(0), features.std(0).clamp_min(1e-4)
    design = torch.cat(((features-mean)/scale, torch.ones(len(x), 1, dtype=torch.float64)), dim=1)
    covariance = design.T@design/len(x)
    target_product = design.T@y/len(x)
    regularizer = torch.eye(design.shape[1], dtype=torch.float64)
    regularizer[-1, -1] = 0.
    candidates, best = [], None
    slim_names = ('encoder.weight', 'normalizer.weight', 'normalizer.bias', 'obs_mean', 'obs_std',
                  'readout.weight', 'readout.bias')
    selected = output/'readout.pt'
    for ridge in (.001, .01, .1):
        coef = torch.linalg.solve(covariance+ridge*regularizer, target_product)
        slope = coef[:-1]/scale[:, None]
        model.readout.weight.copy_(slope.T)
        model.readout.bias.copy_(coef[-1]-mean@slope)
        checks = [cuda_rollout(model, state, case, deadline)[0] for case in development]
        candidate = dict(ridge=ridge, development=checks, training_mse=float((design@coef-y).square().mean()))
        candidates.append(candidate)
        safe = sum(v['safe'] for v in checks)
        score = (checks[0]['passed'], count_success(checks), safe, ridge)
        if best is None or score > best:
            best = score
            selection = candidate
            torch.save(dict(schema='finite_goal_graph_readout_v1', graph_sha256=model.meta['graph_sha256'],
                            contract=vars(goal_contract(FreeBody(), model.meta['graph_sha256'])),
                            teacher_sha256=file_sha256(checkpoint), state_sha256=file_sha256(state),
                            seed=1710, neural_steps=4, ridge=ridge,
                            weights={k: model.state_dict()[k].cpu() for k in slim_names}), selected)
        write_json(output/'progress.json', dict(demos=demos, candidates=candidates))
        print(f'ridge={ridge:g}: {count_success(checks)}/{len(development)}, safe={safe}', flush=True)
    frozen = torch.load(selected, weights_only=True, map_location='cpu')
    for name, tensor in frozen['weights'].items():
        model.state_dict()[name].copy_(tensor)
    checks = []
    for i, case in enumerate(holdout):
        if time.monotonic() >= deadline:
            break
        row, trace = cuda_rollout(model, state, case, deadline)
        path = output/f'frozen_{i:02d}.npz'
        np.savez_compressed(path, **trace)
        checks.append(dict(**row, trace_sha256=file_sha256(path)))
    result = dict(branch='cuda_qualified' if qualify(checks, 13) and count_success(checks[1:]) >= 10 else 'readout_below_goal_gate',
                  demos=demos, training_frames=len(x), candidates=candidates, selected=selection['ridge'], holdout=checks,
                  graph_sha256=model.meta['graph_sha256'], readout_sha256=file_sha256(selected),
                  preregistration_sha256=file_sha256(prereg), elapsed_seconds=time.monotonic()-started)
    write_json(output/'summary.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'settling', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=1200.)
    args = parser.parse_args()
    if not 0 < args.max_seconds <= 1200:
        parser.error('Budget must be in (0, 1200] seconds')
    report = run(args.screen, args.settling, args.output, args.max_seconds)
    print(report['branch'], flush=True)


if __name__ == '__main__':
    main()
