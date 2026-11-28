"""Fit the goal policy's sensory encoder and readout on fixed teacher data."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .diagnose_goal_d0 import write_json
from .evaluate_goal import file_sha256
from .fit_goal_braking_student import cuda_rollout
from .full_brain import ConnectomePolicy
from .learn_goal_teacher import Condition, conditions


def evaluate(model, state, deck, output, label, deadline):
    rows = []
    model.eval()
    for index, condition in enumerate(deck):
        row, trajectory = cuda_rollout(model, state, condition, deadline)
        path = output / f'{label}_{index:02d}.npz'
        np.savez_compressed(path, **trajectory)
        rows.append(dict(row, trace_sha256=file_sha256(path)))
    return rows


def run(inputs: Path, state: Path, output: Path) -> None:
    started = time.monotonic()
    deadline = started + 600
    torch.set_num_threads(1)
    torch.manual_seed(1712)
    manifest = json.loads((inputs / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        if file_sha256(inputs / name) != expected:
            raise ValueError(f'Input mismatch: {name}')
    source = inputs / 'readout.pt'
    saved = torch.load(source, map_location='cpu', weights_only=True)
    model = ConnectomePolicy(69, 18, neural_steps=4, device='cuda')
    state_hash = file_sha256(state)
    if (saved['schema'], saved['graph_sha256'], saved['state_sha256'], saved['neural_steps']) != (
        'finite_goal_graph_readout_v1', model.meta['graph_sha256'], state_hash, model.neural_steps,
    ):
        raise ValueError('Readout checkpoint differs from the fixed task')
    with np.load(inputs / 'teacher.npz', allow_pickle=False) as archive:
        observations = torch.as_tensor(archive['observation'], dtype=torch.float32, device='cuda')
        actions = torch.as_tensor(archive['executed_action'], dtype=torch.float32, device='cuda')
    if (observations.shape, actions.shape) != ((3381, 69), (3381, 18)):
        raise ValueError('Teacher sample count or interface mismatch')
    if not (torch.isfinite(observations).all().item() and torch.isfinite(actions).all().item()):
        raise ValueError('Teacher dataset contains nonfinite values')
    model.load_state_dict(saved['weights'], strict=False)
    model.requires_grad_(False)
    model.encoder.requires_grad_(True)
    model.readout.requires_grad_(True)
    optimizer = torch.optim.Adam([
        {'params': model.encoder.parameters(), 'lr': 1e-4},
        {'params': model.readout.parameters(), 'lr': 3e-4},
    ])
    deck = [Condition(), *conditions(1713, 12)]
    output.mkdir(parents=True, exist_ok=False)
    preregistration = output / 'preregistration.json'
    write_json(preregistration, dict(graph_sha256=saved['graph_sha256'], state_sha256=state_hash,
                                    input_manifest_sha256=file_sha256(inputs / 'manifest.json'),
                                    script_sha256=file_sha256(Path(__file__)), seed=1712, deck_seed=1713,
                                    deck=[vars(case) for case in deck], updates=180, batch=32,
                                    encoder_lr=1e-4, readout_lr=3e-4, wall_limit_seconds=600))

    generator = torch.Generator(device='cuda').manual_seed(1712)
    model.train()
    training = []
    parameters = list(model.encoder.parameters()) + list(model.readout.parameters())
    print(f'train: {len(observations)} teacher frames, 180 updates', flush=True)
    for step in range(1, 181):
        if time.monotonic() - started >= 240:
            raise TimeoutError('Fixed training budget expired before 180 updates')
        indices = torch.randint(len(observations), (32,), generator=generator, device='cuda')
        optimizer.zero_grad(set_to_none=True)
        prediction, _ = model(observations[indices])
        loss = (prediction - actions[indices]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            row = dict(update=step, loss=loss.item(), elapsed_seconds=time.monotonic() - started)
            training.append(row)
            write_json(output / 'progress.json', training)
            print(json.dumps(row), flush=True)

    checkpoint = output / 'candidate.pt'
    weights = {name: model.state_dict()[name].cpu() for name in saved['weights']}
    torch.save(dict(saved, schema='finite_goal_graph_encoder_v1', source_sha256=file_sha256(source),
                    weights=weights, updates=180), checkpoint)
    print('evaluate: trained encoder and frozen readout control', flush=True)
    trained = evaluate(model, state, deck, output, 'trained', deadline)
    model.load_state_dict(saved['weights'], strict=False)
    control = evaluate(model, state, deck, output, 'control', deadline)
    passed = lambda rows: sum(row['passed'] for row in rows[1:])
    qualified = trained[0]['passed'] and passed(trained) >= 10 and all(row['safe'] for row in trained + control)
    write_json(output / 'summary.json', dict(
        branch='cuda_qualified' if qualified else 'below_goal_gate',
        preregistration_sha256=file_sha256(preregistration), source_sha256=file_sha256(source),
        candidate_sha256=file_sha256(checkpoint), trained=trained, control=control,
        trained_holdout=passed(trained), control_holdout=passed(control), updates=180,
        elapsed_seconds=time.monotonic() - started,
    ))
    print(f'holdout: trained={passed(trained)}/12 control={passed(control)}/12', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'state', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.state, args.output)
