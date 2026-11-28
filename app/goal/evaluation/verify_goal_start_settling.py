"""Recompute the paired settling result from physical traces and frozen policies."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from app.goal.diagnostics.check_goal_start_settling import SettlingStudent


from app.goal.free_body import FreeBody
from app.goal.local_goal import load_local_policy
from app.goal.evidence import file_sha256, write_json


@torch.inference_mode()
def verify(output: Path, screen: Path, calibration: Path) -> dict:
    torch.set_num_threads(1)
    report_path = output/'summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    prereg = output/'preregistration.json'
    assert file_sha256(prereg) == report['preregistration_sha256']
    binding = json.loads(prereg.read_text(encoding='utf-8'))
    state = screen/'reset.npz'
    assert binding['state_sha256'] == file_sha256(state)
    initial_actor = screen/'iid_zero_1402/last.pt'
    assert binding['source_sha256'] == file_sha256(initial_actor)
    student, calibrated = output/'student.pt', calibration/'student.pt'
    assert report['checkpoint_sha256'] == file_sha256(student)
    assert binding['parent_sha256'] == file_sha256(calibrated)
    payloads = {name: torch.load(path, weights_only=True, map_location='cpu')
                for name, path in (('student', student), ('calibrated', calibrated))}
    source, context = load_local_policy(initial_actor, state)
    assert context.rho == 0.
    body = FreeBody()
    root = body.model.jnt_dofadr[np.flatnonzero(body.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]]
    with np.load(state) as reset:
        original_qpos, original_qvel = reset['qpos'].copy(), reset['qvel'].copy()
    recomputed = {}
    max_distance_error = max_speed_error = max_action_error = 0.
    for name, payload in payloads.items():
        params = payload['state_dict']
        assert all(torch.equal(tensor, params[f'approach.{key}']) for key, tensor in source.state_dict().items())
        policy = SettlingStudent(source, params['braking_scale'], payload['threshold_m'],
                                 payload['gain'], payload.get('delay_seconds', 0.)).eval()
        recomputed[name] = {}
        for backend in ('native', 'cuda'):
            passed = []
            rows = report['holdout'][backend][name]
            assert len(rows) == len(binding['holdout']) == 13
            for i, (case, result) in enumerate(zip(binding['holdout'], rows, strict=True)):
                path = output/f'{name}_{backend}_{i:02d}.npz'
                assert file_sha256(path) == result['trace_sha256']
                with np.load(path) as z:
                    np.testing.assert_allclose(z['qpos'][0], original_qpos, atol=2e-6, rtol=0)
                    expected_velocity = original_qvel.copy()
                    expected_velocity[root:root+2] += [case['velocity_x'], case['velocity_y']]
                    np.testing.assert_allclose(z['qvel'][0], expected_velocity, atol=2e-6, rtol=0)
                    body.data.qpos[:], body.data.qvel[:] = z['qpos'][0], z['qvel'][0]
                    body.refresh()
                    target = body.center[:2]+[2., case['goal_y']]
                    distance, speed = [], []
                    for q, v in zip(z['qpos'], z['qvel'], strict=True):
                        body.data.qpos[:], body.data.qvel[:] = q, v
                        body.refresh()
                        distance.append(np.linalg.norm(body.center[:2]-target))
                        speed.append(np.linalg.norm(body.velocity[:2]))
                    max_distance_error = max(max_distance_error, float(np.max(np.abs(distance-z['distance_m']))))
                    max_speed_error = max(max_speed_error, float(np.max(np.abs(speed-z['speed_m_s']))))
                    action = policy(torch.from_numpy(z['observation']))[0].numpy()
                    np.testing.assert_allclose(action, z['raw_action'], atol=2e-5, rtol=0)
                    max_action_error = max(max_action_error, float(np.max(np.abs(action-z['raw_action']))))
                    np.testing.assert_allclose(z['executed_action'], np.clip(z['raw_action'], -8., 8.), atol=2e-6, rtol=0)
                    streak = peak = 0
                    for d, v in zip(distance[1:], speed[1:], strict=True):
                        streak = streak+1 if d <= .3 and v <= .2 else 0
                        peak = max(peak, streak)
                    assert len(distance)-1 == result['steps'] <= 250
                    assert bool(peak >= 50) == result['passed']
                    assert result['safe'] and result['max_penetration_m'] <= .030 and result['max_limit_error_rad'] <= .15
                    passed.append(peak >= 50)
            recomputed[name][backend] = passed
    assert max_distance_error <= 3e-6 and max_speed_error <= 3e-6
    counts = {name: dict(original={b: p[0] for b, p in versions.items()},
                         holdout={b: sum(p[1:]) for b, p in versions.items()},
                         paired=sum(all(p) for p in zip(*(x[1:] for x in versions.values()), strict=True)))
              for name, versions in recomputed.items()}
    student_counts = counts['student']
    qualified = all(student_counts['original'].values()) and min(student_counts['holdout'].values()) >= 10
    assert qualified == (report['branch'] == 'both_backends_pass')
    audit = dict(summary_sha256=file_sha256(report_path), checkpoint_sha256=file_sha256(student),
                 traces=52, counts=counts, qualified=qualified, max_distance_error_m=max_distance_error,
                 max_speed_error_m_s=max_speed_error, max_raw_action_error=max_action_error)
    write_json(output/'verification.json', audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'calibration', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.screen, args.calibration), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
