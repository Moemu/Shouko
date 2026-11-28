"""PPO fine-tune of the full-connectome policy on the Yumi body.

The existing G1 teacher cannot stabilize the Yumi body (falls in ~1.7 s).
Here we fine-tune the G1-trained checkpoint
with PPO on a locomotion reward: velocity tracking, upright, heading, alive
bonus, small action penalty, terminal fall penalty.

The policy is memoryless per control step (observation -> 12 joint actions),
so PPO treats each decision step independently; gradients flow through the
measured connectome edges exactly as in DAgger training.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from app.connectome.full_brain import ConnectomePolicy, ROOT, checkpoint_configuration
from app.physics.gpu_body import GPUHumanoid
from app.physics.sim import observation_interface
from app.training.value_diagnostics import gae_targets, save_rollout
from app.training.value_observation import ValueObservationStats, set_new_actor_scales
from app.training.mlp_policy import MLPPolicy
from app.training.recovery_curriculum import RecoveryCurriculum, bootstrap_timeouts
from .gait_reward import SoleClearanceReward
from . import train_full

RUNS = ROOT / 'runs/yumi'
train_full.RUNS = RUNS
evaluate, atomic_json = train_full.evaluate, train_full.atomic_json


class Value(nn.Module):
    def __init__(self, obs_size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_size, 256), nn.ELU(),
                                 nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def freeze_policy_core(policy):
    """Only the bias, encoder and readout belong to the frozen-core optimizer."""
    policy.edge_delta.requires_grad_(False)
    policy.normalizer.requires_grad_(False)


def freeze_policy_readout(policy):
    """Keep the observation-to-feature mapping fixed for readout-only PPO."""
    policy.requires_grad_(False)
    policy.readout.requires_grad_(True)


def quad_yaw(qpos):
    w, x, y, z = qpos[:, 3:7].unbind(1)
    return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def same_weights(stored, live):
    """Exact state-dict comparison; True when an evaluation is of unchanged weights."""
    if not stored:
        return False
    if set(stored) != set(live):
        return False
    return all(torch.equal(stored[key], live[key].detach().cpu()) for key in stored)


def unchanged_checkpoint(path, state):
    if not path.exists():
        return False
    stored = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    return same_weights(stored.get('state_dict'), state)


def value_gate_ready(losses, threshold):
    """Require two complete, consecutive five-iteration windows."""
    if len(losses) < 6:
        return False
    recent = losses[-6:]
    return (all(np.isfinite(v) and v >= 0 for v in recent) and
            sum(recent[:5]) / 5 < threshold and sum(recent[1:]) / 5 < threshold)


def transfer_slope(result):
    """Per-command mean speeds and the cmd -> vx slope fitted across tiers.

    Score on this lineage has a +-0.09 evaluation spread; the tier means and
    their slope are the primary monitoring quantities for the 50-dim
    experiment (observation closure should first move the dead 0.35 tier).
    """
    per_cmd = {}
    for row in result.get('tests', []):
        per_cmd.setdefault(round(row['target_speed'], 2), []).append(row['mean_speed'])
    tiers = {cmd: round(sum(v) / len(v), 3) for cmd, v in sorted(per_cmd.items())}
    if len(tiers) < 2:
        return None, tiers
    xs = list(tiers)
    ys = [tiers[x] for x in xs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return round(slope, 3), tiers


def train(args):
    global RUNS
    if not np.isfinite(args.lateral_precision) or args.lateral_precision <= 0:
        raise ValueError('Lateral reward precision must be finite and positive')
    if args.max_iterations is not None and args.max_iterations < 1:
        raise ValueError('Maximum iterations must be positive')
    if args.value_abort_vloss > 0 and args.value_warmup < 6:
        raise ValueError('The value gate requires at least six warmup iterations')
    if args.readout_only and (args.freeze_brain or args.actor_new_input_std is not None):
        raise ValueError('Readout-only training requires unchanged actor features and scales')
    if args.policy == 'mlp' and (args.freeze_brain or args.readout_only or args.actor_new_input_std is not None):
        raise ValueError('Connectome-specific optimizer/scales cannot be used for an MLP')
    if args.episode_seconds < 0 or not args.initial_yaws or not all(np.isfinite(args.initial_yaws)):
        raise ValueError('Invalid recovery curriculum')
    if args.runs_dir:
        # Keep experimental checkpoints and evidence separate from the accepted lineage.
        RUNS = ROOT / args.runs_dir
        train_full.RUNS = RUNS
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.resume is None:
        args.resume = str(RUNS / 'best.pt')
    control = train_full.TrainingControl(args.max_seconds)
    history = []
    status = dict(phase='initializing', robot='yumi',
                  method=f'{args.policy} PPO on the Yumi body (no teacher)',
                  elapsed=0, history=history, seed=args.seed, pid=os.getpid())

    active_phase = 'initializing'
    def write_status(phase=None, **extra):
        nonlocal active_phase
        if phase is not None and phase not in ('paused', 'stopping'):
            active_phase = phase
        fields = control.fields()
        status.update(phase=phase or active_phase, elapsed=fields['wall_elapsed'], **fields, **extra)
        atomic_json(RUNS/'training.json', status)

    write_status('initializing')
    device = 'cuda'
    configuration = checkpoint_configuration(args.resume)
    interface = dict(configuration['physics_interface'] or {})
    if args.interface_yaml:
        # Pair the body config with the checkpoint explicitly (lesson of
        # HOME_REFERENCE_MISMATCH_20260916): the upright lineage trains against
        # runs/local/yumi_tall.yaml, not whatever yumi.yaml currently holds.
        interface.update(observation_interface(
            yaml.safe_load((ROOT / args.interface_yaml).read_text(encoding='utf-8'))))
    observation_size = configuration['observation_size']
    env = GPUHumanoid(args.worlds, robot='yumi', interface=interface,
                      observation_size=observation_size)
    gait_reward = SoleClearanceReward(env, args.gait_reward) if args.gait_reward != 'none' else None
    policy = (MLPPolicy(observation_size=observation_size) if args.policy == 'mlp' else
              ConnectomePolicy(neural_steps=args.neural_steps, observation_size=observation_size))
    resumed = policy.load(args.resume, interface=env.interface)
    value = Value(policy.encoder.in_features).to(device)
    log_std = nn.Parameter(torch.full((12,), np.log(args.std0), device=device))

    if args.policy == 'mlp':
        optimizer = torch.optim.Adam([dict(params=list(policy.parameters()), lr=args.lr),
                                      dict(params=[log_std], lr=args.lr*0.1)], foreach=False)
    elif args.readout_only:
        freeze_policy_readout(policy)
        optimizer = torch.optim.Adam([
            dict(params=list(policy.readout.parameters()), lr=args.lr),
            dict(params=[log_std], lr=args.lr*0.1),
        ], foreach=False)
    elif args.freeze_brain:
        # Freeze the synaptic edges and normalization parameters.
        # Train neuron_bias (166k operating-point thresholds) + readout +
        # encoder (~1.04M policy parameters at 50 observations). Readout-only was under-capacity
        # for the new straight-leg gait (ppo12 plateaued at score 0.2-0.3);
        # full-network updates destroy the recurrent attractor within 10-15
        # iterations (ppo9/ppo10/ppo13). This is the stable middle ground.
        freeze_policy_core(policy)
        optimizer = torch.optim.Adam([
            # neuron_bias sits inside a 4-step recurrent tanh; large updates
            # saturate the activations and shatter the limit cycle (~iter 30
            # in ppo14). Keep its lr an order of magnitude below readout.
            dict(params=[policy.neuron_bias], lr=args.lr*0.1),
            dict(params=[p for n, p in policy.named_parameters() if n.startswith('readout')], lr=args.lr),
            dict(params=[p for n, p in policy.named_parameters() if n.startswith('encoder')], lr=args.lr*0.5),
            dict(params=[log_std], lr=args.lr*0.1),
        ], foreach=False)
    else:
        optimizer = torch.optim.Adam([
            dict(params=[policy.edge_delta], lr=args.lr*2),
            dict(params=[p for n, p in policy.named_parameters() if n != 'edge_delta'], lr=args.lr),
            dict(params=[log_std], lr=args.lr),
        ], foreach=False)
    value_opt = torch.optim.Adam(value.parameters(), lr=1e-3)
    optimized_parameters = [p for group in optimizer.param_groups for p in group['params']]
    base_lrs = [g['lr'] for g in optimizer.param_groups]
    parameter_names = {id(p): n for n, p in policy.named_parameters()}
    parameter_names[id(log_std)] = 'log_std'
    optimizer_names = [[parameter_names[id(p)] for p in group['params']] for group in optimizer.param_groups]
    state = None
    if args.resume_state:
        # Cross-launch optimizer warm start, not live environment/RNG continuation.
        checkpoint = Path(args.resume)
        state_path = checkpoint.with_name('ppo_state_best.pt' if checkpoint.stem == 'best' else
                                          'ppo_state.pt' if checkpoint.stem == 'last' else
                                          checkpoint.stem + '_state.pt')
        state = train_full.validated_checkpoint_state(checkpoint, state_path, device)
        value.load_state_dict(state['value'])
        log_std.data.copy_(state['log_std'])
        opt_loaded = train_full.restore_optimizer(optimizer, state.get('optimizer'),
                                                 state.get('optimizer_names'), optimizer_names)
        if not train_full.restore_optimizer(value_opt, state.get('value_optimizer')):
            raise ValueError('Incompatible PPO value optimizer state')
        print(json.dumps(dict(resumed_ppo_state=str(state_path), policy_optimizer=opt_loaded,
                              optimizer_state_skipped=None if opt_loaded else 'incompatible parameter groups')), flush=True)
    value_stats = ValueObservationStats.restore(state, policy.obs_mean, policy.obs_std)
    status['policy_kind'] = args.policy
    status['trainable_actor_parameters'] = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    status['configuration'] = vars(args)
    if args.actor_new_input_std is not None:
        set_new_actor_scales(policy, args.actor_new_input_std)
    status['observation_normalization'] = dict(
        actor_mean=policy.obs_mean.tolist(), actor_std=policy.obs_std.tolist(),
        value_mean=value_stats.mean.tolist(), value_std=value_stats.std.tolist(),
        value_source='ppo_state' if state is not None and 'value_observation_stats' in state
                     else 'source_checkpoint_before_actor_scale_change')
    print(json.dumps(dict(observation_normalization=status['observation_normalization'])), flush=True)
    if args.std_override > 0:
        # Fine-tuning a converged gait: the saved exploration noise (std 0.4)
        # is far too large — every iteration churns the policy (clipfrac ~0.3)
        # and the gait collapses within ~15 iterations (ppo9 peaked at iter 10
        # and never recovered; ppo10 runs 1-3 reproduced the collapse).
        log_std.data.fill_(np.log(args.std_override))
        print(json.dumps(dict(std_override=args.std_override)), flush=True)

    def combined(ev):
        # Selection metric: tracking score plus a posture bonus, so short-burst
        # restarts ratchet toward taller walking, not just equal tracking.
        # Plain score-only selection drifts: PPO fine-tuning from the optimum
        # degrades monotonically after ~10 iterations (ppo9 peak at iter 10;
        # ppo10 control with zero posture reward reproduced the collapse).
        if not ev:
            return float('-inf')
        h = ev.get('mean_height', 0.826)
        return ev['score'] + args.posture_select_w * min(max((h - 0.80) / 0.13, 0), 1)

    def save_checkpoint(name, evaluation=None, updates=0, final=False, combined_bar=None):
        state_path = RUNS/('ppo_state_best.pt' if name == 'best' else 'ppo_state.pt')
        extra = dict(evaluation=evaluation, updates=updates, ppo=True, final=final,
                     gait_reward=args.gait_reward, lateral_precision=args.lateral_precision,
                     readout_only=args.readout_only)
        if combined_bar is not None:
            # Honest selection bar: the mean the candidate was accepted under,
            # so a later launch recomputes the same threshold instead of a
            # lucky draw's combined value.
            extra['combined_bar'] = combined_bar
        train_full.atomic_model_save(policy, RUNS/f'{name}.pt', extra,
                                    dict(value=value.state_dict(), log_std=log_std.detach().cpu(),
                                         optimizer=optimizer.state_dict(), optimizer_names=optimizer_names,
                                         value_optimizer=value_opt.state_dict(),
                                         value_observation_stats=value_stats.state_dict()), state_path,
                                    physics=env.interface)

    if not control.safe_point(write_status):
        save_checkpoint('last', updates=0, final=True)
        write_status('stopped', iteration=0)
        return
    write_status('evaluating', iteration=0)
    base = evaluate(policy, env, seconds=args.eval_seconds)
    base_slope, base_tiers = transfer_slope(base)
    base['transfer_slope'], base['per_cmd_mean_speed'] = base_slope, base_tiers
    print(json.dumps(dict(iteration=-1, successes=base['successes'], score=round(base['score'], 3),
                          mean_height=round(base.get('mean_height', 0), 3),
                          transfer_slope=base_slope, per_cmd=base_tiers)), flush=True)
    best_path = RUNS/'best.pt'
    stored_bar = None
    same_as_best = False
    if best_path.exists():
        try:
            stored = torch.load(best_path, map_location='cpu', weights_only=True, mmap=True)
            stored_extra = stored.get('extra') or {}
            stored_bar = stored_extra.get('combined_bar')
            if stored_bar is None:
                stored_bar = combined(stored_extra.get('evaluation'))
            same_as_best = same_weights(stored.get('state_dict'), policy.state_dict())
        except Exception as e:
            print(json.dumps(dict(best_load_warning=str(e))), flush=True)
    if same_as_best:
        # A new evaluation of identical tensors is evidence, not a new model.
        # Preserve the checkpoint, its paired PPO state, and its selection bar.
        best_combined = stored_bar if stored_bar is not None else combined(base)
        print(json.dumps(dict(unchanged_policy=True, fresh_combined=round(combined(base), 3),
                              kept_combined_bar=round(best_combined, 3))), flush=True)
    elif stored_bar is not None and stored_bar > combined(base):
        best_combined = stored_bar
        print(json.dumps(dict(kept_historical_best=round(stored_bar, 3), base_score=round(base['score'], 3))), flush=True)
    else:
        # Different weights taking over at startup face the same confirmation
        # rule as mid-run candidates.
        confirm = evaluate(policy, env, seconds=args.eval_seconds)
        pair = (combined(base) + combined(confirm)) / 2
        print(json.dumps(dict(ratchet_candidate=round(combined(base), 3),
                              ratchet_confirm=round(combined(confirm), 3),
                              ratchet_mean=round(pair, 3))), flush=True)
        threshold = (stored_bar if stored_bar is not None else float('-inf')) + args.ratchet_margin
        if pair > threshold:
            best_combined = pair
            save_checkpoint('best', base, updates=resumed.get('updates', 0), combined_bar=pair)
        else:
            best_combined = stored_bar if stored_bar is not None else combined(base)
            print(json.dumps(dict(kept_historical_best=round(best_combined, 3))), flush=True)
    status['evaluation'] = base

    mask = torch.ones(env.worlds, dtype=torch.bool, device=device)
    env.reset(mask, randomize=True)
    env.command.zero_()
    env.command[:, 0] = torch.linspace(0.15, 0.75, env.worlds, device=device)
    curriculum = RecoveryCurriculum(env, args.initial_yaws, args.episode_seconds)
    curriculum.apply(mask)
    # Turn command follows the same yaw feedback used in evaluation/acceptance.
    # Gait shaping: track which ankle is lowest; reward alternation.
    prev_low = torch.zeros(env.worlds, dtype=torch.long, device=device)
    knee_idx = torch.tensor([10, 16], device=device)  # qpos[7+3], qpos[7+9]

    def reset_extras(done_mask):
        nonlocal prev_low
        prev_low = torch.where(done_mask, torch.zeros_like(prev_low), prev_low)

    iteration = 0
    env_steps = 0  # This launch's training rollout transitions; excludes evaluations.
    warmup_end = args.value_warmup
    value_gate_open = False
    while (control.safe_point(write_status) and not control.budget_exceeded() and
           (args.max_iterations is None or iteration < args.max_iterations)):
        write_status('training', iteration=iteration, env_steps=env_steps)
        rollout_started = time.perf_counter()
        # ---- collect ----
        obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
        feature_buf = []
        knee_sum = torch.zeros((), device=device)
        height_sum = torch.zeros((), device=device)
        reward_sum = torch.zeros((), device=device)
        term_sums = torch.zeros(10, device=device)
        gait_component_sums = torch.zeros(3, device=device)
        pose_count = 0
        policy.eval()
        with torch.no_grad():
            for t in range(args.steps):
                env.command[:, 2] = (-quad_yaw(env.qpos) * 1.4).clamp(-0.2, 0.2)
                obs = env.observation()
                mean, activity = policy(obs)
                if args.readout_only:
                    feature_buf.append(policy.normalizer(activity[policy.outputs].T).detach())
                std = log_std.exp().clamp(0.05, 1.5)
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample()
                val = value(value_stats.normalize(obs))
                prev_action = env.actions.clone()
                fallen = env.step(action)
                vx, vy = env.qvel[:, 0], env.qvel[:, 1]
                yaw = quad_yaw(env.qpos)
                upright = -env.gravity()[:, 2]
                feet_z = env.xpos[:, env.feet, 2]
                low = feet_z.argmin(dim=1)
                switched = (low != prev_low) & (feet_z.max(dim=1).values - feet_z.min(dim=1).values > 0.03)
                prev_low = low
                # Independent terms so drifting sideways or off-heading cannot be
                # subsidized by the packed velocity/survival terms (ppo5/ppo6 drift).
                reward = (1.5 * torch.exp(-4 * (vx - env.command[:, 0]).square())
                          + 0.6 * torch.exp(-args.lateral_precision * vy.square())
                          + 0.8 * torch.exp(-3 * yaw.square())
                          + 0.3 * upright.clamp(0, 1) + 0.1
                          + 0.4 * switched.float()
                          - 0.002 * action.square().mean(dim=1)
                          - 0.01 * (action - prev_action).square().mean(dim=1))
                # Posture shaping (ppo10): the ppo9 gait walks in a deep squat
                # (pelvis ~0.83 m vs 0.96 straight, knees 0.7-1.3 rad) because
                # nothing in the reward preferred extended legs. Add a pelvis
                # height Gaussian and a soft knee-flexion penalty. Both are
                # gated on actually walking at the commanded speed: ungated,
                # PPO collapsed to standing still and farming the posture
                # bonus (observed: score 0.87 -> 0.33 with zero falls).
                knee = env.qpos[:, knee_idx]
                height = env.qpos[:, 2]
                walk_gate = (vx / env.command[:, 0].clamp_min(0.05)).clamp(0, 1)
                # Linear height ramp, not a Gaussian: at the current squat
                # (0.84 m) a sigma=0.05 Gaussian around 0.93 is ~exp(-3.2) with
                # ~zero gradient, so it silently taxed walking without pulling
                # the posture up (ppo10 run 4). The ramp gives constant pull.
                height_ramp = ((height - 0.80) / (args.height_target - 0.80)).clamp(0, 1)
                if args.knee_gate == 'stance':
                    # GAIT_MEASUREMENT_20260918: swing-leg knee flexion is the
                    # only foot-clearance mechanism this body has (per-bout lift
                    # 1-2 cm); taxing it subsidizes the shuffle. Tax the loaded
                    # (lowest) leg's knee only.
                    knee_tax = torch.relu(knee.gather(1, low[:, None]).squeeze(1) - 0.5)
                else:
                    knee_tax = torch.relu(knee - 0.5).mean(dim=1)
                reward = (reward
                          + walk_gate * (args.posture_w * height_ramp
                                         - args.knee_w * knee_tax))
                reward = torch.where(fallen, reward - 1.0, reward)
                gait_bonus = gait_reward() if gait_reward is not None else torch.zeros_like(reward)
                if gait_reward is not None:
                    gait_component_sums += gait_reward.components.mean(dim=0)
                reward += gait_bonus
                reward_sum += reward.mean()
                term_sums += torch.stack([
                    (1.5*torch.exp(-4*(vx-env.command[:, 0]).square())).mean(),
                    (0.6*torch.exp(-args.lateral_precision*vy.square())).mean(),
                    (0.8*torch.exp(-3*yaw.square())).mean(),
                    (0.3*upright.clamp(0, 1)+0.1).mean(),
                    (0.4*switched.float()).mean(),
                    (-0.002*action.square().mean(dim=1)).mean(),
                    (-0.01*(action-prev_action).square().mean(dim=1)).mean(),
                    (walk_gate*(args.posture_w*height_ramp-args.knee_w*knee_tax)).mean(),
                    -fallen.float().mean(), gait_bonus.mean()])
                knee_sum += knee.mean(); height_sum += height.mean(); pose_count += 1
                obs_buf.append(obs); act_buf.append(action); logp_buf.append(dist.log_prob(action).sum(-1))
                truncated = curriculum.truncated(fallen)
                if bool(truncated.any()):
                    env.command[:, 2] = (-quad_yaw(env.qpos)*1.4).clamp(-0.2, 0.2)
                    final_value = value(value_stats.normalize(env.observation()))
                    reward = bootstrap_timeouts(reward, final_value, truncated, args.gamma)
                reset_mask = fallen | truncated
                rew_buf.append(reward); val_buf.append(val); done_buf.append(reset_mask.float())
                if bool(reset_mask.any()):
                    env.reset(reset_mask, randomize=True)
                    curriculum.apply(reset_mask)
                    reset_extras(reset_mask)
        with torch.no_grad():
            env.command[:, 2] = (-quad_yaw(env.qpos)*1.4).clamp(-0.2, 0.2)
            next_val = value(value_stats.normalize(env.observation()))
        rewards = torch.stack(rew_buf)          # T x W
        values = torch.stack(val_buf + [next_val])
        dones = torch.stack(done_buf)
        advantages, returns = gae_targets(rewards, values, dones, args.gamma, args.lam)
        if args.dump_rollout and iteration == 0:
            save_rollout(args.dump_rollout, observations=torch.stack(obs_buf), actions=torch.stack(act_buf),
                         rewards=rewards, dones=dones, values=values, std=std,
                         advantages=advantages, returns=returns,
                         gamma=args.gamma, lam=args.lam, interface=env.interface,
                         iteration=iteration, seed=args.seed,
                         checkpoint_sha256=train_full.file_sha256(args.resume),
                         reward_config=dict(posture_w=args.posture_w, knee_w=args.knee_w,
                                            knee_gate=args.knee_gate, height_target=args.height_target))
        obs_b = torch.cat(obs_buf); act_b = torch.cat(act_buf); logp_b = torch.cat(logp_buf)
        features_b = torch.cat(feature_buf) if args.readout_only else None
        adv_b = advantages.reshape(-1); ret_b = returns.reshape(-1)
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
        torch.cuda.synchronize()
        rollout_seconds = time.perf_counter() - rollout_started

        # ---- update ----
        update_started = time.perf_counter()
        policy.train()
        # Value warmup: with a fresh value network the first advantages are
        # noise; updating the policy on them destroys a good baseline within a
        # few iterations (observed in ppo7: 12/32 -> 0/32 in 5 iterations).
        policy_frozen = iteration < warmup_end
        pi_loss_total = v_loss_total = kl_total = clipfrac_total = 0.0
        count = 0
        policy_update_samples = 0
        stop_early = False
        for epoch in range(args.epochs * (2 if policy_frozen else 1)):
            if stop_early:
                break
            perm = torch.randperm(len(obs_b), device=device)
            for start in range(0, len(obs_b), args.minibatch):
                mb = perm[start:start+args.minibatch]
                if not policy_frozen:
                    if args.readout_only:
                        mean = policy.readout(features_b[mb])
                    else:
                        mean, _ = policy(obs_b[mb])
                    std = log_std.exp().clamp(0.05, 1.5)
                    dist = torch.distributions.Normal(mean, std)
                    logp = dist.log_prob(act_b[mb]).sum(-1)
                    logratio = logp - logp_b[mb]
                    ratio = logratio.exp()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfrac = ((ratio - 1).abs() > args.clip).float().mean()
                    s1 = ratio * adv_b[mb]
                    s2 = ratio.clamp(1-args.clip, 1+args.clip) * adv_b[mb]
                    pi_loss = -torch.min(s1, s2).mean() - args.entropy * dist.entropy().sum(-1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    pi_loss.backward()
                    torch.nn.utils.clip_grad_norm_(optimized_parameters, 5.0, foreach=False)
                    optimizer.step()
                    policy_update_samples += len(mb)
                    pi_loss_total += float(pi_loss)
                    kl_total += float(approx_kl); clipfrac_total += float(clipfrac)
                v = value(value_stats.normalize(obs_b[mb]))
                v_loss = (v - ret_b[mb]).square().mean()
                value_opt.zero_grad(set_to_none=True)
                v_loss.backward()
                value_opt.step()
                v_loss_total += float(v_loss); count += 1
                if not policy_frozen and float(approx_kl) > 1.5 * args.target_kl:
                    stop_early = True
                    break
        iteration += 1
        torch.cuda.synchronize()
        update_seconds = time.perf_counter() - update_started
        env_steps += args.steps * env.worlds
        frac = min(control.active_elapsed() / args.max_seconds, 1.0)
        for group, base in zip(optimizer.param_groups, base_lrs):
            group['lr'] = base * (1 - (1 - args.lr_final_frac) * frac)
        row = dict(iteration=iteration, reward=float(reward_sum)/args.steps,
                   gait_components=dict(zip(['clearance', 'support_timing', 'support_motion'],
                                            (gait_component_sums/args.steps).cpu().tolist())),
                   reward_terms=dict(zip(['forward', 'lateral', 'heading', 'upright_alive',
                                          'switch', 'action', 'action_change', 'posture', 'fall', 'gait'],
                                         (term_sums/args.steps).cpu().tolist())),
                   pi_loss=pi_loss_total/count,
                   v_loss=v_loss_total/count, std=float(log_std.exp().mean()),
                   approx_kl=kl_total/max(count, 1), clipfrac=clipfrac_total/max(count, 1),
                   lr=optimizer.param_groups[0]['lr'], kl_stop=stop_early, value_warmup=policy_frozen,
                   learning_rates=[dict(parameters=names, lr=group['lr'])
                                   for names, group in zip(optimizer_names, optimizer.param_groups)],
                   mean_knee=round(float(knee_sum) / max(pose_count, 1), 3),
                   mean_height=round(float(height_sum) / max(pose_count, 1), 3),
                   rollout_seconds=rollout_seconds, update_seconds=update_seconds,
                   policy_update_samples=policy_update_samples,
                   policy_optimizer_steps=0 if policy_frozen else count,
                   rollout_samples_per_second=args.steps * env.worlds / rollout_seconds,
                   training_samples_per_second=args.steps * env.worlds / (rollout_seconds + update_seconds),
                   elapsed=control.wall_elapsed(), active_elapsed=control.active_elapsed(),
                   env_steps=env_steps)
        history.append(row)
        print(json.dumps(row), flush=True)
        write_status('training', iteration=iteration, peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
                     recovery=curriculum.summary())

        if args.value_abort_vloss > 0 and policy_frozen and not value_gate_open:
            losses = [h['v_loss'] for h in history]
            if value_gate_ready(losses, args.value_abort_vloss):
                warmup_end = iteration
                value_gate_open = True
                print(json.dumps(dict(value_ready=True, iteration=iteration,
                                      v_loss_ma=sum(losses[-5:]) / 5)), flush=True)
            elif iteration >= args.value_warmup:
                save_checkpoint('last', status.get('evaluation'), updates=iteration, final=True)
                write_status('value_not_converged', iteration=iteration,
                             note='Two complete value-loss windows did not pass; policy updates skipped.')
                return

        if iteration % args.eval_every == 0:
            write_status('evaluating', iteration=iteration, env_steps=env_steps)
            result = evaluate(policy, env, seconds=args.eval_seconds, record=True)
            result['iteration'] = iteration
            slope, tiers = transfer_slope(result)
            result['transfer_slope'], result['per_cmd_mean_speed'] = slope, tiers
            atomic_json(RUNS/'evaluation.json', result)
            print(json.dumps(dict(iteration=iteration, successes=result['successes'],
                                  score=round(result['score'], 3),
                                  mean_height=round(result.get('mean_height', 0), 3),
                                  mean_duration=round(result['mean_duration'], 1),
                                  transfer_slope=slope, per_cmd=tiers)), flush=True)
            save_checkpoint('last', result, updates=iteration)
            if combined(result) > best_combined:
                same_as_best = unchanged_checkpoint(RUNS/'best.pt', policy.state_dict())
            else:
                same_as_best = False
            if same_as_best:
                print(json.dumps(dict(unchanged_policy=True, iteration=iteration,
                                      kept_combined_bar=round(best_combined, 3))), flush=True)
            if combined(result) > best_combined and not same_as_best:
                # Confirmation draw: accept on the mean only, and store the mean
                # as the bar (single-eval max selection was the winner's curse).
                confirm = evaluate(policy, env, seconds=args.eval_seconds)
                pair = (combined(result) + combined(confirm)) / 2
                print(json.dumps(dict(ratchet_candidate=round(combined(result), 3),
                                      ratchet_confirm=round(combined(confirm), 3),
                                      ratchet_mean=round(pair, 3), bar=round(best_combined, 3))), flush=True)
                if pair > best_combined + args.ratchet_margin:
                    best_combined = pair
                    result['combined_bar'] = pair
                    save_checkpoint('best', result, updates=iteration, combined_bar=pair)
            status['evaluation'] = result
            # Return to collection distribution after evaluation resets commands.
            env.reset(torch.ones(env.worlds, dtype=torch.bool, device=device), randomize=True)
            env.command.zero_()
            env.command[:, 0] = torch.linspace(0.15, 0.75, env.worlds, device=device)
            curriculum.apply(torch.ones(env.worlds, dtype=torch.bool, device=device))
            reset_extras(torch.ones(env.worlds, dtype=torch.bool, device=device))
    save_checkpoint('last', status.get('evaluation'), updates=iteration, final=True)
    write_status('stopped' if control.finish_requested else 'budget_finished', iteration=iteration, env_steps=env_steps,
                 stop_reason=('requested' if control.finish_requested else
                              'iteration_limit' if args.max_iterations is not None and iteration >= args.max_iterations
                              else 'time_budget'),
                 note='PPO fine-tune ended. Walking acceptance requires the held-out evaluation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=int, default=32)
    parser.add_argument('--policy', choices=['connectome', 'mlp'], default='connectome')
    parser.add_argument('--gait-reward', choices=['none', 'phase_clearance', 'phase_support'], default='none',
                        help='Optional alternating minimum-sole clearance reward experiment')
    parser.add_argument('--initial-yaws', type=float, nargs='+', default=[0.0])
    parser.add_argument('--episode-seconds', type=float, default=0,
                        help='Recovery episode time limit; zero preserves the continuing task')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--minibatch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--neural-steps', type=int, default=4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--lam', type=float, default=0.95)
    parser.add_argument('--clip', type=float, default=0.2)
    parser.add_argument('--entropy', type=float, default=0.001)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--lr-final-frac', type=float, default=0.1)
    parser.add_argument('--target-kl', type=float, default=0.03)
    parser.add_argument('--value-warmup', type=int, default=8,
                        help='iterations that train only the value network before touching the policy')
    parser.add_argument('--std0', type=float, default=0.4)
    parser.add_argument('--std-override', type=float, default=-1,
                        help='if > 0, reset exploration noise to this std after resuming')
    parser.add_argument('--freeze-brain', action='store_true',
                        help='freeze connectome edges; train neuron bias, readout and encoder')
    parser.add_argument('--readout-only', action='store_true',
                        help='freeze all actor tensors except readout; reuse rollout features for PPO updates')
    parser.add_argument('--posture-w', type=float, default=0.4,
                        help='weight of the linear pelvis-height posture term')
    parser.add_argument('--lateral-precision', type=float, default=6.0,
                        help='inverse squared velocity scale in 0.6*exp(-precision*world_vy^2)')
    parser.add_argument('--knee-w', type=float, default=0.2,
                        help='weight of the soft knee-flexion penalty above 0.5 rad')
    parser.add_argument('--knee-gate', choices=['stance', 'both'], default='both',
                        help="tax only the stance (lowest) leg's knee ('both' = legacy two-leg penalty)")
    parser.add_argument('--height-target', type=float, default=0.93,
                        help='target pelvis height (m); straight-leg is ~0.96')
    parser.add_argument('--posture-select-w', type=float, default=0.5,
                        help='weight of mean pelvis height in the best-checkpoint selection metric')
    parser.add_argument('--ratchet-margin', type=float, default=0.03,
                        help='mean of two evaluations must beat the bar by this much to take over best')
    parser.add_argument('--value-abort-vloss', type=float, default=-1,
                        help='require two complete five-iteration loss windows below this threshold; abort at warmup limit otherwise')
    parser.add_argument('--dump-rollout', default=None,
                        help='save the first real rollout before updates for CPU diagnostics; training continues')
    parser.add_argument('--eval-seconds', type=float, default=30)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--max-seconds', type=float, default=270)
    parser.add_argument('--max-iterations', type=int, default=None,
                        help='optional update-count budget, in addition to the time budget')
    parser.add_argument('--actor-new-input-std', type=float, nargs=3, default=None,
                        help='set actor vx/vy/height scales on zero-initialized columns; retain critic coordinates')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--resume', default=None,
                        help='checkpoint to warm start from (default <runs-dir>/best.pt)')
    parser.add_argument('--runs-dir', default=None,
                        help='experiment directory for checkpoints/status (default runs/yumi)')
    parser.add_argument('--interface-yaml', default=None,
                        help='body yaml to pair with the checkpoint (e.g. runs/local/yumi_tall.yaml); '
                             'default is the checkpoint interface over the robot spec yaml')
    parser.add_argument('--resume-state', action='store_true',
                        help='Restore verified PPO state beside --resume; not a live-process resume')
    train(parser.parse_args())
