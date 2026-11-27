"""Server-side bounded PPO worker. Requires the existing mjlab environment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

TASK = {}
TASK_SHA = ""
RATES = [1e-6, 5e-6, 1e-5, 2e-5, 3e-5]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def tensor_digest(value, omit_lr=False):
    import torch

    h = hashlib.sha256()

    def walk(x):
        if torch.is_tensor(x):
            y = x.detach().cpu().contiguous()
            h.update(str((y.dtype, tuple(y.shape))).encode())
            h.update(y.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                if omit_lr and k in ("lr", "initial_lr"):
                    continue
                h.update(str(k).encode())
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        else:
            h.update(repr(x).encode())

    walk(value)
    return h.hexdigest()


def optimizer_steps(state):
    return sorted(float(v["step"]) for v in state["state"].values() if "step" in v)


def run(args, output):
    sys.path.insert(0, str(Path(args.source_repo) / "src"))
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from mjlab_microduck.basketball_finetune import (
        continuation_configs,
        BasketballContinuationRunner,
    )
    from mjlab_microduck.basketball_distillation import load_actor

    assert torch.cuda.is_available(), "CUDA is required; no CPU training fallback"
    torch.set_num_threads(4)
    configure_torch_backends()
    parent = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    for key in (
        "actor_state_dict",
        "critic_state_dict",
        "optimizer_state_dict",
        "iter",
    ):
        assert key in parent, f"Checkpoint missing {key}"
    source_hashes = {}
    for rel in [
        "src/mjlab_microduck/basketball_finetune.py",
        "src/mjlab_microduck/tasks/microduck_basketball_env_cfg.py",
        "src/mjlab_microduck/tasks/mdp.py",
    ]:
        source_hashes[rel] = sha(Path(args.source_repo) / rel)
    common = {
        "status": "PASS",
        "mode": args.mode,
        "task_contract_sha256": TASK_SHA,
        "parent_checkpoint": str(Path(args.checkpoint).resolve()),
        "parent_sha256": sha(args.checkpoint),
        "source_hashes": source_hashes,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

    def config(seed):
        cfg, agent = continuation_configs(
            parent,
            learning_rate=args.learning_rate,
            action_rate_weight=TASK["action_rate_weight"],
            command_scale=TASK["command_scale"],
            episode_seconds=TASK["episode_seconds"],
            seed=seed,
            push_interval_s=TASK["push_interval_s"],
        )
        cfg.scene.num_envs = TASK["num_envs"]
        assert cfg.actions["ball_hold"].levels == (0.0,)
        assert agent["actor"]["class_name"] == "RNNModel"
        return cfg, agent

    if args.mode == "train":
        assert args.learning_rate in RATES and args.iterations in (5, 10, 20, 50)
        cfg, agent = config(TASK["train_seed"])
        agent.update(
            run_name=output.name,
            max_iterations=args.iterations,
            save_interval=args.iterations,
            upload_model=False,
            logger="tensorboard",
        )
        raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
        try:
            runner = BasketballContinuationRunner(
                env, agent, str(output / "training"), "cuda:0"
            )
            runner.load(str(args.checkpoint), map_location="cuda:0")
            restored = runner.alg.save()
            checks = {
                key: tensor_digest(restored[key], omit_lr=key == "optimizer_state_dict")
                == tensor_digest(parent[key], omit_lr=key == "optimizer_state_dict")
                for key in (
                    "actor_state_dict",
                    "critic_state_dict",
                    "optimizer_state_dict",
                )
            }
            assert all(checks.values()), checks
            applied = [float(g["lr"]) for g in runner.alg.optimizer.param_groups]
            assert all(lr == args.learning_rate for lr in applied)
            write(
                output / "restore_audit.json",
                {
                    "checks": checks,
                    "optimizer_lr_excluded_from_equality": True,
                    "requested_lr": args.learning_rate,
                    "applied_lr": applied,
                    "resume_scope": "actor/critic/normalizers/Adam moments and iteration restored; physics, RNG and RNN rollout state start afresh",
                },
            )
            losses = []
            original_update = runner.alg.update

            def counted_update():
                values = original_update()
                losses.append({k: float(v) for k, v in values.items()})
                write(output / "losses.json", losses)
                return values

            runner.alg.update = counted_update
            runner.learn(args.iterations, init_at_random_ep_len=True)
            assert len(losses) == args.iterations
            target = output / "checkpoint.pt"
            previous_updates = (
                parent.get("infos", {}).get("coach", {}).get("total_updates", 0)
                if parent.get("infos")
                else 0
            )
            runner.save(
                str(target) + ".tmp",
                infos={
                    "coach": {
                        "parent_sha256": common["parent_sha256"],
                        "updates_this_block": len(losses),
                        "total_updates": previous_updates + len(losses),
                    }
                },
            )
            Path(str(target) + ".tmp").replace(target)
            after = torch.load(target, map_location="cpu", weights_only=False)
            for group in ("actor_state_dict", "critic_state_dict"):
                assert all(
                    torch.isfinite(x).all()
                    for x in after[group].values()
                    if torch.is_tensor(x)
                )
            trainable_keys = [
                k
                for k in parent["actor_state_dict"]
                if k.endswith("weight") or k.endswith("bias") or "std_param" in k
            ]
            deltas = {
                k: float(
                    (after["actor_state_dict"][k] - parent["actor_state_dict"][k])
                    .abs()
                    .max()
                )
                for k in trainable_keys
            }
            assert max(deltas.values()) > 0, "No actor parameter changed"
            before_steps = optimizer_steps(parent["optimizer_state_dict"])
            after_steps = optimizer_steps(after["optimizer_state_dict"])
            assert min(after_steps) > min(before_steps)
            common.update(
                checkpoint=str(target),
                checkpoint_sha256=sha(target),
                requested_iterations=args.iterations,
                actual_ppo_updates=len(losses),
                new_transitions=TASK["num_envs"]
                * agent["num_steps_per_env"]
                * len(losses),
                source_iteration_label=parent["iter"],
                final_iteration_label=after["iter"],
                action_rate_weight_applied=TASK["action_rate_weight"],
                learning_rate_requested=args.learning_rate,
                learning_rates_applied=applied,
                restore_checks=checks,
                actor_trainable_max_change=max(deltas.values()),
                optimizer_step_min_before=min(before_steps),
                optimizer_step_min_after=min(after_steps),
                losses=losses,
                resume_scope="training-state continuation with fresh simulator episodes; not bitwise execution resumption",
            )
        finally:
            env.close()
    else:
        rows = []
        seed_key = "heldout_seeds" if args.suite == "heldout" else "development_seeds"
        for seed in TASK["evaluation"][seed_key]:
            cfg, agent = config(seed)
            cfg.episode_length_s = TASK["evaluation"]["horizon_seconds"] + 1.0
            raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
            env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
            try:
                obs = env.get_observations()
                assert obs["actor"].shape == (TASK["num_envs"], 61)
                policy = load_actor(parent, obs, device="cuda:0")
                policy.eval()
                frozen_hash = tensor_digest(policy.state_dict())
                n = raw.num_envs
                horizon = TASK["evaluation"]["horizon_seconds"]
                steps = round(horizon / raw.step_dt)
                alive = torch.ones(n, dtype=torch.bool, device="cuda:0")
                first = torch.full((n,), horizon, device="cuda:0")
                total_err = torch.zeros((), device="cuda:0")
                count = 0
                action_sq = torch.zeros((), device="cuda:0")
                action_count = 0
                previous = None
                with torch.inference_mode():
                    for i in range(steps):
                        action = policy(obs)
                        assert action.shape == (n, 14) and torch.isfinite(action).all()
                        obs, _, dones, extras = env.step(action)
                        physical = raw.termination_manager.terminated.clone()
                        failed_now = alive & physical
                        first[failed_now] = (i + 1) * raw.step_dt
                        alive &= ~physical
                        command = raw.command_manager.get_command("twist")[:, 0]
                        velocity = raw.scene["robot"].data.root_link_lin_vel_b[:, 0]
                        total_err += (command[alive] - velocity[alive]).abs().sum()
                        count += int(alive.sum())
                        if previous is not None:
                            action_sq += (
                                (action[alive] - previous[alive]).square().sum()
                            )
                            action_count += int(alive.sum()) * 14
                        previous = action.clone()
                        policy.reset(dones)
                assert tensor_digest(policy.state_dict()) == frozen_hash, (
                    "Evaluation updated policy/normalizer"
                )
                rows.append(
                    {
                        "seed": seed,
                        "survivors": int(alive.sum()),
                        "episodes": n,
                        "first_episode_survival_seconds": first.cpu().tolist(),
                        "mean_abs_forward_error_mps": float(total_err) / count
                        if count
                        else None,
                        "tracking_samples": count,
                        "action_change_rms": float((action_sq / action_count).sqrt())
                        if action_count
                        else None,
                        "policy_and_normalizer_unchanged": True,
                    }
                )
            finally:
                env.close()
        survivors = sum(r["survivors"] for r in rows)
        episodes = sum(r["episodes"] for r in rows)
        times = [x for r in rows for x in r["first_episode_survival_seconds"]]
        common.update(
            suite=args.suite,
            rows=rows,
            survivors=survivors,
            episodes=episodes,
            survival_fraction=survivors / episodes,
            mean_capped_first_survival_seconds=sum(times) / len(times),
            horizon_seconds=TASK["evaluation"]["horizon_seconds"],
            evaluation_note="Fresh frozen deterministic policy, original noise/physics/push settings; ignore all episodes after first physical termination",
        )
    return common


def main():
    global TASK, TASK_SHA
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--binding", required=True)
    p.add_argument("--source-repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--action-rate-weight", type=float)
    p.add_argument("--suite", choices=["development", "heldout"], default="development")
    args = p.parse_args()
    binding = json.loads(Path(args.binding).read_text())
    TASK = dict(binding["task"])
    if args.action_rate_weight is not None:
        if args.mode != "train" or not -2 <= args.action_rate_weight <= 0:
            raise ValueError(
                "Reward override applies only to training and must be in [-2, 0]"
            )
        TASK["action_rate_weight"] = args.action_rate_weight
    TASK_SHA = hashlib.sha256(json.dumps(TASK, sort_keys=True).encode()).hexdigest()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise RuntimeError("Result exists; use a new job id")
    with (output / "started.json").open("x") as f:
        json.dump(
            {
                "pid": os.getpid(),
                "started_unix": time.time(),
                "argv": sys.argv,
                "contract": TASK,
            },
            f,
        )
    start = time.time()
    try:
        result = run(args, output)
        result["elapsed_seconds"] = time.time() - start
        write(output / "result.json", result)
        print(
            "COACH_JOB_PASS",
            json.dumps(
                {k: v for k, v in result.items() if k not in ("rows", "losses")}
            ),
            flush=True,
        )
    except BaseException as e:
        traceback.print_exc()
        write(
            output / "error.json",
            {
                "type": type(e).__name__,
                "message": str(e),
                "elapsed_seconds": time.time() - start,
            },
        )
        raise


if __name__ == "__main__":
    main()
