"""Training bridges to the pinned task implementations. Runs only after approval."""

from dataclasses import asdict
from pathlib import Path
import importlib, os, shutil, subprocess, sys


def command(argv, cwd, env, log):
    with Path(log).open("wb") as stream:
        subprocess.run(
            argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def rsl_train(profile, values, out):
    # Import after a card has been approved and the worker has claimed a GPU.
    sys.path.insert(0, str(Path(profile["source_repo"]) / "src"))
    import torch
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from rsl_rl.runners import OnPolicyRunner

    importlib.import_module("mjlab_microduck.tasks")
    from task_recipes import TASKS

    configure_torch_backends()
    torch.set_num_threads(4)
    task = TASKS[profile["task_id"]]["registry"]
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = values["num_envs"]
    cfg.seed = values["seed"]
    if "action_rate_l2" not in cfg.rewards:
        raise ValueError("Pinned task lacks action_rate_l2")
    cfg.rewards["action_rate_l2"].weight = values["action_rate_weight"]
    # A curriculum must not silently overwrite the approved reward weight.
    removed = []
    for name, term in list((cfg.curriculum or {}).items()):
        if getattr(term, "params", {}).get("reward_name") == "action_rate_l2":
            removed.append(name)
            cfg.curriculum.pop(name)
    agent_cfg = load_rl_cfg(task)
    agent = asdict(agent_cfg)
    agent.update(
        logger="tensorboard",
        upload_model=False,
        seed=values["seed"],
        save_interval=values["iterations"],
    )
    agent["algorithm"].update(learning_rate=values["learning_rate"], schedule="fixed")
    raw = ManagerBasedRlEnv(cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
    try:
        cls = load_runner_cls(task) or OnPolicyRunner
        runner = cls(env, agent, log_dir=str(out), device="cuda:0")
        runner.load(profile["checkpoint"], map_location="cuda:0")
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = values["learning_rate"]
        runner.alg.learning_rate = values["learning_rate"]
        count = 0
        original = runner.alg.update

        def update(*args, **kwargs):
            nonlocal count
            result = original(*args, **kwargs)
            count += 1
            return result

        runner.alg.update = update
        runner.learn(
            num_learning_iterations=values["iterations"], init_at_random_ep_len=True
        )
        if count != values["iterations"]:
            raise RuntimeError("Actual PPO update count differs from card")
        runner.save(str(out / "checkpoint.pt"))
        runner.export_policy_to_onnx(str(out), "candidate.onnx")
        from mjlab.rl.exporter_utils import get_base_metadata, attach_metadata_to_onnx

        attach_metadata_to_onnx(
            str(out / "candidate.onnx"),
            get_base_metadata(raw, run_path=str(out / "checkpoint.pt")),
        )
        return dict(
            algorithm="PPO",
            actual_updates=count,
            learning_rate=values["learning_rate"],
            action_rate_weight=values["action_rate_weight"],
            disabled_reward_curricula=removed,
            checkpoint="checkpoint.pt",
            onnx="candidate.onnx",
        )
    finally:
        raw.close()


def getup_train(profile, values, out):
    official = Path(profile["official_root"])
    recipe = out / "recipe"
    # Preserve geometry imports and reset bank, but never overwrite the source recipe.
    shutil.copytree(
        official / "training",
        recipe,
        ignore=shutil.ignore_patterns("__pycache__", "models", "*.mp4", "*.log"),
    )
    shutil.copy2(profile["train_bank"], recipe / "train-bank.npz")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(recipe) + os.pathsep + str(official / "source/src")
    env.update(
        ENDING_ROLE="above",
        LADDER_SHIFT=".06",
        HANDOFF_ARM="official",
        TRIGGER_MODE="supported_root",
        SWITCH_MARGIN=".04",
        SWITCH_MAX_SPIN="999",
        GETUP_FILE="getup.onnx",
        RECOVERY_MIN_ROOT_Z=".74",
    )
    command(
        [
            profile["python"],
            str(recipe / "train_getup.py"),
            "--checkpoint",
            profile["checkpoint"],
            "--out",
            str(out),
            "--mode",
            "train",
            "--envs",
            str(values["num_envs"]),
            "--iterations",
            str(values["iterations"]),
            "--cost",
            str(values["travel_cost"]),
        ],
        official / "source",
        env,
        out / "train.log",
    )
    if not (out / "final.pt").is_file():
        raise RuntimeError("Get-up training returned without final.pt")
    command(
        [
            profile["python"],
            str(Path(__file__).resolve()),
            "export-getup",
            str(official / "source"),
            str(out / "final.pt"),
            str(out / "candidate.onnx"),
        ],
        official / "source",
        env,
        out / "export.log",
    )
    shutil.copy2(out / "final.pt", out / "checkpoint.pt")
    return dict(
        algorithm="PPO get-up recipe",
        requested_iterations=values["iterations"],
        learning_rate=1e-6,
        training_seed=273,
        travel_cost=values["travel_cost"],
        checkpoint="checkpoint.pt",
        onnx="candidate.onnx",
        normalizer_frozen=True,
    )


def fastsac_train(profile, values, out):
    import torch

    checkpoint = torch.load(
        profile["checkpoint"], map_location="cpu", weights_only=True
    )
    if "global_step" not in checkpoint:
        raise ValueError("FastSAC checkpoint requires global_step")
    for key in ("actor_optimizer", "q_optimizer"):
        if key not in checkpoint or not checkpoint[key].get("param_groups"):
            raise ValueError("FastSAC continuation requires optimizer state: " + key)
        for group in checkpoint[key]["param_groups"]:
            group["lr"] = values["learning_rate"]
    resume = out / "resume.pt"
    torch.save(checkpoint, resume)
    start = int(checkpoint["global_step"])
    target = start + values["iterations"]
    motrix = Path(profile["motrix_root"])
    runner = Path(profile["playground_root"]) / "scripts/motrix_runner.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(motrix) + os.pathsep + env.get("PYTHONPATH", "")
    # Run from a new job directory: Motrix's relative runs/ output cannot overwrite a user's run.
    argv = [
        profile["python"],
        str(runner),
        "train",
        str(motrix / "scripts/train.py"),
        "task=microduck-ball-balance/motrix.fastsac",
        f"num_envs={values['num_envs']}",
        f"seed={values['seed']}",
        "play=false",
        "render=false",
        "algo.asynchronous=false",
        "algo.device=cuda",
        "algo.agent.compile=false",
        "algo.agent.amp=false",
        "algo.agent.learning_starts=0",
        "algo.agent.buffer_size=8",
        "algo.agent.batch_size=64",
        "algo.agent.num_updates=1",
        f"algo.trainer.num_learning_iterations={target}",
        f"resume={resume}",
    ]
    # The override names are checked against the pinned FastSAC dataclass at runtime.
    argv.extend(
        [
            f"algo.agent.actor_learning_rate={values['learning_rate']}",
            f"algo.agent.critic_learning_rate={values['learning_rate']}",
        ]
    )
    command(argv, out, env, out / "train.log")
    candidates = sorted((out / "runs").rglob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise RuntimeError("FastSAC produced no checkpoint under the new job directory")
    latest = candidates[-1]
    after = torch.load(latest, map_location="cpu", weights_only=True)
    if int(after.get("global_step", -1)) < target:
        raise RuntimeError("FastSAC stopped before the requested step")
    for key in ("actor_optimizer", "q_optimizer"):
        if any(
            group["lr"] != values["learning_rate"]
            for group in after[key]["param_groups"]
        ):
            raise RuntimeError("FastSAC applied a different learning rate")
    run_dir = (
        latest.parent.parent if latest.parent.name == "checkpoints" else latest.parent
    )
    command(
        [
            profile["python"],
            str(runner),
            "export",
            str(motrix / "scripts/export_onnx.py"),
            f"run_dir={run_dir}",
            f"output={out / 'candidate.onnx'}",
            "opset=11",
        ],
        out,
        env,
        out / "export.log",
    )
    shutil.copy2(latest, out / "checkpoint.pt")
    return dict(
        algorithm="FastSAC",
        start_step=start,
        end_step=int(after["global_step"]),
        learning_rate=values["learning_rate"],
        checkpoint="checkpoint.pt",
        onnx="candidate.onnx",
    )


def train(profile, values, out):
    if profile["task_id"] in (3, 4):
        return rsl_train(profile, values, out)
    if profile["task_id"] == 5:
        return fastsac_train(profile, values, out)
    if profile["task_id"] == 6:
        return getup_train(profile, values, out)
    raise ValueError("This task does not train a robot policy")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "export-getup":
        raise SystemExit("Internal exporter entry")
    root = Path(sys.argv[2])
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))
    importlib.import_module("mjlab_microduck.tasks")
    from scripts.export import run_export, ExportConfig

    run_export(
        "Mjlab-DeskRecoveryBlind-MicroDuck",
        ExportConfig(
            checkpoint_file=sys.argv[3],
            onnx_file=sys.argv[4],
            num_envs=1,
            device="cuda:0",
        ),
    )
