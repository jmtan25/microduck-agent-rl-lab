"""Portable task recipes. Importing or planning never imports a simulator."""

from pathlib import Path
import math

TASKS = {
    2: {
        "slug": "perturbation",
        "title": "扰动评测",
        "operations": ["evaluate"],
        "sim": "perturbation",
    },
    3: {
        "slug": "stilts",
        "title": "高跷行走",
        "operations": ["evaluate", "train"],
        "sim": "stilt",
        "registry": "Mjlab-Stilt-Flat-MicroDuck",
    },
    4: {
        "slug": "swing",
        "title": "摆动控制",
        "operations": ["evaluate", "train"],
        "sim": "swing",
        "registry": "Mjlab-SwingPump-MicroDuck",
    },
    5: {
        "slug": "fastsac",
        "title": "球面平衡",
        "operations": ["evaluate", "train"],
        "sim": "ball_balance",
    },
    6: {
        "slug": "ladder",
        "title": "爬梯上桌",
        "operations": ["evaluate", "train"],
        "sim": "ladder",
        "registry": "Mjlab-DeskRecoveryBlind-MicroDuck",
    },
    7: {"slug": "rdk", "title": "RDK 部署", "operations": ["deploy"], "sim": "walking"},
    8: {"slug": "navigation", "title": "语言导航", "operations": ["navigate"]},
}


def number(low, high, default, integer=False):
    return dict(
        type="integer" if integer else "number",
        minimum=low,
        maximum=high,
        default=default,
    )


def parameters(task, operation):
    if operation not in TASKS[task]["operations"]:
        raise ValueError("Operation does not belong to task")
    props = {"seed": number(0, 2**31 - 1, 42, True)}
    if task == 6:
        props["seed"]["description"] = (
            "Full-sequence evaluation seed; the preserved get-up training recipe uses seed 273."
        )
    if task == 8:
        props.update(
            scene={
                "type": "string",
                "enum": ["official_apartment", "living_room", "corridor"],
                "default": "corridor",
            },
            seconds=number(2, 120, 24),
        )
    elif task == 6:
        props.update(seconds=number(10, 120, 30), num_envs=number(1, 256, 64, True))
    else:
        props["steps"] = number(50, 6000, 500, True)
    if task == 3:
        props["stilt_height_cm"] = {
            "type": "number",
            "enum": [25, 200],
            "minimum": 25,
            "maximum": 200,
            "default": 25,
        }
    if operation == "train":
        props.update(
            iterations=number(1, 500, 5, True), num_envs=number(1, 1024, 64, True)
        )
        if task in (3, 4, 5):
            props["learning_rate"] = number(1e-7, 1e-3, 1e-5)
        if task in (3, 4):
            props["action_rate_weight"] = number(-2, 0, -0.02 if task == 3 else -0.03)
        if task == 6:
            props["travel_cost"] = number(0, 10, 0)
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def validate_parameters(task, operation, values):
    schema = parameters(task, operation)
    if set(values) != set(schema["properties"]):
        raise ValueError("Provide exactly the recipe parameters")
    for name, rule in schema["properties"].items():
        v = values[name]
        if rule["type"] in ("integer", "number"):
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError("Non-finite/non-numeric " + name)
            if rule["type"] == "integer" and type(v) is not int:
                raise ValueError("Integer required: " + name)
            if not rule["minimum"] <= v <= rule["maximum"]:
                raise ValueError("Out of bounds: " + name)
        elif not isinstance(v, str):
            raise ValueError("String required: " + name)
        if "enum" in rule and v not in rule["enum"]:
            raise ValueError("Unsupported value: " + name)
    return values


def defaults(task, operation):
    return {
        k: v["default"] for k, v in parameters(task, operation)["properties"].items()
    }


def profile_example(task):
    base = "/srv/microduck"
    p = {
        "task_id": task,
        "python": base + "/.venv/bin/python",
        "operations": TASKS[task]["operations"],
    }
    if task != 8:
        p["playground_root"] = base + "/topic/02-可运行代码/microduck-playground-stilts"
    if task in (2, 3, 4, 5):
        p["onnx"] = base + "/models/" + TASKS[task]["slug"] + "/policy.onnx"
    if task in (3, 4):
        p.update(
            source_repo=base + "/playground",
            checkpoint=base + "/models/" + TASKS[task]["slug"] + "/checkpoint.pt",
        )
    if task == 5:
        p.update(
            python=base + "/MotrixLab/.venv/bin/python",
            motrix_root=base + "/MotrixLab",
            checkpoint=base + "/models/fastsac/checkpoint.pt",
        )
    if task == 6:
        p.update(
            official_root=base + "/playground/experiments/desk-climb",
            climber_onnx=base + "/models/ladder/climber.onnx",
            getup_onnx=base + "/models/ladder/getup.onnx",
            checkpoint=base + "/models/ladder/getup.pt",
            train_bank=base
            + "/playground/experiments/desk-climb/training/train-bank.npz",
        )
    if task == 7:
        p.update(
            hbm=base + "/models/rdk/walking.bin",
            board_host="192.0.2.20",
            board_port=8765,
            board_control_port=8766,
        )
    if task == 8:
        p.update(
            python=base + "/env-sim/bin/python",
            gpu_memory_utilization=0.7,
            lightnav_root=base + "/LightNav-0",
            lesson_root=base + "/topic/02-可运行代码/lightnav-learning",
            model_env=base + "/env-lightnav",
            model_path=base + "/models/LightNav-0",
            robot_model=base
            + "/playground/src/mjlab_microduck/robot/microduck/robot_allcollisions.xml",
            walking_policy=base + "/models/walking/alpha_walking.onnx",
            model_port=8050,
        )
    return p


def validate_profile(p):
    task = p.get("task_id")
    if type(task) is not int or task not in TASKS:
        raise ValueError("Expected task_id 2..8")
    allowed = set(profile_example(task))
    if set(p) - allowed:
        raise ValueError("Unknown profile keys: " + ",".join(sorted(set(p) - allowed)))
    ops = p.get("operations", TASKS[task]["operations"])
    if (
        not isinstance(ops, list)
        or not ops
        or len(set(ops)) != len(ops)
        or any(x not in TASKS[task]["operations"] for x in ops)
    ):
        raise ValueError("Invalid operations")
    required = set(profile_example(task)) - {"operations"}
    if "train" not in ops:
        required -= {"checkpoint", "source_repo", "train_bank"}
    if not required <= set(p):
        raise ValueError("Missing profile keys: " + ",".join(sorted(required - set(p))))
    for key in required - {
        "task_id",
        "board_host",
        "board_port",
        "board_control_port",
        "model_port",
        "gpu_memory_utilization",
    }:
        value = p[key]
        if (
            not isinstance(value, str)
            or not Path(value).is_absolute()
            or "\x00" in value
        ):
            raise ValueError("Absolute path required: " + key)
    if task == 8 and (
        type(p["gpu_memory_utilization"]) not in (int, float)
        or not 0.1 <= p["gpu_memory_utilization"] <= 0.95
    ):
        raise ValueError("gpu_memory_utilization must be between 0.1 and 0.95")
    for key in ("board_port", "board_control_port", "model_port"):
        if key in p and (type(p[key]) is not int or not 1024 <= p[key] <= 65535):
            raise ValueError("Invalid port: " + key)
    if task == 7 and (
        not isinstance(p["board_host"], str)
        or any(c in p["board_host"] for c in "\n\r\x00 /")
    ):
        raise ValueError("Invalid board host")
    return {**p, "operations": ops}


def inputs(p):
    """Paths hashed by the CPU preflight and verified again before execution."""
    p = validate_profile(p)
    task = p["task_id"]
    paths = {}
    trees = {}

    def file(key, path):
        paths[key] = str(path)

    if task != 8:
        pg = Path(p["playground_root"])
        trees["playground"] = str(pg / "src")
        # Include script dependencies and robot geometry, not just the entry point.
        trees["scripts"] = str(pg / "scripts")
    if task in (2, 3, 4):
        file("simulator", pg / "scripts/gpu_inloop_video.py")
        file("onnx", p["onnx"])
    if task in (3, 4) and "train" in p["operations"]:
        trees["training_source"] = str(Path(p["source_repo"]) / "src")
        file("checkpoint", p["checkpoint"])
    if task == 5:
        file("simulator", pg / "scripts/motrix_gpu_inloop_video.py")
        file("motrix_runner", pg / "scripts/motrix_runner.py")
        file("onnx", p["onnx"])
        trees["motrix_scripts"] = str(Path(p["motrix_root"]) / "scripts")
        trees["motrix_configs"] = str(Path(p["motrix_root"]) / "configs")
        for package in (
            "motrix_rl",
            "motrix_env_core",
            "motrix_envs",
            "motrix_env_motrixsim",
            "motrix_deploy",
            "motrix_deploy_tasks",
        ):
            trees[package] = str(Path(p["motrix_root"]) / package)
        if "train" in p["operations"]:
            file("checkpoint", p["checkpoint"])
    if task == 6:
        file("simulator", pg / "scripts/bpu_official_ladder_pair_video.py")
        file("climber", p["climber_onnx"])
        file("getup", p["getup_onnx"])
        trees["official_source"] = str(Path(p["official_root"]) / "source/src")
        trees["official_scripts"] = str(Path(p["official_root"]) / "source/scripts")
        trees["recipe"] = str(Path(p["official_root"]) / "training")
        if "train" in p["operations"]:
            file("checkpoint", p["checkpoint"])
            file("train_bank", p["train_bank"])
    if task == 7:
        file("simulator", pg / "scripts/bpu_inloop_video.py")
        file("hbm", p["hbm"])
        transform = Path(p["hbm"]).with_suffix(".input_transform.json")
        if transform.is_file():
            file("input_transform", transform)
    if task == 8:
        trees["lightnav_demo"] = str(Path(p["lightnav_root"]) / "mujoco_demo")
        trees["lesson"] = p["lesson_root"]
        file("lesson_entry", Path(p["lesson_root"]) / "lightnav_lesson.py")
        file("server", Path(p["model_env"]) / "bin/lightnav-serve")
        file("robot_model", p["robot_model"])
        file("walking_policy", p["walking_policy"])
        trees["robot_assets"] = str(Path(p["robot_model"]).parent)
        trees["navigation_model"] = p["model_path"]
    return paths, trees


def evaluation_command(p, values, output, candidate=None):
    """Build an actual upstream CLI, with all assets and outputs explicit."""
    task = p["task_id"]
    out = Path(output)
    py = p["python"]
    pg = Path(p.get("playground_root", "/"))
    if task in (2, 3, 4):
        argv = [
            py,
            str(pg / "scripts/gpu_inloop_video.py"),
            "--task",
            TASKS[task]["sim"],
            "--onnx",
            candidate or p["onnx"],
            "--output",
            str(out / "video.mp4"),
            "--steps",
            str(values["steps"]),
            "--seed",
            str(values["seed"]),
            "--physics-device",
            "cuda:0",
        ]
        if task == 3:
            argv += ["--stilt-height-cm", str(values["stilt_height_cm"])]
    elif task == 5:
        argv = [
            py,
            str(pg / "scripts/motrix_runner.py"),
            "video",
            str(pg / "scripts/motrix_gpu_inloop_video.py"),
            "--onnx",
            candidate or p["onnx"],
            "--output",
            str(out / "video.mp4"),
            "--steps",
            str(values["steps"]),
            "--seed",
            str(values["seed"]),
        ]
    elif task == 6:
        argv = [
            py,
            str(pg / "scripts/bpu_official_ladder_pair_video.py"),
            "--backend",
            "gpu",
            "--official-root",
            p["official_root"],
            "--climber-onnx",
            p["climber_onnx"],
            "--getup-onnx",
            candidate or p["getup_onnx"],
            "--output",
            str(out / "video.mp4"),
            "--seconds",
            str(values["seconds"]),
            "--num-envs",
            str(values["num_envs"]),
            "--record-env",
            "0",
            "--seed",
            str(values["seed"]),
            "--physics-device",
            "cuda:0",
        ]
    elif task == 7:
        argv = [
            py,
            str(pg / "scripts/bpu_inloop_video.py"),
            "--task",
            "walking",
            "--bpu-host",
            p["board_host"],
            "--bpu-port",
            str(p["board_port"]),
            "--hbm",
            p["hbm"],
            "--output",
            str(out / "video.mp4"),
            "--steps",
            str(values["steps"]),
            "--seed",
            str(values["seed"]),
            "--physics-device",
            "cpu",
        ]
    else:
        raise ValueError("Navigation uses the managed service worker")
    return argv
