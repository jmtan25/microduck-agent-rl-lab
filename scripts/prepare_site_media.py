"""Optional maintainer tool: encode existing experiment recordings, no simulation/training.
The checked-in site/assets files are sufficient for normal Pages publishing.
"""

import argparse, hashlib, json, re, shutil, subprocess
from pathlib import Path

SPECS = [
    (
        "basketball",
        1,
        "篮球平衡",
        "BASKETBALL BALANCE",
        "outputs/task1/basketball_carry_seed101.mp4",
        "outputs/task1/basketball_carry_seed101.json",
        "保留 LSTM 状态，在自由篮球上持续平衡。",
        "MuJoCo · 30 秒",
        "已有预训练策略的单种子回放；非本轮 Agent 续训的效果演示。",
        2,
    ),
    (
        "stilts",
        3,
        "高跷行走",
        "STILTS LOCOMOTION",
        "task3_20261019/results/notebook_release/outputs/gpu_videos/stilt_gpu_latest.mp4",
        "task3_20261019/results/notebook_release/outputs/gpu_videos/stilt_gpu_latest.json",
        "让策略、形态和执行器配置保持一致。",
        "25 cm 高跷 · 10 秒",
        "已有任务专属模型；此段 500 个控制步没有重置。",
        3,
    ),
    (
        "swing",
        4,
        "摆动控制",
        "SWING CONTROL",
        "task4_20261020/results/notebook_release/outputs/gpu_videos/swing_gpu_latest.mp4",
        "task4_20261020/results/notebook_release/outputs/gpu_videos/swing_gpu_latest.json",
        "观察周期动作、摆动幅度与任务反馈。",
        "任务专属策略 · 10 秒",
        "历史仿真回放；不表示当前平台已提供该任务的一键训练。",
        4,
    ),
    (
        "ball-balance",
        5,
        "球面平衡",
        "FASTSAC BALANCE",
        "task5_20261022/results/fullscale_20s/video_seed101.mp4",
        "task5_20261022/results/fullscale_20s/video_seed101.json",
        "FastSAC 策略驱动球面上的动态平衡。",
        "MotrixLab · 20 秒",
        "固定 seed 101 的完整回放，无重置；使用独立于篮球 PPO 的模型与接口。",
        4,
    ),
    (
        "ladder",
        6,
        "爬梯上桌",
        "SKILL HANDOFF",
        "task6_20261026/results/gpu_physics/seed123.mp4",
        "task6_20261026/results/gpu_physics/seed123.json",
        "从攀爬到起身，观察两套策略如何交接。",
        "双策略 · 30 秒",
        "seed 123、环境 17 的一次成功回放，记录站稳 17.06 秒；不替代全回合统计。",
        8,
    ),
    (
        "navigation",
        8,
        "语言导航",
        "LANGUAGE NAVIGATION",
        "task8_20261031/improvement_20261101/runs/verified_corridor_r1/corridor_latest.mp4",
        "task8_20261031/improvement_20261101/runs/verified_corridor_r1/corridor_report.json",
        "“沿着走廊走到盆栽旁，然后停下。”",
        "LightNav-0 + MPC",
        "使用已有导航与行走模型。按仿真时间播放，推理期间暂停仿真；该次末端距目标约 0.42 米。",
        8,
    ),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def encode(ffmpeg, source, target, start=None, duration=None):
    args = [ffmpeg, "-y", "-loglevel", "error"]
    if start is not None:
        args += ["-ss", str(start)]
    args += ["-i", str(source)]
    if duration is not None:
        args += ["-t", str(duration)]
    args += [
        "-map",
        "0:v:0",
        "-an",
        "-map_metadata",
        "-1",
        "-vf",
        "fps=30,scale='min(960,iw)':-2,setsar=1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    subprocess.run(args, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-workspace", required=True)
    p.add_argument("--ffmpeg")
    a = p.parse_args()
    ffmpeg = a.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    source_root = Path(a.source_workspace).expanduser().resolve()
    repo = Path(__file__).absolute().parents[1]
    out = repo / "site/assets"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (
        slug,
        task,
        title,
        english,
        video,
        report,
        desc,
        badge,
        note,
        poster_time,
    ) in SPECS:
        src = source_root / video
        report_file = source_root / report
        if not src.is_file() or not report_file.is_file():
            raise ValueError("Missing source for " + slug)
        target = out / (slug + ".mp4")
        encode(ffmpeg, src, target)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-ss",
                str(poster_time),
                "-i",
                str(target),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out / (slug + ".jpg")),
            ],
            check=True,
        )
        probe = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", str(target)], text=True, capture_output=True
        )
        duration = re.search(r"Duration: ([0-9:.]+)", probe.stderr).group(1)
        rows.append(
            {
                "id": slug,
                "task_id": task,
                "title": title,
                "english": english,
                "description": desc,
                "badge": badge,
                "note": note,
                "video": "assets/" + target.name,
                "poster": "assets/" + slug + ".jpg",
                "duration": duration,
                "speed": 1,
                "audio": False,
                "source_sha256": sha(src),
                "report_sha256": sha(report_file),
                "published_sha256": sha(target),
                "bytes": target.stat().st_size,
                "provenance": "Project-recorded simulation footage; existing task policies, not newly generated at page visit.",
            }
        )
    encode(ffmpeg, source_root / SPECS[0][4], out / "hero.mp4", start=4, duration=12)
    shutil.copy2(out / "basketball.jpg", out / "hero.jpg")
    (repo / "site/media-manifest.json").write_text(
        json.dumps(
            {
                "kind": "curated_recordings",
                "not_live_execution": True,
                "selection_note": "Representative recorded episodes, not a random sample or aggregate success-rate claim.",
                "videos": rows,
                "hero": {
                    "video": "assets/hero.mp4",
                    "source": "basketball",
                    "source_start_seconds": 4,
                    "clip_seconds": 12,
                    "speed": 1,
                    "sha256": sha(out / "hero.mp4"),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(
        "Prepared",
        len(rows),
        "full recordings + one hero excerpt;",
        round(sum(p.stat().st_size for p in out.glob("*.mp4")) / 1024**2, 2),
        "MiB video",
    )


if __name__ == "__main__":
    main()
