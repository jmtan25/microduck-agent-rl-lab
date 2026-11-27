# MicroDuck Agent RL Lab

**让 Astra 参与机器人强化学习：提出奖励与超参数方案，连接训练执行、评测和结果反馈。**

[项目视频展示](https://jmtan25.github.io/microduck-agent-rl-lab/) · [八任务接入](docs/TASKS.md) · [GPU 配置](docs/GPU_SETUP.md)

面向 MicroDuck 初学者的本地 Agent 工作台。选择任务、描述目标、连接自己的资源，由 Coach 查阅任务经验、提出实验方案和参数候选；确认实验卡后，执行器运行对应脚本，取回 checkpoint、视频与评测结果，再交给 Coach 评估下一步。

任务工作流覆盖篮球、扰动、高跷、摆动、球面平衡、爬梯、RDK 部署和语言导航。PPO / FastSAC 负责更新机器人策略；Astra 负责实验层面的奖励配置、超参数探索和训练评估。

## 快速启动

需要 macOS 或 Linux、Python 3.11+。本地工作台不依赖 GPU，也无需安装 PyTorch。

```bash
git clone https://github.com/jmtan25/microduck-agent-rl-lab.git
cd microduck-agent-rl-lab
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/microduck-lab serve --open
```

打开终端给出的地址，即可选择任务、检查资源或查看记录。在爬梯任务点击「复算爬梯评测」，可以用 CPU 计算内置案例并下载 JSON；在篮球任务可以查看已完成的训练流程。

服务器运行时，在**另一个终端进入同一仓库目录**执行后续命令。文档统一使用 `.venv/bin/microduck-lab`，无需先激活虚拟环境，也不依赖全局 PATH。

macOS 的 `Start.command` 也可以启动工作台；它是源码启动器，不会安装全局命令。需要命令行接入服务器时，使用上面的安装步骤。

## 连接自己的任务环境

生成八份私有连接配置：

```bash
.venv/bin/microduck-lab profiles --profiles-dir lab-config
```

按 [任务接入表](docs/TASKS.md) 准备对应的代码、环境和模型，把配置里的路径改为自己的路径。然后连接一个任务，例如高跷：

```bash
.venv/bin/microduck-lab connect --task 3 \
  --host my-gpu --profile lab-config/task-03.local.json
```

同一服务器准备好全部任务后，也可以批量连接：

```bash
.venv/bin/microduck-lab connect --task all \
  --host my-gpu --profiles-dir lab-config
```

`my-gpu` 是自己已有的 SSH 配置别名。任务使用不同服务器时，逐项指定对应别名。连接会检查文件、生成版本绑定并验证 SSH 回传；训练、仿真、导航或板端作业仍由实验卡启动。

篮球还提供自动安装入口：

```bash
.venv/bin/microduck-lab connect --task 1 --host my-gpu --bootstrap
```

## Coach 与模型配置

默认配置是 Codex app-server + `gpt-6.2-astra`，推理级别为 `high`。使用已登录的 Codex；可以在本地 `config.json` 中把 `model` 改成自己的 Codex 通道支持的模型标识，平台不锁定 Astra。

```json
{
  "model": "gpt-6.2-astra",
  "effort": "high"
}
```

将这些字段合并到 `~/.local/share/microduck-agent-rl-lab/config.json`，保留已有执行器配置，重启服务后生效。

Coach 可以围绕任务提出奖励权重、学习率与训练轮数的候选方案；每个候选使用独立实验卡和输出目录，再读取实际评测结果进行比较。篮球、高跷与摆动支持动作变化惩罚调整，爬梯起身支持位移惩罚与姿态库配置，FastSAC 支持学习率与训练预算配置。

实验卡写明参数、资源预算和止损。用户批准后才执行；原模型保留，候选模型和结果单独回传。模型与工具边界见 [架构说明](docs/ARCHITECTURE.md)。

## 工作流与产物

| 任务 | 执行路径 | 主要产物 |
| --- | --- | --- |
| 篮球 | 基线 → PPO 续训 → 候选评测 | checkpoint、恢复记录、分种子结果 |
| 扰动 | 行走策略 → 扰动仿真 → 记录 | 回放视频、控制与重置报告 |
| 高跷 | 基线 → PPO 续训 → ONNX → 候选评测 | checkpoint、ONNX、视频与报告 |
| 摆动 | 基线 → 奖励/学习率配置 → PPO → 候选评测 | checkpoint、ONNX、视频与报告 |
| 球面平衡 | 基线 → FastSAC 续训 → ONNX → 候选评测 | checkpoint、ONNX、运行报告 |
| 爬梯 | 双策略评测 → get-up 续训 → 双策略再评测 | get-up checkpoint、ONNX、交接记录 |
| RDK | 上传模型 → 板端推理 → 仿真回传 | 模型哈希、视频与板端报告 |
| 语言导航 | 启动 LightNav → 场景闭环 → 回传并关闭服务 | 视频、预测轨迹、停止与距离记录 |

本地历史保存在 SQLite 中，结果和产物可以下载。已有篮球记录包含 5 轮 PPO 续训及基线、候选各 128 回合的评测；爬梯案例提供三组共 960 回合的数据复算。具体记录见 [篮球流程](docs/GPU_ACCEPTANCE.md)。

## 开发

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/package_release.py
```

CPU 测试覆盖任务配置、命令生成、审批、监督、产物回传与报告。测试不调用模型或 GPU。各执行器使用外部任务环境；接入参数和源码版本见 [八任务接入](docs/TASKS.md)。

`site/` 是独立的静态展示页，本地工作台运行在各自电脑的 `127.0.0.1`。发布前先审阅本地预览，再按 [发布说明](docs/PUBLISHING.md) 操作。

## 来源与许可

个人 Agent 工程项目，主要实现与实验推进由 Coding Agent 完成。任务环境、机器人策略和导航模型来自相应上游项目；本项目负责将它们接入 Agent 工作流。

平台代码采用 Apache-2.0。模型与上游资源遵循原作者许可，来源见 [NOTICE](NOTICE) 和 [视频清单](site/media-manifest.json)。
