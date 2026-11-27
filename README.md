# MicroDuck Agent RL Lab

**把Astra放入MicroDuck的强化学习教学，<br>
让Agent做你的鸭子的好教练。**

[项目视频展示](https://jmtan25.github.io/microduck-agent-rl-lab/) · [跟教练开始实践](docs/COACH_GUIDE.md) · [八任务接入](docs/TASKS.md)

面向 MicroDuck 初学者的强化学习教学与实践平台。围绕八类机器人任务，把 Astra 作为 Agent 教练接入任务理解、奖励设置、参数调整、训练执行和结果解读，让你一边动手，一边理解小鸭子是怎样学会动作的。

你可以直接告诉教练想让鸭子学会什么，或说明卡在哪里。Astra 结合任务资料和已有结果，解释训练要点、提出候选方案；你确认资源预算后，平台调用对应的训练与评测脚本，再把结果交给教练复盘。PPO / FastSAC 更新机器人策略，Astra 提供学习与训练指导。

## 教练会帮你做什么

- **把目标讲清楚：** 这项任务要学什么，已有策略和环境能提供什么，需要关注哪些表现。
- **理解并调整奖励：** 解释奖励项的作用，结合反馈提出权重调整，说明希望观察到的变化。
- **安排参数对照：** 围绕学习率、训练轮数等设置提出候选方案，比较一次练习前后的结果。
- **一起读懂反馈：** 看实际训练记录与评测，解释本轮观察，建议保留当前方案还是安排下一步。

第一次使用可以从 [教练实践指南](docs/COACH_GUIDE.md) 开始。八类任务是可选择的实践入口，你可以按兴趣和现有资源选择。

## 快速启动

需要 macOS 或 Linux、Python 3.11+。本地工作台不依赖 GPU，也无需安装 PyTorch。

```bash
git clone https://github.com/jmtan25/microduck-agent-rl-lab.git
cd microduck-agent-rl-lab
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/microduck-lab serve --open
```

打开终端给出的地址，选择一个任务，把目标或问题写给 Coach。没有连接 GPU 时，可以先查看篮球实践案例，或在爬梯任务复算已有评测；准备好计算资源后，再让教练提出一次实际训练的方案。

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

## Astra 教练与模型配置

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

## 你可以从八类任务里练什么

| 任务 | 练习重点 | 教练如何帮助你 | 技术路径 |
| --- | --- | --- | --- |
| 篮球 | 平衡奖励、动作平滑与扰动恢复 | 解释奖励权重和学习率，安排前后对照 | 基线 → PPO 续训 → 候选评测 |
| 扰动 | 如何评估策略的恢复表现 | 分清扰动、终止、重置与恢复记录 | 行走策略 → 扰动仿真 → 记录 |
| 高跷 | 机器人形态与策略的匹配 | 梳理高度、模型与训练配置，再安排续训 | PPO → ONNX → 回放与评测 |
| 摆动 | 奖励怎样引导动作节奏 | 结合摆动表现讨论奖励与参数候选 | 奖励/参数配置 → PPO → 评测 |
| 球面平衡 | FastSAC、归一化与动作尺度 | 解释接口和参数设置，比较续训结果 | FastSAC → ONNX → 候选评测 |
| 爬梯 | 两个技能怎样交接 | 读交接记录，讨论初始状态与起身训练 | 双策略评测 → get-up 续训 → 再评测 |
| RDK | 策略如何从模型文件走到板端 | 检查模型格式、输入输出与部署条件 | 上传模型 → 板端推理 → 仿真回传 |
| 语言导航 | 高层导航与低层控制的分工 | 解读语言、预测轨迹和停止信息 | LightNav → 场景闭环 → 结果记录 |

每次实践保留训练记录、模型文件和评测，便于回看与比较。篮球案例包含 5 轮 PPO 续训及前后各 128 回合评测，爬梯案例提供三组共 960 回合的数据复算。可以结合 [篮球实践案例](docs/GPU_ACCEPTANCE.md)，认识 Coach 怎样读取和解释一次训练的结果。

## 开发

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/package_release.py
```

CPU 测试覆盖任务配置、命令生成、审批、监督、产物回传与报告。测试不调用模型或 GPU。各执行器使用外部任务环境；接入参数和源码版本见 [八任务接入](docs/TASKS.md)。

`site/` 是独立的静态展示页，本地工作台运行在各自电脑的 `127.0.0.1`。发布前先审阅本地预览，再按 [发布说明](docs/PUBLISHING.md) 操作。

## 来源与许可

个人 Agent 工程项目，主要实现与实验推进由 Coding Agent 完成。任务环境、机器人策略和导航模型来自相应上游项目；本项目将它们接入教练式的教学与实践过程，帮助初学者理解并推进 MicroDuck 强化学习训练。

平台代码采用 Apache-2.0。模型与上游资源遵循原作者许可，来源见 [NOTICE](NOTICE) 和 [视频清单](site/media-manifest.json)。
