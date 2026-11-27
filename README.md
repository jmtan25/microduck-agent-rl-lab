# MicroDuck Agent RL Lab

**一个可以在本地复算案例、连接 GPU 推进篮球训练的 MicroDuck 工作台。**

[公开演示页](https://jmtan25.github.io/microduck-agent-rl-lab/) · [篮球训练记录](docs/GPU_ACCEPTANCE.md) · [GPU 接入](docs/GPU_SETUP.md)

先用 CPU 复算爬梯评测，得到三组成绩、分种子对比和 JSON。然后查看一次篮球 PPO 续训的完整记录，或连接自己的 GPU，让 Coach 根据目标提出实验卡、在你批准后执行并读取结果。

## 从克隆到第一份结果

需要 macOS 或 Linux、Python 3.11+。下面的路径不需要 GPU、机器人、Codex 账号或模型权重。

```bash
git clone https://github.com/jmtan25/microduck-agent-rl-lab.git
cd microduck-agent-rl-lab
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/microduck-lab serve --open
```

打开终端给出的地址，点击 **复算爬梯评测**。页面会显示：

| 冻结模型 | 主评测成功 | 成功率 |
| --- | ---: | ---: |
| 原模型 parent | 103/256 | 40.23% |
| 原库续训 C | 95/256 | 37.11% |
| 扩库续训 P | 114/256 | 44.53% |

还会生成分种子图、同条件重复结果，并提供 **下载运行记录** 按钮。数据来自已完成的 960 回合评测；点击复算只重算统计，不重新仿真，也不解释自然语言目标。

P−C 是 +7.42 个百分点，但四个评测种子的配对 t 区间为 [−8.48, +23.33] 个百分点。同条件重复也改变了排序，当前不能宣称扩库带来稳定收益。成功口径是全回合中交接后连续站稳 10 秒，未交接仍计入分母；主评测与重复批次分开报告。

![本地工作台](docs/workbench.jpg)

命令行也可以直接导出结果。在另一个终端进入仓库目录后运行：

```bash
.venv/bin/microduck-lab recompute --output handoff96.json
```

服务只监听本机 `127.0.0.1`，每个人启动自己的实例。访问凭证在终端链接中；运行记录存到 `~/.local/share/microduck-agent-rl-lab/`。macOS 的 `Start.command` 是另一种源码启动方式，**不会安装命令行程序**；后续需要 `doctor`、`connect` 等命令时，使用上面的虚拟环境安装路径。

## 再看篮球训练如何完成

在工作台选择 **篮球训练流程 → 展开训练记录**，可以依次查看已完成的实验卡、基线评测、PPO 续训、候选评测、文件回传和结果复核。这是历史记录回放，打开它不会调用模型或 GPU。

实际验收做了 **5 轮 PPO 续训**，基线和候选在同一批 10 秒评测中均为 **128/128**。训练完成后曾发生文件回传失败；修复后只补传了已有 checkpoint 和结果，没有重新训练。详见 [GPU 验收记录](docs/GPU_ACCEPTANCE.md)。该案例验证执行链路，未证明策略提升。

## 哪些任务现在能做

| 入口 | 本仓库提供的能力 |
| --- | --- |
| 爬梯上桌 | 内置评测数据的 CPU 复算、图表和 JSON 下载 |
| 篮球 | 历史训练记录；连接自己的环境后可用 Coach 推进基线评测、PPO 续训、候选评测 |
| 扰动、高跷、摆动、球面平衡、端侧部署、语言导航 | 视频或资料入口、任务接口约定；没有附带训练适配器 |

六段视频展示已有任务策略的代表性仿真回放。上游代码、机器人模型与权重需要另行取得，具体来源见 [任务资料](docs/TASKS.md) 和 [视频来源清单](site/media-manifest.json)。

## 连接自己的 GPU 与 Coach

先完成上面的本地安装。Coach 需要已通过 ChatGPT 账号登录、支持动态工具的 Codex，以及可使用 `gpt-6.2-astra` 的账号。实测 CLI 版本为 `0.171.0-alpha.13`；其他版本兼容性未保证。页面的登录与额度检查只检查订阅状态，**不验证所需模型能否启动**。

在另一个终端进入仓库目录：

```bash
.venv/bin/microduck-lab doctor --check-subscription
.venv/bin/microduck-lab connect --host my-gpu --bootstrap
```

`my-gpu` 替换为自己的 SSH 配置别名。连接阶段安装锁定环境并做 CPU 通信检查，不启动训练；已有环境可使用 `--root` 或 [仓库自带的远端路径示例](examples/basketball.remote.example.json)。完整步骤见 [GPU 接入说明](docs/GPU_SETUP.md)。

连接通过后，在篮球页打开 **连接自己的 GPU 与 Coach**，填写目标。模型使用受限工具读取资源和结果、提出实验卡。你核对参数、GPU 预算与止损条件并批准后，平台才启动作业；完成后取回 checkpoint 与报告，交给模型复核。

执行器权限、故障恢复和订阅检查边界见 [架构文档](docs/ARCHITECTURE.md)；注册自己的路径与任务脚本见 [执行器配置](docs/ADAPTERS.md)。平台没有用 RL 训练大语言模型，也没有训练统一的八任务策略。

## 开发与发布

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/package_release.py
```

这些检查不调用模型或 GPU。[验证记录](docs/VALIDATION.md) 区分 CPU 测试、实际 GPU 验收与尚未验证的环境。`site/` 是独立的 GitHub Pages 展示页，只托管静态内容；部署方式见 [发布说明](docs/PUBLISHING.md)。

## 参与与来源

这是个人 Agent 工程实践：用户提出产品目标和资源边界，主要代码实现、实验推进与审计由 Coding Agent 完成。本项目整理任务资源，连接 Coach、执行器与结果记录；上游策略、仿真器和导航模型属于原作者，不署为自研。

平台新代码采用 Apache-2.0。第三方来源与许可边界见 [NOTICE](NOTICE)，不含第三方权重或硬件设计。项目不是任何上游项目的官方产品。
