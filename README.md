# MicroDuck Agent RL Lab

**选择任务，描述目标，让 Agent 根据证据推进下一步。**

[观看公开视频演示](https://jmtan25.github.io/microduck-agent-rl-lab/) · [GPU接入说明](docs/GPU_SETUP.md) · [实测验收记录](docs/GPU_ACCEPTANCE.md)

本仓库包含两部分：`site/`是任何人可访问的GitHub Pages视频展示页；`src/`是下载后在使用者电脑上运行的真实工作台。`127.0.0.1`表示每位使用者自己的电脑，不影响开源分发。GitHub Pages不运行Python后端，实际训练使用自己的模型账号与GPU。

面向 MicroDuck 初学者的本地任务工作台：把八类任务的接口约定、已有经验、实验记录和执行器整理成 Coach 可调用的工具。用户负责目标与资源授权，Coding Agent 承担主要实现和实验执行。

这是可运行的个人工程原型。它研究的是 **Agent 如何协助机器人 RL 工作流**；没有用 RL 训练大语言模型，也没有训练一个同时掌握八个任务的统一策略。

## 快速启动

需要 macOS 或 Linux、Python 3.11+。基础工作台只使用 Python 标准库，没有 npm 构建或云服务依赖。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/microduck-lab serve --open
```

macOS也可以双击 `Start.command`（需要Python3.11+）。

或直接从源码启动（不安装任何第三方包）：

```bash
PYTHONPATH=src python3 -m microduck_lab.cli serve --open
```

打开终端显示的本地链接，选择任务，点击 **先做 CPU 检查**。即使没有机器人、GPU、模型权重或 Codex，也能检查内置任务约定、重新计算已记录的对照数据并下载运行记录。

链接含本地访问凭证，请勿分享。服务只监听 `127.0.0.1`；不支持直接暴露公网或多人使用。

![工作台截图](docs/workbench.png)

## 已经接通的功能

| 路径 | 当前能力 |
| --- | --- |
| 八任务选择 | 篮球平衡、扰动评测、高跷、摆动、FastSAC球平衡、爬梯上桌、RDK部署、语言导航 |
| CPU检查 | 读取任务包、核查注册资产、查询任务经验、分析存档；真实工具执行，无模型调用 |
| Astra Coach | 通过已安装 Codex 的官方 app-server 接入 ChatGPT 订阅；新会话调用平台工具，结合返回结果生成结构化报告 |
| 实验计划 | 根据管理员注册的执行器和参数约束，生成含命令、资源上限、预期决策与止损条件的不可变实验卡 |
| 执行 | 用户逐卡批准后启动本地或 SSH 命令；独立进程监督超时与取消，结果回写记录，可继续交给 Coach |
| 证据 | SQLite保存运行、工具调用、模型报告、实验卡和结果；记录可下载，服务重启不自动重跑模型或作业 |

八个任务均可检查与分析，**尚未逐一封装成开箱即用的训练服务**。新机器仍需安装任务环境、取得合法模型资产并配置执行器。没有配置的任务会明确显示缺少执行器，不会回放旧视频冒充新执行。

## 开启 Astra

先安装支持 app-server 动态工具的 Codex，并通过 ChatGPT 账号登录。在页面点“检查 Astra 连接”，或运行：

```bash
microduck-lab doctor --check-subscription
```

本版本实测 `codex-cli 0.171.0-alpha.13`、`gpt-6.2-astra`、`high`。协议仍可能变化；兼容性失败会停止，不会换模型或换 API 账单。macOS 自动识别 Codex 桌面应用内的 CLI，也可在配置文件中显式指定路径。

调用前核对 ChatGPT 登录、周窗口和服务端 included usage 标志；工具继续执行前再次核查。子进程移除 API-key 环境变量，不调用购买、reset 或额外额度接口。运行后检查额外余额是否发生变化。**这些是客户端额度检查，不是独立于账号设置的服务端计费锁**；并发使用同一账号也会改变额度。无法确认可用订阅额度时不发起调用。

模型只获得九个有类型约束的任务工具：检查任务、检查环境、查询经验、列出证据、分析证据、列出执行器、起草实验卡、列出真实实验、读取实验结果。批准和执行不是模型工具。模型工作目录为空临时目录，关闭 shell、文件修改、Web、MCP、Apps、记忆和子代理；官方动态工具宿主桥保留开启。

## 接入自己的GPU服务器（v0.2）

已有环境：`microduck-lab connect --host my-gpu --root /srv/my-microduck`。
新环境：`microduck-lab connect --host my-gpu --bootstrap`。
macOS也可双击`ConnectGPU.command`。服务器不能下载模型时，可加`--asset-cache`同步已校验的本地公开资产。

首个真实任务适配器覆盖篮球的基线评测、PPO续训和候选评测，已经实际完成一次5轮工程验收；连接阶段只做CPU验证，后续GPU执行仍需要实验卡确认。连接过程、换机要求和验收状态见[GPU接入说明](docs/GPU_SETUP.md)。

## 配置真实资产与执行器

运行数据默认放在 `~/.local/share/microduck-agent-rl-lab/`，与源码分开。复制 `examples/config.example.json` 到该目录的 `config.json`，修改后重启服务。

```bash
microduck-lab serve --workspace /absolute/path/to/your/microduck --open
```

`--workspace` 用于检查本项目约定的任务资产。上游代码、权重、训练环境和硬件不随本包分发。详见 [任务来源](docs/TASKS.md)、[执行器配置](docs/ADAPTERS.md) 和 [架构与边界](docs/ARCHITECTURE.md)。

`examples/adapter.ssh.example.json` 是明确标注的配置模板，路径和评测包装器需要由部署者配置；它不是已安装的服务器。新执行器先做 CPU 接口检查，再审阅最小 GPU 实验卡。v0.2 已在学校GPU上完成真实训练—评测—文件回传—Astra反馈验收，实际占用约0.071 GPU小时；过程中的回传错误与CPU修复均保留记录。详见[验收报告](docs/GPU_ACCEPTANCE.md)。

## 可复算的历史结果

内置爬梯上桌案例来自96轮冻结模型的三组评测，共960回合：每组256主评测回合，另有64回合同条件重复。成功定义为完整任务中交接后连续站稳10秒，未交接也在主分母内。

| 模型 | 主评测成功 | 成功率 | 额外重复批次（64回合） |
| --- | ---: | ---: | ---: |
| 原模型 parent | 103/256 | 40.23% | 原批次25 → 重复26 |
| 原库续训 C | 95/256 | 37.11% | 20 → 25 |
| 扩库续训 P | 114/256 | 44.53% | 29 → 23 |

P−C 为 +7.42 个百分点，四个评测种子配对 t 区间为 **[−8.48, +23.33]** 个百分点。重复批次排序改变，不能宣称稳定提升。评测种子不能代替训练种子，原128轮实验没有完成；这里记录的是另行冻结的96轮端点。

篮球案例展示历史上模型决策确实推动了10次PPO更新并最终保留原策略，不代表续训优于基线。其余六个案例是带来源哈希的材料盘点，没有将保存输出数量包装成任务成功率。网页上的存档分析不会占用 GPU。

## 发布项目展示页

`site/`包含6段仿真回放、任务切换、Agent工作流、工程验收结果和GitHub源码入口。所有视频已编码为浏览器可播放的H.264 MP4，不需要访问学校服务器。

在仓库 Settings → Pages 中将 Source 设为 **GitHub Actions**，推送到main后，`.github/workflows/pages.yml`仅发布`site/`。操作细节见[发布说明](docs/PUBLISHING.md)。

本地预览发布页：

```bash
python3 -m http.server 8771 --bind 127.0.0.1 --directory site
```

## 开发与验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src
```

测试不需要 Codex 登录，也不调用模型或 GPU。真实模型联调与浏览器结果见 [验证记录](docs/VALIDATION.md)。构建干净的源码ZIP：

```bash
python3 scripts/package_release.py
```

发布脚本使用文件白名单，排除运行数据库、访问凭证、账号信息、原始模型响应、权重和私人工作区。ZIP与哈希写入 `dist/`。

## 项目归属与许可

这是个人 Agent 工程实践：用户提出产品目标和资源边界，主要代码实现、实验推进和审计由 Coding Agent 完成。上游机器人策略、仿真器和导航模型有独立作者，本项目不将它们署为自研。

新平台代码采用 Apache-2.0；来源和边界见 [NOTICE](NOTICE)。不包含第三方训练代码、机器人模型权重或硬件设计。`site/assets/`中的仿真录屏由本项目运行产生，所用上游策略与资产来源见[媒体清单](site/media-manifest.json)。任务资料受 Datawhale MicroDuck 专题、Microduck Playground、Pollen Robotics MicroDuck、篮球发布模型及 LightNav-0 等工作启发。不是这些项目的官方产品。
