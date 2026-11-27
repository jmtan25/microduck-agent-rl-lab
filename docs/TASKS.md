# 八任务实践与连接配置

按兴趣和资源选择一个任务。每个任务既是一次机器人实践，也是理解奖励、策略、训练或部署的具体场景。学习提问示例见 [教练实践指南](COACH_GUIDE.md)，下表保留实际接入所需的资源与入口。

本地执行 `microduck-lab profiles` 生成 `task-01.local.json` 至 `task-08.local.json`。这些文件只描述你自己的环境位置，不包含凭证；不要把自己的配置提交到仓库。SSH 用户、端口和跳板机放在自己的 SSH config 中。

## 资源与入口

| 编号 | 环境与资源 | 适配器调用 |
| --- | --- | --- |
| 1 篮球 | 发布模型的 Python 3.12 环境、源码包与完整 PPO checkpoint | `basketball_pipeline.py`：基线、PPO、候选 |
| 2 扰动 | 任务代码、MuJoCo/mjlab/CUDA 环境、行走 ONNX | `gpu_inloop_video.py --task perturbation` |
| 3 高跷 | 高跷 PPO checkpoint 与匹配 ONNX、训练源码、任务回放脚本 | PPO runner、ONNX exporter、`--task stilt` |
| 4 摆动 | 摆动 PPO checkpoint 与匹配 ONNX、训练源码、任务回放脚本 | PPO runner、ONNX exporter、`--task swing` |
| 5 球面平衡 | MotrixLab FastSAC 环境、完整 checkpoint 与匹配 ONNX | `motrix_runner.py` → train/export/video |
| 6 爬梯 | desk-climb 源码与 training 配方、climber/get-up ONNX、get-up checkpoint 和训练姿态库 | 双策略回放、`train_getup.py`、官方 exporter |
| 7 RDK | 工作站的任务环境、walking HBM；板端已运行配套控制/推理服务 | upload_and_switch → `bpu_inloop_video.py` |
| 8 导航 | LightNav-0 模型环境、MuJoCo 场景环境、模型权重、机器人 XML 与行走 ONNX | 受监督的 lightnav-serve → lightnav_lesson 场景闭环 |

`python` 是实际运行该任务的解释器。Task 5 应指向 MotrixLab 环境；Task 8 指向仿真环境，`model_env` 单独指向 LightNav 模型环境。两者可以位于同一 GPU 服务器。

`playground_root` 指向 Datawhale 任务材料里的 `02-可运行代码/microduck-playground-stilts`；`source_repo` 是训练对应的 Microduck Playground checkout。二者职责不同。连接时会检查入口脚本是否存在，并对源文件与模型建立哈希绑定。

## 按任务连接

在仓库根目录执行，例如：

```bash
.venv/bin/microduck-lab profiles --profiles-dir lab-config
# 编辑 lab-config/task-03.local.json 中的路径
.venv/bin/microduck-lab connect --task 3 --host my-gpu --profile lab-config/task-03.local.json
```

`operations` 控制登记哪些工作流。例如只需要回放时，高跷配置可写 `"operations": ["evaluate"]`，无需提供续训 checkpoint。准备好训练资源后改为 `["evaluate", "train"]` 并重新连接。连接本身不启动任务计算。

每项任务可以绑定不同 SSH 主机。八项都位于同一服务器时，可以用 `connect --task all --host my-gpu --profiles-dir lab-config` 依次登记。正在执行或状态未明的作业会阻止替换其配置。

## 训练参数

- 篮球：PPO 轮数、学习率、动作变化惩罚；基线和候选保持同一评测设置。
- 高跷与摆动：PPO 轮数、环境数、学习率、`action_rate_l2` 权重。匹配该奖励项的自动课程会停用，避免覆盖显式权重；高跷训练/回放采用相同的高度及 0.5 支撑混合设置。
- FastSAC：学习率和训练预算。恢复时在独立 checkpoint 副本上应用优化器学习率，保留原文件；训练后再核对实际优化器学习率。
- 爬梯 get-up：续训轮数、环境数、位移惩罚和训练姿态库。保留上游配方的学习率 1e-6、训练种子 273 与冻结归一化；`seed` 参数控制前后双策略评测种子。

调参产生新候选，评测报告保留任务原本的指标。运行完成与机器人达到目标是不同字段；不会用进程退出码生成虚构成功率。

## RDK 与导航

RDK 的 `board_host`、控制端口和推理端口由你配置。部署流程发送所选 HBM 及可选的 `.input_transform.json`，核对板端返回的模型哈希，再运行仿真闭环。不会通过 SSH 终止板端上其它程序，也不会操控实体机器人的电机。

导航工作流使用配置的空闲模型端口，启动自己的 LightNav 子进程并等待就绪；结束、失败或超时后清理本次启动的服务。已占用端口会被拒绝，不接管已有监听器。输出包含实际模型预测、轨迹和终止原因。

## 对照源码版本

适配时核对的入口来自以下源码快照。接入其它版本时，连接检查会记录该版本文件哈希；API 或命令参数发生变化时需要相应调整。

- [Datawhale 任务代码](https://github.com/datawhalechina/every-embodied/tree/87781597b03916570e2f5c74e8ea29f7ab866539/16-专题组队学习/05-MicroDuck运动策略与任务开发专题)：通用回放与 RDK 入口。
- [高跷/摆动训练源码](https://github.com/Vottivott/microduck-playground/tree/c5fcc50219fef01ac9931d0079c583ccbb29b689)。
- [MotrixLab](https://github.com/Motphys/MotrixLab/tree/e3496b71eb008b37f41931bfc34caa8f15a69520)：FastSAC 配置和训练/导出接口。
- [爬梯配方](https://github.com/Vottivott/microduck-playground/tree/f010ef1cefcad49c05c20a4a78f840af83a643b9/experiments/desk-climb)：含几何、训练姿态库和续训入口。
- [导航任务代码](https://github.com/datawhalechina/every-embodied/tree/4b8ed144fbf5b385093a28b594e9bc069aebec75/16-专题组队学习/05-MicroDuck运动策略与任务开发专题)、[LightNav-0](https://github.com/lightorigins/LightNav-0)。模型版本见 [媒体来源](../site/media-manifest.json)。

源代码与模型按上游说明安装；平台不复制第三方权重。新增适配器通过 CPU 配置、命令与回传合约检查，真实设备执行保留为用户批准的实验。
