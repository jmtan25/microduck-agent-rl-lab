# 执行器配置

执行器是管理员信任的固定命令模板。模型只能填写严格参数，起草卡片；用户点击确认之后才会执行。所有执行器（包括CPU测试）走相同审批链。

## 先验证CPU执行通路

在源码根目录执行下面的配置脚本，只创建文件，不启动作业：

```bash
python3 scripts/configure_cpu_fixture.py --data-dir /tmp/microduck-fixture
PYTHONPATH=src python3 -m microduck_lab.cli serve --data-dir /tmp/microduck-fixture --port 8769
```

在篮球页要求 Coach“检查执行器，并为cpu-transport-check起草一张连通测试卡，参数为空，最长30秒；这不是机器人评测”。审阅并确认后，测试程序会写出 `kind=transport_fixture` 的结果。它仅验证执行链路，不报告成功率、不调用GPU。

## 注册自己的任务脚本

将执行器对象加入私有 `config.json` 的 `adapters` 数组。必须包含：

| 字段 | 约定 |
| --- | --- |
| id / task_id / title | 唯一标识、绑定任务、用户可读名称 |
| transport | local 或 ssh |
| argv / cwd | 绝对可执行路径、参数数组、绝对工作目录；不通过shell |
| parameters | 严格JSON对象schema；数值有上下限，字符串必须是枚举 |
| max_seconds / gpus | 单卡时限上限及GPU数量；卡片会进一步确定本次预算 |
| source_files | 可选，本地审阅副本的绝对路径；批准时重新核对哈希 |
| env | 仅允许CUDA_VISIBLE_DEVICES、OMP_NUM_THREADS、MUJOCO_GL、PYTHONPATH |
| result_contract | 任务结果文件应包含的字段和成功口径 |

占位符必须独占一个argv项，例如 `"--seed", "{seed}"`。禁止自由路径或命令字符串参数；模型只能选择预先登记的模型ID。模型ID到实际权重路径的映射保存在可信包装器中。

任务脚本通过环境变量 `MICRODUCK_JOB_DIR` 获取新作业目录，并在其中写 `result.json`。建议格式：

```json
{
  "schema_version": 1,
  "kind": "robot_evaluation",
  "metric_definition": "full_episode_handoff_stable_10_seconds",
  "checkpoint_sha256": "...",
  "source_sha256": "...",
  "seed": 123456,
  "successes": 20,
  "episodes": 64,
  "switches": 50,
  "training_updates": 0
}
```

stdout/stderr保留在作业目录。退出码0只表示程序完成，不能自动解释成机器人任务成功。数据文件最大1 MiB；大轨迹与视频另存并在结果中引用。

## SSH

篮球无需编写评测包装器：使用仓库内的 `microduck_lab.remote.basketball_job`，由 `connect` 命令上传并登记。远端路径示例见 `examples/basketball.remote.example.json`，完整步骤见 [GPU 接入](GPU_SETUP.md)。以下约定用于另行开发其它任务的 SSH 执行器。

- `host` 推荐使用自己的SSH配置别名和密钥；密码不写入配置。
- `python` 为远端环境中的绝对Python路径，`remote_root`为新建作业目录所在的绝对路径。
- 平台通过SSH标准输入发送监督程序与已批准请求，启动独立监督进程，然后读取状态文件。
- 监督程序在远端执行卡片的期限；断开网页或SSH连接不解除该期限。
- 启动状态不确定时不重复启动。用卡片ID定位远端目录，检查status.json与进程，再决定恢复。不要删除尚未处理的unknown记录来强行重试。
- 本地source_files只能锁定审阅副本；远端任务包装器仍应报告并核对实际运行代码与checkpoint哈希。

## 接入现有八任务

本版本已整理每个任务的知识与验收要求。训练环境和脚本入口按任务分别配置：篮球用发布模型配套PPO续训链；高跷、摆动用各自任务ID；球平衡用MotrixLab FastSAC；爬梯使用climber/get-up双模型；部署与导航主要是推理/接口流程。

不要将历史协议中固定的种子列表、输出目录或冻结评测文件直接作为可变生产执行器。将现有脚本包成只接受经审阅参数的入口，写入独立新目录，保留代码/权重/指标版本。先验证CPU契约，再为首次GPU验证单独生成实验卡。

## 注册自己的模型和场景资产

在私有config.json中添加assets数组，并配置workspace_root。路径必须在该工作区内，例如：

```json
{
  "workspace_root": "/absolute/path/to/microduck",
  "assets": [
    {"task_id": 1, "id": "basketball-policy", "relative_path": "artifacts/basketball/policy.onnx", "kind": "onnx"},
    {"task_id": 6, "id": "getup-checkpoint", "relative_path": "models/getup.pt", "kind": "checkpoint"}
  ]
}
```

Coach检查这些注册文件的存在性、字节数和SHA-256；不会反序列化checkpoint，也不会自动运行模型。完整接口与数值一致性检查仍需可信的任务执行器。这里的JSON是要合并进已有配置的片段，不应覆盖其它配置。
