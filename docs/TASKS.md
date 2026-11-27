# 任务包与来源

每个任务包包含目标、验收口径、资产清单、版本相关的经验、外部来源和可查询的存档。该包不是统一多任务策略，不会因为勾选任务就自动获得对应技能。

| 任务 | 知识重点 | 本包的历史证据 | 新运行还需 |
| --- | --- | --- | --- |
| 篮球平衡 | 61维观测、14维动作、LSTM状态、BAM执行器、续训恢复 | 真实Coach决策与10次PPO更新记录 | 发布策略、匹配仿真和PPO执行器 |
| 扰动评测 | 施力、策略闭环、重置与终止 | 上游参考Notebook资产盘点 | 指定行走策略与扰动回放入口 |
| 高跷 | 几何、质量、形态对应策略 | 已整理Notebook盘点 | 对应形态模型与专属任务环境 |
| 摆动 | 任务奖励、节奏与幅度、候选对照 | 已整理Notebook盘点 | 摆动checkpoint与评测/续训入口 |
| 球面平衡 | FastSAC、归一化、动作单位、导出 | 已整理Notebook盘点 | MotrixLab环境及模型 |
| 爬梯上桌 | 双技能交接、全回合口径、重复波动 | 15批/960回合的聚合计数、来源哈希及可复算统计 | climber/get-up模型对、场景与冻结评测器 |
| RDK部署 | ONNX/HBM、浮点/BPU对齐、工作站物理 | 已整理Notebook盘点 | 板卡、工具链、匹配HBM与转换/推理入口 |
| 语言导航 | 视觉语言→轨迹→MPC→行走、延迟与停止 | 已整理Notebook盘点 | LightNav-0模型服务、场景和行走策略 |

所有内置案例都标记 `not_a_live_run=true`。调用分析工具只是重新计算已有数据，只有已批准并执行的适配器才能产生新实验。

## 上游归属

- [Datawhale every-embodied](https://github.com/datawhalechina/every-embodied)：MicroDuck任务学习材料与工作流来源。
- [Microduck Playground](https://github.com/Vottivott/microduck-playground)：任务环境、策略及工具链资源之一。
- [Pollen Robotics MicroDuck RL](https://github.com/pollen-robotics/microduck_rl) 与 [MicroDuck](https://github.com/pollen-robotics/microduck)：机器人与基础RL工作。
- [MicroDuck篮球发布模型](https://huggingface.co/HannesVonEssen/microduck-basketball)：篮球任务预训练策略及配套发布资源。
- [LightNav-0](https://github.com/lightorigins/LightNav-0) 与 [模型权重](https://huggingface.co/LightOriginsHQ/LightNav-0)：导航模型和配套模拟器。

模型、上游源代码、Notebook全文、仿真网格和视频不随此平台包重新分发。平台使用自行整理的任务说明、自己的实验聚合结果和来源指纹；取得外部资产时遵守各自许可。

任务6早期展示曾使用2秒窗口，本包96轮案例使用10秒窗口；这两种口径不能合并。模板命令和文档也不等于已经运行验证。
