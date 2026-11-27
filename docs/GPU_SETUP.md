# 为教练的实践方案连接 GPU

Astra 提出训练方案后，需要由你的计算资源完成实际训练与评测。本页帮助你把 GPU 接到工作台，让教学中的参数讨论能够落到一次具体练习。

本页说明篮球自动安装与接入。其它任务使用配套连接配置，见 [八任务接入](TASKS.md)。

以下命令均在已按 README 安装的仓库根目录执行，不依赖 shell 激活。

连接只准备环境并进行CPU通信验证，不会启动训练。实际流程仍是：Coach起草实验卡 → 用户确认 → 基线评测 → PPO续训 → 候选评测 → 校验与下载产物 → Astra自动复核。

## 最少需要什么

- 本地安装本平台，能通过SSH密钥登录自己的服务器。端口、跳板机、用户名等使用自己的SSH配置别名。
- 远端为Linux NVIDIA环境，有正常的`nvidia-smi`与`python3`。
- 篮球运行环境固定Python3.12；依赖来自公开模型发布包的uv.lock。平台Web端仍可使用Python3.11+。
- 首次安装建议预留15GiB以上空闲空间；模型和源码约75MB，其余为Python、PyTorch和仿真依赖。

macOS可以双击根目录的`ConnectGPU.command`，按提示填写SSH别名及已有任务目录。也可以用下面的一条命令。

## 已经有篮球任务环境

约定目录如下：

```text
/srv/my-microduck/
  .venv/bin/python
  vendor/basketball-release/src/mjlab_microduck/...
  artifacts/basketball/checkpoint.pt
```

```bash
.venv/bin/microduck-lab connect --host my-gpu --root /srv/my-microduck
```

非标准布局可复制 `examples/basketball.remote.example.json` 为 `basketball.local.json`，按自己的服务器路径修改，无需改 Python 代码：

```json
{
  "python": "/srv/my-env/bin/python",
  "source_repo": "/srv/basketball-source",
  "checkpoint": "/srv/models/basketball/checkpoint.pt"
}
```

```bash
.venv/bin/microduck-lab connect --host my-gpu --profile basketball.local.json
```

## 全新环境

```bash
.venv/bin/microduck-lab connect --host my-gpu --bootstrap
```

默认安装到服务器用户目录下的独立应用目录。可用`--root /your/data/basketball`指定模型与环境位置，用`--remote-root /your/data/lab-runtime`指定平台运行时与新作业位置。

脚本下载以下固定版本，校验SHA256后解压，按发布包自己的`uv.lock`导出带哈希的依赖并安装新虚拟环境；BAM使用同一Git commit的已校验源码归档，避免依赖长连接git下载：

- 模型：`HannesVonEssen/microduck-basketball`
- revision：`6e61a733aeff338bdd352148819bc99cf9a51491`
- checkpoint SHA256：`57a322eff092cb71e7cba831791232f0cc4fd45ede0441cad6d87813b0033e41`
- source.tar.gz SHA256：`9cd29c21a8d6ae4edce7b4f4e9d0e9e05a3a153a90923f016ba474d9163f9a27`

安装器不初始化CUDA、不跑物理仿真，也不修改系统驱动。依赖或网络失败时保留日志并停止。已有uv不在SSH的PATH中时，可用`--uv-binary /absolute/path/to/uv`指定；已有合法依赖缓存可用`--uv-cache /absolute/path/to/cache`复用，新虚拟环境仍按发布包锁文件创建，不复制旧venv。

## 服务器无法下载模型

如果本地已有对应版本的两个公开资产，可以通过SSH同步：

```bash
.venv/bin/microduck-lab connect --host my-gpu --bootstrap --asset-cache ./artifacts/basketball
```

缓存目录需要同时含`source.tar.gz`和`checkpoint.pt`；也可放入同一固定commit的`bam.tar.gz`（SHA256：`71e3b7f3a791c9577b934cb13154509892341b0006414d922fca0ace53cb8371`）。客户端和服务器核对相同的SHA256，不接受另一版本文件冒充。该选项只解决模型/源码传输；服务器安装依赖仍需访问PyPI、GitHub归档服务或自己的合法包缓存。

## 接通时实际检查什么

1. SSH使用BatchMode，验证用户已有登录方式；不索取或保存密码。
2. 只读检查Python、包版本、NVIDIA驱动信息和当前占用；不创建CUDA上下文。
3. 检查checkpoint存在性与哈希，对运行源码和仿真资产建立指纹。
4. 把本平台的监督程序、任务包装器和不可变绑定文件放入独立目录。
5. 通过与正式作业相同的SSH监督通路执行一个明确标注的CPU测试，取回实际结果。
6. 测试通过才登记执行器；运行中的Web服务可重新加载配置，无需改动源码。

连接报告中的`connected_gpu_unverified`表示通信和前置检查通过，尚未执行GPU验收。它不等于机器人任务成功。

## 正式执行与恢复边界

篮球执行器支持64环境、学习率枚举、动作变化惩罚权重以及5/10/20/50轮续训。模型提出的参数必须匹配约束，预算和命令都写进实验卡。默认选择空闲GPU；可用`--gpu 0`或GPU UUID固定设备。卡忙则不启动，不排队无限重试，也不终止其他用户的进程。

每次正式作业：

- 冻结原checkpoint做两个新种子、各64回合、10秒首回合评测；
- 核查actor/critic/归一化与Adam恢复，显式应用本轮学习率；
- 记录实际PPO更新次数、交互量、参数变化与新checkpoint哈希；
- 用相同种子对候选做冻结评测，确认评测没有更新策略或归一化状态；
- 把结果、恢复审计、训练日志和checkpoint下载到本地，逐文件校验；
- 自动交给Astra复核本次结果。复核只用订阅额度，不自动批准下一轮GPU作业。

训练、评测和产物回传分别留存记录，候选的实际表现交给 Coach 比较与评估。

原模型、旧研究协议和旧评测目录不被覆盖。每次作业使用新ID；远端监督进程负责超时，网页或SSH断线不解除期限。启动回执不确定时只查询状态，不重复启动。

平台不提供跨用户的GPU资源预留；如果所在集群要求调度器，必须另外接入调度器适配器，不能绕过其资源规则。
