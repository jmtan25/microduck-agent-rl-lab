# GitHub源码与github.io项目发布页

项目源码仓库：<https://github.com/jmtan25/microduck-agent-rl-lab>

项目展示页：<https://jmtan25.github.io/microduck-agent-rl-lab/>

## 两个入口各做什么

| 入口 | 用途 | 运行位置 |
| --- | --- | --- |
| github.io项目页 | 观看6类任务视频、了解Agent工作流和已记录成果、跳转源码 | GitHub Pages静态托管 |
| 下载后的工作台 | 调用自己的Codex订阅、检查资产、审批训练、连接自己的GPU | 使用者本机127.0.0.1＋自己的SSH服务器 |

公开页面不连接发布者的本地工作台、学校GPU或模型账户。视频是既有仿真录像，不会因为访客打开页面而触发训练。

## 部署

1. 上传本仓库的源码与`site/`到自己的GitHub仓库，默认分支main。
2. 打开 Settings → Pages，将 Build and deployment / Source 设为 **GitHub Actions**。
3. 运行 `Publish project page` workflow，或向main推送site文件变更。
4. 等待部署成功，访问页面URL。工作流仅上传`site/`，不会把运行数据库、SSH配置或其它工作区目录放到网站。

Fork到别的账号或更换仓库名时，更新`site/index.html`与`site/app.js`中的GitHub地址、README中的页面地址，以及页面的og:image URL。页面媒体均使用相对路径，兼容`/<repository>/`项目子路径。

## 内容更新

日常发布不需要重新编码视频。可修改静态HTML、CSS、JS，再推送main。

视频已随仓库提供，克隆后可以直接播放。替换素材时请自行提供有权发布的录像，使用 H.264 MP4 与 faststart 编码，保持真实播放速度；同步更新 `site/media-manifest.json` 的文件哈希、上游策略版本与选择口径。原始研究工作区和媒体整理脚本不随本包分发。

篮球流程回放读取 `site/basketball-record.json`，是已发生实验的静态记录，没有模拟批准按钮，不会启动作业。工作台截图来自本地 CPU 复算界面。

## 展示口径

- 六段视频展示已有策略的代表性回放，不等于平台刚训练出六个技能，不代表总体成功率。
- 爬梯视频是一次成功记录；统计评测另见仓库报告。
- 语言导航按仿真时间播放，推理时暂停仿真。
- 篮球GPU工程验收为5轮PPO、7,680条交互，基线/候选均128/128；这次没有证明稳定效果提升。
- 没有虚构论文入口、机构署名或模型训练能力。

GitHub官方说明：[Pages的静态托管范围](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)、[Actions部署Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)。
