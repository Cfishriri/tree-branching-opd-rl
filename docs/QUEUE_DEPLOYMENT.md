# 错峰队列部署验证

日期：2026-11-25（Asia/Shanghai）。服务端：`ssh-cn-huabei1.ebcloud.com:34591`，主机 `cs-c58a3-afbe0-server`，路径 `/root/data2/w2s_mvp`。仅部署本项目文件，未结束现有 GPU 作业。

## 实际完成

- 服务端 Python 3.12.16 独立 venv，Torch 2.8.0、Transformers 4.51.3、PEFT 0.15.2、Datasets 3.5.1。大体积 CUDA/Torch 包从服务器已有安装独立复制，其余依赖按服务端清单安装，`pip check` 通过。
- 原 Torch 2.6.0 下载较慢，仅终止了本项目的 pip 下载进程；改用 2.8.0 后重新执行完整验证。本机仍为 2.6.0；两地 tiny smoke 更新数不同不作为算法差异。
- 24 个部署文件逐一 SHA256 核对。源包 SHA256：`36881cdeb9573af2d1a0aa24a128c135fc2c94e5d941477d858baa62f52a2972`。
- 本机完整测试 52 passed / 3 Linux 专用 skipped；服务器完整测试 54 passed / 1 Windows DPAPI 专用 skipped。
- Linux 测试通过真实子进程验证等待与失败停止，使用模拟时钟；未为测试降低生产门槛。生产 CLI 要求至少 600 秒，实际判断为严格大于。
- 服务器四组 tiny Qwen + LoRA 实际训练、分叉计数、精确预算与绘图通过。每组训练 256 Token，评测 96，更新数（grpo/random/entropy/weak）7/5/6/6；合成奖励不代表 GSM8K 效果。总 Token 图已视觉检查。
- 离线模型资产哈希、tokenizer token→ID 相等、GSM8K train/test 分离和 1024/32 样本准备完成。

## 启动证据

北京时间 13:09:49 启动队列，PID `487674`。后续重新 SSH 查询：PPID=1、SID=487674，确认已经脱离原 SSH 会话。13:10:51 的状态仍为 waiting，GPU 3 空闲累计 61.9 秒，其余三卡忙碌；四个任务均为 pending，无错误。

配置：weak 8192 Token 预检 → grpo/random/weak 各 65536 Token pilot。一次一个单卡进程；每个新任务都重新通过连续空闲超过 10 分钟的门槛。预检失败或后续任务异常即停止。启动与心跳已验证，真正 A800 模型训练和方法效果尚未验证。

## 可复核产物

后续路径规则调整：用户要求新服务器文件在 `/root/data2`、旧服务器文件在 `/root/blockdata`。已写入项目 `AGENTS.md`，启动器将 HF/CUDA/Torch/Triton/Matplotlib/pip 缓存和临时目录全部置于项目目录，逐项核验进程环境。真实训练尚未开始时重新启动等待队列，当前 PID 为 `490132`；上述 `487674` 为首次部署历史 PID，旧状态目录保留，新队列重新累计十分钟。已有只读共享模型/数据仍使用原路径。

服务器相对项目根目录：

- `deployment/verify.log`：完整 CPU 检查输出。
- `deployment/verification.json`：Python/包版本、检查项、源码哈希。
- `deployment/requirements.lock.txt`：完整依赖版本。
- `deployment/runtime_source.json`：独立复制 CUDA/Torch 包的来源和版本。
- `runs/queued_20261125/assets.json`：模型文件、数据和 revision。
- `runs/queued_20261125/plan.json`：全部真实启动参数。
- `runs/queued_20261125/queue/state.json`、`events.jsonl`、`launcher.log`：当前状态与事件。
- `runs/queue_cpu_smoke/plots/`：仅为合成验证图。

部分证据已下载到本地 `runs/queue_deploy/evidence/`。状态会随服务器运行变化；本文件记录部署时快照，最新状态须读取服务端 state.json。运行、停止方式和局限见 `docs/IDLE_QUEUE.md`。

## 用户授权立即启动（北京时间 2026-11-25 13:25）

13:23 重新检查：四卡全空闲，可见容器内未发现其他训练/排队任务，只有 SSH/Jupyter 等基础进程和系统磁盘维护 cron。GPU UUID 与原先全部不同，旧调度进程已不存在。保留旧状态后，按用户明确指示增加并使用 `--start-now`，只跳过第一个任务的十分钟等待，不跳过空闲判定、锁与最终复查。修改后的 18 项 Linux 队列测试通过，依赖检查与两个模型全部文件 SHA256 复核通过。

新调度 PID 271，13:25:38 在 GPU 0 启动预检 PID 280。13:26:32 已完成模型和数据加载，GPU 显存 7717 MiB、利用率 39%，开始初始评测。完整预检验收与研究效果尚待后续结果。新启动授权和 GPU 快照记录在 `deployment/manual_start.json`；当前源码哈希在 `deployment/source_sha256.json`，原部署压缩包保留为历史版本。

13:27:58 进一步核验：初始 8 题评测已完成，生成 2032 Token；首个训练采样组完成 594 Token，并在第 32 Token 处实际分叉。该组奖励全同，GRPO 按设计未更新；真实非零梯度仍待出现混合奖励组后验证。当前已证实真实生成和分叉，不把进程启动或初始评测当作完整预检成功。
