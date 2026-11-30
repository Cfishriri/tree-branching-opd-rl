# 服务端错峰实验队列

2026-11-29 最新覆盖：本项目已获授权的实验迭代及同轮阶段切换取消连续空闲十分钟要求，实时资源检查、UUID 锁、启动前复查、阶段验收与全部 STOP 继续生效；无可运行的已授权任务时让出 GPU。新规则见 [AGENTS.md](../AGENTS.md)，当前 V2 的实施状态见 [STATE.md](../STATE.md)。下文十分钟门槛保留为历史默认错峰模式，不用于覆盖最新迭代授权。

2026-11-25 用户另行授权四卡空闲时并行，当前批次见 [PARALLEL_BATCH.md](PARALLEL_BATCH.md)。下文描述默认串行错峰模式；原队列现已停止，当前状态位于 parallel_queue/state.json。

部署目标：SSH 端口 34591，项目 `/root/data2/w2s_mvp`。队列由服务器执行，关闭本地电脑或断开 SSH 不影响它；服务器重启后不自动恢复。每次只运行一个单卡实验。

## 自动启动条件

每 15 秒查询全部可见 GPU，按 UUID 分别计时。同一 GPU 的每次采样必须同时满足：

- NVIDIA 进程列表可读且为空。
- 已用显存不超过 256 MiB、可用显存至少 24 GiB。
- GPU 利用率不超过 2%。
- 连续观测时长严格大于 600 秒；按整齐的 15 秒采样，首次合格点为 615 秒。

忙碌、指标未知、设备消失/替换、查询异常或采样间隔超过 35 秒都会重新计时。拿到本项目 GPU 锁后再次查询，满足条件才设置 `CUDA_VISIBLE_DEVICES=GPU UUID` 启动。每个任务结束后，下一任务重新等待超过 10 分钟。

这是离散采样的空闲判定，无法观测两次采样之间的瞬时活动。本项目锁可防止本项目重复启动，不能阻止其他用户的调度器在最终检查后抢占同一张卡。

用户明确授权立即开始且人工检查无其他队列时，可给启动器追加 `--start-now`。该选项只跳过第一个任务的空闲时长；仍检查无 GPU 进程、显存与利用率，并在拿锁后复查。后续任务仍重新等待超过 10 分钟。默认启动行为不变。

## 队列内容与验收

| 顺序 | 任务 | 训练生成 Token | 评测 |
|---|---|---:|---|
| 1 | weak 真模型预检 | 8192 | 8 题，起点/终点 |
| 2 | GRPO pilot | 65536 | 固定 32 题，每 32768 Token |
| 3 | random 分叉 pilot | 65536 | 同上 |
| 4 | weak 分叉 pilot | 65536 | 同上 |

模型为 Qwen2.5-3B-Instruct + 冻结 Qwen2.5-0.5B-Instruct；LoRA，seed 42，GSM8K，生成上限 512 Token。三个 pilot 从相同基础模型独立初始化；预检 adapter 不作为 pilot 初始权重。评测生成 Token 单列，分叉共享前缀不重复计入训练生成量。

预检须有实际 optimizer 更新、weak 前向、分叉、有限训练指标和准确的 Token 账本；任何任务报错或验收不通过都会停止整个队列。不存在静默重试或覆盖旧输出。

全部 pilot 完成后自动生成：`accuracy_vs_rollout_tokens`、`accuracy_vs_total_tokens`、`accuracy_vs_wall_clock`（PNG/SVG）及汇总 CSV。32 题、单 seed 是初步验证，不能据此确认方法优越；等生成 Token 不等于等 FLOPs。

## 准备与启动

服务器环境使用 `requirements-server.txt`：Torch 2.8.0、Transformers 4.51.3、PEFT 0.15.2；本机原环境的 Torch 2.6.0 保留在 `requirements.txt`。服务器 CUDA/PyTorch 包为已有安装的独立文件副本，来源记录在 `deployment/runtime_source.json`；完整依赖版本另存部署快照。共享模型/数据只读，模型文件和数据保存 SHA256。

路径硬性规则：新服务器（34591）项目文件在 `/root/data2`，旧服务器（32186）在 `/root/blockdata`；当前启动器将缓存和临时目录也固定在项目根目录内。

在服务器项目目录执行一次（已经部署的队列不要重复执行）：

```bash
cd /root/data2/w2s_mvp
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_local.py --output runs/queue_cpu_smoke
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m scripts.prepare_idle_queue
.venv/bin/python -m scripts.start_idle_queue --manifest runs/queued_20261125/plan.json
```

提交返回 PID 后，须检查 `state.json` 和心跳确认实际启动。重复启动会被已存在的目录/进程锁拒绝。新的实验批次需明确使用新的 run name；已有失败任务先查日志，不删除状态自动重跑。

## 查看与停止

```bash
cd /root/data2/w2s_mvp
cat runs/queued_20261125/queue/state.json
tail -n 30 runs/queued_20261125/queue/events.jsonl
tail -n 30 runs/queued_20261125/queue/preflight_weak.log
```

`state.json` 包含进程 PID、更新时刻、GPU 空闲秒数、当前任务、各任务状态及错误。日志仅在相应任务开始后存在。预检结果在 `runs/queued_20261125/preflight/weak`，正式结果在 `runs/queued_20261125/pilot/{grpo,random,weak}`，图在 `pilot/plots`。本地 GPU 监控程序重新打开后可显示 W2S 队列状态。

停止后续派发：

```bash
touch /root/data2/w2s_mvp/runs/queued_20261125/queue/STOP
```

若正在训练，会让当前任务结束后停止后续任务；不会终止已有训练或其他人的进程。

## 一个学习入口：连续空闲计时

阅读 `w2s/gpu_queue.py` 的 `IdleGate.observe`，再看 `tests/test_gpu_queue.py`。在副本或测试中把第 590 秒的利用率改为 3%，预测原来第 615 秒还能否启动，再运行对应测试核对。关键区别是“此刻空闲”和“过去十分钟的每次观测都空闲”。生产脚本不允许把门槛降到 600 秒以下。当前仅记录为接触到这一概念，尚未取得用户独立练习证据。
