# Agentic ALFWorld 双机排队交接

2026-11-29 最新覆盖：已获授权的本项目实验迭代及同轮阶段接续不再额外等待十分钟；实时资源、UUID 锁、前阶段验收、STOP 及跨机防重继续执行。下文为 11 月 28 日部署时点记录，不代表旧实验已恢复；当前实施状态见 [STATE.md](../STATE.md)，长期规则见 [AGENTS.md](../AGENTS.md)。

2026-11-28，北京时间。用户明确授权旧机也部署并排队同一套 Agentic 实验，两机避免重复阶段。

## 已部署状态

| 机器 | 项目根目录 | 新队列 PID | 14:48 状态 |
| --- | --- | --- | --- |
| 旧机 SSH 32186 / cs-d225a-8d1f2-server | /root/blockdata/w2s_mvp | 160776 | waiting，0/4，外部任务占两卡 |
| 新机 SSH 34591 / cs-c58a3-afbe0-server | /root/data2/w2s_mvp | 64963 | waiting，0/4，GPU 2、3 空闲观察中 |

两机 release 和 run 的末级目录均为 `agentic_alfworld_mve_20261128_cluster_v2`，实验身份仍为 `agentic_alfworld_mve_20261128_v1`。生产计划在各自 `runs/<目录>/plan.json`，状态在 `queue/state.json`，事件在 `queue/events.jsonl`。所有写入均在相应项目根目录，模型读取现成 `/public/huggingface-models/Qwen/` 资产。

新机原 PID 30345 通过新增该 run 的 STOP 正常退出。退出后重新核对：仅 `queue_started`、`queue_stopped` 两个事件，四阶段全部 pending，admission 和阶段输出均不存在。没有终止 GPU worker；新旧机所有历史 STOP 保留。

## 单卡准入与跨机所有权

只需任意一张 A800 连续空闲严格超过 600 秒，无需四张卡全空。该卡必须没有计算进程，used ≤256 MiB、utilization ≤2%、free ≥65536 MiB；保留 GPU UUID 锁、5 秒最终复查，以及峰值加 `max(20%, 8 GiB)` 的显存余量。每一阶段都重新观察空闲窗口，生产禁用 `--start-now`。

共享认领服务运行在新机 `10.238.128.84:19586`，PID 34350。状态目录为新机项目下 `runs/agentic_cluster_authority_20261128`；两机认证密钥分别在各自 `deployment/agentic_cluster_20261128/claim.key`，权限 0600，从未写入本地源码、包或日志。旧机到新机的认证 status 已通过，部署验收时 owner=null。该服务和队列均为远端独立会话，不依赖本地 Windows 持续在线。

第一台通过最终 GPU/资产/输出检查的机器永久认领整轮四阶段：`preflight → dev_calibrate → seen_lock → sealed_test`。全部阶段留在该机，沿用该机实测成本率。另一台在尝试入场时发现 peer owner，记录 `claimed_on_peer` 并退出，不启动 child、不生成 admission。

认领使用 HMAC、请求 ID、互斥锁及独占文件创建；文件和新目录及其父目录在返回授权前 fsync。部署先同步了预建项目/运行父目录。没有租约超时、自动接管或失败重试；网络错误会停止该队列，已认领的失败任务不会被另一台重跑。队列失败后的任何恢复需要人工检查，而非删除 claim 后直接重启。项目锁不能约束外部调度器，外部资源变化仍由最终复查和既有失败路径处理。

## 冻结实验与数据

模型保持 Qwen3-8B BF16 executor + Qwen3-14B BF16 controller，单卡初估峰值 46 GiB。seed=20261127，all-in 成本、七个 arm、预算、场景分组、成功门槛及阶段验收不变。模型配置、tokenizer 配置和权重索引锚点在两机与原计划一致。两机各固定 22 项生产资产，包括新增 claim 模块。

旧机从新机冻结包复制数据；分区仅替换 `/root/data2/w2s_mvp` 为 `/root/blockdata/w2s_mvp` 的绝对路径并重算相关 SHA-256。逐行断言除 game_file 外全部字段及顺序一致，并核验每个游戏原始 SHA-256。五分区分别为 smoke 12、dev 60、seen 140、unseen 134、sealed 300，仍按 scene_group 隔离。

新计划文件 SHA-256：

- 旧机：`e2614751642da3eafa80de20edbe68e5cc4199aeae7969ca464a8bf2f4fbfce1`。
- 新机：`75711a388d3b7b367dd0d45fa69286fe8f747d44ef8c3938fce8d6cf74646c0c`。

原计划按每 episode 4–12 秒的未实测初值，四阶段约 3.3–9.8 小时运行，加至少约 30 分钟阶段间空闲复查；外部排队无法预估，不能据此给出可靠完成时刻。真实 GPU 预检尚未运行；完成后会按 mean_episode_seconds 自动修订后续阶段估计，并在实际启动收据记录北京时间窗口。

## 验证与边界

- Windows 相关测试：109 passed / 13.29s。
- 旧机 Linux：169 passed, 1 skipped / 16.36s；新机 Linux：169 passed, 1 skipped / 44.16s。
- 包含真实双队列通过 socket 争用一个 authority：恰好一边运行四个 CPU child，另一边零 child；真实 authority 进程重启保留 owner，Linux 第二进程 flock 被拒绝；丢失授权回复、错误认证、损坏记录、fsync 失败均不产生第二个 owner。
- 两机 CUDA_VISIBLE_DEVICES 为空，真实训练侧 `.tw-pddl` 初始加三步回放的 4 个摘要一致，TreeRunner fixed_branch 的两次 replay 检查通过，k_eff=[2]，账本守恒。未加载 GPU 模型，未形成任何实验效果结论。
- requesting-code-review 独立只读审查发现的新建目录持久化问题已修复；补充的真实双队列和进程验收通过。原队列 STOP 退出后的二次核查已落实。

本次实际 import 为 torch 2.8.0+cu128、transformers 4.57.6、tokenizers 0.22.2、alfworld 0.4.2、textworld 1.7.0。新机 Python 3.12.16，旧机独立 `.venv-agentic` Python 3.11.17。历史 STATE 中的 transformers 4.51.3 不是本次实测值；新机共享基环境未修改。旧机首次依赖构建因 PATH 无 python 失败，修正专用环境 PATH 后安装成功，原 `.venv` 和共享基础环境未改。

本地证据在 `runs/agentic_cluster_20261128/`：部署收据、CPU 报告、两机快照、原队列交接、认领服务和队列启动收据。两机 run 中有 `deployment_receipt.json`、`cpu_acceptance_report.json`、`queue_launch_receipt.json`；认领服务日志在新机 `deployment/agentic_cluster_20261128/authority.log`。

## 学习入口（可稍后做）

核心概念：同机 GPU UUID 锁和跨机实验所有权解决不同层次的互斥；永久认领在机器失联时仍拒绝第二 owner，避免仍在运行的旧进程与新进程重复。当前只记录为接触到该知识，未收到用户独立实操反馈。

约 30 分钟练习：3 分钟预测同一 attempt 与新 attempt 的差别；7 分钟阅读 `w2s/agentic/cluster_claim.py` 的 ClaimAuthority.claim 和 `scripts/agentic_mve_queue.py` 的最终准入分支；15 分钟在临时 CPU 测试副本运行 `test_same_attempt_is_idempotent_but_a_new_attempt_cannot_replace_it` 与真实双队列测试，尝试只更换 node_id 并预测结果；5 分钟解释“机器失联为何不自动解锁”及该测试不能证明 GPU 模型效果的原因。不要在生产 claim 上练习。
