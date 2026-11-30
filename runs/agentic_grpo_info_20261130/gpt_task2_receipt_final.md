# Task 2 最终交付回执

工作日：2026-11-30，Asia/Shanghai。末次实查：2026-11-30T16:05:44.466801+08:00。状态：**Pilot 单阶段队列已挂入，监督器实查存活**；当前 queue 状态 `waiting`，尚未派发worker，未持有GPU UUID锁。此回执验证工程启动条件，尚不宣称 Pilot 科研结果或 Main 启动授权。

## 修复与本地验收

1. `w2s/agentic_grpo_info/sampler.py`：ActionNormalizer 只把格式变体映射到同一 admissible 命令；无效文本执行原 parse_action，保留原始生成与全额计费，无拒绝或重采样。
2. `models.py`：HFController 使用确定性 argmax；候选数大于4时仅发送 depth/admissible_count，公共主干保留完整信息；解析失败、缺键、非法类型或非有限分数确定性退回零分，并保存计数与解析事件。
3. `gradients.py`：支持时保留 response_length+1 个 logits；反向域使用非重入 checkpoint，显式保持零 dropout 并恢复原 training/checkpoint 状态，采样域仍为 eval/use_cache。
4. `protocol.py`：依协调者正式裁定改为 maximize_Main_K → maximize_Pilot_K → minimize_scene_intersection → seeded_task_priority；新增覆盖 Pilot 多样性优先级的回归测试。协议文档同步记录正式奖励语义与授权边界。

新增模块测试 **50 passed**。最终本地 UTF-8 全仓 **767 passed, 12 skipped, 21 warnings，退出码0**；12个跳过项均为 Windows 不适用的平台/锁测试，远端覆盖。源 SHA 前后一致。证据：`local_task2_final_acceptance.json`、`pytest_task2_final_full_utf8.log`。

本地真实随机初始化微型 CPU Qwen3：checkpoint 与完整 logits 梯度最大误差 1.1920928955078125e-7，小于1e-6；384个 B 坐标，B 梯度范数1.1563193798，A 非零梯度坐标0，B=0 logits 逐位一致，权重 SHA 不变，状态恢复。见 `cpu_science_task2_receipt.json`；该证据不替代预训练8B/14B的实际 GPU 数值审计。

## 前置取证与冻结任务

原 `prereq_forensics.json`、`_v2.json`、`_v3.json` 保留；`prereq_forensics_v4.json` 记录四个 true：accepted_frozen_pddl_semantics、absorbing_contract_verified、anomaly_attribution_verified、gate_passed。v3 原始 SHA 由 v4 保留并核对。连接使用既有凭据读取器、known_hosts、RejectPolicy 和三项30秒超时，未输出凭据。

精确 MILP：Main24题/六类各4，K_main=16；Pilot12题/六类各2，K_pilot=12；scene_overlap=12；train_dev 场景池上限16，task_id交集0。旧目标序结果16/2/2，新目标序16/12/12；交集增大是两组场景覆盖优化及全池16簇上限的结果，未引入结果或奖励筛题。

六类 train_smoke 使用 AlfredDemangler+AlfredInfos，仅 reset 一次读取 policy_commands 后关闭；原生首次成功终止长度3/4/7/7/6/8，ever_success==final_reward。吸收态指本实验在首次 raw_env_done 立即停止的执行契约，未声称底层 API 禁止终局后调用，也未执行 post-done 步。

三类异常任务、共9个冻结 trial 的静态证据表明：5个 trial 同一对象同时位于来源台面和目标容器；PickupObject 仅删除所选来源关系，冷却/加热后残留目标关系即可满足 goal，官方 walkthrough 自身也无放置。其余4个 trial 为有显式放置的对照。协调者已正式接受官方冻结 PDDL 的 raw_env_done==won 作为唯一基准奖励语义；不改题、不删题、不改奖励。选入 Pilot/Main 的36题中 12 题存在初态重复包含，仅作描述脚注；见 v4 selected_game_annotations。未读取 train_sealed 题面、目标或轨迹。

## 发布与 Linux CPU 验收

服务器：`cs-c58a3-afbe0-server:34591`。正式 release：`/root/data2/w2s_mvp/releases/agentic_grpo_info_20261130_v1`。逐文件核验 **135** 个 SHA，文件0444、目录0555；验收及启动后复核源码和权限均保持。冻结子集：`/root/data2/w2s_mvp/data/alfworld/manifests_grpo_info_20261130/pilot_12.json` 与 `main_24.json`，文件0444。完整发布清单：`deployment_receipt.json`；release payload manifest SHA：`2b8fc9cb2e397482f8a277a524ea3fd133e39ab9d468b5c6eb8267bf76f6f6b5`。

原项目 python 是指向项目外共享环境的符号链接；未修改该链接或共享环境，另把同一解释器 ELF 复制到项目内 `.venv-agentic/bin/python-agentic-grpo-info`，0555，SHA `56669a3ab5a9f9d39308bb6f4ed10204c307d8db1a91c78cae1baf9f1ecbe7bd`；已核验 sys.prefix 为项目 venv，现有 torch/transformers 可用。此后生产计划固定该路径及 pyvenv.cfg。

Linux CPU 最终 **351 passed, 0 failed, 0 skipped，退出码0**，包含全部50项新测试、V1/V2回归和本地跳过的 POSIX/flock/inherited-FD 测试；CUDA_VISIBLE_DEVICES 为空。日志：`/root/data2/w2s_mvp/runs/agentic_grpo_info_pilot_20261130_v1/cpu_validation_fixture_root/pytest_linux.log`。验收代码直接来自不可变 release；独立工作目录通过目录链接提供旧测试所需的相对源码布局，并保留两份原始历史 JSON 夹具及 SHA。

初次验收350 passed/1 failed/0 skipped，原因是本次打包漏带两份历史V2证据；补夹具后的第二次329 passed/22 errors，原因是独立工作目录尚缺旧夹具相对复制源码的路径。两次日志及 transport 均原样保留；最终补全只读源码目录视图后全套通过，没有修改业务源码、测试断言或冻结发布文件，没有重试生产实验。CPU receipt 同时记录两次失败和修正。发布前两次低速 SFTP 上传由本 worker 停止，未创建 release 或启动任务，残留的自有临时文件保留；随后流式传输完成发布。

真实 smoke 池专项：六类任务跨叶子/跨任务/重放后 libdownward 唯一映射计数 `[1]`，活跃环境计数 `[1]`，采样测量 1388 次，最终空闲池1；成功叶子到首次原生终局，look 测试树四叶均完整50步，深度16分叉且唯一生成事件152，无早停。原 helper 在末尾读取可变 sys.argv，回执实际落在 release/task；该额外文件与成功 stdout 的JSON内容完全一致，原文件SHA为1fe327571d6f4e2d88cdc7d12e0b3f5a0ab83f486efd9cb328e08670f32a0eb9。仅将本次自有额外产物迁移至规范输出路径，未重跑smoke，135个冻结文件始终未变，发布精确清单与模式恢复后再次核验。具体改写argv的上游依赖尚未定位；生产runner已在环境加载前完成参数解析，不依赖终了读取argv。

远端真实随机初始化微型 Qwen3（torch2.8.0+cu128、transformers4.57.6、CUDA空设备）复验：checkpoint/完整logits梯度最大误差 **0.0**，B梯度范数 **1.156319260597229**，384个B坐标，A非零梯度坐标0，策略logits逐位一致、权重SHA不变、eval/checkpoint/use_cache均恢复。科学计算主体直接取冻结helper，外层提前固定输出位置以避免可变argv影响；完整数值与命令嵌入 `linux_cpu_validation.json`，gate_passed=true。

## Pilot 队列与末次实查

Run：`/root/data2/w2s_mvp/runs/agentic_grpo_info_pilot_20261130_v1`。stage=pilot_grpo_info，auto_main=false，iteration_no_idle_wait=true，max_parallel_gpus=4，min_free_mib=65536，confirm_delay_seconds=3。Actor=Qwen3-8B，Controller=Qwen3-14B；全部模型、代码、选中题、子集、解释器和门禁证据共 **224** 项资产逐文件固定SHA。计划 SHA：`0c62adf35b5545d67e606f1c3083504e6f0bca7354517a99532630d9b06c6026`；角色统计 `{"code": 135, "data": 38, "model": 35, "receipt": 3, "runtime": 2, "fixture": 2, "validation": 9}`。

监督器 PID **38644**，实查存活；队列锁已持有；尚未派发worker，未持有GPU UUID锁。状态文件：`/root/data2/w2s_mvp/runs/agentic_grpo_info_pilot_20261130_v1/queue/status.json`。尚未发生GPU准入；当前四卡均有外部进程，监督器每轮重新检查空闲资源，满足无计算进程、显存与利用率门槛后才会按UUID加锁并做3秒复查。末次实时状态如下（MiB）：

| GPU | UUID | 已用 / 空闲 | 利用率% | 计算PID |
|---|---|---:|---:|---|
| 0 | GPU-9e08ee9d-2b89-e226-f49a-f6bd96dd7cb7 | 35442.0 / 45711.0 | 0.0 | 58844 |
| 1 | GPU-6e7bdb7c-f0c1-d0b3-44f0-66304ca60f1c | 36132.0 / 45021.0 | 0.0 | 58845 |
| 2 | GPU-34c88f6b-c903-1130-23d0-91735daf479c | 35892.0 / 45261.0 | 0.0 | 58846 |
| 3 | GPU-ae212387-94cc-b493-b854-9d73b3d55476 | 36776.0 / 44377.0 | 0.0 | 58847 |

保留并逐SHA核验 **21** 个历史STOP，stop_paths只指新run自有STOP。未向任何外部进程发送信号，未恢复旧任务，异常不自动重试。Pilot结束只进入 awaiting_review，Main须独立审阅授权。最新实查与初始启动回执都保存在 `launch_receipt.json`，原始初始回执另存 `launch_receipt_initial.json`。

## 时间预估、证据边界与学习入口

Pilot为12题×2 repeats；六个核心臂及四个机制臂，每臂每repeat共同生成预算上限196608 token，另计独立参考采样和控制器/反向成本。按4卡历史32.4 token/s及加载、反向等未校准成本给出约 **11.89–23.94小时**。计划创建时“立即获得4卡”的情景推算窗口为北京时间 **2026-12-01T03:56:41.691018+08:00 至 2026-12-01T15:59:54.283610+08:00**；当前尚在排队，实际开始与完成时间无法估计，不能把该情景推算当作实际完成承诺。排队等待未知且不含在运行耗时内；如果入场时不足4张可用卡，实际并行数更少，运行时间相应增长。

本任务是冻结策略离线采样信息量测量，只计算初始LoRA梯度，没有optimizer更新；单测、真实环境验收和队列入场均不等同于方法收益。Pilot尚未完成，Risk、SNR、显存峰值与实际吞吐结论等待完整账本与独立科研验收，不能据当前启动状态宣称树采样提升GRPO。

学习入口：`protocol.py:metadata_matching`。核心概念是“词典目标前一层最优值被冻结后，后一层才优化”，因此提高Pilot场景数会在16簇有限池中必然增加交集；可在副本的小型元数据列表中增加一个场景，先预测K_main/K_pilot/overlap，再运行对应测试核对，正式冻结名单不变。当前仅记为接触到的知识，用户尚未实操或复述验证。

交付索引：`prereq_forensics_v4.json`、`deployment_receipt.json`、`linux_cpu_validation.json`、`pilot_plan_validation.json`、`launch_receipt.json`、`pilot_post_launch_transport.json`。旧语义阻塞快照 `gpt_task2_receipt.md` 与原始失败/取证材料保留。
