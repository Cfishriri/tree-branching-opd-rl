# Agentic V2 Task 2 工程交付回执

日期：2026-11-29，Asia/Shanghai；核验时点：2026-11-29T14:13:10.291455+08:00。

**三项修复、本地复测、不可变发布、Linux CPU验收和独立生产队列挂载均完成。** 监督器PID **1838**，核查时状态waiting / preflight_v2、jobs=[]。GPU1已空闲进入600秒窗口，其他三卡仍有外部VLLM。科研效果和实卡吞吐待后续预检与正式运行产生。

## 1. 修复与数值核验

- w2s/agentic/models.py：所有草案及两次自然补采均非法时单独记natural_draft_invalid，返回Expansion((), natural_failed=True)，由原continue路径执行INVALID并扣E，不再抛异常且不冒充fork_degenerated。D3_1A新增回归测试验证连续非法仍跑满E160，没有调用约束补采。
- models.py：O只做一次共享prefix prefill，候选后缀使用深拷贝cache独立teacher forcing，显式attention_mask/cache_position，评分包含换行终止符。分别记录prefill、缓存复用、候选评分token、实际输入token与同步GPU秒。
- world_memory.py：go to开放台面且反馈含可见内容时记opened_partial；controllers.py：V2支持首尾空白和一层JSON围栏，继续拒绝额外正文、多对象、嵌套围栏及不可行动作。V1原有行为及测试全过。

改动产品/测试文件：上述四模块、tests/test_agentic_v2.py、tests/test_agentic_v2_pipeline.py、新增scripts/agentic_v2_linux_cpu_validation.py。部署操作脚本与原始证据保存于本回执同目录，用户原有.gitignore未改动。

微型FP32 CPU Qwen3逐token及整条动作log-prob最大误差为 0.0 / 0.0，均小于1e-4。两候选调用长度为[42, 11, 17]：prefill=42、cached=84、scored_action_tokens=28、实际forward tokens=70、生成decode=0；原无缓存完整前向需112个输入token。单测验证每个候选开始时cache长度相同，没有互相污染。证据：kv_cache_numeric_validation.json、pytest_task2_fixes.xml。

## 2. 验收结果

| 验收 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| 本地V2修复与流水线专项 | 65 | 0 | 0 |
| 本地全项目pytest | 681 | 0 | 12（Windows平台） |
| Linux Agentic V1/V2与GPU/队列锁 | 271 | 0 | 0 |

本地设置PYTHONUTF8=1，命令为 .venv/Scripts/python.exe -m pytest tests -q --junitxml=runs/agentic_v2_20261129/pytest_task2_full.xml，耗时159.72秒、21条既有依赖警告。Linux使用/root/data2/w2s_mvp/.venv-agentic/bin/python，CUDA_VISIBLE_DEVICES为空，完整命令见linux_cpu_validation.json；包含本地跳过的POSIX/flock集成测试。

native专项仅访问train_smoke六类各一题，全部恰好第L50步成功。仅验收脚本在reset一次性申请policy_commands后立即关闭；生产模块不请求该能力。PddlEnv/PddlEnv.step/AlfredInfos源码SHA与冻结成功探针一致。12次跨游戏装载复用1个解释器，libdownward唯一路径映射序列[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]保持有界，6份成功分支与6份未解根前缀密封结果重载后全部正确。真实子进程继承两份flock FD，在父进程关闭副本后仍排他，子进程退出后可再次获取。九项行为、非干扰泄漏审计、队列smoke、失败不自动重试均通过。

Linux版本：Torch2.8.0、Transformers4.57.6、pytest9.2.0、ALFWorld0.4.2、TextWorld1.7.0。一次独立SSH状态查询连接失败，原验收连接正常完成，没有重跑CPU验收或实验。证据：pytest_task2_full.log/xml、pytest_task2_linux.log/xml、linux_cpu_validation.json、task2_linux_cpu.log。Task1历史记录与四份探针均保留。

## 3. 发布与冻结清单

写入前核实服务器cs-c58a3-afbe0-server、SSH34591、绝对项目根/root/data2/w2s_mvp。新release为/root/data2/w2s_mvp/releases/agentic_v2_20261129_v1，文件0444、目录0555，发布后再次逐文件核验SHA一致；包含123份代码、测试、协议与证据。发布包SHA256=229b8d51421e2d4f20894c927fc7f7e5647e247907566289e63d0099a6009441；release_files.json SHA256=e46b0a42ae7bb1b48b2cf3b5d49b7760f3031d319477111fc18f2a8bf8f7f5d7。

冻结目录/root/data2/w2s_mvp/data/alfworld/manifests_v2_20261129/，清单SHA256=a311833a51a796c015023c892077cadcde873c53f30842ddc571573c9a22b42b。源清单SHA256=ffe95af51189b91e15313189d6c82aea1ace5cf6ad6eab9d316fc7055f9c19e6，抽样seed20261129、确认seeds[20261129, 20261130]。四子集为preflight6/dev24/diag12/confirm90；仅使用冻结JSONL元数据，没有读取sealed游戏文件、题面、目标或结果。

| task_type | 确认题数 | 类内互异scene_group |
|---|---:|---:|
| pick_and_place_simple | 15 | 15 |
| look_at_obj_in_light | 15 | 15 |
| pick_clean_then_place_in_recep | 15 | 15 |
| pick_heat_then_place_in_recep | 15 | 15 |
| pick_cool_then_place_in_recep | 15 | 15 |
| pick_two_obj_and_place | 15 | 15 |

确认集全局51个scene_group，簇大小分布为1题×25簇、2题×16簇、3题×7簇、4题×3簇。类间重合仍按全局scene_group聚类统计。成功探针复制到新run的assets/remote_raw_done_policy_probe_v2.json，SHA256=049707da1d323d5c88eaec40d2b69cf0da3f9e88ff0a4d2ba5ca778729223b30。

## 4. 生产队列与保护

run=/root/data2/w2s_mvp/runs/agentic_v2_20261129_v1，plan.json SHA256=16b27c10bf34188075b484c16a55035f8ccc099ca30e5a7b84e31e7b2a8afd7f。schema_version2/protocolv2，Actor=/public/huggingface-models/Qwen/Qwen3-8B、Controller=/public/huggingface-models/Qwen/Qwen3-14B，BF16/E160/L50/k2/h12。max_parallel_gpus4、auto_confirm=true、min_free_mib65536、confirm_delay_seconds3、idle_seconds600、poll_seconds15。

共固定165项SHA256资产：全部release文件、源/新清单元数据、成功探针、两模型完整13片权重及配置/tokenizer等文件，模型资产合计45950052068bytes。共享模型只读，全部项目写入/缓存/日志位于/root/data2/w2s_mvp下。

启动命令：/root/data2/w2s_mvp/.venv-agentic/bin/python -u -m scripts.agentic_v2_queue --plan /root/data2/w2s_mvp/runs/agentic_v2_20261129_v1/plan.json --idle-seconds 600 --poll-seconds 15；cwd为新release，独立会话后台常驻，日志supervisor.log。北京时间2026-11-29T14:11:21.202170+08:00启动。

已核验PID 1838存活且命令/cwd匹配，deployment/locks/agentic_v2_queue.lock由该进程FD ['3']持有，第二获取被拒绝；state/status.json可读、waiting/preflight_v2/jobs=[]。派发时按UUID互斥并继承FD，外部进程或空闲窗口不足均阻止派发。

| GPU index | UUID | 型号 | 已用MiB | 空闲MiB | 利用率% |
|---:|---|---|---:|---:|---:|
| 0 | GPU-9e08ee9d-2b89-e226-f49a-f6bd96dd7cb7 | NVIDIA A800-SXM4-80GB | 70395 | 10758 | 89 |
| 1 | GPU-6e7bdb7c-f0c1-d0b3-44f0-66304ca60f1c | NVIDIA A800-SXM4-80GB | 0 | 81153 | 0 |
| 2 | GPU-34c88f6b-c903-1130-23d0-91735daf479c | NVIDIA A800-SXM4-80GB | 70395 | 10758 | 96 |
| 3 | GPU-ae212387-94cc-b493-b854-9d73b3d55476 | NVIDIA A800-SXM4-80GB | 70393 | 10760 | 92 |

部署前外部PID为11733/11205/10820/7914，核查时仍在GPU运行的外部PID为[11733, 10820, 7914]。期间GPU1上的11205退出，GPU1变为空闲；本任务没有向外部进程发送任何信号，不能把外部退出归因于本任务。其他三张卡的VLLM PID保持。10份历史STOP路径与内容逐一核验保留；生产stop_paths仅为本run自有STOP，隔离pytest夹具STOP不作用于生产队列。失败停止、不自动重试、不复用已有失败输出。

## 5. 时间与研究边界

阶段固定为preflight30ep→dev168ep→confirm900ep，工程/协议硬门控全部通过才接续，确认90题×2seed×5臂事前冻结。核查时没有GPU子进程。

排队等待未知。按未实测4–8分钟/ep加加载开销，若4卡同时可用，预检36–72分钟、开发约3–6小时、确认约15–30小时；若仅单卡，预检约2–4小时。GPU1在14:13核查时刚进入空闲观察，必须持续超过600秒并经最终3秒复核后才有资格派发，约14:23之后可能启动，具体取决于后续活动。预检后监督器将以实际episode均值和加载开销修订北京时间完成窗口。plan_validation.json中的各阶段窗口是独立即时开跑的条件示例。

本回执证明修复、CPU验证、部署与排队完成；实卡BF16显存/吞吐、正式成绩、统计显著性和科研解释待后续运行产出。

## 6. 学习提示

核心概念是共享prefix KV-cache：相同前缀只算一次，各候选后缀仍独立评分，可变cache必须隔离。入口为AgenticModelBackend.select_legal_action和test_HF_constrained_scoring_full_actions_and_all_forward_tokens。可在副本增加一个候选，先预测prefill不变、cached增加42、scored tokens增加该后缀长度，再与参考分数核对。目前记录为接触到的知识，没有用户独立练习证据。

## 最终状态补充（2026-11-29T14:17:48.563032+08:00）

GPU1在初次核查短暂空闲后，现已被外部VLLM PID12298重新占用。四卡当前均有外部进程，IdleGate已清除GPU1的空闲累计；监督器PID1838存活、队列锁有效，仍为waiting/preflight_v2、jobs=[]。本任务未向外部进程发送信号，未派发V2 GPU子进程。14:13的空闲状态保留为历史快照，约14:23派发的条件已不满足，排队和绝对完成时间继续未知。
