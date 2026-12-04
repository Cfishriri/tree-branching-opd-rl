# V4.1 Numerical Recovery Implementation Plan

**Goal:** 修正本次 BF16 行为概率审计问题，并确认单个已授权 V4.1 实验恢复运行。

**Naming:** 按2026-12-01用户更正，当前实验统一称为V4.1；设计无重大改变时沿用当前版本。下文run/release的v4、v5均为历史部署标识，保留实际路径，不据此升级实验版本。

**Architecture:** 保持冻结实验目标、生成预算与三项概率门槛，仅稳定 BF16 计算路径；优先核验已有恢复任务，避免重复派发。失败产物与历史 STOP 全保留。

**Tech Stack:** PyTorch、Qwen3、LoRA、现有 UUID/flock 队列、SSH 只读取证。

**后续更新（2026-12-01 11:00）：** 下列10:29为历史启动核验，旧部署轮次5随后在第276次生成max=0.64036失败。按用户新重启指令，已实施FP32输出头及异常取证、6项本地/2项Linux定向断言和2次真实GPU生成短检；10:58:09启动独立V4.1 run，11:00:46确认GPU1 worker运行。完整回执见 runs/agentic_v4_opd_20261130/restart_v41_20261201/RESTART.md。不称断点续训，不宣称完整Stage0通过。

- [x] 核查旧失败：run v4 首个 M1 scout 第21次生成 max=.50464594>.50，664生成Token、无完整forest及AdamW更新。证据见 `runs/agentic_v4_opd_20261130/stage0_diagnosis_20261201_101407/`。
- [x] 核查实际修复：远端部署轮次5 `trainer.load_models` 已设置 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`；mean<=.05、max<=.50、forced-cache<=1e-3不变，原behavior概率不改写。
- [x] 读取既有真实GPU定向验收：`/root/data2/w2s_mvp/runs/v4_numeric_probe_user_20261201/receipt.json`，24步、820生成Token、gate_passed=true。只说明短数值路径通过，不等于Stage0或训练完成。
- [x] 核验同一V4.1实验已恢复：新机部署轮次5，监督器49309、worker53685，GPU1 UUID锁，首步审计通过，队列running。不得另起重复实验或改写正在运行的发布。
- [x] FP32输出头及异常样本保存为未部署备选：仅5项直接相关CPU测试与独立静态审查；保留候选，生产工作区恢复至既有部署轮次5数值设置。
- [x] 保存10:29:31最终只读启动状态与时间估计；Stage0完整结果仍待运行生成，不把进程存活当作门禁通过。

本轮不运行全仓测试、不重复补采GPU诊断、不改变研究设计或新加实验。GPU1占位尝试因既有worker的UUID锁退出，未加载模型，未重试。
