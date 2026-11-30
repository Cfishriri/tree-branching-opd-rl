# Gate queue integration contract

Status (2026-11-26 Beijing): integrated v3 Linux release passed220 CPU tests/1 platform skip; frozen audit -> G1 -> G2 queue is running as PID15125 and waiting for an idle GPU. Current evidence and operating notes: docs/QUEUE_TAKEOVER_20261125.md. Earlier test counts and pending items below are the preserved original handoff history.

Owned files: w2s/gate_queue.py; scripts/prepare_hard_math_queue.py; scripts/start_hard_math_queue.py; tests/test_gate_queue.py. Existing gpu_queue and experiment modules are not modified.

## Experiment child handshake (Codex integration)

Parent sets CUDA_VISIBLE_DEVICES to the claimed GPU UUID and retains both deployment/locks/queue.lock and deployment/locks/<UUID>.lock. On Linux it passes both file descriptors to the child:

- W2S_QUEUE_LOCK_PROTOCOL=inherited-v1
- W2S_QUEUE_HELD_GPU_LOCK=<UUID>
- W2S_QUEUE_HELD_GPU_LOCK_PATH=<absolute lock path>
- W2S_QUEUE_HELD_GPU_LOCK_FD=<inherited fd number>
- W2S_QUEUE_HELD_QUEUE_LOCK_FD=<inherited fd number>
- W2S_QUEUE_PARENT_PID=<parent PID>

Child must validate matching CUDA_VISIBLE_DEVICES/UUID, project-root lock path and inherited FD inode before relying on the handoff. It must NOT open the lock path and attempt another flock. Keep inherited descriptors open until child work ends. Do not run the child's standalone 'GPU must have zero processes' check after PyTorch has allocated on the device. In standalone mode retain its ordinary idle check and lock acquisition. Never use this environment marker to skip locks without valid inherited descriptors in production.

Integration resolved: logprob_audit.py and hard_math_probe.py now use gpu_admission.admit_gpu, validating the inherited parent/path/FD protocol without re-locking. Real Linux child/flock tests pass. The queue did not edit those experiment files.

## Status files

Every child must create its declared output directory exclusively (refuse existing directory), then write output/status.json atomically. Process must exit 0 to be accepted.

- audit: {"status":"completed","formal_training_ready":true|false}. Missing readiness acts as false. When plan.allow_frozen_probes_after_failed_audit is true, false allows frozen g1/g2 only; train remains blocked. No flag can authorize training without true.
- g1_probe / g2_probe: {"status":"completed","gate_passed":true|false,"gate_failures":[...]}. Missing/nonboolean/false gate_passed stops the whole queue. Reason aliases gate_reasons/reason are also recognized.
- train: existing gpu_queue.validate_job checks exact tokens, metrics.csv, train.jsonl and optional actual update.

Module mapping: audit -> w2s.logprob_audit; g1_probe/g2_probe -> w2s.hard_math_probe; train -> w2s.train. The producer supplies the complete argv including the probe's phase flag; the queue does not guess CLI flags. Exactly one --output PATH or --output=PATH must match the declared output. Duplicates and argparse abbreviations are rejected. Stages cannot go backwards.

## Preparation input schema

Run preparation in the repository's Python environment, with repository as working directory. JSON spec:

~~~json
{
  "server": {"profile":"new", "hostname":"ACTUAL_HOSTNAME"},
  "python":"/root/data2/w2s_mvp/.venv/bin/python",
  "g0":{"path":"/root/data2/w2s_mvp/runs/G0/report.json"},
  "assets":[
    {"role":"model","path":"/absolute/read-only/model-shard.safetensors","sha256":"EXPECTED_64_HEX"},
    {"role":"data","path":"/absolute/read-only/data.parquet","sha256":"EXPECTED_64_HEX"}
  ],
  "allow_frozen_probes_after_failed_audit":true,
  "env":{"HF_HUB_OFFLINE":"1","HF_DATASETS_OFFLINE":"1"},
  "jobs":[
    {"name":"audit","kind":"audit","output":"audit",
     "argv":["{python}","-m","w2s.logprob_audit","--output","{output}"]},
    {"name":"g1","kind":"g1_probe","output":"g1",
     "argv":["{python}","-m","w2s.hard_math_probe","--output","{output}"]},
    {"name":"g2","kind":"g2_probe","output":"g2",
     "argv":["{python}","-m","w2s.hard_math_probe","--output","{output}"]}
  ],
  "postprocess":null
}
~~~

This is a schema example, not a runnable experiment: supply all actual required child CLI arguments and every loaded model/data asset with its real expected hash. G0 report must contain {"status":"passed"} only after real CPU acceptance. Preparation records its hash, checks assets, includes repository Python module hashes, verifies hostname/root, and refuses an existing run directory. The runner verifies evidence again. Shared source assets are read-only; all new outputs remain in the project. Hash checking verifies the explicitly listed files; the producer must list the complete actual model shards/config/tokenizer and dataset inputs, not an unrelated sample file. This queue does not infer a complete model inventory from arbitrary child arguments.

Every job may include estimate={"work_units":100000,"units_per_second_low":20,"units_per_second_high":40,"overhead_seconds_low":120,"overhead_seconds_high":300,"basis":"named preflight measurements; loading and evaluation included"}. Units must match the reference throughput. Without a reference it records pending_first_samples / 待首批样本估算. Estimates appear at launch_checked and job_started in state/events with Asia/Shanghai timestamps. Queue wait is explicitly unknown, separate from runtime.

## Commands

~~~bash
python scripts/prepare_hard_math_queue.py --spec /root/data2/w2s_mvp/queue_spec.json --run-name hard_math_gate_20261125_a
python scripts/start_hard_math_queue.py --manifest /root/data2/w2s_mvp/runs/hard_math_gate_20261125_a/plan.json
~~~

No --start-now by default. Only an explicit manual authorization may use it; first job still requires current idle conditions, GPU lock and final recheck. Every subsequent job waits afresh for >600 seconds. --local-test produces/accepts test plans only and cannot be mixed with production. Old server profile uses the explicitly verified project under /root/blockdata.

Outputs: run/launch.json, launcher.log, queue/state.json, events.jsonl, <job>.log, and exclusive child output directories. Create queue/STOP to stop after an active child completes; never kills another job. A child failure, missing completion or failed gate has no automatic retry. No postprocess means skipped, with no mandatory plotting.

The shared advisory locks coordinate this project's tools. They cannot prevent an unrelated scheduler from launching after the final GPU check. Runtime ETA logs do not send notifications.

## 本轮验收结果与交付边界

- 本地 Windows / Python 3.11，全量命令：.venv/Scripts/python.exe -m pytest -q --tb=short；结果 126 passed、11 skipped、16 warnings，15.74 秒。警告来自已有 Matplotlib/PEFT 依赖。
- 新增 test_gate_queue.py 共 40 个用例，全部纳入上述通过结果；包含真实无 GPU 子进程、600 秒边界、每阶段重置计时、审计失败/布尔值缺失、门控停止、锁互斥、STOP、已有目录保护、哈希检查、输出参数歧义、启动器不抢占状态目录及北京时间估算。
- Linux 专用的现有测试在 Windows 跳过；本轮未声称 Linux 继承 FD 分支已实测。上线前须在服务器做 CPU 队列测试与子进程锁协议验证，不需要加载模型或启动 GPU 实验。
- prepare/start/gate_queue 三个 CLI 的 --help 均已运行通过。
- 未修改 gpu_queue.py、core.py、sympy_verifier.py、data.py、train.py 或 logprob_audit.py；本轮仅新增自有文件，没有 SSH、没有部署、没有新 GPU 任务。
- 与 Codex 的剩余集成点：实际 G0 report、完整资产哈希、完整 probe CLI、logprob_audit/hard_math_probe 的 inherited-v1 锁协议。全部定稿后再 prepare；准备后修改任何已绑定源码，应生成新的 run-name 和 plan，不能静默沿用旧证据。
- 学习入口：w2s/gate_queue.py 的 validate_stage 和 run_queue；可在测试副本里把 audit readiness 改为字符串 "true"，预测 train 是否会启动，再运行对应测试。本轮仅算接触到严格布尔门控与空闲计时，未认定用户已独立掌握。
