# Coordinator takeover: queue integration review

Final review checkpoint: source changes are now in w2s/gate_queue.py, scripts/prepare_hard_math_queue.py, scripts/start_hard_math_queue.py and tests/test_gate_queue.py. Review these final changes for blockers, especially real code_dir/cwd/PYTHONPATH binding and preserving project-root locks/output/cache. The v3 immutable snapshot is recorded in runs/queue_takeover_20261125_v3/release_manifest.json. Production CPU acceptance is running with CUDA_VISIBLE_DEVICES empty using runs/queue_deploy/takeover_cpu_accept_v3.py. v2 stopped at CPU collection because monitor/gpu_monitor.py was missing from its package, and will not be used for experiments. v3 includes every monitor Python module without any credentials/config files. The Linux frozen-only report is explicitly rejected for any plan with a train job. No need to repeat the completed full Windows suite or launch anything. Please report concrete important issues or readiness.

User authorized taking over Gemini and ensuring the already-approved audit -> G1 -> G2 queue proceeds correctly. No formal training is authorized without numerical acceptance.

Independent reviewer task (read-only): review w2s/gate_queue.py, scripts/prepare_hard_math_queue.py, scripts/start_hard_math_queue.py, w2s/gpu_admission.py, w2s/hard_math_probe.py, and docs/G0_HARD_MATH_DELIVERY_20261125.md. Identify blockers for a Linux-only immutable-release deployment. Review current changes again if the source changes while you work. Do not modify shared files or launch anything.

Known integration gaps for root to address:
- Existing queue assumes code lives at project root; new audited code is in releases/g0_20261125_v1. Add explicit code_dir within project releases, preserving output/lock/cache project root, and bind executed sources.
- Original G0 aggregate remains blocked because Windows OS isolation is absent. Linux-specific G0 may pass only after source hashes, Linux tests, sandbox, census, and synthetic plumbing evidence are actually checked. Do not replace original blocked report or claim Windows passes.
- Need fresh remote identity, GPU/process/queue observation; complete model/tokenizer/audit-input/data hashes; real Linux CPU integration verification before background submission.
- Planned queue: audit fixed diagnostic data (false readiness may allow frozen probes), B g1/200 at response cap 2048, then independent B g2/128. Any probe gate false stops; no fallback or automatic retries; no train entry.
- Default idle strictly >600 seconds each stage; shared project queue/GPU UUID locks.

Success: actual queue PID and state verified on the new server, default idle gate enabled, new outputs exclusive, runtime/Beijing ETA evidence persisted. All new server writes stay under /root/data2/w2s_mvp.
