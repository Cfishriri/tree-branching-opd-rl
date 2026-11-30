# GPU 2 log-prob audit preparation — 2026-11-25

## Actual state

The user authorized experiment startup. GPU execution was vetoed by the actual
resource state, before submitting any GPU task. At **17:47:57 Beijing**, the new
server `cs-c58a3-afbe0-server` (SSH 34591) reported GPU 2 UUID
`GPU-34c88f6b-c903-1130-23d0-91735daf479c` using **74513 / 81920 MiB**, 91%
utilization; `VLLM::EngineCore` PID 57481 used 74504 MiB. The latest observed PID
differs from the earlier coordinator notification. GPU 3's existing worker PID
16598 was still present. No remote files or processes were modified. No waiting
queue, watcher, retry, or notification task was installed. Waiting time is unknown.

## Completed preparation

- Read-only download of the existing mixed-node snapshot, fresh groups, original
  status and plan into `runs/gpu2_verify_20261125/source/`. Fixed input checks
  passed: four distinct TRAIN questions, sixteen branches, 3267 suffix tokens,
  matching node IDs, finite cached log probabilities and per-row length alignment.
- Verified all **32** source hashes of the **existing** immutable release
  `/root/data2/w2s_mvp/releases/mixed_probe_20261125_v1` against its plan. This
  does not validate a new audit release; none was deployed.
- Added `w2s/logprob_audit.py`, leaving training and sampling implementations
  unchanged. It forces the original sampled actions without generating new
  tokens or running optimizer updates. The stored behavior denominator remains
  available as an independent reference.
- Local CPU verification: **21 passed**, one existing PEFT warning about the
  synthetic model having no base-model config file. Command:

```powershell
./.venv/Scripts/python.exe -m pytest tests/test_logprob_audit.py tests/test_backend.py tests/test_mixed_node_probe.py -q
```

Artifacts: `runs/gpu2_verify_20261125/preparation_summary.json`,
`remote_readonly.json`, `cpu_tests.txt`, and the source inputs. The summary
contains input/code SHA256 and the exact validation scope.

## Prepared numerical comparisons

| Comparison | Intended diagnostic |
|---|---|
| Forced cached batch vs original cached probabilities | Reproduce the original numerical path |
| Cached batch vs cached single | Batch-shape sensitivity |
| Dummy token 0 vs 1 after a row finishes | Finished-row interaction |
| Shared batch-one prefix prefill vs batch-four prefill | Prefix-cache replication and prefill shape |
| Full-sequence recomputation vs cached batch | Accumulated cached-vs-full difference |
| All logits vs trimmed logits, first 32 suffix tokens | `logits_to_keep` control with bounded output memory |
| Gradient forward vs evaluation forward | Train/eval and checkpointing consistency |
| Real cached denominator vs ratio-one gradient control | Sensitivity of the loss gradient to numerical ratios |

Each comparison reports absolute log-prob p50/p95/p99/max, ratio range, fraction
outside [0.8,1.2] and active clipping fraction. Gradient controls report norms,
cosine and relative L2 difference. The ratio-one control is explicitly diagnostic;
it must never replace behavior probabilities in training or be called a fix.

The CLI supports BF16/FP32 and SDPA/eager conditions. FP32 promotes weights loaded
as BF16, isolating arithmetic precision rather than recovering original weight
precision. Cross-condition comparisons require matching `logps.pt` artifacts.
The first-32-token all-logits check does not prove equality for every longer
suffix or every output shape. CPU tests cannot establish the cause of 14B drift.

## Deferred GPU steps

Before GPU execution: verify new-server identity and root again, run server CPU
tests, deploy a separate immutable audit release and validate its source hashes.
Use paths only under `/root/data2/w2s_mvp`, including caches, logs and temporary
files. Preserve GPU 3 releases and outputs.

The audit CLI itself requires the exact GPU 2 UUID in `CUDA_VISIBLE_DEVICES`,
code and inputs/outputs under the project root, the existing UUID flock, and
a final idleness check. It refuses an owned lock or busy GPU before loading
the model. Existing root cache/temp environment variables must be set at launch.

No new GPU completion time can be stated while the card is busy. After admission,
estimate each numerical condition from the first condition's measured load and
forced-forward timing, and report a Beijing completion interval. The previous
four-group diagnostic took 137.76 seconds overall, including 57.77 seconds of
generation, but the new multi-control audit performs more passes.

Only after resolving the numerical gate should the separate development update,
14B/scorer memory-margin and batched greedy evaluation measurements proceed.
No new development training or batched-eval implementation is claimed here.

## Learning contact

Core concept: mathematically equivalent likelihoods may differ across finite-
precision execution paths; successful backpropagation alone does not validate
importance ratios. Entry points are `forced_cached_logps`, `full_logps`,
`summarize`, and the finished-row CPU test. A small exercise is to change the
dummy token in a test copy, predict which live-row probabilities should change,
then compare against a single-sequence forward. No user practice feedback has
been received; this is recorded as exposure, not independent mastery.
