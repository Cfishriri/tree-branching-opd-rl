# G0 hard-MATH engineering delivery

Commissioned workday: 2026-11-25. Verification continued into 2026-11-26 Beijing time. **Overall status: blocked.** No GPU model, actor update, or production queue was started in this implementation task.

The requested Windows and Linux symbolic isolation contract is not fully met: Linux has a default-deny seccomp filter and an address-space limit; Windows has a Job Object memory/process limit and a Python audit policy, but no OS-level file/network isolation. The machine-readable report deliberately says status=blocked; it must not pass queue preparation.

## Delivered implementation

| Files | Behavior |
|---|---|
| w2s/answers.py, w2s/core.py | Balanced final box/hash extraction, strict comma groups, exact Fraction values, structured states, unresolved reward refusal; GSM8K compatibility retained |
| w2s/sympy_verifier.py, w2s/sympy_worker.py | Whitelisted AST, rational/arithmetic/pi/real roots, bounded integer powers, exact comparison, explicit unknown, killable worker, complexity/depth limits and platform capability reporting |
| w2s/data.py, scripts/prepare_math_data.py | All 14 pinned source hashes/counts verified; all original test hashes reserved before eligibility filtering; disjoint train-only probe/train/dev pools and sealed original test |
| w2s/candidates.py | Original-token newline boundaries, gap32 grid fill, first64/tail64/max16; excludes the first final-answer marker and all later positions |
| w2s/hard_math_probe.py | Frozen temperature1 G1/G2, no optimizer; all-question G2 mean includes zero-candidate questions as zero opportunities; uniform distinct min(2,C) nodes and four fresh siblings; unique-question/complete-sibling validation; atomic status, raw pending evidence, Wilson and question bootstrap intervals |
| w2s/backend.py, w2s/train.py | Optional batched greedy evaluation, left padding with explicit attention/position masks; evaluation token accounting separate |
| w2s/gpu_admission.py, w2s/logprob_audit.py | Any assigned GPU UUID, inherited-v1 parent/path/FD device+inode validation; no re-lock or self-allocation idle recheck; standalone lock and A800 idle check retained |
| scripts/fetch_teachability_artifacts.py, scripts/analyze_teachability.py | Read-only completed-artifact download with SHA256; full 512-question/node ledger checks, candidate coverage, legacy baselines and reward re-audit |

Queue-owned source files were read and snapshotted but not edited. No queue plan was prepared or launched. The audit remains a diagnostic and conservatively emits formal_training_ready=false; this implementation does not authorize training.

After the v2 snapshot, the four separately owned queue files changed in the shared workspace. Report hashes record this drift. Test counts below certify the frozen v2 snapshot; they do not certify the newer workspace queue files. Combine and verify a new shared snapshot before production preparation; do not silently substitute those files into the tested release.

## Verification and artifacts

- Windows full suite: **206 passed, 12 skipped**, 21.79s. Linux full suite: **217 passed, 1 skipped**, 35.68s. Existing dependency warnings remain. All 218 collected cases are represented across the two platforms; a skip is not a pass on that platform.
- Linux includes a real pass_fds child with parent-held GPU/queue flocks, FD validation and independent lock-conflict checks. It does not allocate a GPU.
- Linux worker checks reject Python file read/write/socket, direct libc file open/socket, and a 600 MiB allocation against the 512 MiB limit. Timeout tests kill the actual worker. Windows tests establish only the declared audit/Job capabilities.
- Independent review found five issues (answer-region nodes, Gate validation, comma-group digit limit, comparison-intermediate classification, postconstruction depth). All were fixed and covered; follow-up: 73 targeted tests passed, no remaining issue in that review scope.
- Local full census and prepared pools: runs/G0_20261125/math_v2/. Data version v1 is preserved; v2 additionally reserves all original test hashes. The v1 code release and CPU evidence are also preserved; code release v2 additionally fixes the G2 denominator. A/B manifest JSON content and partition SHA256 values match across platforms; manifest line endings differ (Windows CRLF, Linux LF).
- Linux evidence downloaded with hashes: runs/G0_20261125/linux_artifacts_v2/; deployment hashes: release_manifest_v2.json and remote_release_v2.json beside it.
- Separate server release: /root/data2/w2s_mvp/releases/g0_20261125_v2; CPU results/data: /root/data2/w2s_mvp/runs/G0_20261125_cpu_v2. Hostname checked before writing: cs-c58a3-afbe0-server, SSH34591. Runtime/cache/temp/log/output paths are beneath the project root; CUDA visibility was empty for validation.
- Local and Linux standalone G1/G2 tiny smokes completed with 64 / 288 generated tokens, four synthetic questions each. They have zero optimizer updates and deliberately fail the formal Gate; they are plumbing evidence.

## MATH census

Source: EleutherAI/hendrycks_math, revision21a5633873b6a120296cce3e2df9d5550074f4a3, original train7500/test5000. Source manifests retain every parquet SHA256. Gold self-consistency accepts **9542/12500 under A**, **10306/12500 under B**. The other2958/2194 are invalid or outside the declared gold grammar, represented as invalid_gold verifier errors in census; they are excluded with reasons rather than treated as wrong model answers. No unresolved worker error/timeout/unknown was observed in this census. Parsing a gold against itself is not independent verification of source mathematical correctness. Dataset licensing metadata was not independently audited in this task.

Final eligibility: Level3–5, no Asymptote problem, exactly one final answer box, accepted contract. No exact duplicate was removed in these retained pools; the reservation rule also excludes a train problem matching any original test question even if that test gold was filtered out.

| Partition | A | B |
|---|---:|---:|
| sealed original test |2504|2706|
| g1_debug |32|32|
| g1 |200|200|
| g2 |128|128|
| g2_reserve |128|128|
| dev |256|256|
| actor_train |3053|3349|

Sealed test counts refer to the contracted subset, not the entire MATH test set. Debug and reserve pools cannot silently pass the standard Gate.

## Historical 512-question result correction

Evidence: runs/G0_20261125/teachability_analysis_v2/analysis.json, based on512 questions,758 nodes and3032 sibling suffixes. Input hashes, prefix relationships and the generation ledger were checked. Original labels and scorer artifacts were preserved.

The new last-marker parser changes20 sibling rewards, all0→correct;19 mixed nodes become nonmixed. Mixed count is **35/758 (4.62%)**, formerly54/758(7.12%); corrected counts are train23/validation6/test6. Five main answers change0→correct, giving **493/512 (96.29%)**, formerly488/512. Inspected examples contain an earlier #### followed later by the actual final marker; the old regex greedily consumed both across lines.

On **legacy labels**, best Epoch1 scorer selects4/26 mixed questions on the multinode test subset (74 nodes), versus Random expectation3/26, Entropy2/26, Earliest/Latest/depth-fit/cost-proxy3/26. Scorer legacy selected cost is31466 tokens,0.1271 mixed/1000tokens; Random0.0951. The deployable train-prior legacy Brier baseline is0.09798 on this subset; aggregate scorer Brier0.07418 concerns all101 test nodes and cannot substitute for subset Brier.

Per-node scorer predictions were never saved. Corrected scorer selection, multinode AUROC/AP/Brier, paired bootstrap and scorer cost-head selection remain unavailable. Cost-only is a train-fit depth cost proxy. The legacy4/26 is contaminated by reward extraction errors and does not establish useful ranking. No scorer was re-run.

| Candidate rule | >=2 | >=4 | none |
|---|---:|---:|---:|
| original collected |42.19%|8.20%|21.48%|
| grid32 / tail64, starts32 |99.02%|78.52%|0.20%|
| grid32 / tail32, starts32 |99.80%|90.43%|0%|
| step_gap32_v1 |84.57%|39.06%|0.98%|
| step gap48 |76.95%|21.29%|0.98%|
| step gap64 |67.77%|10.16%|0.98%|

Grid rows use the legacy grid function for offline comparison; step rows include answer-region exclusion. Coverage measures available cuts, not newly measured mixed rates or learning gains.

## Exact CLI prepared for later review

These are **not executed GPU commands**. G0 is blocked; full loaded-model asset hashes and a production queue plan are still required. A standalone call needs one real idle GPU UUID in CUDA_VISIBLE_DEVICES; queue children receive the inherited-v1 environment from the parent. Set project-local caches/temp as documented for the existing queue.

~~~bash
cd /root/data2/w2s_mvp/releases/g0_20261125_v2
/root/data2/w2s_mvp/.venv/bin/python -m w2s.hard_math_probe \
  --stage g1 --partition g1_debug \
  --data-manifest /root/data2/w2s_mvp/runs/G0_20261125_cpu_v2/math/A_manifest.json \
  --model /public/huggingface-models/Qwen/Qwen2.5-14B-Instruct \
  --max-new-tokens 2048 --seed 20261125 \
  --output /root/data2/w2s_mvp/runs/hard_math_g1_debug_20261125_a
~~~

Formal G1 uses --stage g1 --partition g1 and a new exclusive output; G2 uses --stage g2 --partition g2, its independent128-question pool and another new output. Contract B uses B_manifest.json; do not merge A/B results as one task. Response caps are2048 or4096; changing the cap requires a newly locked configuration. CPU-only usage is python -m w2s.hard_math_probe --stage g1 --smoke --output NEW_PATH (similarly g2). Training evaluation accepts --eval-batch-size N (default1).

Audit CLI: python -m w2s.logprob_audit --snapshot SNAPSHOT --groups GROUPS --output NEW_OUTPUT --precision bf16 --attention sdpa [--gradient-check]. All three paths must be in the project. The stored diagnostic inputs are not arbitrary held-out gold.

## Learning entry

Core concept: **reward extraction can change the target label before model training is assessed.** Read answers.final_region → verify_rational → hard_math_probe.probe_summary. In a copy or Python scratch file, compare an earlier #### plus newline plus 15#### 15 against gold #### 15, then predict how one false zero in four otherwise correct siblings changes mixed. Run the answer regression afterward. Explain separately what a passing parser test, frozen probe and generalization result establish. User has not submitted an exercise or explanation; record exposure only.
