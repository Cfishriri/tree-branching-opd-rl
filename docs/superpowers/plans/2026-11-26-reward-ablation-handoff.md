# Reward ablation and dependent queue implementation plan

**Goal:** User-authorized small reward calibration after residual GRPO and utility finish, without reviving stopped historical jobs.

**Architecture:** A single FP32 14B LoRA process collects shared candidate pools at one fixed base checkpoint. Five selection rules use the same pool; selected groups receive one real AdamW update from identical initial parameters/state and independent evaluation. A CPU supervisor waits for both real exit receipts, validates raw final data, then claims an idle listed GPU through existing admission.

**Tech stack:** Existing PyTorch/PEFT, MATH contract B verifier, existing backend and exact same-parent GRPO update.

## Locked design

- Reference: 8 shuffled actor_train questions, 4 independent completions each. Estimate reward ascent gradient with leave-one-out baseline and sequence-summed log probabilities. No reference update.
- Calibration: 4 further actor_train questions, root plus up to 2 prefix nodes, 4 siblings each. Freeze RMS scales for signed proxy and pre-clip gradient norm; median positive cost scale. Floors 1e-8 prevent division by zero. Floors/zero reference must be reported, never used as a hidden gate.
- Validation: 4 further questions, same candidate construction. Each block has 64 disjoint dev questions, covering all 256 dev questions once per arm. No use of sealed test labels for reward or selection.
- Proxy: phi = reference ascent gradient dot actual displacement produced by fresh AdamW at learning rate 1e-5, zero decay, clip norm1, existing token-mean GRPO loss. No idealized SGD approximation.
- Score: phi/s_phi - 0.1*C/s_C + a*4*p_hat*(1-p_hat) + b*G/s_G, with (a,b)=(0,0),(.25,0),(0,.25),(.25,.25). Static random ignores all scores. All-correct/all-wrong groups stay; binary actor rewards unchanged.
- Weights .25/.1 are declared screening choices, not derived optima. Mixed term is empirical variance, not guaranteed learning value. No per-node normalization or clipping negative proxy values.
- Charge all newly decoded candidate tokens to every arm, including discarded candidates and main trajectory exactly once. Prefix prefill is a separate forward counter. Reference/calibration generation and backwards, real updates, actual/deduplicated evaluation costs separate. Report selected loss tokens; do not equate them with generation budget.
- Same choices share evaluation, but standalone evaluation token cost is retained per arm. Static unchanged actor is an additional diagnostic.
- Outcome-informed oracle reward calibration, not evidence of an online learned controller or end-to-end sampling efficiency. Four updates/arm is a screening exercise. Ties/uncertain differences are inconclusive. Primary outcome is real held-out accuracy change; mixed frequency/norm/score are diagnostics.

## Files and verification

- [x] w2s/reward_ablation.py: fixed parameter restore, reference gradient, actual displacement, selectors, ledger, raw outcomes and real evaluation.
- [x] tests/test_reward_ablation.py: real versus scored update, restore/constant outcomes, signed score/length effect, prefix accounting, CPU end-to-end and no-overwrite.
- [x] scripts/reward_ablation_queue.py: two completed controls/exit0, exact training ledger and finite probabilities, raw final evaluation; invalid dependency stops, idle/UUID locks, no retry or old STOP removal.
- [x] tests/test_reward_ablation_queue.py: real subprocess, both dependencies, failed/incomplete receipts, STOP, GPU lock, pinned asset mutation, no overwrite.
- [x] Linux CPU validation: 32 passed, 6.93 seconds. Initial packaging missed the GPU parser; fixed before any GPU launch.
- [x] Release under /root/blockdata/w2s_mvp/releases/reward_ablation_20261126_v1; one supervisor PID535209 verified waiting_dependency at 21:17 Beijing, old STOP files preserved, no new GPU worker launched.

## Runtime and failure interpretation

Prior FP32 dev evaluation: 256 questions in about 5100 seconds with batch8. This trial has 256-1024 actual dev completions depending on duplicate selections/zero-update reuse, plus at most 278528 new reference/candidate tokens. Expected runtime 3-8 hours excluding queue; revise using actual samples. Both residual jobs still need full 2706-question final tests, currently roughly another 17-20 hours. No automatic retry on OOM, verifier issue, numerical audit failure, missing output or dependency failure. Zero reference gradient/identical arm choices are uninformative/inconclusive, not a win.
