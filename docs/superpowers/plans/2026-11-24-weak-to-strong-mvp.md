# Weak-to-Strong MVP Implementation Plan

> Execution: implement inline in this session under the user's explicit request to write and verify runnable code.

**Goal:** Deliver a single-GPU experiment comparing independent GRPO, random branching, and frozen weak-model guided branching at exactly matched exploration token checkpoints.

**Architecture:** One shared PyTorch/Transformers/PEFT training path. Rollouts record behavior log probabilities, branch prefixes are conditioning only, and a hard ledger charges every newly sampled token including rejected/truncated trajectories. Real GPU results remain pending until hardware is available.

**Tech Stack:** Python 3.11, pinned PyTorch/Transformers/PEFT, GSM8K, matplotlib. No distributed runtime or teacher training.

## Global Constraints

- Confirmed: two A800 GPUs, per-card memory not supplied. Independent experiment processes run on separate GPUs; Qwen2.5-3B-Instruct + 0.5B-Instruct, BF16 LoRA. 7B is an explicit override.
- First experiment isolates allocation; OPD is optional and is not part of the first implementation.
- Teachability is a causal trailing-window positive log-likelihood gap, not a validated measure of learning potential.
- Confirmed by user: exact training exploration token budget; evaluation tokens, forward tokens, and wall time separately audited.
- No benchmark improvement claim from synthetic tests. No overwriting existing run directories.

## File map and acceptance criteria

1. `w2s/core.py`, `tests/test_core.py`: numerical answer extraction, hard budget ledger, causal node scores, relative advantages, clipped loss. Verify exact boundaries, signed/fractional answers, all-equal rewards, and prefix masks.
2. `w2s/backend.py`, `w2s/rollout.py`, `tests/test_backend.py`: real Transformers autoregressive sampling, reusable per-node KV prefixes, frozen weak likelihoods, random/entropy/weak selection. Verify copied caches, EOS accounting, selected-node causality, and budget exhaustion with tiny random Qwen models.
3. `w2s/train.py`, `w2s/data.py`: load pinned model/data revisions, initialize LoRA, collect groups, apply one clipped GRPO update per group, evaluate held-out GSM8K at exact checkpoints, log CSV/JSONL and save adapter. Verify actual gradient changes on tiny models and zero training on shared prefixes.
4. `w2s/plot.py`, `scripts/setup.sh`, `scripts/run_all.sh`: fail-fast preflight, sequential methods with same seeds/settings, plots against exploration tokens/all generated tokens/wall seconds, per-run provenance and logs. Verify offline smoke and plot generation.
5. `README.md`, `STATE.md`: exact commands, module map, score/loss definitions, evidence limits, troubleshooting and a short learning exercise.

## Verification commands

```sh
python -m pytest -q
python -m w2s.train --smoke --method grpo --output runs/smoke/grpo
python -m w2s.train --smoke --method random --output runs/smoke/random
python -m w2s.train --smoke --method weak --output runs/smoke/weak
python -m w2s.plot --root runs/smoke
```

Success: tests pass; each smoke run executes real forward/backward on random tiny Qwen, reaches its exact exploration cap and writes metrics/adapter/manifest; plotter rejects mixed benchmark/synthetic runs. GPU smoke and real accuracy remain explicitly unverified locally.

## Execution record

- [x] Budget, reward, score and loss primitives.
- [x] Real cached sampling, weak likelihoods and suffix masks.
- [x] Training/evaluation/logging/checkpoint loop.
- [x] Two-GPU independent-run launcher and plotting.
- [x] 24 tests; four-arm offline forward/backward smoke; figure inspection.
- [x] Code review: repaired saved adapter revision and verified it.
- [x] README, learning exercise, STATE and verification record.
- [ ] Real A800 preflight and GSM8K effectiveness curves: require server access.
