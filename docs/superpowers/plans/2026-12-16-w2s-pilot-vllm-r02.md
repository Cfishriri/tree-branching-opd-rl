# W2S Pilot vLLM r02 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove runtime LoRA merging and FlashInfer sampler JIT without changing the 12-job pilot.

**Architecture:** Stage immutable BF16 models once on CPU, bind their manifest to the release, and verify the real V1 sampler constructor offline. Initialize the inference process's own CUDA primary context only after admission and UUID verification.

**Tech Stack:** Python, vLLM 0.11.0 V1, PyTorch, PEFT, safetensors, Linux flock.

## Global Constraints

`w2s_pilot_vllm_20261216_r02`, `/root/data2/w2s_mvp`, offline, no GPU access or queue launch during delivery. No writes to existing runs or external claims. Only stopped Pilot r01 scratch may be removed. Preserve all scheduling, scoring and cohort contracts.

---

1. [ ] `tests/test_w2s_pilot.py`, new wake script and queue: enforce native sampler and ninja PATH, test the constructor on a simulated CUDA branch and make UUID verification precede context initialization.
2. [ ] `w2s/w2s_pilot/{common,premerge,backend,jobs,preflight}.py`: publish a CPU-only cache atomically, reject incomplete or mismatched assets, load only cached weights for vLLM, defer B preprocessing to the admitted engine.
3. [ ] Run only the pilot pytest module and pyflakes, review the scoped diff including `error.md`, then run `scripts/sync_git.py --version w2s-pilot-vllm-r02`.
4. [ ] Stage verified Git objects and the three merged models, run `bash -n` and CPU-only `--dry-run`, record the receipt in `tmp/` and hand off without launching.
