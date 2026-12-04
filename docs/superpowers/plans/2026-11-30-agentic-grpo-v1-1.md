# Agentic GRPO V1.1 Implementation Plan

**Goal:** Implement the approved V1.1 offline protocol and local CPU acceptance only.

**Architecture:** Keep the existing forest/ledger/gradient pipeline. Add one deterministic public context module shared by the Controller and S_rule, use top-1 selection with independent keyed fallback/HT RNG, and align HT to the existing E0 references.

**Tech Stack:** Python, PyTorch, Transformers/Qwen3, pytest.

## Constraints

- No remote release, GPU, queues, training, task reselection, or historical artifact changes.
- Six core arms, five exploratory mechanisms, C_max=19200/HT=24000, 14 Holm comparisons.
- Full candidate D, state-before-action tags, shared compressed text, actual chat-template cap 3072, output cap 64.
- Preserve metadata_matching v4 and frozen pilot_12/main_24.

## Implementation and verification

- [x] Update protocol.py, ledger.py and queue validation; reject stale protocol, budget and comparison family.
- [x] Create context.py: public-only state prefixes, Action span entropy/midrank, deterministic compression and audit hashes; preserve all depths and full goal.
- [x] Update models.py: frozen system prompt, greedy top-1, strict JSON, zero retry, recorded failure.
- [x] Update sampler.py: all depths, independent tie/fallback/HT RNG, S_rule and same-trunk shadow diagnostics.
- [x] Correct gradients.py by 3/4 and remove runner reference rescaling; expose shadow summaries.
- [x] Extend tests/test_agentic_grpo_info.py with parser, compression, leakage, timing, all-depth, HT enumeration, queue and shadow assertions; retain tiny real CPU Qwen3 checks.
- [x] Run `.venv/Scripts/python.exe -X utf8 -m pytest tests/test_agentic_grpo_info.py -q`; fix all failures.
- [x] Run full `.venv/Scripts/python.exe -X utf8 -m pytest -q -rs`, retain native UTF-8 log, source hashes and exact platform skips.
- [x] Write runs/agentic_grpo_info_20261130/gpt_v1_1_task1_report.md with evidence and remaining Linux/Pilot limits.
