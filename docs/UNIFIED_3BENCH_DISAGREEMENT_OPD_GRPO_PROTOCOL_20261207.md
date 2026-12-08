# Unified 3-Benchmark Teacher-Disagreement + Action-OPD (0.25) + GRPO Protocol (2026-12-07)

**Decision status:** approved by user (`2026-12-07 00:23` Beijing) for unified execution across **ALFWorld**, **ScienceWorld**, and **Multi-Hop Search QA (MuSiQue-Ans)** on `:34591` (`/root/data2/w2s_mvp`), queued via a pure-CPU `0 MiB` VRAM dynamic 4-GPU watcher shielding verified `hold_gpus.py` and admitting each GPU once `utilization.gpu < 3%` continuously for `>= 10 minutes` (`600 s`) with zero non-holder compute processes.

## 1. Unified Models, Training Hyperparameters & Budget (Identical Across All 3 Benchmarks)

- **Student**: `/public/huggingface-models/Qwen/Qwen3-8B` (BF16 frozen base + detached cloned frozen FP32 `lm_head` + trainable LoRA `r=16, alpha=32, dropout=0` on `q_proj, v_proj`, `enable_thinking=False`, `seed=20261207`).
- **Frozen Privileged Teacher (`disagreement_opd_grpo` arms only)**: `/public/huggingface-models/Qwen/Qwen3-14B` (BF16 frozen, `torch.no_grad()`, zero decode, identical Qwen3 tokenizer). Chunked `<=8` token-rows FP32 projection + single-event backward + staged rollout/backward, hard peak VRAM cap `<= 72 GiB` on a single A800 80GB.
- **Optimizer & Budget**: `AdamW(lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)`, combined `clip_grad_norm_(1.0)`, `2` complete 4-leaf forests per optimizer step (`8` trajectories/update), **`160,000` newly generated action tokens per arm** (shared prefix counted once; partial final forest logged without updating).
- **Six Single-Card Arms (3 Benchmarks × 2 Arms, Scheduled Dynamically Across 4×A800)**:
  1. `alfworld_disagreement_opd_grpo` vs `alfworld_root_grpo`
  2. `scienceworld_disagreement_opd_grpo` vs `scienceworld_root_grpo`
  3. `musique_disagreement_opd_grpo` vs `musique_root_grpo`

## 2. Unified Turn-Level Disagreement Forking + Strict Action/Query-Span OPD (0.25) + GRPO

- **Treatment (`disagreement_opd_grpo`)**:
  1. Run 1 blind trunk and **retain it as leaf 0** (zero discarded rollouts).
  2. Over the trunk's first `<= 8` decision turns (`<= 6` search turns on MuSiQue), compute Turn-level Disagreement strictly on the effective **Action / Query-body token span `M_t`** (**100% masking out `Thought`, `Observation` / `<information>`, prompts, template tags, special tokens, and EOS**):
     `D_t = mean_{i in M_t} KL(p_student(. | x_<i) || q_teacher(. | x^priv_<i))`
     (also log shadow Action-Entropy `H_t` and symmetric `JSD_t` on exact `M_t` for correlation monitoring).
  3. Fork at `t* = argmax_t D_t` (earliest tie-break; fallback to root if no valid turn), deterministically restore exact environment & public prompt state right before turn `t*`, and sample **3 fresh blind sibling continuations** (4-leaf forest).
  4. **Objective (Fixed `0.25` Weight, Anti-ERR-001)**: `L = L_GRPO + 0.25 * L_OPD_action`.
     - `L_GRPO`: 4-leaf group-relative PPO clip (`eps=0.2`, `A_k = r_k - mean(r)`) on blind actor tokens (observations/prompts masked out).
     - `L_OPD_action`: mean reverse-KL `KL(p_student || stopgrad(q_teacher))` strictly over **ALL parseable Action/Query tokens (`M_t`)** on the shared prefix + all 4 suffixes, across **ALL complete forests including `K=0` and `K=4`** (no mixed-only gate, no `k=0,1` truncation; exact zero gradient on `Thought` and `Observation`).
- **Control (`root_grpo`)**: Identical initial LoRA weights (`seed=20261207`), identical task order, identical `160,000` generated token budget, `4` independent root-to-leaf blind rollouts per task, pure `L_GRPO`.

## 3. Three Benchmark Contracts (Zero Eval Leakage)

| Benchmark | Train / Blind Eval Splits | Action Format & Effective Span `M_t` | RL Reward `r` | Train-Only Privileged Teacher Info (`14B`) |
|---|---|---|---|---|
| **ALFWorld** | Official `3,553` train (6-type stratified) / Official `valid_unseen` (`134`) + 32-task curve at `0/40/80/120/160k` | `Thought: ... \nAction: <cmd>` (`L=50`, `96` tok/turn, `T=0.8`); `M_t` = delimiter-aware Action tokens (`masks.py`) | Binary `won in {0, 1}` | Step-0 initial PDDL object-location facts mapped to public names |
| **ScienceWorld** | Official `get_variations_train()` (`simplificationStr="easy"`, stratified across all runnable task types) / Frozen stratified `get_variations_dev()` (`120` variations) + 30-var curve at `0/40/80/120/160k` | Identical `Thought: ... \nAction: <cmd>` (`L=50`, `96` tok/turn, `T=0.8`); `M_t` = identical `masks.py` Action tokens | Terminal normalized score `max(0.0, score) / 100.0` (report both mean score & 100%-win rate) | Train-only initial object/room locations & high-level subgoal target summary derived from variation metadata (zero verbatim gold action script, zero eval access) |
| **MuSiQue-Ans (Multi-Hop QA)** | Official `19,938` train (`bm25_index_v1`, unchanged) / Frozen `main_panel` (`400` hop-stratified) + 64-q curve at `0/40/80/120/160k` | Clean no-`<think>` prompt (brief 1-sentence reasoning + `<search>query</search>` or `<answer>short answer</answer>`, `6` calls, `256` tok/turn, `512` total, `12` query-body tokens, `T=1.0`); `M_t` = `<search>` query-body tokens | Binary official Answer EM `in {0, 1}` | Unordered gold supporting passages `S_gold` (128 tok each in fixed hash order; zero DAG, zero final answer string) |

## 4. Dynamic 4-GPU Pure-CPU Queue & Strict Admission Contract (`:34591`)

- All writable code, JDK (`tools/jdk`), venv packages, caches, temp, logs, and run outputs live strictly under `/root/data2/w2s_mvp/`. Read-only `/public/huggingface-models/Qwen/Qwen3-{8B,14B}` untouched. Preserve all historical `STOP` files unchanged. `retry=false`.
- **Per-GPU Admission Rule (Shielding Verified `hold_gpus.py`, `< 3%` Util for `>= 10 min`)**:
  - Pure-CPU watcher (`0 MiB` VRAM, poll `15 s`, max wait `48 h`, respects run-local `STOP`).
  - Verified holder mask: ignore ONLY processes whose live `/proc/<pid>/cmdline` is `python3 -u /root/data-y/zhangminyu/OPRD/jspace/merge/hold_gpus.py` with `used_memory <= 8,192 MiB`.
  - A GPU is idle-candidate iff `utilization.gpu < 3%` (`<= 2%`) AND **zero non-holder compute processes** exist on that GPU (never touch active `ray::WorkerDict` / `VLLM` or any other user process!).
  - Once a GPU stays idle-candidate continuously for `>= 600 s` (`10 minutes`): acquire its canonical UUID flock, re-verify exact `(pid, start_time, cmdline)` of any `hold_gpus.py` on THAT GPU via `pidfd`, send `SIGTERM` ONLY to that verified `hold_gpus.py`, verify `0` compute apps & `used_mib <= 4096`, and launch the next queued arm resident (`train -> blind eval`, zero inter-eval idle gate!). When an arm finishes on a held GPU, immediately run the next remaining queued arm under the same lock until all 6 arms are assigned; release each GPU immediately once no queued arms remain.
- **Required Monitoring Logs (All 6 Arms)**: `val_curve.jsonl` (same-token-budget validation curve), `blocks.jsonl` & `fork_metrics.jsonl` (`mixed_rate`, `k_zero_rate`, `Entropy` vs `Disagreement` distribution & Pearson/Spearman correlation, `rl_grad_norm`, `opd_grad_norm`, `effective_grad_ratio`, `selector_wall_seconds`, `peak_vram_gb`), and final blind evaluation JSON + `summary.json`.
