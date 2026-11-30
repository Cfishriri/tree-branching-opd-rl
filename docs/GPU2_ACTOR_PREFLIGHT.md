# GPU 2 actor preflight — 2026-11-25

User explicitly requested using newly idle GPU 2 while GPU 3 continues labeling.
Run Qwen2.5-14B-Instruct LoRA rank 16, random node selection, four fresh sibling
continuations, 32768 exact exploration tokens, seed 42, response limit 2048.
Use shuffled eligible GSM8K train positions 512–751 for fitting and 752–767
for the initial/final development check; no GSM8K test examples are evaluated.
This is an engineering preflight, not a method-comparison result.

1. Add explicit development evaluation and test the disjoint sample ranges.
2. Permit explicitly requested concurrent dispatchers to acquire only their
   assigned GPU locks. Default global-lock behavior is unchanged. Verify a busy
   GPU or occupied GPU lock still blocks launch. GPU 3's locks remain untouched.
3. Deploy a new immutable source release and run CPU tests. Recheck identity,
   current processes, queued GPU assignments, and GPU 2 availability before launch.
4. Start one bounded job, inspect actual model loading and generated output,
   record times and receipt. Do not retry failure or start formal RL automatically.

Success requires exact token accounting, a real finite optimizer update, and
complete initial/final development checks. Probability ratios and truncation
still require review before a formal comparison; successful process exit is not
proof of acceptable numerical drift. Estimated run time is 15–40 minutes including
loading, sampling, updates, and development evaluation, based on current 14B
sampling around 70 new tokens/s with allowance for actor updates.

Launched 2026-11-25 16:21:04 Beijing, dispatcher PID 35389, GPU UUID
GPU-34c88f6b-c903-1130-23d0-91735daf479c. Estimated finish 16:36–17:01.
Release: /root/data2/w2s_mvp/releases/actor_preflight_20261125_v1.
Run: /root/data2/w2s_mvp/runs/actor_preflight_20261125.
Server CPU tests: 85 passed, 1 skipped. Source snapshots are immutable.
