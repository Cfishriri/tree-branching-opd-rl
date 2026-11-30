# Mixed-node actor diagnostic — 2026-11-25

The GPU-2 development run finished at 16:42:48 Beijing with 32768 exploration
tokens and zero optimizer updates. Among 31 groups, 29 were all-correct, one
all-wrong, and one incomplete. The finite-update gate correctly rejected it.
Do not retry that run or relabel it successful.

Next, snapshot four already completed, question-distinct mixed nodes from the
label TRAIN split only, with their original rewards, suffixes, answers, and
source hashes. This is a deliberately selected engineering diagnostic. It is
not an unbiased comparison or an evaluation of scorer performance.

On idle GPU 2, load initial 14B+LoRA, sample four NEW siblings at each fixed
prefix, and compare cached sampling log probabilities with full-sequence
recomputation. Before any optimizer update, audit all four groups. If a fresh
group is mixed, perform one real GRPO update on that group, checking finite
gradients and actual LoRA weight changes. If all fresh groups are uniform,
exercise backward once on a stored real mixed group, explicitly using
recomputed reference probabilities: original behavior log probabilities were
not stored, so this replay path cannot validate on-policy importance ratios.

Record which path was used, all fresh generated tokens, replay provenance,
forward-only audit cost, train forward cost, memory, timing, numerical drift,
and actual parameter change. Never use this diagnostic adapter to initialize
formal comparison arms. Its success does not automatically admit formal RL.

Verify CPU tiny-model sampling/backward and uniform-reward rejection; preserve
running GPU-3 labels and phase-2 handoff. Use the same GPU UUID locks, a new
immutable source release, separate output, and a single bounded job with no
automatic retries. Estimate 5–15 minutes including load and all checks.

Started 2026-11-25 16:51:45 Beijing on GPU 2, supervisor 43205, worker 43216.
Expected completion 16:57–17:07. The selected train question indices are
13, 15, 16, 24; new generation upper bound 31232 tokens. Server CPU tests:
89 passed, 1 skipped. Release: /root/data2/w2s_mvp/releases/mixed_probe_20261125_v1.
Run: /root/data2/w2s_mvp/runs/mixed_probe_20261125. GPU-3 work is unchanged.
