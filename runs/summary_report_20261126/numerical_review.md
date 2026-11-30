# Numerical audit review - 2026-11-26

Local artifact review. No new generation, optimizer updates or GPU execution.

## Runtime cost

| Configuration | Groups | Seconds | Peak CUDA GiB | Gradient diagnostic | Formal ready |
|---|---:|---:|---:|---|---|
| bf16_sdpa | 4 | 375.011006 | 28.374658 | mixed groups | false |
| fp32_sdpa | 4 | 417.142106 | 56.567585 | not run | false |
| bf16_eager | 4 | 416.007311 | 28.378809 | mixed groups | false |

Peak CUDA means maximum allocated memory, not nvidia-smi reservation or system RAM. Runtimes are not directly comparable: BF16 runs include gradient diagnostics; FP32 does not.

## Fixed-action full versus same-run cached path

| Config | Group | Rewards | Tokens | abs delta logp p99 | abs delta logp max | Ratio outside clip | Active clipping | Stored gradient cosine | Relative gradient L2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| bf16_sdpa | train/shuffled/13 | [1.0, 0.0, 0.0, 0.0] | 992 | 0.108666793 | 0.242559671 | 0.00302419346 | 0.00201612897 | 0.7395592331886292 | 0.6757504940032959 |
| bf16_sdpa | train/shuffled/15 | [1.0, 1.0, 1.0, 0.0] | 589 | 0.178638607 | 0.613516808 | 0.00848896429 | 0.00509337848 | 0.684594452381134 | 0.7364669442176819 |
| bf16_sdpa | train/shuffled/16 | [1.0, 1.0, 1.0, 1.0] | 726 | 0.124935269 | 0.301955223 | 0.00413223123 | 0 | not run | not run |
| bf16_sdpa | train/shuffled/24 | [1.0, 0.0, 1.0, 1.0] | 960 | 0.162652612 | 0.240439177 | 0.00416666688 | 0.00208333344 | 0.9962129592895508 | 0.17120756208896637 |
| fp32_sdpa | train/shuffled/13 | [1.0, 0.0, 0.0, 0.0] | 992 | 4.77051799e-05 | 8.67843628e-05 | 0 | 0 | not run | not run |
| fp32_sdpa | train/shuffled/15 | [1.0, 1.0, 1.0, 0.0] | 589 | 4.57000569e-05 | 7.93933868e-05 | 0 | 0 | not run | not run |
| fp32_sdpa | train/shuffled/16 | [1.0, 1.0, 1.0, 1.0] | 726 | 5.51939011e-05 | 9.44137573e-05 | 0 | 0 | not run | not run |
| fp32_sdpa | train/shuffled/24 | [1.0, 0.0, 1.0, 1.0] | 960 | 4.5597757e-05 | 0.000121951103 | 0 | 0 | not run | not run |
| bf16_eager | train/shuffled/13 | [1.0, 0.0, 0.0, 0.0] | 992 | 0.160916895 | 0.487145424 | 0.00504032243 | 0.00100806449 | 0.6683510541915894 | 0.7447378039360046 |
| bf16_eager | train/shuffled/15 | [1.0, 1.0, 1.0, 0.0] | 589 | 0.181775644 | 1.056252 | 0.00679117162 | 0.00679117162 | 0.35615065693855286 | 0.9348636269569397 |
| bf16_eager | train/shuffled/16 | [1.0, 1.0, 1.0, 1.0] | 726 | 0.144811168 | 0.228676081 | 0.00275482098 | 0 | not run | not run |
| bf16_eager | train/shuffled/24 | [1.0, 0.0, 1.0, 1.0] | 960 | 0.129888192 | 0.223215103 | 0.00312500005 | 0.00208333344 | 0.985934853553772 | 0.18651270866394043 |

Gradient columns use original stored behavior denominators; clipping columns compare full recomputation with same-run cached replay. These are different reference comparisons.

## Full recomputation versus original stored behavior

| Config | Group | abs delta logp p99 | abs delta logp max | Ratio outside clip | Active clipping |
|---|---|---:|---:|---:|---:|
| bf16_sdpa | train/shuffled/13 | 0.132794604 | 0.483612299 | 0.00302419346 | 0.00201612897 |
| bf16_sdpa | train/shuffled/15 | 0.145164192 | 0.701044321 | 0.00339558581 | 0.00339558581 |
| bf16_sdpa | train/shuffled/16 | 0.118506834 | 0.237659931 | 0.00137741049 | 0 |
| bf16_sdpa | train/shuffled/24 | 0.154979229 | 0.199032068 | 0.00208333344 | 0.00104166672 |
| fp32_sdpa | train/shuffled/13 | 0.126563475 | 0.629634619 | 0.00201612897 | 0.00201612897 |
| fp32_sdpa | train/shuffled/15 | 0.108469017 | 0.235252976 | 0.0016977929 | 0.0016977929 |
| fp32_sdpa | train/shuffled/16 | 0.121771276 | 0.146329641 | 0 | 0 |
| fp32_sdpa | train/shuffled/24 | 0.114988886 | 0.229694128 | 0.00104166672 | 0 |
| bf16_eager | train/shuffled/13 | 0.16465576 | 0.487727642 | 0.00504032243 | 0.00201612897 |
| bf16_eager | train/shuffled/15 | 0.189005956 | 0.781963468 | 0.00848896429 | 0.00679117162 |
| bf16_eager | train/shuffled/16 | 0.144994602 | 0.226771832 | 0.00137741049 | 0 |
| bf16_eager | train/shuffled/24 | 0.153660074 | 0.236258984 | 0.00312500005 | 0.00312500005 |

## Why formal training remains blocked

- Written target: at least 32 questions / 10000 loss tokens; finite aligned probabilities; p99 absolute delta <=0.02; max <=0.10; zero ratio-outside/active-clipping at identical weights. These audits cover 4 fixed groups / 3267 loss tokens.
- BF16 full/cached and original-behavior differences exceed targets. Mixed-group gradient cosines show sensitivity; a small affected-token fraction does not establish negligible gradient impact.
- FP32 full/cached maximum differences are approximately 1e-4 on these groups. This supports an arithmetic-precision contribution but does not diagnose all causes, validate historical BF16 denominators under FP32, or establish a working training recipe.
- BF16 eager attention alone does not resolve discrepancies. Its four maximum full/cached differences and three mixed-group gradient cosines are shown above.
- First-32-token all-logits/trimmed-logits and dummy-token controls show zero differences in these files. These bounded controls do not certify every possible input.
- Every audit conservatively writes formal_training_ready=false. The flag is not an automatically calculated pass decision. Successful process completion is not training readiness.

## Evidence limits

- FP32 promotes BF16-loaded weights and omits gradient checks; no native FP32 checkpoint weights are recovered.
- Gradient cosine compares the stored-denominator gradient against a ratio-one sensitivity control on the same fixed actions. It does not measure learning benefit or generalization.
- logprob_bridge is CPU tested only; this review contains no 14B GPU result for that new control.
- No method accuracy, scorer superiority or RL improvement conclusion follows from these engineering diagnostics.

## Sources

- runs\old_takeover_20261126\bf16_results.json
- runs\dual_g2_20261126_v1\fp32_results.json
- runs\old_takeover_20261126\audit_completed.json
- runs\old_takeover_20261126\bf16_manifest.json
- runs\dual_g2_20261126_v1\fp32_status.json
- runs\dual_g2_20261126_v1\latest_now.json
- runs\summary_report_20261126\raw\bf16_eager_results.json
