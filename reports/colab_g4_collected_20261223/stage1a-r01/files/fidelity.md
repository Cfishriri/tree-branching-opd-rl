# Calibration fidelity

Layer and compression gradients: relation space; Pareto: full parameters.

| Diagnostic | Value |
|---|---|
| layer | {'gradient_space': 'per-trajectory student relation matrices (not parameter gradients)', 'trajectories': 256, 'repeats': 100, 'pairs': 1008, 'expectation_error': 1.3444106938820255e-16, 'stratified': {'variance': 1.0355375697353606e-06, 'step_cosine': 0.22704292547959556, 'relative_l2': 4.281912511187147}, 'iid': {'variance': 1.0652394553190867e-06, 'step_cosine': 0.22549568830310712, 'relative_l2': 4.343314937008538}, 'variance_reduction_pct': 2.7882825251557164} |
| ot | {'bound': 0.1666102255087602, 'cost_gap': 0.026936022142191374, 'l1': 0.11140497568583893, 'tv': 0.055702487842919465} |
| jsd | {'tail': 0.012053558500156214, 'tight_bound': 0.005993183506006972, 'bound': 0.008354890140708449, 'mae': 0.0013998449221885114, 'overlap': 0.9556133075663188, 'spearman': 0.9989058356643926, 'max_error': 0.4737110899401012} |
| compression | {'top': {'eta_m': 0.21680179234081526, 'rho_rel': 0.0013769987469549915}, 'fixed': {'eta_m': 0.031349453742578165, 'rho_rel': 0.0009381219359365382}, 'random': {'eta_m': 0.03038131171659824, 'rho_rel': 0.0009575538038372613}, 'fixed_enrichment': {'eta_m': 7.198107690261052, 'rho_rel': 1.5054658732359119}, 'random_enrichment': {'eta_m': 7.459573001103011, 'rho_rel': 1.5171707217268529}} |
| pareto | {'alignment': 0.7527204457811414, 'c': 0.13317613899392025, 'lambda_1to1': 92.79709839846507} |
| valid | 256 |
