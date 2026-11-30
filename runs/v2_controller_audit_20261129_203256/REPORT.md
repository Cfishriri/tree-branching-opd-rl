# V2 control-policy diagnostic audit

## Material Passport

- Mode: academic-research-suite / experiment-agent / validate (read-only).
- Verification Status: ANALYZED. Existing logs were recomputed; no experiment rerun.
- Evidence cutoff: 2026-11-29 20:35:59 +08:00; byte lengths of append-only episodes/events frozen once.
- Primary population: `agentic_v2_20261129_dev_dual_v2/dev_v2/{shard_0,shard_1}`.
- Excluded from primary Dev: the original superseded single-episode Dev, CPU/synthetic acceptance artifacts, V1, and Preflight.
- Research interpretation remains the coordinator's responsibility.

## Main findings from completed primary Dev episodes

The frozen snapshot contains 19/168 completed episodes. Marginal successes are D3_1B 1/3, D_no_fork 1/3, N_X 3/4, T_rule 2/4, H4 3/5. These unequal, running-stage denominators cannot support method ranking.

1. **The observed controller does not always continue or collapse to N_X.** D3_1B has 142 review/controller calls: 109 continue (76.76%), 9 fork (6.34%), and 24 abandon_branch (16.90%). All nine forks have K_eff=2. Costs include 278 live and 153 speculative steps. There are three parsing failures, each reverting to continue; consequently 106/109 continues are not parsing fallbacks. Raw controller outputs were not persisted, so original invalid/infeasible requested actions cannot be reconstructed from final action logs.
2. **Shallow abandonment is real but concentrated in one case.** There are 24 abandonments; 19 have absolute branch action depth<10. All 19 are from the same failed examine-bowl-under-lamp episode, which has 20 abandonments. Its exact20 depths are [4,31,5,6,3,9,6,3,6,3,6,3,6,3,6,3,3,3,3,3]. Repeated events from one episode are not independent task evidence. The other two D3 episodes have 2 abandonments each: heat-egg failure at depths29,33 and clean-cloth success at12,12. Both failed D3 episodes consume E=160; the successful episode consumes E=111. Shallow local closure did not prematurely terminate the whole failed episode.
3. **Existing paired results do not show net fork harm.** Only two task+seed pairs currently match D3_1B against D_no_fork: heat-egg both fail, clean-cloth D3 succeeds and D_no_fork fails. D3 wins=1, losses=0, both fail=1, both succeed=0. The descriptive paired difference is +50pp on these two pairs; exact two-sided McNemar p=1.0. This tiny completion-selected subset proves neither benefit nor harm. It is not a confirmatory test or a valid generalization to the remaining tasks.
4. **The logs cannot identify a zero-shot-model causal defect.** There is no matched trained-controller intervention or alternative prompt/view/trigger intervention in these records. Model capacity, prompt semantics, view representation, periodic triggers, deterministic temperature0 policy, search-state changes and task-specific failures remain distinct explanations. D3_1B vs D_no_fork compares access to fork under their resulting trajectories, rather than a replayed same-node counterfactual advantage.


## Comparability and uncertainty

Preflight is a separate smoke population and is not added to the primary Dev denominator. Its30completed episodes cover6tasks×5arms; all five arms succeed on the same2/6tasks, with4shared failures. D3_1B has173controller calls,153continue,16fork,4abandon and0parse failures; all16forks haveK_eff=2. Its four abandonment depths are14,13,13,49 (none<10). D_no_fork has275calls,269continue,6abandon and0parse failures. Every preflight failed episode in both controller arms consumesE160. All four paired D3 comparisons have6pairs,2both-success,4both-failure,0discordances; exactMcNemar p=1.0. Preflight provides no observed net fork benefit or harm in its smoke tasks.

**Retrieval boundary:** all3episode files were downloaded at their frozen byte lengths. Event files, immutable release source files, and most manifest/status files could not be retrieved before SSH transfer timeout. Feasible-action denominators, exact steps-since-restore, review-trigger signals, controller original output, child-specific suffix lengths and branch causal advantages are therefore unavailable in this audit. Empty event-derived containers in `analysis.json` mean missing coverage (`event_trace_coverage=0`), never measured zero. Absolute abandonment depth is computed directly from final closed branch actions. Source semantics below refer to locally read code, not a verified immutable remote source hash.

The downloaded shard0status was atomically replaced after inventory: it says running11/84 whereas frozen shard0episodes contain9rows. It is a later live status, not a count contradiction or the analysis cutoff. No final Dev gate passage is inferred from it; running false gate fields are not completed-stage failures.

- D3 vs N_X: one common task, both fail. D3 vs T_rule: one common task, both fail. D3 vs H4: two common tasks, one D3-only success and one both-failure. All corresponding exact McNemar p values are1.0 and are exploratory bookkeeping only.
- D_no_fork aggregate:148controller calls,145continue,3abandon,1parse failure; abandonment depths29,12,12. Its clean-cloth and heat-egg failures consumeE160; its successful cool-apple task consumesE22. Its three episodes are not identical to the D3 three-episode set.
- Events are nested within episodes, tasks are nested in scene groups, and only one seed is currently represented. No event-level statistical independence is assumed.
- Full failure-budget usage establishes budget adherence only; it does not establish useful exploration, final-stage gate passage, or a research advantage.
- Short lookahead suffixes must be distinguished from short absolute branch depths and from controller abandonment. The runner invokes no controller inside a lookahead suffix; a short suffix can be caused by public success, cycle closure, local path limit, or remaining-E clipping.

## Statistical fallacy scan (11/11 checked)

| Check | Audit result |
|---|---|
| Simpson's paradox | Task composition differs by completed arm; no pooled ranking inferred. Task-specific abandonment concentration reported. |
| Ecological fallacy | 24 decisions are not24independent tasks;19shallow events come from one episode. |
| Berkson/selection bias | Ongoing completion can select shorter/successful episodes; snapshot is descriptive. |
| Collider bias | Completed-at-cutoff is potentially affected by strategy and outcome; not conditioned into causal claims. |
| Base-rate neglect | Action numerators and review-call denominators, successes and episode denominators are reported separately. |
| Regression to mean | No before-after or selected-extreme improvement inference. |
| Survivorship bias | Active/incomplete episodes are excluded from complete-episode estimates and must remain explicit. |
| Look-elsewhere effect | Four paired comparisons disclosed; no significance or winner claim. |
| Garden of forking paths | Frozen cutoff/primary stage fixed; superseded Dev and Preflight kept separate. Exploratory diagnostic labels disclosed. |
| Correlation/causation | Abandon frequency and failure association do not identify causal harm or zero-shot weakness. |
| Reverse causality | Difficult/failed states can cause abandonment; abandonment is not assumed to cause failure. |

## Artifacts and boundaries

- `inventory.json`: original remote inventory; its convenience counts contain an indentation bug and are INVALID. They are not used for this report. Definitive counts are recomputed from local episode bytes in `analysis.json`.
- `snapshot_receipt.json`: retrieved paths/byte sizes/SHA256; `snapshot/`: original bytes. Metadata files are downloaded later than inventory; the append-only log cutoff is the frozen byte length rather than a global transactional filesystem snapshot.
- `analyze.py`: local CPU-only statistics and event ownership reconstruction.
- Remote operations are limited to identity checks and reading authorized files; no remote file writes, GPU starts/stops, queue edits, or source modifications.
