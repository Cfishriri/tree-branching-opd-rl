# ALFWorld 640k Two-Seed Implementation Plan

**Goal:** Launch equal-budget ALFWorld ADOPD-V6 and Root-GRPO with two paired seed streams, restorable milestone checkpoints, and ordered GPU 0/2 handoffs.

- [ ] Extend the existing ADOPD training loop with exact milestone budgets, two official blind panels, and serialized heavy work. Verify checkpoint state and evaluation coverage with the focused CPU test.
- [ ] Add the GPU 0/2 supervisor. Test both handoff orders, including the per-process and aggregate loading thresholds before each teacher release.
- [ ] Run only the targeted test, push with sync_git.py, stage the pushed SHA, and verify Linux imports. Freeze the previous dispatcher before signaling either GPU worker.
- [ ] Verify both new students and the new teacher on their assigned GPUs, then save the deployment receipt and commands.
