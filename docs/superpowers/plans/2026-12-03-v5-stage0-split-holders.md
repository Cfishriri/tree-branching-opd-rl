# V5 Stage 0 Split Holders

Goal: run the frozen Stage 0 protocol using all four owned GPU reservations.

- [x] Reserve GPU 0/3 with the released no-retry holder without touching the GPU 1/2 watcher.
- [x] Recognize explicitly pinned standalone holders and prefer the prior watcher pair for Pair 1.
- [x] Launch from a fresh release and record model residency, UUID locks, and probe state.
