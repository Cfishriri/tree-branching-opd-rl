# MuSiQue Frontier-PI Watcher Implementation Plan

**Goal:** Wait without GPU allocation and hand four clean devices to the frozen supervisor once.

**Architecture:** A Python standard-library watcher samples `nvidia-smi` and `/proc`, keeps a monotonic clean-poll gate, and takes the existing per-UUID locks only at handoff. The frozen supervisor rechecks admission and takes its own locks after the watcher releases them.

**Tech Stack:** Python, Linux `/proc` and pidfds, `nvidia-smi`, pytest, SSH.

## Global Constraints

Do not modify the frozen release, BM25 index, existing runs, or 36 historical STOP entries. No CUDA or model imports in the watcher. All new remote writes belong under `/root/data2/w2s_mvp`. Never retry an attempted handoff.

### Task 1: Watch and hand off

- [x] In `scripts/musique_frontier_pi_watcher.py`, pin the four UUIDs, require clean polls at least 15 seconds apart, recheck identity and GPU state before each authorized SIGTERM, and wait at most 15 seconds for idle GPUs.
- [x] Record atomic status and first-failure JSON; honor run-local STOP and the 24-hour deadline. Start the frozen script with the fresh run config and preserve its own admission checks.
- [x] In `tests/test_musique_watcher.py`, exercise busy-node reset, identity and timing guards, STOP, and one-shot failure with fake devices and clock. Run only this test file on each host.

### Task 2: Deploy and verify

- [x] Snapshot historical STOP metadata/content, frozen manifests and external compute identities. Stage independently on host `cs-c58a3-afbe0-server`, then detach the watcher with stdout/stderr directed to `watcher.log`.
- [x] From a fresh SSH connection, confirm active zero-VRAM polling, no first failure or SIGTERM, unchanged historical STOP inventory and external compute, and write the dated receipt locally and on the server.
