# V4.1 Cross-Host Handoff Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run B2, B1, and B0m on the new server and drain M2/M1 without interrupting them.

**Architecture:** Pin the old receipts byte-for-byte in a read-only reference tree, separately from the destination runtime asset inventory.

**Tech Stack:** Python, SSH, NVIDIA SMI, Linux flock.

## Global Constraints

V4.1 fullresp-stepmean-lam012; lambda 0.012; 262144 generation tokens per arm. No Stage 0 or InitEval rerun, full-suite test, train-task rescan, automatic retry, historical STOP edits, or external process signals; GPU 3 remains reserved.

- [x] Start the existing independent holder on each idle UUID; verify holding.
- [x] Send one SIGTERM to verified old supervisor PID 463599; confirm both workers continue and no overlapping arms start there.
- [x] Pin the original evidence and verify the destination inventory without opening game files.
- [x] Run one targeted admission assertion and hand GPU 0-2 to the new supervisor under existing UUID locks and 3-second recheck.
- [x] Verify workers and GPU 3; write the launch receipt.
