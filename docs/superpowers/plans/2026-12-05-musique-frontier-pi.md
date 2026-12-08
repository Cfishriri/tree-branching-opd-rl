# Frontier-PI MuSiQue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run the approved four-arm MuSiQue comparison without weakening its query credit or budget gates.

**Architecture:** Keep public retrieval separate from sealed annotations. Attach PI and OPSD from the trainer. Hold UUID locks across hard-panel selection and resident training/evaluation.

**Tech Stack:** Python, NumPy/SciPy CSR, PyTorch, Transformers, PEFT, UUID admission locks and Paramiko.

## Global Constraints

Frozen protocol SHA 9A4E9EEC22E2D162F6EDEDC1C4725D7C9145E5BD84938C588B146968E539F07B; official #i -> question_decomposition[i-1].id resolution. No GPU work before focused tests and frozen CPU index; no retries or changes to historical STOP files.

- [x] Implement data and CSR retrieval; stage raw JSONL, public/private snapshots, main panel and serialized BM25. Verify with DAG/scorer and retrieval tests.
- [x] Implement actor, exact logprobs and PI: cache-free loss, actual-hit pair direction and query-only targets. Verify all-wrong LoRA gradient and parity.
- [x] Implement trainer and hard panel; verify cumulative paired-unit pacing and delivery gates in the single focused test file.
- [ ] Implement supervisor; check immutable remote release, launch once and verify four-device progress.
