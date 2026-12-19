# SmallMath Colab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Ship one uploadable Colab notebook for paired D100, CR100 and S0 evaluation.

**Architecture:** Embed a Python 3.12 driver and spawned vLLM workers in `colab/W2S_SmallMath_Step100_Colab_A100_80G.ipynb`. Use immutable data/model identities and locally verified, content-addressed Drive chunks.

**Tech Stack:** uv, PEFT, PyTorch, vLLM 0.11.0, PyArrow, NumPy, pytest.

## Global Constraints

No server operations, GPU use during preparation, training edits, private repositories or credentials. Preserve FP32 adapters; separate 484/96/20 and all 600; no cross-backend score splicing.

### Tasks

- [x] Test identities, splitting, scoring, merge and replay in `tests/test_w2s_smallmath_colab.py` using real SmallMath metadata and miniature Qwen3.
- [x] Embed setup, CPU validation/merge, isolated generation, two schedules and Drive reporting in the notebook.
- [x] Run only `pytest -q tests/test_w2s_smallmath_colab.py`, nbformat validation and targeted pyflakes; send verified local artifact first, then scoped sync if available.
