# AIME avg@32 Colab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Single upload, progressive three-arm AIME 24 + 25 evaluation.

**Architecture:** Reuse the accepted embedded SmallMath worker with separate AIME artifacts. Verify both raw files and project-normalized inputs, score equal-length question clusters and persist only completed samples.

**Tech Stack:** Colab Python 3.12, pinned vLLM 0.11.0, PyArrow, PEFT and NumPy.

## Global Constraints

No training edits, remote operations or GPU tests. Fixed 8/16/24/32 milestones, 128 concurrent requests, SHA256 seed per panel, question and repetition. Report partial progress without extrapolating results.

### Tasks

- [x] Verify the public sources, teacher tokenizers, and prior seeds in `tests/test_w2s_aime_colab.py`.
- [x] Embed four waves, optional teacher follow-up, paired cluster bootstrap and exact paired sign randomization in `colab/W2S_AIME24_25_Avg32_Step100_Colab_A100_80G.ipynb`.
- [x] Validate the shipped worker, notebook, resume and fake-engine refill; run scoped pyflakes and deliver the artifact.
