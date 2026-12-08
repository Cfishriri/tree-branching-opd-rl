# GPU 0+2 Ablations Implementation Plan

**Goal:** Start MuSiQue OPSD immediately on GPU 2 and queue the four remaining ablations on GPUs 0 and 2.

- Extend the existing student to accept one shared teacher path. Allow the supervisor to own IPC shutdown and extend the ScienceWorld root Update-8 token ceiling to 160,000.
- Start Arm 1 independently of the GPU 0 handoff. Use the existing canonical UUID locks and strict NVML admission. Reuse one teacher for the three remote arms and check each arm's completion evidence before recording its result.
- Run only the focused GPU 0+2 ablation tests, push through scripts/sync_git.py, stage the frozen ScienceWorld manifest and reference contract, start the CPU supervisor, and record the live Arm 1 PID.
