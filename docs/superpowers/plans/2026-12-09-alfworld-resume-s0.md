# ALFWorld s0 recovery implementation plan

The approved task fixes the 640k Update-8 window and resumes the existing s0 checkpoint in a fresh directory. The current supervisor, teacher, s1 and external Ray processes retain their original identities throughout deployment.

- [ ] Extend `w2s/adopd_v6/optimization.py` with a budget-aware soft window and explicit hard-failure classification. Keep `gate_error` compatible with existing callers.
- [ ] Extend `w2s/adopd_v6/student.py` with warning logging and checkpoint restoration through the normal `run_full_alfworld` and `train` entry points. Verify panel equality and restore optimizer, adapter, counters, task stream, milestones and CPU/CUDA RNG. Copy only forest rows at or before the checkpoint token boundary.
- [ ] Add `scripts/gpu02_alfworld_640k_resume_s0.py`. Acquire a dedicated resume slot, verify GPU 2 ownership and free memory, share the existing teacher and heavy lock, then wait for natural predecessor exits before canonical-lock Stage 2 handoff. Preserve r01 status and logs.
- [ ] Add and run only focused CPU tests for soft/hard gates, checkpoint continuation and the mocked GPU 2 to GPU 0 handoff. Run `.venv/Scripts/python.exe -m pytest tests/test_gpu02_alfworld_resume_s0.py -q`.
- [ ] Run the required versioned `scripts/sync_git.py` command. Stage r02 from committed source, record the exact SHA and pinned PID identities, and launch one CPU supervisor.
- [ ] Verify both GPU 2 students and resumed teacher IPC while checking all protected PID start times. Write the requested local JSON receipt with commands and Beijing ETA estimates.

All work executes in this persistent session. Each implementation step receives a focused self-review and only directly affected tests.
