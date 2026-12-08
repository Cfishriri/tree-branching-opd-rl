# ADOPD-V6 public-only teacher implementation plan

- [x] Add a focused CPU regression exercising the public-only fork and OPD teacher calls in `tests/test_adopd_v6_core.py`. Run it with `python -m pytest -q tests/test_adopd_v6_core.py -k public_only`.
- [x] Pass the privilege flag through `w2s/adopd_v6/student.py` while keeping the teacher present. Select one arm and check the three task panels before reusing run06's initial records.
- [x] Implement `scripts/adopd_v6_nopriv_ablation.py` using the existing teacher socket, health check, process aliases, and run-local UUID locks. Prioritize ALFWorld and watch the ScienceWorld PID for immediate GPU 2 admission. Require 30 seconds of clean samples for GPU 3.
- [ ] Run the focused tests, sync with version `ADOPD-V6-NoPriv`, stage the immutable release on port 34591, and record launch and GPU status in the receipt.
