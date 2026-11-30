# Two-server GPU Monitor Implementation Plan

> For agentic workers: implement in this session; the user's request authorizes implementation and verification.

**Goal:** A Windows one-click terminal monitor for both existing SSH servers, refreshing every 10 seconds.

**Architecture:** Local Python polls both servers concurrently over persistent SSH connections. A standard-library-only remote probe returns NVIDIA metrics, process labels and the known queue status; it runs from stdin and writes nothing remotely. Rich renders the dashboard.

**Tech Stack:** Python 3.11+, Paramiko 4.0.0, Rich 14.1.0, Windows PowerShell DPAPI credential import.

## Constraints

- Explicit ports 32186 and 34591; verify against existing known_hosts.
- Reuse the old server's SSH key and the new server's DPAPI credential. No plaintext credential files, CLI passwords or credential logging.
- Read-only monitoring; never launch, stop or reserve GPU workloads.
- Empty GPU process list, memory <=256 MiB and utilization <=2% for three consecutive successful polls means observed idle, not a reservation.
- Missing metrics, failures or disconnects must not appear as idle. Show queue activity separately.
- Keep the monitor environment separate from the training environment.

## Files and steps

- [x] Add `monitor/remote_probe.py`: parse NVIDIA XML, map UUID to visible GPU index, label GPU processes via bounded ancestry, report container RAM and known active queues.
- [x] Add `monitor/gpu_monitor.py` and `monitor/servers.json`: SSH authentication, concurrent polling, reconnect, idle tracking, Chinese dashboard and JSON/finite-poll modes.
- [x] Add `monitor/requirements.txt`, `monitor/start.ps1`, root `monitor-gpus.cmd`: isolated setup and one-click launch with Ctrl+C exit.
- [x] Add `tests/test_gpu_monitor.py`: empty vs unknown metrics, active low-memory processes, disconnect reset, GPU index mapping, queue caveat and secret-free error handling. Run `.venv/Scripts/python.exe -m pytest tests/test_gpu_monitor.py -q`.
- [x] Validate using both real servers: one JSON snapshot and at least three refresh cycles; confirm no remote files or jobs created. Verify launcher syntax and document startup, status semantics and limitations in `monitor/README.md`.
- [x] Update the root README with the monitor entry point.
