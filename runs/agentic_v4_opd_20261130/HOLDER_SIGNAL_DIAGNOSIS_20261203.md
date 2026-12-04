# GPU 0/3 占位退出只读核查

核查时间：2026-12-03 16:00–16:03，Asia/Shanghai（UTC+08:00）。

结论：确认两张卡的占位程序走了 SIGTERM/SIGINT 信号处理退出路径；未发现当前实验监督器、交接器或资源守候发出该信号的证据。现有证据无法识别发送者，不能断言是本项目，也不能归因于其他用户。

## 直接证据

- GPU0 占位 PID 12651、GPU3 占位 PID 12652，均在 2026-12-03 15:26:14 +08:00 将 `status.json` 更新为 `status=released, reason=signal`。两进程均已退出。
- 原目录 `/root/data2/w2s_mvp/runs/v5_stage0_hold_gpu03_20261203_132536/gpu_{0,3}`。两卡的 RELEASE、父目录 RELEASE/STOP 均未发现；记录的有界截止时间为次日 2026-12-04 13:25:36，尚未到期。
- 实际使用的冻结引擎 `/root/data2/w2s_mvp/releases/v5_stage0_32b4b_20261203_112333/scripts/gpu_reservation.py` 第90–91行，将 SIGTERM 与 SIGINT 都登记为 `release('signal')`；该处理器仅保存通用原因，没有信号编号、发送者 PID/UID。引擎 SHA-256 为 `664a7c1487d22a1cf8e122c5ff6faceb6683b556acc37de295d6a25b5edda72c`。
- 此次记录的退出路径区别于该引擎的 `release_marker`、`STOP`、`24_hour_deadline` 与 `failed` 路径。不能据当前受限系统日志进一步审计全部内核事件。

## 当前项目进程核查

- 当前实验 run `/root/data2/w2s_mvp/runs/v5_stage0_32b4b_20261203_142936` 的监督器 PID 16368、Pair1 worker PID 16370 仍运行。16:00 实查其占用 GPU1/2。
- 冻结交接代码 `handoff.py::acquire_pair` 在预检通过后对所属占位写 RELEASE，第122–123行；资源守候的 `release_all()` 也通过写标记释放自身子进程，第123–134行。所查冻结队列、交接模块和守候引擎没有向占位发送 kill/terminate 的调用。
- GPU0/3 不存在 `pair2_handoff.json` 或 `pair2_cuda_claim.json`；`assignment.json` 的副本数仍为1。探针 PASS 文件的 mtime 为 15:26:51，晚于占位退出37秒。没有证据表明此次退出属于第二对实验的正常交接。
- 资源守候 PID 18455 仍存活，状态 `attempts_exhausted`；其自身各卡尝试已在更早时刻消耗完，不管理这两个独立占位的重试。故本次退出后没有自动补占。
- 16:00 GPU0/3 已由其他 `ray::WorkerDict` 进程 PID 27981/27982 使用。这仅说明核查时的占用，不证明其发送过信号。

## 追溯限制

- 容器内没有 `auditctl`、`ausearch`、`journalctl`，未发现 `/var/log/audit/audit.log`、`/var/log/kern.log` 或 `/var/log/syslog`。
- `dmesg --ctime` 返回 `Operation not permitted`。
- 对 root 已保存 shell history 中针对两 PID/本项目占位名称的 kill/pkill/killall 定向检索未发现记录；不能据此排除未落盘、经 SSH/脚本或其他进程发送的信号。
- 仅根据 `reason=signal` 无法还原发送者；今后若需准确归因，需在新占位入口另行记录信号编号及 siginfo 发送者 PID/UID，或由宿主机预先开启信号审计。本次未修改信号处理逻辑。

## 证据与操作范围

- `holder_exit_inspection_20261203.json`：远端身份、4份相关运行快照、占位状态/日志/标记与GPU/进程快照。
- `holder_signal_forensics_20261203.json`：实际冻结源码及SHA、STOP/RELEASE存在性、审计工具可用性与日志权限结果。
- 本次仅远端只读查询、本地保存取证与报告；没有发送信号、创建/删除远端 RELEASE/STOP、修改正在运行的任务、恢复占位或重启实验。
