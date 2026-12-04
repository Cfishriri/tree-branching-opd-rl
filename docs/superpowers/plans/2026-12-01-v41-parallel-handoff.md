# V4.1 全部空卡调度与阶段接续 Implementation Plan

> **For agentic workers:** 分工执行：资源agent占卡，implementation agent新增并行队列和定向断言，review agent独立只读审查；root部署与阶段交接。

**Goal:** 立即利用全部可用空卡，并在当前Stage0自然完成且门禁通过后，以最多四卡并行执行已授权独立Stage1实验臂。

**Architecture:** 当前冻结worker保持运行。其余空卡以UUID互斥驻留占位。新独立发布/run复用成功source Stage0，不重跑；旧supervisor只接收停止后续派发指令，当前阶段自然结束、全局锁释放后唯一接管者启动。先完成/复用InitEval，再并行独立Stage1臂，失败不重试。

**Tech Stack:** Python、现有flock/UUID inherited-v1协议、独立不可变release/run、现有trainer。

## Global Constraints

- 当前实验版本V4.1；研究设计/config/seed/每臂生成预算不变。
- 新机所有写入/root/data2；不触碰外部忙卡，历史STOP和产物保留。
- 当前worker不重启；仅父监督器停止未来派发，成功源状态/报告与退出/锁释放全部确认后接管。
- 占位不称训练；实任务可运行立即交接；实验失败不自动取消明确的后续四卡需求，独立watcher继续安全预留，STOP/RELEASE/有界截止释放。
- 只运行直接受影响的极简定向断言，不跑全仓或新增全量预检。

## Tasks

- [x] 资源agent核查实时卡位，在全部空卡启动有界holder，记录UUID/PID/RELEASE与显存；11:12:28已确认GPU1实验+GPU0/2/3占位，无外部PID被触碰。原holder在11:13源失败后过早释放，另增独立资源守候修正。
- [x] implementation agent新增scripts/agentic_v4_opd_parallel_queue.py及tests/test_agentic_v4_opd_parallel_queue.py；复用source成功Stage0/InitEval，四卡并发独立Stage1，锁持有覆盖child整个生命周期；单个失败零重试且不杀其他worker。
- [x] 仅6个fake调度断言覆盖并发/去重、前置门禁、失败/锁生命周期、holder交接；本地6 passed，独立review通过，未扩大测试。
- [ ] root部署并行发布/独立run：被源Stage0真实失败门禁拦截；当前没有成功Stage0可复用，不启动handoff或并行生产队列。部署脚本已准备，保留待修复项。
- [x] root保存卡位/源失败/队列未启动证据，更新STATE.md与回执；明确生产实验停止、原预计完成时间失效、占位排队时长未知。

调度接口由实现agent给出确切plan字段后写入部署脚本，不新增研究参数或绕过阶段验收。

11:19核查：源Stage0于11:13:08因概率一致性审计max=1.226284>0.50失败（11,044生成Token），未生成stage0_report。prepare_parallel在源状态断言处拦截，尚未创建新release/run或启动handoff/parallel queue。全部源产物保留，生产实验不自动重试。四张卡随后均被外部Ray进程占用，不触碰。

- [x] 独立资源watcher已部署，11:29:49唯一PID8475、waiting_busy；源实验失败不取消四卡预留，忙卡等待，UUID真实空闲后一次性启动holder；STOP/RELEASE/截止释放，预留过程与失败实验重试分离。3条资源定向断言通过，审查RLock修正已发布；截止12月2日11:25:54北京时间。
