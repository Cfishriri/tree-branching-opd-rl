# Agentic 配额异常排查与修复验证

2026-11-29 11:42–11:57，Asia/Shanghai。仅工程修复和CPU验收，没有新增或恢复GPU实验。

## 原因与证据边界

直接原因是共享Lustre存储返回EDQUOT：主实验于02:12:28停止，seen_lock 399/700；8B自控制于02:12:23停止，304/700。两者均在复制Fast Downward的libdownward.so至项目tmp时失败，退出码1。

确认一项可重复的生命周期缺陷：TextWorld 1.7.0 PddlEnv继承空的Environment.close；适配器只调用此close。fast_downward.load_lib每次复制一份32,247,424字节动态库，加载后删除文件名，但库映射继续保留文件空间，直到卸载或进程结束。检查中的actor-only进程保留524个不同库路径，按文件大小约15.74GiB；普通目录du看不到这部分。

这是确定会增加配额压力的缺陷，但没有足够证据认定它是凌晨EDQUOT的唯一原因。缺少当时完整用量历史，系统无lfs/quota/xfs_quota工具，无法确定触发的是用户、组、项目还是存储目标配额。当前df有余量不能证明当时没有超限。

挂载点约1TiB，11:57可用127.43GiB，inode使用约14%。项目可见tmp约137MiB、runs约1.6GiB、cache约172MiB。6次同路径32MB库复制、fsync和SHA-256校验均成功，探针自己的临时目录自动清理；未删除任何已有文件。

## 修复和验证

入口：w2s/agentic/env_adapter.py的_IDLE_PDDL_ENVS、AlfworldAdapter._load和close。关闭后移交空闲解释器；下一游戏重新load、seed、reset。活跃分支仍使用独立解释器，合成环境不入池。库数量受历史最大同时活跃环境数限制，不再随累计题数线性增长。

首版显式close_lib在真实卸载/重载测试中SIGSEGV，已拒绝并保留v1证据；最终v2复用解释器，保留少量库直至进程结束。未修改共享依赖、运行发布、模型、提示、控制规则、预算或数据分区。

- Windows相关测试134 passed；新机Linux CPU相关测试134 passed，48.56秒。
- 六类真实ALFWorld任务、24个环境实例，含双环境并存、前缀回放、关闭一个后另一个继续行动。
- 原实现库映射0→24，每轮增加2份；v2为0→2，此后12轮均保持2。测试末尾按库大小由约738MiB降为61.5MiB。
- 修复前后所有测试动作、观察摘要链、回放及活跃同伴继续行动摘要一致。
- 验证未使用GPU。这证明资源增长被约束和测试路径一致，不证明模型方法有效或所有未来配额故障均被排除。

候选：/root/data2/w2s_mvp/releases/agentic_planner_cleanup_20261129_v2。
远端验收：/root/data2/w2s_mvp/runs/agentic_planner_cleanup_validation_20261129_v2。
本地凭据：candidate_deployment_v2.json；完整验收final_validation.json；崩溃定位native_crash_trace.json；复制探针copy_probe.json。

## 当前状态与恢复边界

11:57 actor-only原发布仍正常终测252/1302，error=null；未注入修复或中断。候选发布不会释放这个旧进程此前持有的库。两个失败任务仍failed，原始产物、claim和STOP全部保留。

恢复须使用验收后的新发布及独立输出，并处理完整episode去重、残缺阶段验收与配置/资产hash。不能删除claim、覆盖输出、重启旧队列或把失败阶段冒充完成。当前未实现续跑工具，也未启动恢复任务。

## 接触到的知识

删除文件名不等于释放底层空间，进程映射可继续持有文件。关键入口为env_adapter.py的_load/close。可选练习：把CPU验证循环次数从2改为3，预测旧实现映射36、修复版仍2，再在独立CPU副本验证。用户未实操或复述，不能记为已独立掌握。
