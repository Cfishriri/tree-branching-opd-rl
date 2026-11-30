# V1继续价值判断与主动中止记录

时间：2026-11-29 12:40，北京时间。

用户在提出V2已修改后询问当前任务是否仍值得继续，并表示没有价值则希望停掉。核对本地V2定稿与新机实时任务后，判断剩余V1终测仅有补齐旧协议档案的价值，对当前推进V2的新增价值低，按用户意愿执行停止。这里不把“低边际价值”表述为“已有数据完全没有价值”。

## 判断依据

- V2设计：docs/AGENTIC_V2_OPTIMIZATION_PLAN_20261129.md，文件状态为待审阅、尚未实现。它检验等新增探索步数E=160的搜索优势，使用公共调度、局部abandon、独立世界记忆视图等新协议。
- V1运行：agentic_alfworld_mve_actor_only_20261128_v1/sealed_test。它采用旧树调度与actor_only预算，存在提前整题停止与预算欠用，不能作为V2的同协议对照；V2对照需在新协议下产生。
- 已有三通道完整开发集和actor_only完整seen_lock足以支持当前已确认的机制诊断，继续当前终测主要提升对旧实现的描述精度，不能回答修正后V2是否有效。
- 原终测后续将运行train_sealed；本次停止时该分区尚无完成episode，保留V2拟用的未评测确认池。停止本身不构成对任何全局“零污染”保证，后续仍应检查其他来源访问记录。

## 实际执行与验证

1. deploy.remote断言新机hostname与/root/data2/w2s_mvp路径；核对plan、release、worker命令、PID1308的进程启动时钟与父PID34944；通过pidfd向确定的worker发信号，避免PID复用误杀。
2. 独立审计目录保存停止前plan/queue/stage快照。在原run增加STOP，阻止后续派发；SIGTERM仅发送给当前worker，未群杀、未修改其他进程。
3. 12:40:05核查worker、queue均已退出；GPU0显存0MiB、free81153MiB，无计算进程。GPU1/2/3其他用户VLLM进程保留。
4. 队列自然记录failed及Job exited with code -15; no automatic retry。此处是主动中止，非配额复发。原stage/status.json未改写，仍是历史running快照；以run/user_stop_20261129.json和独立stop_receipt.json识别最终状态，不能据旧快照宣称仍运行或已完整完成。
5. 保留298条有效JSON完整episode，其中99题三方法完整配对、另1题仅1个方法。99题快照：llm_dynamic28/99、independent_retry51/99、single_react31/99。全部valid_unseen；train_sealed无完成episode。不以中途快照作完整确认性推断；停止原因须随数据公开，避免选择性报告。
6. 终止时正在执行的episode未必有完整账本结尾，只复用episodes.jsonl中完整且完成必要配对的行；events.jsonl尾部不能冒充完整episode。

## 证据与边界

- 本地：v1_value_snapshot.json、v1_stop_receipt.json、check_v1_value.py、stop_obsolete_v1.py。
- 完整压缩备份：v1_stopped_archive.tar.gz（7,515,167字节），整包SHA-256与远端一致；包内status/manifest/events/episodes四份文件逐项SHA-256均与停止回执一致，校验凭据v1_archive_verification.json。首次直接SFTP传输阻塞，取消本地下载后改用受限并发传输压缩包；未重复执行远端停止。
- 远端审计：/root/data2/w2s_mvp/runs/agentic_v1_user_stop_20261129_124002。
- 原始run：/root/data2/w2s_mvp/runs/agentic_alfworld_mve_actor_only_20261128_v1。
- 原始release、全部已有产物、跨机claim及历史STOP均保留；两EDQUOT任务未恢复；V2未实施或启动。

本次涉及的核心概念是实验协议可比性：模型和题目相同不足以直接合并结果，预算口径、调度、可见信息也须一致。用户尚未给出解释或实操反馈，仅记录为接触到的知识。
