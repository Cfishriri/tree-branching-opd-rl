# 2026-11-26 RL：无混合率启动门槛

当前发布与输出分别为旧服务器的`/root/blockdata/w2s_mvp/releases/hard_math_rl_utility_20261126_v2`、`/root/blockdata/w2s_mvp/runs/hard_math_rl_utility_20261126_v2`。所有写入、缓存、临时文件均在旧机约定目录；模型共享目录只读，按GPU UUID互斥。

模型：14B FP32算术+LoRA actor；冻结3B前缀表示+正则化线性评分头。全部全对/全错/部分正确节点保留，按题隔离训练、验证、开发留出。成功率头无权BCE拟合m/4；选点头无权BCE拟合u=4*p_hat*(1-p_hat)。m=0/1/2/3/4时u=0/.75/1/.75/0。加权消融w=1+u，端点权重仍为1。

偏好进入效用预测与选点，actor正确性奖励保持0/1、各组权重1。加权损失一般改变条件均值，不能把它当校准成功概率：若w=1+u，其最优预测为E[wu|x]/E[w|x]，而不是E[u|x]。因此成功率头独立无权训练并报告Brier/分箱校准；主实验固定无权效用头，加权只作消融。

开发留出消融（52题/104节点）中，无权/加权效用头的目标MSE分别0.060913/0.067996，选中节点平均经验效用分别0.110577/0.096154，随机期望0.079327；未验证加权有益。独立成功率头的分支级Brier0.160819，train-prior基线0.203339，但例如预测0.8–1分箱的平均预测0.941856与经验0.854167仍有差距：无权训练不保证实际校准。样本少、节点题内相关且该开发池已查看，不能作为确认性效果证据。此消融只验证评分头，不等于加权RL的最终评测消融。

四分支经验成功率有噪声；观察全对/全错不证明真实p=1/0。经验u的条件期望为3p(1-p)，是奖励方差代理，有固定比例偏差，不是实际梯度或泛化收益。开发留出52题中无权/加权分别选中7/6个mixed题、随机期望5题，未建立可靠优势，不能据此改主实验。最终按独立评测判断。

GRPO、random、entropy、utility四组各524288训练生成Token；同模型、seed、优化器与统一候选规则。dev256在0/262144/524288评测，sealed original-test2706只在固定最终checkpoint评测。主链沉没生成计入训练预算，未混入兄弟相对优势；仅新鲜同父四分支后缀训练。相同生成Token不等于相同FLOPs。

真实行为log-prob直接来自新的FP32采样，更新前逐组审计有限值、p99绝对差<=.02、最大<=.10、初始clip=0。异常保存原始批次并停止，不盲重试。GPU0的utility共驻预检32768Token通过后，两lane自动运行GPU0 grpo→entropy、GPU1 utility→random；无15%或其他混合比例门槛。预检非零实际更新用于验证优化器/显存路径，不是对研究效果的判断。

已完成成本：标签873576生成Token、冻结表示212960前向Token、CPU拟合/评估12.55秒。runtime独立记录evaluation tokens、weak forward tokens/scoring seconds、train forward/loss tokens。自动生成开发准确率对训练Token、含评测Token、墙钟三图；封存测试单独摘要。

v1因reward为property、asdict漏字段而在首批评测失败：训练0、更新0、评测4358Token、强前向8176Token、墙钟144.31秒。旧产物完整保留，作为工程开销单列；v2显式导出reward，并增加真实验证器贯通训练/评测的三类回归。Linux114项验收通过。

v2后台supervisor PID406496/406497于北京时间15:32:30提交，GPU0预检worker PID407135于15:33:47启动；初始预计15:48–16:22完成。正式每组原先暂估6–18小时，含完整终测，需按真实吞吐修正。实时快照与后续修订以本目录review_progress文件、launch_receipt.json和STATE.md为准；提交/加载不是训练成功证据。

北京时间15:45:16独立确认第8组真实更新：13454训练Token，rewards=[0,1,1,1]，有限非零梯度范数0.10280047；真实行为/训练log-prob最大差0.000180602、p99=0.000067517，初始越界和active clip均0。15:47:35预检仍运行，GPU1等待依赖，尚未观测正式arm启动。保存证据review_snapshot.json与review_progress_154516.json。加载时显存快照不代表稳态峰值。

按前段28.53训练生成Token/秒及8题工程评测速度，预计预检15:55–16:10完成；正式每组修订为12–24小时、双卡两批24–48小时，包含加载、dev256三次及sealed2706完整终测，不含已进行的预检。远端estimate_revision_first_samples.json独立保存估计修订，旧启动估计与不可变plan保留。问题长度、更新频率和吞吐变化仍会影响时长。

最终核验（北京时间16:00）：完整预检正常exit0，32768训练Token、8716评测Token、3真实更新、22092概率审计Token，全部通过；1396.88秒，PyTorch峰值分配64.3498GiB，评分1.609秒。随后自动启动GPU0 GRPO PID419129（15:59:21）与GPU1 utility PID419179（15:59:27）。独立/proc核验cwd/env/方法/预算与UUID锁均正确；16:00:58尚处加载/初评首批阶段，未观测正式optimizer更新。完整证据review_formal_launch.json、preflight_final_status.json、preflight_final_metrics.csv。

formal_estimate_revision.json已同时落盘旧机run目录和本地：每组12–24小时，首批北京时间11月27日约04:00–16:00完成；后续GPU0 entropy、GPU1 random，四组预计11月27日16:00至28日16:00完成。修订不改旧计划或启动收据，不把估计当保证。后续实际结果以各arm/status.json、metrics.csv和固定最终评测为准。
