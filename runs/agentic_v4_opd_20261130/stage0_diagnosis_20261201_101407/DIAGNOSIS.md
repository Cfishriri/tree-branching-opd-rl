# V4 Stage 0 故障定位

核查日期：2026-12-01，北京时间。首次读取 10:14，进程及文件元数据复核 10:16:45。

## 已确认的直接原因

新机 `cs-c58a3-afbe0-server:34591` 的 run `/root/data2/w2s_mvp/runs/agentic_v4_opd_20261201_v4` 于 03:32:20 在首个 M1 forest 的侦察轨迹第 21 次生成评分时失败。堆栈为 `stage0_verify → ForestTrainer.forest → collect_forest → run_trajectory → score_scout → audit`，最终异常：

```text
FloatingPointError: Behavior sampled logprob audit mean=0.021338412538170815, max=0.5046459436416626
```

`w2s/agentic_v4_opd/trainer.py:66–67` 对 BF16 同时要求平均绝对误差不超过 0.05、最大绝对误差不超过 0.50。本次平均误差通过，最大误差超出 0.0046459436（相对阈值约 0.929%），触发程序主动终止。这里的误差是已采样 Token 的 log-probability 差，不是成功率、奖励、KL 或梯度误差。

8B 与 14B checkpoint 均已加载成功；本次堆栈没有 OOM、环境 step 或 tokenizer 兼容错误。日志开头的弃用警告不是本次终止异常。队列于 03:32:25 记录 `failed / RuntimeError: Stage failed; no automatic retry`，这是子进程失败摘要。10:16:45 查询监督器 PID 5012 与 worker PID 16532 均无进程记录。

## 冻结配置与实际影响

- run v4 复用不可变 release `agentic_v4_opd_20261201_v3`，与已有启动回执一致；本次没有误用 v1 或 v2 的源码路径。
- Actor `Qwen3-8B`，外部 probe `Qwen3-14B`；L=50，temperature=0.8，max_new_tokens=96；Stage 0 生成预算 262144，更新门槛 32768。
- `iteration_no_idle_wait=false`，3 秒准入复查，`auto_stage2=false`，保留指向 v3 历史 STOP 的路径。失败 GPU UUID 为 `GPU-9e08ee9d-2b89-e226-f49a-f6bd96dd7cb7`。
- 已计费 `train_gen_tokens=actor_decode_tokens=664`，21 次唯一生成，20 次环境步，0 replay，`teacher_decode_tokens=0`。教师 prefill 46203（shared 25482 + probe 20721），学生评分 prefill 21096；它们不计入训练生成 Token。
- `stage0_verify/` 只有 `status.json`，没有完整 forest 的 metrics 或 Stage 0 report。结合 `collect_forest` 先完整执行 scout 后才生成新叶的控制流，本次尚未完成第一棵 forest，没有发生 AdamW 更新；Init Eval 与 Stage 1 未派发。
- 原等待态预估完成时间已失效。当前不是仍在运行或自动重试。

## 数值分歧的定位与证据边界

`models.py::_draw` 使用 eval/no_grad、`use_cache=True` 的逐 Token 路径；`response_logprobs(..., grad=True)` 使用 train 模式及 gradient checkpointing、`use_cache=False` 的整段路径。两者使用相同的温度 0.8 和原始 Token；BF16 模型输出之后才转 FP32 做 log-softmax，不能据此认定前向已经是 FP32。尚未发现本次阈值越界前发生参数 step 的代码路径。

首个 draw 的日志为 mean=0.0116199860、max=0.2984121740、forced_cached_max_abs=0.0。它证明首个 draw 的原采样概率可由 cache 路径重放，但 `trainer.py:57` 的 `forced_cached_max_abs_error is None` 条件只检查首个 draw，没有重放第 21 个出错 draw。

因此，“BF16 cache/full 前向数值路径差异”是首要待验证解释，不能把本次具体异常直接裁定为无害舍入误差。失败 draw 的 prompt_ids、raw_token_ids、逐 Token 差值与 Action mask 没有持久化；无法判断最大差发生在 Thought 还是 Action，也无法仅用已有文件精确重放。首步 forced=0 不证明失败步 forced=0。

补充源码核对：已按 SHA 核验四份原始证据及下载的远端 `trainer.py`。`models.py`、`opd_loss.py` 与本地相同；本地 `trainer.py::load_models` 比失败发布多两行注释/设置，其中设置为 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`。本次排查未写入该设置；它当前不在失败发布中，不能据此认定远端已经应用或已经解决错误。差分保留为 `trainer_source_diff.patch`，实际远端源码保留为 `release_v3_trainer.py`。

## 最小后续处理方案（尚未实施或运行）

1. 保持当前阈值及原始 behavior logprob，在越界时保存该 draw 的 event_id、prompt/raw IDs、原始行为概率、带符号差值、Action mask 与 dtype，并对该 draw 做 forced-cache 重放后仍抛错。只在异常路径增加必要取证，不改写行为概率，不以放宽 0.50 阈值作为修复。
2. 有失败 draw 后，仅用冻结 8B 对该单例比较：A 原 cache forced replay，B 整段 eval/no_grad，C 整段 train/grad+checkpoint。A 不匹配原行为概率则查 cache/状态；A 匹配且 B≈C、A 与 B 偏离才支持 cache/full 数值解释；B 与 C 偏离则查模式/checkpoint 路径。无需重新加载 14B、重扫数据或运行完整 Stage 0 来完成该单例差分。
3. 当前缺少单例原始输入；若需要补取，最短范围是按冻结首题/seed 重放至出错的第 21 次生成并保存证据，仍属于一次新的 GPU 诊断运行。本次没有执行该运行。后续应使用独立 release/run 保留本次失败产物与全部 STOP，不自动重试。
4. 根据差分结果选择共享且更稳定的前向计算路径，再以失败单例及直接受影响的最小梯度检查验收。局部 FP32 投影或 attention 路径调整只是待验证候选，当前不能声称已经修复。

## 本次范围与学习入口

本次仅远端只读取证与本地源码审查；未修改生产代码、不可变发布、冻结计划或服务器环境，未运行 GPU 诊断、模型采样、训练或测试套件。已把用户指定四份原文件保存到本报告同级 `agentic_v4_opd_20261201_v4/`，汇总见 `snapshot.json`，文件 SHA、mtime 与进程快照见 `metadata.json`。

接触到的知识：同一组权重在带 cache 的采样路径和整段训练评分路径上可以出现不同数值；一次首步校验不能覆盖后续所有生成。关键入口为 `trainer.py::audit` 和 `models.py::{_draw,response_logprobs,forced_cached_logprobs}`。小练习：只阅读 `audit` 中的 `is None` 条件，预测第 1 与第 21 次生成是否会进入 forced-cache 检查，并指出需要在哪个异常分支保留证据。尚无用户实操或复述反馈，不记为独立掌握。
