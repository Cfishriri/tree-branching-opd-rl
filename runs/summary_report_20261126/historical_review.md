# 历史结果审计说明（2026-11-26）

本说明只读取本地原始产物与既有CPU分析；未SSH、未启动或重训模型、未改实验代码。3B pilot沿用其历史奖励契约；512题部分区分旧标签与严格最终答案提取后的重判。

## 3B + 0.5B GSM8K pilot

每组严格65536训练生成Token，seed42，评测32题，起点均28/32。

| 方法 | 最终正确 | 相对起点 | 混合组/已采组 | 更新次数 | 含加载与评测耗时 |
|---|---:|---:|---:|---:|---:|
| 独立链GRPO | 29/32（90.625%） | +1题 | 19/57 | 19 | 1700.49秒 |
| 随机分叉 | 31/32（96.875%） | +3题 | 21/80 | 21 | 2344.38秒 |
| 原始0.5B gap引导 | 29/32（90.625%） | +1题 | 19/73 | 19 | 2303.13秒 |

模型为Qwen2.5-3B-Instruct与冻结0.5B，LoRA rank16、lr1e-5、响应上限512；weak是action log-likelihood gap启发式，未经节点价值特化，也非精确KL或OPD实验。核心循环为无参考KL、每组一步的简化GRPO。三组评测生成分别23303/22822/23347Token；额外标签154279Token；合计420359Token。等生成Token不能解释为等FLOPs，且四卡并发墙钟并非隔离性能基准。

随机比weak多答对2题，精确双侧McNemar p=0.50；weak与GRPO的32题正确性向量一致。单训练种子、32题、不同训练题覆盖以及未解决log-prob重算偏差，均限制结论。该pilot支持工程闭环，不能证明小模型选点优于随机，也不能证明等效。

原始证据：

- `runs/analysis_20261125/raw/pilot/{grpo,random,weak}/{metrics.csv,eval.jsonl,train.jsonl,manifest.json}`
- `runs/analysis_20261125/analysis.json`（methods、paired）
- `runs/analysis_20261125/REPORT.md`（历史CPU复算与限制）

## 冻结14B的512题标注：纠错后信号更稀疏

原标注512题、758节点、3032条续采；总758886生成Token，10813.46秒（约3小时），零主链/分支截断。旧奖励主链488/512=95.3125%，混合54/758=7.1240%；旧节点为683全对、54混合、21全错。

严格最终标记重判将20条续采由0纠正为正确，使19个伪混合节点消失；5条主链由0纠正为正确。因此应采用：

- 主链493/512=96.2891%；
- 真混合35/758=4.6174%，训练/验证/测试混合节点分别23/6/6；
- 节点702全对、35混合、21全错。

候选节点0/1/2/3/4个的题数为110/186/118/56/42，296/512=57.8125%的题没有选择或只有一个选择；多节点题216/512=42.1875%。这使直接学习题内排序及展示选点收益都很困难。

**必须更正此前长度汇总：** `coevolution_review_summary.json` 的72867主链Token来自284题的中途快照，不能除以512得到所谓142Token均长。刚对完整`labels/questions.jsonl`逐题实算：主链总131798Token，平均257.418，中位241Token。旧切分要求约256Token才有2点、384Token才有4点，与真实中位长度仍明显错配；候选不足的结论成立，原142均长依据不成立。

原始/复算证据：

- `runs/G0_20261125/teachability_raw/labels/{status.json,manifest.json,questions.jsonl,nodes.jsonl}`
- `runs/G0_20261125/teachability_analysis_v2/analysis.json`：`strict_verifier_disagreements`、`strict_verifier_main_disagreements`、`strict_verifier_mixed_counts`、`changed_mixed_nodes`
- `runs/analysis_20261125/coevolution_review_summary.json`明确标注partial snapshot：284题、422节点、37旧混合，不是512题终稿。

## 旧7B scorer结果不可当作特化成功

7B LoRA rank8训练3epochs，最佳为epoch1；202.48秒、peak16.50GiB。原训练标签只有36个混合正例，验证Brier从epoch1的0.0911到后两轮约0.113发生反弹。

在旧污染标签下，测试101节点/53题，scorer选中4/53（7.55%），random期望3/53（5.66%）；仅26道多节点测试题中，scorer4/26（15.38%），random期望3/26（11.54%）。它只是1题的旧标签差异，缺逐题配对结果，不能给稳定优势结论。原scorer测试Brier0.0741778，甚至不优于只用训练基率的可部署常数0.0732060；使用测试基率的事后最优常数Brier约0.0729340仅能作诊断，不是可部署对照。

**纠错后，以上scorer命中率及Brier不能直接沿用。** 当时未保存逐节点预测与选中ID，无法按新标签恢复scorer排序、校准及配对区间。旧模型由受污染标签训练，因此目前只能说“没有可靠的特化增益证据”，不能说已证明特化有效，也不能说已证明方法无效。

本次另用raw测试节点和19个标签修正记录CPU复算：corrected Random期望为2.3333/53=4.4025%；这不能与未纠错scorer的4/53混比。该补充仅为描述，不是新模型评估。

证据：

- `runs/G0_20261125/teachability_raw/scorer_batched/{status.json,manifest.json}`
- `runs/G0_20261125/teachability_analysis_v2/analysis.json`：`selection.test_all`、`selection.test_multinode`、`scorer_best`、`limitation`

可保留的研究判断：奖励解析、题目难度、候选覆盖及真实数值一致性必须先验收；混合奖励表示更新机会，不保证有效梯度或最终泛化收益。尚无OPD或完整协同演化带来准确率提升的实验证据。
