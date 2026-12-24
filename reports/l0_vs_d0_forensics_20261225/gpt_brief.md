你现在作为 W2S Latent-OPD 项目的首席理论/实验诊断专家（GPT 6.3 Astra, ultra 深度思考模式），与主协调者联合进行深度数据分析与根因诊断。严禁修改业务代码、严禁占卡或启动任何训练，只做严格的数据分析、代码机制审查、根因定位与可验证的改进假设设计。

## 背景与现象
我们刚刚完成 `JustRL-1.5B -> Qwen3-4B` Full-FT Pair 0 的 100 步首轮对照（同源 Pair-0 `inputs / cal4 / plan4 / scale4`，同口径零误拒 `r09 grade.py`）：
- `S0` 基座（配对 1,160 条）：`67.24%` (`780/1160`)
- `D0@100` Direct-OPD（配对 1,160 条）：`70.17%` (`814/1160`，`+2.93 pp` vs `S0`，cluster bootstrap `P(>0)=1.000`)
- `L0@100` Latent-OPD（PRO 6000 `r07` 当前已出 29/36 块 = 1,160 条配对）：`69.57%` (`807/1160`，`+2.33 pp` vs `S0`，`L0 - D0 = -0.60 pp`，95% CI `[-2.63, +1.28] pp`，`P(>0)=0.262`)。

## 请直接读取以下本地原始数据与核心实现代码（全部已在工作区）
1. 完整本地数据目录：`reports/l0_vs_d0_forensics_20261225/`
   - `summary.txt`（配对准确率、bootstrap、逐题胜负、100 步训练动力学与 Dynamic OT 摘要）
   - `pro6000_l0.json`（L0 100 步完整 `steps/1..100`、Step 0/50/100 全部 6 份 Dynamic OT 审计、`scale4.json`、`plan4_summary`、1,160 条逐样本记录）
   - `shared_d0_s0.json`（D0 165 步完整 `steps/1..165`、D0 Step 0/50/100/150 审计、D0.early 与 S0 逐样本记录）
2. 历史参考：`reports/colab_g4_collected_20261223/`（4B 离线保真度表）与当前核心实现：
   - `w2s/latent_opd/objective.py`
   - `w2s/latent_opd/full_step.py`
   - `w2s/latent_opd/workers.py`
   - `w2s/latent_opd/ot.py`
   - `w2s/latent_opd/dynamic_ot.py`
   - `w2s/latent_opd/spec.py`

## 请你写一份硬核、不留情面、数据驱动的联合诊断报告并落盘至 `reports/l0_vs_d0_forensics_20261225/gpt_astra_diagnosis.md`（同时在完成消息中汇报核心结论），必须逐一回答以下 5 个问题：
1. **机制级根因排查（用真实数据与代码行号证伪/证实每个假设）**：
   - 梯度动力学：`L0` 的 `grad_norm` 均值是 `D0` 的 `~2.9×`（且出现 `50.6 / 17.1 / 14.7` 尖峰），而 `full_step.py` 如何做梯度裁剪/累积？`lambda_1to1 = 86.91` 固定不变是否导致后期隐空间梯度压制/淹没了 OPD 梯度（尤其 `D0` 梯度衰减 7× 后）？
   - 隐空间目标本身：`L0` 相对 `D0` 的 Dynamic OT（`ot_cost_w0 / ot_cost_wplus / drift_l1_w0`）与 `plan4` 权重结构说明了什么？关系矩阵 $\Delta R = R_{W^+} - R_{W_0}$ 在 `P->A` 与 `A->A`、以及 `1/32` 稀疏选点 + 3 层随机采样的方差下，是否造成了高方差噪声或反向拉扯？
   - `scale4` 校准口径：Step 0 用 `1:1` 范数比标定 `lambda`，在 `c = +0.117` 近正交下是否过大？是否应该按 `lambda` 衰减、分梯度裁剪（separate grad clip）、或按方差/信噪比/余弦投影（PCGrad / 只保留正交有益分量或显著减小 `lambda`）？
   - 代码实现层面：核查 `objective.py` / `full_step.py` / `workers.py` 是否存在任何符号错误、归一化尺度错误、mask/layer 采样 bug、或者 `cpu_adamw` / BF16 autocast 数值精度问题（特别是为什么 `L0` 在 Step 5/18/54 出现 `17/50/15` 巨大 `grad_norm` 尖峰，而 `D0` 一次都没有！）？
   - 为什么之前 LoRA 先导（r02）看似有不同趋势，而 Full-FT 100 步下 `L0` 与 `D0` 持平略弱（`-0.60 pp`）？
2. **用 Python 脚本对 `pro6000_l0.json` 与 `shared_d0_s0.json` 做进一步量化检验**（例如：按题难度分层（S0 易/中/难题）看 `L0 vs D0` 的差异、响应长度与截断率分布、Dynamic OT 矩阵逐层偏移、以及 `grad_norm` 与 `alpha` 时间序列相关分析）。
3. **死守高价值创新假设 vs 诚实淘汰无效组件**：
   - 明确区分“工程/优化病灶（如梯度尖峰+全局裁剪淹没 OPD、固定大 $\lambda$ 未衰减）”与“方法假设本身失效（如跨模型关系 $\Delta$ 在 Full-FT 4B 上信息量不足或被输出端 dense OPD 覆盖）”。
4. **给出最小卡时（1–2 天内单卡可验证）的“关键诊断实验 + 翻盘方案”优先级排序**：
   - 明确哪些零成本/极低成本离线诊断（用现成的 `D0@100` 与 `L0@100` 权重只需几分钟！）可以立刻证伪或证实你的核心假设；
   - 给出 2–3 个最具进攻性、最有希望在 Full-FT 4B 上显著拉开 `L0 > D0` 的精确改进方案（含数学公式、预期风险与最小验证步骤）。
