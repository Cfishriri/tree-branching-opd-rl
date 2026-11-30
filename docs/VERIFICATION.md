# MVP 验证记录

工作日：2026-11-24。执行环境：Windows / Python 3.11.15 / torch 2.6.0+cpu / transformers 4.51.3 / peft 0.15.2。

## 验收结果

| 检查 | 结果 | 结论边界 |
|---|---|---|
| pytest | 24 passed | 数学、索引、计数、真实 tiny 模型梯度及绘图拒绝规则 |
| uv pip check | 53 packages compatible | 本机安装依赖兼容 |
| bash -n | setup/run_all/smoke 通过 | 语法正确，未在 Linux/CUDA 执行 |
| scripts/verify_local.py | 四组通过 | 真实 tiny 模型 + 合成奖励，不是 GSM8K 效果 |
| 绘图 | 3 PNG + 3 SVG + CSV | 总 Token 图已视觉检查，明确 synthetic 标识 |
| 独立审查 | 重要问题已修复 | adapter revision 固定；GPU 运行仍待验证 |

最终离线闭环命令（项目根目录）：

    .venv/Scripts/python.exe -m pytest -q
    .venv/Scripts/python.exe scripts/verify_local.py --output runs/verified_smoke_v2

四组训练量均为 256 Token，评测量各 96，含评测总量 352（本次 smoke 恰好一致，真实评测不保证一致）。grpo/random/entropy/weak 实际 optimizer 更新数为 6/6/5/4。weak 的前向计数为 30，其他组为 0。每组新生成量由 completion_lengths 减 train_starts 的和逐条核对，与账本增量相等。

首轮测试暴露 teachability 整数输入导致 mean dtype 错误，已显式转 FP32 并回归通过。代码审查确认 PEFT 默认保存 revision=null 会使后续 base reload 使用 main，现保存解析后的 commit，并检查 adapter_config.json。

工具调用过程中 PowerShell 将 Python stderr 警告视为错误，导致一次验证包装命令提前退出；最终改由 Python subprocess 记录 stdout/stderr、核对退出码，四组全部重跑通过。早期 runs/check_v1 与 runs/verified_smoke 不作为最终证据。

保留的第三方警告：matplotlib/pyparsing 弃用提示；tiny 模型无 Hub config 时 PEFT 保存提示。真实模型是否产生相关警告须服务器核查，未隐藏警告或把它们当作功能成功证据。

## 未验证项与实验结论

本机无 CUDA，模型 Hub 请求超时。因此没有真实 GSM8K Accuracy 曲线，没有 A800 显存/吞吐/成本测量，没有有效性结论。当前成果是通过本地闭环验证的 MVP 代码、启动脚本与记录机制。
