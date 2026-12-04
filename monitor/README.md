# 两台服务器 GPU 实时监控

GitHub 归档不包含本机的 servers.json。新机器使用前，复制 servers.example.json 为 servers.json，填写自己的服务器与认证文件路径；实际配置和凭据保持在本机。下文已配置的两机描述属于原工作机器。

在 Windows 项目根目录运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1` 即可启动，默认每 10 秒刷新，Ctrl+C 退出。首次启动自动创建独立的 `.venv-monitor` 并安装两个固定版本依赖，不改训练环境。

已配置 `ssh-cn-huabei1.ebcloud.com` 的两个端口：32186（旧服务器，两张卡）、34591（新服务器，四张卡）。GPU 数量每轮自动发现，不写死。

面板显示 GPU 编号、显存已用/总量/剩余、利用率、进程 PID 和训练/评测任务；显示容器系统内存（含缓存）和能识别的任务队列。时间统一为北京时间。部分 veRL 任务额外显示最新已完成训练步数。

本项目的 `w2s.hard_math_rl` 任务只显示方法名和一组进度，例如 `W2S utility 50/256`（评测已完成题数/总题数）或 `W2S utility 262144/524288`（训练生成 Token/预算）。加载、失败和完成时保留简短状态。计数随当前阶段切换，训练预算用完后仍可能继续评测；进度按日志保存后刷新，单个长组运行期间数值可能暂时不变。

这些是本机监控中的任务显示标签；不会改服务器的原生进程名。每轮采集都会重新发送当前探针，因此探针升级后已打开的监控窗口也会自动读取新标签，不需要重启训练。

## 启动方式

在项目根目录的 PowerShell 中：

~~~powershell
# 持续监控
powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1

# 每 5 秒刷新
powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1 -Interval 5

# 只检查一次
powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1 -Once

# 查看三轮后退出
powershell -NoProfile -ExecutionPolicy Bypass -File .\monitor\start.ps1 -Interval 5 -Cycles 3

# 机器可读结果：每次每台服务器一行 JSON
& .\.venv-monitor\Scripts\python.exe .\monitor\gpu_monitor.py --once --json
~~~

如果窗口较窄，任务名会以省略号截断；放大窗口或使用 JSON 模式查看完整字段。持续监控期间保持终端打开，电脑休眠、网络中断会停止有效采集；恢复后自动尝试重连。

## 如何判断空闲

- **占用**：存在任何 GPU 进程，或者显存占用超过 256 MiB，或者利用率超过 2%。任务仍在时，即使显存突然降下来也显示占用。
- **空闲候选 1/3、2/3**：当次无 GPU 进程、显存不超过 256 MiB、利用率不超过 2%，尚未连续观察够三次。
- **确认空闲**：连续三次成功采集都满足条件。默认间隔 10 秒，首次确认通常在约 20 秒后。独立的“空闲时长”列以 `HH:MM:SS` 从首次候选开始累计，确认空闲、没有待运行实验或超过十分钟都不会使其归零；有效采样之间按本地时间继续显示累计值。它只是已观察到的状态，不能证明两次采集之间从未出现短任务。
- **未知 / 连接失败**：缺少必要指标或采集失败。断线会清空空闲计数；超过 `max(30秒, 2×刷新间隔)` 的旧数据不作为当前空闲证据。

发现占用或必要指标缺失后，新一轮空闲从下一次候选开始计算。断线或采样间隔过长后的首轮恢复会注明重新计时原因；过期、占用和未知状态不显示持续增长的空闲时长。重开本地监控窗口同样从首次观察开始，历史时长不跨进程保存。更新本地计时或界面代码后，需要退出并重新运行上述监控启动命令才会生效。

队列提示与 GPU 空闲分开显示。旧服务器的 `run_training50.py`、新服务器的两个 OPD 启动脚本能被识别；其他调度器或他人新启动的任务无法预知。即使标绿，也不代表预约成功。程序不会预测一个没有可靠进度的任务何时结束，也不会启动、停止或抢占训练。

## 认证与部署

- `servers.json` 只保存服务器地址、端口、用户名和凭据文件路径。
- 旧服务器使用 `~/.ssh/id_ed25519`；新服务器使用已存在的 `~/.ssh/credentials/ebcloud-root-34591.clixml`。
- 加密凭据由当前 Windows 用户通过 PowerShell DPAPI 解密，只在本地进程内存中使用，不写入代码、参数或日志。不支持把这个 CLIXML 文件复制给其他 Windows 用户后直接解密。
- SSH 主机密钥严格匹配 `~/.ssh/known_hosts`；未知或变化的密钥会拒绝连接。主机换机后须核实新指纹再更新本机记录。
- 远端只执行通过标准输入传入的 Python 探针，读取 `nvidia-smi`、`/proc` 和已有日志；不安装包、不创建监控文件、不修改已有任务。
- 默认不写历史日志。需要记录时可将 `--json` 输出重定向到自己指定的本地文件；其中包含进程和实验名称，不包含登录密码。

## 验证与学习入口

测试命令：`.venv/Scripts/python.exe -m pytest tests/test_gpu_monitor.py -q`。
界面测试需要 `monitor/requirements.txt` 中的 `rich`；未安装时仅跳过界面测试。完整验收应在同时包含 pytest 和监控依赖的环境中运行。

核心入口是 `gpu_monitor.py` 的 `gpu_state()` 和 `IdleTracker.update()`。一个小练习：用 `-Interval 5 -Cycles 3` 检查三轮，预测首次可能确认空闲的时间。提示：第一次采样发生在开始时，不需要先等一个完整间隔。调整刷新间隔不会改变正在运行的远端训练。

这是辅助观察工具；单元测试验证状态判定，真实 SSH 验证连接与采集，二者都不证明未来没有任务重新占卡。
