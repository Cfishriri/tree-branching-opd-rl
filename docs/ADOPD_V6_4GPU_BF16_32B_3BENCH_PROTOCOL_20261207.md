# ADOPD-V6｜单卡 BF16 教师与三个并行学生

**审批稿 · 2026-12-07 北京时间**　实验 ID `adopd_v6_qwen3_32b_bf16_to_8b_3bench`。请求批准下述两阶段顺序。当前仅完成本地源码、错误档案及文献审阅。两台服务器均未访问。

## 1　核心假设与文献定位

固定每臂 160,000 个学生生成 token。假设 32B 教师的训练期私有事实能帮助挑出值得重采的交互回合，并在同奖森林上为可执行动作提供梯度。主检验为每个基准上末步盲学生的配对收益。六个单种子运行只支持整套方法的比较，无法单独识别额外信息、模型容量、分叉或蒸馏各自的贡献。

|已发表路线|本实验对应的可验证区别|
|---|---|
|Tree-GRPO 利用共享前缀与树内/树间相对优势。TreeRL 从 on-policy 搜索树生成过程监督。|V6 从外部教师获取动作分布，在四叶回报相等时仍检验参数是否更新。Ji 等，arXiv 2509.21240。Hou 等，ACL 2025，2025.acl-long.604。|
|TreeOPSD 由树上终局回报构造逐回合后验教师。BranchOPD 已在 Agent 环境研究师生分歧选点和主干、分支的 token 蒸馏。|V6 在完整动作发生前回滚，从训练期 reset 事实和已采动作正文计算整回合分数。两项损失共用可执行正文掩码，并逐森林校准梯度。Zou 等，arXiv 2610.23181。Chen 等，arXiv 2610.13481。|
|Search-R1 训练多轮检索并屏蔽检索结果。|MuSiQue 对搜索请求与最终答案的正文均训练，额外测量教师 GPU 成本。Jin 等，arXiv 2503.09516。|

## 2　四卡拓扑与进程身份

根目录 `/root/data2/w2s_mvp`。在 `releases/<实验ID>/<release_id>/` 放不可变实现，在 `runs/<实验ID>/<run_id>/` 放 manifest、面板、日志、套接字及分臂产物。模型只读根目录 `/public/huggingface-models/Qwen/`。四个角色用物理 index→UUID 清单绑定 `CUDA_VISIBLE_DEVICES`。

|物理 GPU|驻留角色|Linux comm / 完整 argv[0]|
|---|---|---|
|0|冻结 `Qwen3-32B`，全量 BF16，只前向| `adopd-32b-tchr` / `adopd_v6_teacher_32b_bf16` |
|1|ALFWorld，`Qwen3-8B` BF16 + LoRA| `adopd-8b-alf` / `adopd_v6_alfworld_8b` |
|2|ScienceWorld，同配置| `adopd-8b-sci` / `adopd_v6_scienceworld_8b` |
|3|MuSiQue，同配置| `adopd-8b-msq` / `adopd_v6_musique_8b` |

启动器用 `exec -a <完整名>`，worker 初始化时用 `setproctitle(完整名)`，最后对主线程 `PR_SET_NAME(短名)`（≤15 字节）。在私有 venv 的 bin 下使用真实 basename 为短名的解释器副本或硬链接，使按 executable path 显示的驱动也可辨认。离线查 `ps -o pid,comm,args` 与 `/proc/<pid>/exe`。首次真实 CUDA 上线按 PID 对照 NVML/`nvidia-smi` 实际显示并保留收据。启动方式、comm、argv、驱动展示分别验收。

## 3　严格两臂、分叉与任务边界

1. 每个学生先跑 **`adopd_grpo`**。同一题保留盲主干为叶 0。对 ALFWorld 前 8 个回合、ScienceWorld 前 12 个回合、MuSiQue 最多 7 个决定（≤6 次搜索，含终答）中有合格正文的回合打分。取最大分，平分取最早，无候选回根并记数。从选中回合行动前重放，核对各步公开观察、合法集、奖励、done 与盲 prompt IDs，重新独立采样 3 条盲后缀。教师不生成行动。
2. 同卡随后跑 **`root_grpo`**。按相同初始 LoRA 字节、全新优化器与 RNG、同一固定任务序列，从根独立采样 4 条轨迹。训练、验证、终评的教师调用均为 0。种子 `20261207`。固定顺序允许两臂在 token 预算耗尽时完成不同数量的题，报告共同前缀长度和各自题数。
3. 两臂同用 BF16 冻结基座，FP32 可训练 LoRA 与梯度，`r=16, alpha=32, dropout=0, q_proj/v_proj`，AdamW `lr=1e-5, betas=(.9,.999), eps=1e-8, wd=0`。每个完整四叶森林一次更新机会。每臂恰好 160,000 个**实际生成** ID（Thought、格式、EOS、无效尝试、末尾残段均计，共享前缀计一次）。中途耗尽的森林保存真实 token 与尾损，不虚构奖励或加入更新。总计 960,000 个训练生成 ID。

|任务与盲评|执行正文、上限与奖励|只在训练 reset 读取一次的教师输入|
|---|---|---|
|ALFWorld：六类 3,553 训练。固定曲线 32。官方 valid_unseen 134 终评|合法 `Action` 命令。50 回合、96 token/回合。终局 won 取 0/1| `alfworld_facts` 对应 `AlfGame.reset → initial_locations`，仅目标类别物体在初始 PDDL 的位置与容器。随后关闭 facts。|
|ScienceWorld 1.2.3 easy：用 `scripts/scienceworld_rented_a800_2arm.py::FAMILIES/freeze_manifest` 固定十族。各族官方 train、dev 1+4、test 6。以 (family,variation) 对四组两两查重，冻结 manifest。曲线 10、dev 终评 40、test 终评 60|合法 `Action` 命令。50×96。终局 `max(0,raw_score)/100`。同时报原始负分、满分率。各叶使用独立新 JVM，重放逐步核准| `science_facts(getObjectTree(),taskDesc)` 的公开目标与目标匹配的初始位置。V6 固定 unified 版本最多 32 条位置。清单记录十个实际族和预定义替补。|
|MuSiQue-Ans：19,938 train。固定 dev 曲线 64 与盲测 main_panel 400，按 hop 分层|恰有一项有效 `<search>…</search>` 或 `<answer>…</answer>`。正文分别为 ≤12-token 查询或非空终答。BM25 top-3，≤6 次搜索，≤256 token/回合、≤512 token/轨迹。终局按现有规范化 EM，另报 F1| `SearchGame.reset/passage` 获取训练 `support` 每项首个 key，去重按 key 排序，只发标题+正文，每段最多 128 tokens。忽略先修边、分解、轨迹。封存答案及 aliases 仅供私有段脱敏与独立奖励器。|

两模型启动前比对完整 token↔ID 映射、special IDs、聊天模板和输出宽度，再共用同一官方 tokenizer 与输出合同，`apply_chat_template(enable_thinking=False)`，无要求生成 `<think>` 的指令。模拟器输出简短 Thought 行与 Action 行，检索输出短句与一个操作标签。外部观察只进输入。评测的 student、打分 IPC 与指标计算隔离，盲策略仅见公开历史。ScienceWorld 公开合法表可无损压缩。两侧保留同一公开历史，按完整最旧回合裁剪，预留本次响应与事实，最终总长 ≤4,096。保护当前题面、合法表和当前响应。记录裁剪，必需部分仍超限则报错。

**泄漏审计。** 旧 MuSiQue 已做忽略大小写的别名边界替换，未证明所有文本变体均被去除。私有段对主答案及非空别名做 Unicode NFKC、casefold、空白归一后的边界脱敏（映射回原文），最终解码再检。残留则拒绝传输。学生原本公开的题面、BM25 检索结果与已采响应保持原义。断言只发训练行的私有白名单字段，评测端不能开启 privilege。该保证覆盖显式答案/别名和数据流。支持段仍可能给出足以推断答案的证据。

**损失行。** 从实际响应 ID 对齐执行器接受的**那一次**命令、查询或终答。仅保留语义正文内的稳定 token，排除纯空白及输出末尾标点/换行。分词融合了标签、结构冒号、标点尾、特殊符或 EOS 的整行权重 0。正文首词只可连带普通前导空格。保留词内标点，执行器原始答案文本单独保留。非法命令、多标签、超查询上限及伪造观察不贡献相应操作行。记录合法空掩码和非法率。旧 `formats.response` 的 Action 掩码只含搜索，旧 `actor_rows` 含额外文本。实现须对有效终答返回正文行，selector、GRPO、OPD 共用同一组原始响应索引。

## 4　精确数学与 Update-8

对响应索引 j，教师和学生分别读取各自 `len(prompt)-1+j` 的因果预测。强制相同的学生前导响应 ID。令 p、q 为全 151,936 维 logits 除以 0.8 后的 FP32 softmax，m=(p+q)/2（实现用 logaddexp）。JSDⱼ=[KL(p‖m)+KL(q‖m)]/2。选点分数 **Dₜ=meanⱼ∈Mₜ log(1+JSDⱼ)**，范围 [0,log(1+ln2)]。每个候选记录 D、`raw_jsd=mean JSD`、`log1p_kl=mean log(1+KL(p‖q))`、`action_seq_llr=abs(mean(log p[y]−log q[y]))`、深度、执行文本、选点标记、mask IDs/可读 pieces。

设 Aᵢ=Rᵢ−mean(R₁…R₄)。Action-GRPO 为独有后缀正文上的负均值 `min(ratio*A, clip(ratio,.8,1.2)*A)`。组内共有前缀的中心化优势为 0。ratio 用同一盲采样分布的新旧已采 token 概率（模拟器 T=.8，MuSiQue T=1，均全词表、不加 top-k/p 截断）。Action-OPD 为全森林唯一正文行的 mean KL(p‖stopgrad(q))，含共享前缀一次及所有后缀，不依赖 K、Var(R) 或所选深度。K 表示四叶中满分叶数。ScienceWorld 的 K=0 可以仍有分数方差。

逐森林独立累积未裁剪 FP32 LoRA 梯度 gR、gD。双范数均正时 `w=stopgrad(||gR||₂/||gD||₂)`，更新上次正 w。gR=0 且 gD≠0 时沿用上次正 w（首次 1.0），执行纯 OPD。合成 `gR+w*gD` 后一次 global clip=1，再 AdamW。处理臂 gD=0、合成梯度不有限或严格抵消均记录为未交付，停止该基准并留证。对照 gR=0 时不推进 AdamW 动量。完整森林全部记账，禁止剔除零方差或 K=0 后补计下一棵。

**各基准独立交付。** 自第一个处理森林起按次序计数，前 8 个完整森林须在累计 ≤40,000 个生成 token 内完成。8/8 要求有限非零 gD、正 w、实际 LoRA 位值改变。所有符合执行规则的正文行 OPD 覆盖 100%，禁区加权行 0，双梯度时 `w||gD||/||gR||∈[0.9,1.1]`。遇等分森林逐棵验证纯 OPD。记录 K=0、Var=0、双梯度各自样本数，未出现标“未观测”。离线构造等分与双信号微型例验证两分支，单列真实观察。若中途即达 40k 且不足 8，或任一硬项失败，冻结该基准并保留证据，其他基准独立继续。禁止自动重试或用后续步替换失败步。

按 error.md 的 ERR-001 及 ScienceWorld 多加熵臂教训核对，阶段一总计仅六臂。目标是 100% 完整森林覆盖。按每森林 2,400–4,000 个唯一生成 ID、有效正文占 8%–20% 的**情景**，每臂约 40–66 个完整森林、12.8k–32k 正文行，MuSiQue 每森林最多 2,048 个生成 ID，需单独外推（至少 78 个完整森林，含可能的末尾残段）。Update-8 用各臂实测替换假设，报正文/全部生成 ID、实际优化步、梯度比/夹角、裁剪系数、尾损、teacher prefill、BM25 调用及 GPU·h。

## 5　GPU 0 教师显存、IPC 与生命周期

官方 `Qwen/Qwen3-32B/model.safetensors.index.json` 给出 **65,524,246,528 B ≈61.02 GiB**。模型 config 给出 hidden 5,120、词表 151,936。按设备 80 GiB、常驻 holder 4,308 MiB=4.21 GiB，扣除后理论余量 **14.77 GiB**，还需承担 CUDA context、激活、SDPA/BLAS workspace 及分配器。只分片直接加载一份 BF16 权重，GPU0 单进程、单 FIFO worker、batch=1、eval/no_grad、SDPA 高效 kernel、use_cache=False，环境 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。盲学生解码/评测和选点用 inference_mode，回合结束释放学生 KV，优化器反传另行启用梯度。教师使用 backbone 的末层隐藏态，关闭全层/attention 输出，禁止产生 [4096,V] logits。

按 ≤8 个目标行取 hidden，再做 FP32 lm_head 与全词表 FP32 log_softmax。以 4,096 个词表输出为一片临时提升 BF16 head 权重，禁 TF32，拼满同一行全部词再一次归一化。最大临时权重片 80 MiB、8 行完整 FP32 矩阵 4.64 MiB，基础 BF16 head 已计入 61.02 GiB。峰值预留 ≥2 GiB 设备空余。加载后首个真实请求记录驱动 free 和 torch 峰值，依长度记录，实测不足立即失败并保留现场。该预算尚未经过本配置实卡验证。

CPU Unix 域套接字作控制面，`SO_PEERCRED` 与私有目录 0700。用匿名 `memfd` + `SCM_RIGHTS` 传二进制，避免在项目目录外落盘。请求含协议版本/run/bench/forest/turn/request_id、tokenizer/模型指纹、T、私有 prompt IDs、已采响应 IDs 与升序行索引。服务器校验身份、索引、长度及上下文。每客户最多 1 个未完成请求，最多排在另外 2 个服务请求之后。单次计算一个 turn 的 backbone，再逐 ≤8 行回传。响应只含该批连续 little-endian FP32 `log_q[rows,151936]` 与请求/行号、shape、字节数。收到并验证后分块搬至学生卡、ACK、关闭 fd，断连回收。无 top-k、BF16 压缩或文本序列化。

3–15 行为 **1.82–9.12 MB**。最大包若目标仅 CPU IPC <2 ms，需有效吞吐 >4.56 GB/s。端到端另含队列、32B prefill、D2H、H2D。分别记录 p50/p95、字节及 GPU 服务时长。选择器和更新请求单列，按完整输入键复用才可记命中。三处理臂分别发送 DONE（或由监督器登记失败）。各自盲评及 root 可独立启动。最后一个处理客户端结束且队列排空后，监督器关闭教师与套接字并收割 PID。

## 6　预算、盲评与结果判据

按相同初始权重共享 0 点盲评。ALFWorld、MuSiQue 在 40/80/120k 取固定曲线。160k 从终评相同 ID 提取曲线点。ScienceWorld 在 80k 各测 10，160k 各测独立 40+60。盲评 batch=1、greedy、仅学生，全程记录实际 checkpoint 已更新到的 token 与逐题心跳。全程盲评量为 ALF 492、Science 230、MuSiQue 1,248 个 episode，六个末步 checkpoint 的选取规则均事先锁定。

每卡两臂墙钟情景：`160000/v_ADOPD + 160000/v_root + N_eval × 平均评测生成长度/v_eval + 加载与落盘`（速率以 token/s）。假设含环境、反传及**三路竞争**的处理臂有效 6–22、root 12–42，盲评 12–30。ALF/Science 每题 300–900、MuSiQue 80–250 token，每卡加载等另留 0.3–1 h。所得 ALF 约 4.7–22.4 h、Science 4.0–16.9 h、MuSiQue 4.3–19.4 h，阶段一取最慢者，按 **约 5–23 h** 规划。累计四卡占用上限按约 **20–92 GPU·h** 规划，另报各 PID 实际卡时和教师繁忙时长。GPU 0 串行服务三客户所用秒数之和，是处理阶段墙钟的下界。首批真实森林按 GPU0 服务需求、学生有效速率和每题盲评耗时替换情景，超过区间如实延展。

阶段二沿既有 V2 supervisor 的 5–18 h 规划。设获批实际交接为北京时间 T₀，则阶段一预计 T₀+5–23 h，两阶段预计 T₀+10–41 h。等待批准或外部忙卡另计。例如 12 月 8 日 00:00 实际启动，阶段一约 12 月 8 日 05:00–23:00，北京时间全链约 12 月 8 日 10:00 至 12 月 9 日 17:00。这些是条件估算，目前没有三客户端共享 32B 的实测速率。

各基准报告末步配对差、胜负平和 10,000 次分层配对 bootstrap 95% CI（按任务族或 hop）。ALF 成功率、MuSiQue EM 另报双侧精确 McNemar，Science 主指标为 test 60 的十族等权平均裁零终局分及满分率。三主结果跨基准作同时显著性声明时用 Holm 校正（Science 用族内配对符号置换检验均值差）。逐基准判读：区间全正支持该基准联合方法，全负提示受损，跨零归为未定。另报单位 GPU·h 成本。曲线与终评重合 ID 仅作跟踪，不据此选模。一次训练种子仅估计该权重在题目间的不确定性。

## 7　审批与零等待交接

1. **现在只审设计。** 用户签字后由 sol 在 CPU 构建两套独立 release 与同一调度入口。定向验收覆盖三类动作掩码（含终答/标签粘连/非法命令）、教师私有字段哨兵、四面板互斥、四叶去重/零方差更新、相同初始 LoRA、进程命名、FIFO 三客户并发/断连与 FP32 round-trip、小模型投影数值对齐，以及两个阶段的假进程交接。只做与本改动直接有关的断言。GPU 峰值和真实延迟在获准启动后随实际负载记录。
2. **旧任务→阶段一。** 先部署可执行入口、两阶段 manifest、日志路径与生命周期监督器。仅在获批切换时，核准旧项目的 PID 47352/47355/47358/47361、start tick、UID、run、UUID 及所属监督器，关闭旧任务后续派发，保存已有产物与历史 STOP。在停止前检查四卡仅含本轮已核对的旧 worker 与许可的 holder。使用 pidfd 仅终止精确匹配的旧 worker，收割退出。身份变化或外部忙卡则暂停。交接器接管四个 canonical UUID locks，核对即时计算进程快照。holder 按已知完整 argv、PID/start tick、GPU UUID 与占用上限核准（旧共存方案 8,192 MiB 上限），仅忽略该 holder，未知计算进程阻断，绝不向 `hold_gpus.py` 发信号。立即启动教师与三学生，CPU ready 握手控制首次请求。无固定等待。
3. **阶段一→独立阶段二。** 监督器确认六臂各 160k、终评与退出码齐全、三个 gate PASS、教师及学生已退出。事件触发同一监督器，在 UUID 锁下只做一次外部忙应用快照。干净即连续 exec，**人为等待 0 秒**，模型冷加载单列。出现未知应用/STOP/失败则保留记录暂停依赖阶段，其余健康的阶段一基准可完成。保留锁的等待阶段仅为 CPU 协调，不额外开 GPU 占位程序。
4. **阶段二原协议** `docs/MUSIQUE_V2_DEDAG_LAZY_MISS_PROTOCOL_20261205.md`：GPU 0/1/2/3 对应 `G1_PR/G3_A/G3_B/G3_C`，正式短名 `msqv2-g1pr/msqv2-g3a/msqv2-g3b/msqv2-g3c`。用 Qwen3-8B 与原始 seed/初始适配器、256 题/32 blocks、原硬面板选择→四臂训练→400+80 盲评，独立 run。沿用现存 50 题 preflight 证据，记录其使用旧指令。仅改 `w2s/musique_frontier_pi/policy.py::V2_INSTRUCTION` 的一句输出要求为简短普通文本后接一个 search/answer 标签，保留 `enable_thinking=False` 与查询上限。继承锁的入口绕过旧 V2 的清退 holder 路径。命名与 holder 共存为调度改动。此阶段的四臂与预算均不计入 ADOPD-V6。
5. 交付部署时附可复制的绝对路径 `setsid nohup` 启动和看日志命令，写清运行环境、GPU UUID、北京时间和实际 PID。无明文口令。此审批稿不构成部署回执。
