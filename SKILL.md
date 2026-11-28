---
name: ruc-llm-book
description: "知识库 from 《大语言模型》by 赵鑫/李军毅/周昆/唐天一/文继荣(人大 RUC AI Box,免费开源教材,13+1 章新版)。Use when 学习或查阅 LLM 基础与工程全链路:四阶段发展史(SLM→NLM→PLM→LLM)、扩展法则(KM/Chinchilla 公式与资源分配)、涌现能力(ICL/指令遵循/CoT 与争议)、GPT 演变、资源地图(模型/数据集/代码库)、数据准备(级联清洗/毒性阈值/去重)、模型架构(配置对照表/RoPE/ALiBi/SwiGLU/长上下文/SSM)、预训练(3D 并行/ZeRO/混合精度/参数量与算力账)、指令微调(Self-Instruct/Evol-Instruct/LoRA 显存账)、人类对齐(RLHF 三阶段/DPO)、解码与部署(束搜索/温度/量化 GPTQ/AWQ)、提示学习、规划与智能体(三组件/RecAgent)、评测(三分法/MMLU/Pass@k/Chatbot Arena)、应用与展望(数据污染/RAG 定位)。"
---

<!-- argument-hint: [topic, formula name, or chapter number] -->

# 大语言模型
**作者**:赵鑫 · 李军毅 · 周昆 · 唐天一 · 文继荣(人大 RUC AI Box)| **Pages**:391 | **Chapters**:13 + 总结(五部分)| **Generated**:2026-11-28

> 免费开源中文教材([GitHub](https://github.com/rucaibox/llmbook)),源自综述《A Survey of Large Language Models》的入门重写版。**本 PDF 为 13 章新版**——比公开 10 章版多出 **第十章 提示学习、第十一章 规划与智能体、第十三章 应用**。全书主线:**扩展法则定上限、数据工程定质量、激发不注入、对齐定安全、工具定边界**。

## How to Use This Skill

- **Without arguments** — load core frameworks for reference
- **With a topic** — ask about `扩展法则`, `LoRA 显存`, `DPO`, `GPTQ`, `涌现争议`, `ZeRO` 等;我读取相关章节
- **With chapter** — ask for `ch06`
- **Browse** — ask "what chapters do you have?"

---

## Core Frameworks & Mental Models

### 发展史与关键技术(Ch 1)
- **四阶段**:SLM(n-gram+平滑,维数灾难)→ NLM(Bengio 分布式词表示/word2vec)→ PLM(预训练+微调)→ LLM(规模+涌现)。**上下文学习与思维链是区分 LLM 与 PLM 的标志**。
- **六大关键技术**:规模扩展 · 数据工程(**采集→清洗→配比与课程**)· 高效预训练(3D 并行/ZeRO/沙盒实验)· 能力激发(**指令微调不注入新知识,只激发**)· 人类对齐(**3H**:Helpful/Honest/Harmless;RLHF→DPO;超级对齐)· 工具使用(插件="眼睛和耳朵")。
- **三大挑战**:涌现缺理论解释;算力限制消融(小模型结论可能不迁移);对齐与监管。
- **GPT-2 洞察**:有监督目标与无监督目标本质相同(都是下一个词预测)——"语言模型将每个任务都视为基于世界文本子集的下一个词预测问题"。

### 扩展法则与涌现(Ch 2)
- **KM 法则**(2020):L(N)/L(D)/L(C) 幂律,α≈0.076/0.095/0.050;损失分解 = **不可约损失**(数据熵)+ 可约损失。
- **Chinchilla**(2022):L(N,D)=E+A/N^α+B/D^β;C≈6ND → `N_opt ∝ C^a, D_opt ∝ C^b`;**a>b 加参数,b>a 加数据**。
- **三大涌现能力**:ICL(GPT-3 提出,任务依赖)· 指令遵循(BBH 零样本 62B+)· 逐步推理(CoT,62B/540B 显著,8B 无)。**门槛随数据质量下降**(LLaMA-2 7B 亦可展现)。
- **涌现 vs 扩展法则**:任务性能(跃升,不可预测)vs 建模损失(平滑,可预测)——**争议**:不连续指标+稀疏规模点可能"制造"涌现;**但用户感知天然离散**。
- **GPT 四阶段**:早期探索(GPT-1)→ 路线确立(GPT-2 无监督多任务/GPT-3 175B+ICL)→ 能力增强(对齐)→ 能力跃升(ChatGPT/GPT-4)。

### 资源地图(Ch 3)
- **模型表**(参数/词元/硬件/天数):LLaMA **65B/1400B 词元/2048 A100/21 天** 是效率锚点;LLaMA-2 70B/2000B;QWEN 14B/3000B;Falcon 180B/3500B。
- **数据集**:网页(RefinedWeb **5T** 词元/RedPajama **30T**)· 书籍 · 维基 · 代码 · 混合;微调数据分指令(FLAN/Alpaca)与对齐(HH-RLHF)。
- **代码库**:Hugging Face · DeepSpeed(ZeRO)· Megatron-LM(并行)· 本书配套 YuLan-GARDEN。

### 数据准备(Ch 4)
- **质量过滤**:启发式(快,10M–100M 文档)→ 分类器(FastText/PLM/LLM API 三档)——**级联组合**;误删保护(文言文召回机制);**改写保留**局部缺陷文本。
- **毒性过滤**:Jigsaw 160K 六类;阈值权衡——**Dolma 0.4 高阈值只滤 30%**(后续工序还会剔)。
- **去重**:句子级 Jaccard n-gram(n=5, 0.95)+ 文档级 MinHashLSH。

### 模型架构(Ch 5)
- **四组件配置对照表**(14+ 模型):现代默认 = **Pre RMSNorm + RoPE + SwiGLU + 因果解码器**;变奏:ALiBi(BLOOM,无参数外推)、GELU(Falcon)、GeGLU(GLM)。
- **RoPE**:旋转矩阵融合相对位置(H/2 子空间,θᵢ=10000^(2i/H),长期衰减);**无外推 → PI(压缩距离)/NTK(改基)改造**。ALiBi:距离线性惩罚,无可训参数,外推好。
- **三架构**:enc-dec(T5)/**causal(GPT 系,主流)**/prefix(GLM-130B/U-PaLM,输入双向+输出单向,参数共享)。
- **长上下文**:PE 扩展(PI/NTK)+ 窗口调整(并行/Λ形/滑窗)+ 长文本数据(**~1B 词元数百步 → 100K+ 窗口**;LongWanjuan 三分法:整体型/聚合型上采样/杂乱型去除)。**外推≠理解**。
- **SSM 系**:Mamba/RWKV/RetNet 解码 **O(H²)** 与长度无关、可并行;标准 SSM 不可并行;尚未成主流。

### 预训练(Ch 6)——算力账本
- **优化默认**:AdamW(β₁ 0.9/β₂ 0.95/ε 1e-8)· 预热 0.1%–0.5% · 梯度裁剪 1.0 · BF16(范围 10³⁸)。
- **3D 并行**:DP(简单可扩展)+ PP(**必须配梯度累积**)+ TP;**ZeRO-1/2/3**:16P → 4P+12P/N_D → 2P+14P/N_D(FSDP 等价);激活重计算(CP→8CP)。
- **算力账**:参数量 `2VH+H+L(4H²+3HH′+2H)`(**LLaMA-7B 精确命中**)→ 运算量 `C·P`(重计算 8CP)→ 时间(**实际 FLOPS=理论 30–70%**;LLaMA-65B 2048 卡 1.4T ≈ **20.6 天**,论文 21 天)。

### 指令微调(Ch 7)
- **数据三源**:NLP 数据集+任务描述(**描述是关键**,去掉性能显著降)· 真实用户查询(InstructGPT)· 合成(**Self-Instruct**:175 种子→生成→过滤;**Evol-Instruct**:深度/广度演化;**指令回译**:文本作输出逆向合成输入)。
- **数据组织**:比例混合(**FLAN v2:46/27.9/24.2/1.8**)+ **最大容量**(30K/20K/5K/100K 防主导)。
- **LoRA**:过参数化低内在秩;ΔW=AB^T(R≪H);训后合并**推理零开销**;**显存 16P → 2P+16P_LoRA**(LLaMA-7B 108GB→14GB,P_LoRA=4·2·L·H·R,R=8→8.4M);**QLoRA 0.5P**(单卡 A6000 48GB 微调 65B);AdaLoRA 动态秩。
- **实验**:数据复杂/多样性 ↑ → 对话 48.51→58.20;参数 7B→13B → MMLU 49.66→56.81。

### 人类对齐(Ch 8)
- **RLHF 三阶段**:SFT → **RM 训练**(排序式标注最优——减少标注员不一致;线性头 LLM→标量;**RM 规模 ≥ 待对齐模型**,LLaMA-2 同检查点)→ **PPO + KL 惩罚**(防漂移,可迭代)。
- **DPO**:决策函数重写奖励函数(r ≈ β·log(π_θ/π_ref))→ **SFT 级复杂度**、免 RM 免采样、超参易选。
- **SFT vs RLHF**:模仿学习 vs 偏好学习;SFT 教"怎么做",RLHF 教"哪种更好";资源:预训练 ≫ RLHF > SFT。

### 解码与部署(Ch 9)
- **解码配置**(照抄头部):T5/GPT-3 束搜索 4+长度惩罚 **0.6**;Alpaca top-k 50/top-p 0.9/温度 **0.7**;LLaMA 代码 pass@1 温度 **0.1**、pass@100 **0.8**。束 3–6,过大有损。
- **加速**:增量解码(KV cache)→ 系统级优化 → 投机解码。
- **量化**:S/Z/R 三要素;对称/非对称;粒度张量→通道→组(精度↑开销↑);**大模型首选 PTQ**;**GPTQ**(逐列补偿,3/4 比特)与 **AWQ**(关键权重 0.1%–1% 激活感知缩放);**LLM 难点=激活值大数值**。

### 提示学习(Ch 10,新版)
- **四原则**:清晰目标 / 分解子任务 / 少样本 / 模型友好格式;优化两路径:**离散(搜索)/ 连续(向量)**。
- **ICL**:示例的**选择/顺序/格式**三敏感;底层机制未定论。
- **复杂化思维链**:按步骤数/问题长度选复杂示例,**优于随机**。

### 规划与智能体(Ch 11,新版)
- **规划方案**:自然语言(直观,不保证正确执行)vs 代码(严谨,解释器保证)——按任务选;**一次性生成(简单低容错)vs 迭代式(交互修正)**;反馈=外部+内部。
- **智能体三组件**(RecAgent 例):**记忆**(短期=上下文窗;长期=外部存储+检索+反思写入+清理)· **规划**(分解+多候选+实时调整)· **执行**(LLM 自身或外部工具)。**工作流闭环**:检索记忆→生成规划→执行交互→反馈入短期记忆(舍弃无关观察)。

### 评测(Ch 12,新版)
- **六任务族指标**:PPL/分类/生成(BLEU/ROUGE)/QA(EM/F1)/**Pass@k(执行类,无偏估计)**/Elo。
- **三分法**:基准自动(MMLU/C-Eval 知识;GSM8K/BBH/MATH 推理;HumanEval/MBPP 代码)· 人类(**Chatbot Arena 匿名成对+Elo**)· 模型(**AlpacaEval/MT-Bench**,GPT-4 judge;**风险:访问限制+数据泄露**)。

### 应用与展望(Ch 13–14)
- **MLLM**:视觉编码器+连接模块+LLM;**微调分层**(图文对 <1M 只训连接模块 / 高质量大数据微调 LLM / 1B 微调视觉编码器);视觉指令数据 GPT-4 合成。
- **专业领域**:医疗/教育/法律/金融/科研。
- **全书四大展望**:原理解释(为什么"下一个词预测"行)· **架构多元化**(decoder-only 一家独大的担忧)· 省算力训练(沙盒结论可能不迁移)· 推理成本与 **RAG 作为新任务/新数据的通用方案**;**数据污染**=公平评测头号威胁。

---

## Chapter Index

| # | Title | Key Frameworks |
|---|-------|----------------|
| [ch01](chapters/ch01-introduction.md) | 引言 | 四阶段发展 · **六大关键技术** · 3H · 三大挑战 · 四领域影响 |
| [ch02](chapters/ch02-fundamentals-scaling-emergence-gpt.md) | 基础介绍 | 两阶段构建 · **KM/Chinchilla 公式** · 损失分解 · 三大涌现能力 · 涌现争议 · GPT 四阶段 |
| [ch03](chapters/ch03-resources.md) | 大语言模型资源 | **模型配置表**(词元/硬件/天数)· LLaMA 变体生态 · RefinedWeb/RedPajama · 代码库三件套 |
| [ch04](chapters/ch04-data-preparation.md) | 数据准备 | 通用/专用数据 · **级联清洗**(启发式→轻量→强分类器)· Dolma 阈值 0.4 · Jaccard/MinHashLSH 去重 · 词元化 |
| [ch05](chapters/ch05-model-architecture.md) | 模型架构 | 输入编码/注意力/FFN · **四组件配置对照表** · RMSNorm/RoPE/ALiBi/SwiGLU · **三架构** · 长上下文(PI/NTK/三窗口法/LongWanjuan)· SSM/Mamba |
| [ch06](chapters/ch06-pretraining.md) | 模型预训练 | 预训练三任务 · 优化默认值 · **3D 并行 + 梯度累积** · **ZeRO 三方案** · 激活重计算 · BF16 · **参数量/运算量/时间/显存公式**(LLaMA 验算) |
| [ch07](chapters/ch07-instruction-finetuning.md) | 指令微调 | 数据三源 · **Self-Instruct/Evol-Instruct/指令回译** · 比例混合+最大容量 · **LoRA 显存账** · AdaLoRA/QLoRA · 实验分析 |
| [ch08](chapters/ch08-human-alignment.md) | 人类对齐 | 3H 与细化标准 · **RLHF 三阶段**(排序标注/RM 规模原则/PPO+KL)· **DPO 推导** · SFT vs RLHF |
| [ch09](chapters/ch09-decoding-deployment.md) | 解码与部署 | 束搜索+长度惩罚 · 温度/top-k/top-p · **各系统实际配置** · KV cache · 量化数学 · **GPTQ/AWQ** |
| [ch10](chapters/ch10-prompt-learning.md) | 提示学习 | **四设计原则** · 离散/连续优化 · ICL 示例三敏感 · **复杂化思维链** · 底层机制讨论 |
| [ch11](chapters/ch11-planning-agents.md) | 规划与智能体 | 方案生成(一次性/迭代式;语言/代码)· 外部/内部反馈 · **智能体三组件**(记忆/规划/执行)· RecAgent · 工作流闭环 |
| [ch12](chapters/ch12-evaluation.md) | 评测 | **六任务族指标** · Pass@k 无偏估计 · 评测三分法 · Chatbot Arena(Elo)· AlpacaEval/MT-Bench · 综合体系 |
| [ch13](chapters/ch13-applications-and-outlook.md) | 应用(含总结) | 五研究方向 · 五专业领域 · **MLLM 架构与两阶段训练** · **数据污染** · 全书四大展望 |

## Topic Index

- **3H 对齐标准** → ch01, ch08
- **AdamW / 优化器设置** → ch06
- **ALiBi / RoPE / 位置编码** → ch05
- **BF16 / 混合精度** → ch06
- **Chinchilla / KM 扩展法则** → ch02
- **DPO** → ch08
- **GPT 系列演变** → ch02
- **GPTQ / AWQ / 量化** → ch09
- **HumanEval / Pass@k** → ch12
- **ICL / 上下文学习** → ch02, ch10
- **Jaccard / MinHashLSH 去重** → ch04
- **LoRA / AdaLoRA / QLoRA** → ch07
- **LongWanjuan / 长上下文** → ch05
- **Mamba / SSM / RWKV / RetNet** → ch05
- **MLLM / 视觉指令微调** → ch13
- **RecAgent / 智能体三组件** → ch11
- **RMSNorm / SwiGLU / Pre-LN** → ch05
- **RLHF 三阶段 / PPO / KL 惩罚** → ch08
- **RoPE 外推 / PI / NTK** → ch05
- **Self-Instruct / Evol-Instruct / 指令回译** → ch07
- **SSM 复杂度对比** → ch05
- **ZeRO / FSDP / 3D 并行** → ch06
- **数据课程 / 数据工程** → ch01, ch04
- **广 播式评测 / Chatbot Arena / Elo** → ch12
- **毒 性过滤 / Dolma 阈值** → ch04
- **扩展法则 / 资源分配** → ch02
- **沙盒实验 / 小模型预测** → ch01, ch14
- **数据污染** → ch14
- **复杂化思维链** → ch10
- **涌现能力与争议** → ch02, ch12
- **最大容量采样** → ch07
- **算力账(参数量/运算量/时间/显存)** → ch06
- **级联清洗 / 改写保留** → ch04
- **解码策略与实际配置** → ch09
- **激 发 vs 注入** → ch01, ch02, ch07
- **长上下文继续预训练** → ch05
- **预 训练任务(语言建模/去噪/混合)** → ch06

## Supporting Files

- [glossary.md](glossary.md) — 所有关键术语及定义
- [patterns.md](patterns.md) — 技术与工作流(何时用/怎么做/代价与取舍)
- [cheatsheet.md](cheatsheet.md) — 决策规则、公式、阈值默认值、危险信号

---

## Scope & Limits

本书是**入门级教材**(面向有深度学习基础的高年级本科生/低年级研究生),技术细节点到为止;数据/模型表格止于 2024.01,快速演进的模型与榜单需查最新来源;公式以 LLaMA 为范例。**本 PDF 为 13 章新版**(含提示学习/规划与智能体/评测/应用四新版章),与网络公开 10 章版不同。互补:**huyen-ai-engineering**(英文 adaptation 视角)· **bojieli-ai-infra**(Infra 量化深化)· **ghashami-genai-interviews**(架构问答)· **huangjia-rag-engineering**(RAG 实施)。LLMBook 为 RUC AI Box **免费开源**教材,蒸馏版可公开发布。
