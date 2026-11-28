# ruc-llm-book

Agent skill generated from 《大语言模型》 by 赵鑫 · 李军毅 · 周昆 · 唐天一 · 文继荣 (中国人民大学 RUC AI Box) with [book-to-skill](https://github.com/virgiliojr94/book-to-skill).

A structured knowledge base covering the full LLM engineering chain from the free open-source Chinese textbook: 发展史与六大关键技术 · 扩展法则(KM/Chinchilla 公式)· 涌现能力与争议 · GPT 演变 · 资源地图 · 数据准备(级联清洗/去重)· 模型架构(配置对照表/长上下文/SSM)· 预训练(3D 并行/ZeRO/**算力账公式**)· 指令微调(Self-Instruct/**LoRA 显存账**)· 人类对齐(RLHF 三阶段/DPO)· 解码与部署(量化 GPTQ/AWQ)· 提示学习 · 规划与智能体 · 评测 · 应用与展望。

**This PDF is the 13-chapter new edition** — adds 提示学习 / 规划与智能体 / 评测 / 应用 beyond the widely-circulated 10-chapter version.

## Install

```bash
npx skills add https://github.com/in-changing/ruc-llm-book --skill ruc-llm-book
```

## Files

```
SKILL.md          — core frameworks + chapter/topic index (load first)
chapters/         — 13 chapter modules (ch01–ch13), on-demand
glossary.md       — key terms with definitions
patterns.md       — techniques and workflows (何时用/怎么做/代价与取舍)
cheatsheet.md     — decision rules, formulas, thresholds, danger signals
```

## License note

The source textbook 《大语言模型》 is **freely distributed by RUC AI Box** for educational use. This skill contains **synthesized summaries and structured extractions** (frameworks, formulas, thresholds, worked examples reconstructed) — not the book's text. Credit for the source material belongs to the original authors. Formulas are cited with attribution.
