# Prompts 与 AI 交互记录

本目录满足交付要求第 2 条:
> 将与 AI 交互过程中的所有提示词截图放入 `prompt/` 目录

## 当前内容

| 文件 | 内容 |
| --- | --- |
| `prompt-01-架构调研和方案对比.png` | Prompt 1: 接题, 让 AI 做架构调研 / 三种 Agent 方案对比 / 技术栈推荐 |
| `phase1实施.png` | Prompt 3 起的 Phase 1 关键词检索实施对话 |
| `phase2实施.png` | Prompt 4-5 的 Phase 2 语义检索实施对话 |
| `phase2-使用Doc2Query扩展索引.png` | Prompt 6 的 Doc2Query 离线扩展调优对话 |

完整的 user prompt 文本版备份在仓库根目录 [../prompts.md](../prompts.md), 含全部 10 条 prompt
(包括 key 提供、Phase 3 开发、最终打包等), 便于面试官 grep 与逐条对照.

AI 端使用的模型: **claude-opus-4-7** (Anthropic Claude Code CLI).
应用内嵌的 LLM (Moonshot moonshot-v1-32k) prompt 见 [../app/llm.py](../app/llm.py) 与 [../app/agent.py](../app/agent.py),
是源码的一部分.
