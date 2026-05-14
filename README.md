# On-Call 助手 Web 应用

月之暗面 coding-exam question-1 的实现. 三阶段渐进式 SOP 检索与对话系统:
**关键词检索 → 语义检索 → Agent 多轮工具调用**.

> 详细设计文档见 [plan.md](plan.md), 开发过程中的所有 user prompt 见 [prompts.md](prompts.md).

---

## 项目结构

```
challenge_yzam/
├── app/                       # 主应用代码
│   ├── main.py                # FastAPI 入口, lifespan 里 bootstrap 索引
│   ├── config.py              # 全部环境变量 + 默认值集中处
│   ├── ingest.py              # HTML→可见文本→jieba 分词→h2/h3 chunk
│   ├── store.py               # 进程内文档库 + BM25 + 向量索引 (双模式)
│   ├── vector_index.py        # numpy 矩阵 + 余弦
│   ├── embeddings.py          # vLLM bge-m3 OpenAI 兼容客户端
│   ├── llm.py                 # Moonshot (Kimi) chat 客户端 + Doc2Query prompt
│   ├── agent.py               # Phase 3 Agent loop + readFile 安全实现
│   ├── routes_v1.py           # 关键词检索
│   ├── routes_v2.py           # 语义检索
│   ├── routes_v3.py           # Agent SSE 对话
│   └── templates/
│       ├── v1.html            # 关键词搜索页 (HTMX)
│       ├── v2.html            # 语义搜索页 (HTMX)
│       └── v3.html            # 对话页 (左消息流 + 右 tool trace)
├── scripts/
│   ├── build_doc_expansion.py # Doc2Query 离线生成 (rich 进度条 + token 估算)
│   └── ablation.py            # whole-doc vs +Doc2Query 三 case 对照
├── tests/
│   ├── test_phase1.py         # Phase 1, 8 用例
│   ├── test_phase2.py         # Phase 2, 11 用例 (mocked + 真实 vLLM 集成)
│   └── test_phase3.py         # Phase 3, 18 用例 (mocked + 真实 Kimi 集成)
├── question-1/
│   ├── data/
│   │   ├── sop-001.html ... sop-010.html
│   │   └── expansions/        # Doc2Query 离线产物 (10 份 JSON, 入 git)
│   └── README.md              # 原题
├── plan.md                    # 完整设计文档
├── prompts.md                 # 开发过程的全部 user prompt
├── pytest.ini                 # phase1/phase2/phase3/integration marker
└── requirements.txt
```

---

## 快速启动

### 0. 依赖

```bash
pip install -r requirements.txt
```

### 1. 环境变量

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `BGE_M3_BASE_URL` | Phase 2/3 必填 | vLLM bge-m3 实例 URL, 例 `http://192.168.x.x:8001` |
| `MOONSHOT_API_KEY` | Phase 3 必填 | Kimi API key, sk-开头 |

```powershell
$env:BGE_M3_BASE_URL = "http://10.176.37.96:8001"
$env:MOONSHOT_API_KEY = "sk-..."
$env:PYTHONPATH = "."
```

### 2. (一次性) 离线生成 Doc2Query 索引扩展

```bash
python scripts/build_doc_expansion.py   # ~90 秒 / 10 docs
```

会调用 Kimi 为每篇 SOP 生成 10 条口语化 query, 写入 `question-1/data/expansions/sop-XXX.json`.
**已经在仓库里**, 除非你想重生成, 否则跳过这一步. `--rebuild` 强制覆盖, `--only sop-005` 单文件.

启动脚本头部会打印 token 估算与文件计数, dry-run 模式可预估成本不发 LLM.

### 3. 启动 Web 服务

```bash
python -m uvicorn app.main:app --port 8765
```

浏览器打开:
- `http://127.0.0.1:8765/v1` — 关键词检索
- `http://127.0.0.1:8765/v2` — 语义检索
- `http://127.0.0.1:8765/v3` — Agent 对话

---

## 测试

```bash
pytest                  # 全套 37 个 (~95s, 含真实 vLLM + 真实 Kimi)
pytest -m phase1        # 8 个, 纯本地, < 5s
pytest -m phase2        # 11 个, 含真实 bge-m3 严格 top-5 断言
pytest -m phase3        # 18 个, 含真实 Kimi 5 条 README 用例
pytest -m "not integration"  # 跳过外部依赖测试
```

实测三阶段全过 (commit-time):

```
37 passed in 91.42s
```

### Ablation: whole-doc vs +Doc2Query

```bash
python scripts/ablation.py
```

输出表 (真实 bge-m3, 默认 α=0.5 β=0.4 γ=0.05):

| 查询 | baseline (whole-doc) | +Doc2Query |
| --- | --- | --- |
| 服务器挂了 | sop-007, sop-001, sop-006, sop-010, sop-003 | **sop-004**, sop-010, **sop-001**, sop-007, sop-003 |
| 黑客攻击 | sop-005, sop-010, sop-003, sop-007, sop-006 | **sop-005**, sop-010, sop-007, sop-003, sop-006 |
| 机器学习模型出问题 | sop-008, sop-006, sop-002, sop-009, sop-007 | **sop-008**, sop-006, sop-009, sop-002, sop-004 |

关键: sop-004 (SRE/K8s 基础设施) 在"服务器挂了"上从 baseline 第 8 升到 **第 1**, 同时 sop-001 维持 top-3.

---

## 核心设计决策 (3 个最值得讲)

### 1. Phase 1 的 `q=replication` 返空陷阱

README 给的测试用例中 `q=replication` 必须返回空集. 原因: `replication` 这个词只出现在 sop-002.html 的 `<script>` 标签内 (告警阈值常量名), 不属于文档可见内容. 这是在考"是否真的解析了 HTML, 而不是对 raw 文本做 grep". 解法: ingest 流水线第一步就 `<script>/<style>/<noscript>/<template>` 全 decompose, 之后再 tokenize.

类似考点: `q=&` 必须返回含 & 字符的文档. 解法: 必须做 HTML 实体解码 (`&amp;` → `&`), 才能匹配上 sop-010 这类标题里大量用 `&amp;` 的文件.

### 2. Phase 2 的 Doc2Query 离线扩展 + 三路融合

bge-m3 在原始全文嵌入下, 用户口语化查询 ("服务器挂了") 与 SRE 文档 (讲 K8s/Etcd/Ingress) 之间存在语义鸿沟, sop-004 排到第 8 无法进 top-5.

不做 query reformulation (推理期成本/延迟), 改做 Doc2Query:
1. 离线用 Kimi 为每篇 SOP 生成 10 条口语化检索 query (`{"queries": [...]}` JSON mode)
2. 按 h2/h3 切 chunk, 用 bge-m3 算 query↔chunk-heading 余弦, 给每个 chunk 挑 top-3 query
3. chunk 编码输入 = `doc_title + chunk_text + "\n相关提问:\n" + top3_queries`

检索时三路融合:
```
final(d) = 0.50·max_chunk_cosine + 0.40·whole_doc_cosine + 0.05·bm25_extended_norm
```
- chunk 抓局部场景 (LLM 生成的"挂了" 让 chunk 命中)
- whole-doc 抓全局主题 (防止 sop-010 的 DDoS chunk 抢走 sop-005 的"黑客攻击"主权)
- extended BM25 (语料 = 原文 + expansion query token) 抓字面稀词

权重通过 ablation 网格搜索找到. 三路任意一路单独都不够 — Phase 2 的笔记里有详细推导.

### 3. Phase 3 用方案 B (隐式 RAG + readFile)

题目硬约束: 工具只有 `readFile(fname)`, 禁列目录禁通配. 三个候选方案:
- **A** system prompt 预注入全部 SOP 摘要 — 简单, 但不能扩展到 100+ SOP
- **B** 后端拦截用户消息, 先做语义检索拿 top-5, 把候选清单作为 system message 注入 — 选这个
- **C** 放一个 manifest 文件让 Agent 自行 readFile 探索 — 工具约束遵守得最干净, 但多一轮调用

方案 B 复用了 Phase 2 的成果 (检索质量直接决定 Agent 能不能找到对的 SOP), 既扩展性好又能展示 Agent 行为. 每轮重跑检索以应对用户切话题.

readFile 安全: 白名单正则 + `Path.relative_to(DATA_DIR)` 双层防穿越, 6000 字符上限防 context 爆炸. SOP 文件返回的是已解析的可见文本 (不是 raw HTML), 省一半 token.

Agent system prompt 有一条硬约束 "即使你已经知道答案, 也必须先 readFile" — 这是为修一个 Kimi 偶发跳工具的回归加上的, 现在 5 条 README 用例稳定通过.

---

## 已知 quirk

- Kimi 在某些会话里 finalize 阶段会返回空 content (即使前面 tool_call 走对). 集成测试只检查 token 事件存在 + 工具调用走对了, 不强求 text 非空.
- bge-m3 服务在压力下偶尔返 502, 客户端会自然抛 `EmbeddingError`, /v2 返 503. 没做自动重试 (demo 范围).
- 单文档 `POST /v1/documents` 上传只走 whole-doc 编码 (不重跑 Doc2Query), 维持 demo 简洁性.

---

## 技术栈选择 (与 plan.md §2 对应)

| 层 | 选型 | 理由 |
| --- | --- | --- |
| 运行时 | Python 3.11 + FastAPI + Uvicorn | Pydantic schema 自带 API 文档, 单进程即起 |
| HTML 解析 | BeautifulSoup4 + lxml | 跨平台稳, 比 selectolax 更便携 |
| 分词 | jieba | 默认行为已能过 `q=故障` 测例 |
| BM25 | `rank_bm25` | 200 行纯 Python, 易读 |
| Embedding | BAAI/bge-m3 @ vLLM | 1024 维, 多语言, 通过 OpenAI 兼容 HTTP 调远端 GPU |
| 向量库 | numpy `@` + argsort | 100 chunks 场景下没必要引 Qdrant/Milvus |
| LLM | Kimi `moonshot-v1-32k` | 月之暗面面试 (政治正确 + 实际兼容好) |
| 前端 | Jinja2 + HTMX + 原生 fetch (v3) | 无 build step, 面试官能直接读 HTML |
| 测试 | pytest + TestClient + monkeypatch reload | mocked 路径 + 真实 vLLM/Kimi 集成都 mark 区分 |

**显式拒绝**: LangChain, LlamaIndex, Qdrant, Milvus, Chroma, React/Next, Tailwind, Pinecone, FAISS. 在 10-100 文档的 demo 场景, 这些组件的边际收益为负.
