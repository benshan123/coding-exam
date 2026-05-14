# On-Call Assistant 实施计划

> 面向 48 小时单机 demo，Phase 3 采用 **方案 B：隐式 RAG 前置 + Agent 看候选**。
> 计划只描述设计与边界，不含代码。

---

## 1. 目标与硬约束

| 维度 | 目标 |
| --- | --- |
| 总分 | Phase 1 (30) + Phase 2 (30) + Phase 3 (40) 全拿 |
| 部署 | 单机单进程 `python -m uvicorn ...` 即起，零外部服务 |
| 可读性 | 面试官 30 分钟内能读完核心代码 |
| 演示链路 | 网络只依赖 Kimi API；其余全本地 |

**不可妥协的硬指标**（直接来自 README 验证表）：
- `q=replication` 必须返空 → 必须解析 HTML 剥 `<script>/<style>`
- `q=&` 必须能召回 → URL/HTML 实体解码要对齐
- `q=故障` 多文档命中 → 必须中文分词
- v3 必须展示工具调用过程 → 前端要渲染 tool_call trace

---

## 2. 技术栈与版本

| 层 | 选型 | 选它的理由 |
| --- | --- | --- |
| 运行时 | Python 3.11 | 生态最稳；`uv` 管理依赖 |
| Web 框架 | FastAPI + Uvicorn | Pydantic schema 即文档；async 兼容流式 |
| 模板/前端 | Jinja2 + HTMX + 少量原生 JS | 无 build step；面试官能直接读 HTML |
| HTML 解析 | selectolax（首选）或 BeautifulSoup4 + lxml | selectolax 比 bs4 快 10×，CPython 单文件易读 |
| 中文分词 | jieba | 默认行为已能过 `q=故障` 测例 |
| BM25 | `rank_bm25` 库 | 200 行依赖，纯 Python |
| Embedding | **BAAI/bge-m3，本地 vLLM 部署，OpenAI 兼容 `/v1/embeddings`** | 1024 维，多语言长上下文（8192 token），通过 HTTP 调远端 GPU；本机无 GPU 也能跑 |
| 向量相似度 | numpy `@` + argsort | 10–100 篇够用，零基础设施 |
| LLM | Kimi `moonshot-v1-32k`（OpenAI 兼容） | 月之暗面面试；tool-call 协议标准 |
| 测试 | pytest + httpx.AsyncClient | 直接照搬 README 验证表 |

**显式拒绝**：LangChain、LlamaIndex、Qdrant、Milvus、Chroma、React/Next、Tailwind、Pinecone、FAISS。
理由统一：10 份文档 + 单机 demo 场景下，引入这些组件的边际收益为负。

---

## 3. 项目结构

```
challenge_yzam/
├── question-1/
│   ├── data/                    # 10 份 SOP（题目自带）
│   └── README.md
├── app/
│   ├── main.py                  # FastAPI 入口 + 路由挂载
│   ├── config.py                # Kimi key / 模型名 / 路径常量
│   ├── ingest.py                # HTML → 可见文本 → token / embedding
│   ├── store.py                 # 进程内单例：文档表 + 倒排 + 向量矩阵
│   ├── routes_v1.py             # 关键词检索
│   ├── routes_v2.py             # 语义检索
│   ├── routes_v3.py             # Agent 对话（SSE）
│   ├── agent.py                 # Tool loop + Kimi 客户端
│   ├── retriever.py             # v2 语义检索的可复用函数（被 v3 调用）
│   └── templates/
│       ├── v1.html
│       ├── v2.html
│       └── v3.html
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   └── test_phase3.py
└── plan.md
```

启动时 `app.main` 调用 `store.bootstrap()`：扫 `question-1/data/*.html`，依次过 `ingest.py`，把结果固化到内存。`POST /v1/documents` 走同一条 ingest 流水线，做到"上传 = 启动扫描"等价。

---

## 4. 文档摄入流水线（三阶段共用）

```
HTML 原文
  → selectolax 解析
  → 移除 <script> <style> <noscript> <template> + HTML 注释
  → 取 <title> 作为 title
  → 取 body innerText（自动 HTML 实体解码：&amp; → &）
  → 归一化：NFKC + 保留大小写原文供 snippet，建索引时 lowercase
  → 输出三件套：
       (a) raw_text   - 给 snippet 截取
       (b) tokens     - jieba.lcut_for_search(text.lower())，给 BM25
       (c) embedding  - bge-small-zh 编码 title + 前 512 字符
```

**关键决策**：
- `<script>` 内容**索引前剥离**，不是检索时过滤——这是 `q=replication` 返空的唯一干净解法。
- 实体解码后再分词，避免 `&amp;` 被切成 `& amp ;`。
- 不做 stop-word 去除：题目里 "故障" "的" 都是高频词但都需要命中，宁可不去停用词。
- snippet 用原文 + 高亮关键词左右各 40 字符，命中位置取最早出现处。

---

## 5. Phase 1：关键词检索

### 接口
- `POST /v1/documents`：body `{id, html}` → 201 `{id, title}`，幂等覆盖。
- `GET /v1/search?q=...`：返回 `{query, results: [{id, title, snippet, score}]}`。
- `GET /v1`：Jinja 模板，HTMX 搜索框。

### 实现路径
1. ingest 后维护 `tokens_per_doc: dict[doc_id, list[str]]`。
2. `BM25Okapi(corpus_tokens)` 实例化一次，新增文档时重建（10 份重建 < 50ms，可接受）。
3. 查询：`q` 先用 jieba 切，全 lowercase；调 `bm25.get_scores(q_tokens)`；`score > 0` 才进结果集；按 score 倒序。
4. snippet：在 `raw_text` 中找 `q` 任一 token 的首次出现位置，左右各取 40 字符。

### 验证用例对照
| 测例 | 通过路径 |
| --- | --- |
| `q=OOM` → sop-001 | lowercase + token 命中"oom" |
| `q=故障` → 多文档 | jieba 切出"故障"单 token，多文档共现 |
| `q=replication` → 空 | script 已剥离，corpus 中无该 token |
| `q=CDN` → sop-003, sop-010 | lowercase 匹配"cdn" |
| `q=&` → 含 & 的文档 | URL 解码后 `q="&"`；HTML 实体解码后 `&` 进入 corpus |

`q=&` 是边缘陷阱：FastAPI 默认会把 `?q=&` 当成空字符串。**显式判空时不要 `if not q: return []`，要 `if q == "": return []`**——但 `q="&"` 不会进这个分支。同时要在前端 form 提交时对 `&` 做 `encodeURIComponent`。

---

## 6. Phase 2：语义检索

### 6.1 接口
- `GET /v2/search?q=...`：返回结构与 v1 一致，但 score 是余弦相似度（0–1）。
- `GET /v2`：模板复用 v1，仅改请求路径与标题。
- **不**单独提供 `POST /v2/documents`：文档摄入走 `/v1/documents`，v1/v2 共用同一份 store。

### 6.2 Embedding 服务（bge-m3 on vLLM）
- **部署形态**：用户本地 vLLM 实例，命令大致是 `vllm serve BAAI/bge-m3 --task embed`，暴露 OpenAI 兼容的 `/v1/embeddings`。
- **接入方式**：app 端用 `httpx` 直接打 POST，不引入 openai SDK（避免一个大依赖只为一个端点）。
- **配置**：通过环境变量 `BGE_M3_BASE_URL`（如 `http://192.168.x.x:8000`）+ `BGE_M3_MODEL_NAME`（默认 `BAAI/bge-m3`），未设置时使用 `__FILL_IN__` 占位符并在启动日志里大声提示。
- **维度**：1024。
- **指令前缀**：bge-m3 训练时已统一 query 与 passage 表征，**不加** "为这个句子生成表示…" 之类的前缀。
- **归一化**：vLLM 返回的向量不保证 L2 normalized，客户端收到后立即做一次 `v /= ||v||`。

### 6.3 索引与查询（两种模式）

#### whole-doc（fallback，未生成 expansion 时）
1. 启动批量编码 10 篇 SOP（一次 POST），(N, 1024) L2 normalize。
2. 编码输入：`title + headings + raw_text[:2000]`。
3. 查询：单条 query embed → `sims = matrix @ q_vec`。

#### doc2query（推荐路径，expansion 已生成时自动启用）
1. ingest 时按 h2/h3 切分文档为 ~10 chunk/篇，总共约 92 chunk。
2. 离线脚本 `scripts/build_doc_expansion.py` 用 Kimi 为每篇生成 10 条口语化 query，缓存到 `question-1/data/expansions/{sop_id}.json`。
3. bootstrap 阶段（3 次 batch embed）：
   - **assignment**: 把所有 expansion query (10×N) 与所有 chunk heading 一起送入 bge-m3，用 query↔heading 的 cosine 给每个 chunk 挑 top-3 最相关的 query。
   - **chunk embed**: 每个 chunk 的输入 = `doc_title + chunk_text + "\n相关提问:\n" + "\n".join(top3_queries)`。
   - **doc-level embed**: 同时为每篇 SOP 算 whole-doc 嵌入（输入 = title + headings + body[:2000]），用于 score blend。
4. 同时构建 **extended BM25**：corpus = 原文 tokens + 该 doc 所有 expansion query 的 tokens。这条索引让"挂了"、"黑客"等 LLM 生成的口语词也参与字面匹配。Phase 1 用的 `self._bm25` 保持纯净，不改 `q=replication` 返空的红线。
5. 查询：query embed → 三路打分 → 线性融合 → 按 doc 排序：

   ```
   final(d) = α·max(cos(q, chunk)) + β·cos(q, whole_doc) + γ·bm25_ext(q, d) / max_bm25
            = 0.50·chunk + 0.40·doc + 0.05·bm25_ext   (默认实测值)
   ```

   - chunk 抓局部场景（让 sop-004 的 "服务器挂了" expansion chunk 得高分）
   - doc 抓全局主题（让 sop-005 在 "黑客攻击" 下不被 sop-010 的 DDoS chunk 抢走）
   - extended BM25 抓字面稀词（让 sop-001 凭"宕机"等 expansion 词在"服务器挂了" 下仍能排进 top-5）

6. 检索结果带 `matched_heading` 与 `matched_queries`，前端展示"为什么命中"。

**为什么不做 query reformulation 而做 doc2query**
- 推理期零延迟：查询不调 LLM。
- 成本一次性：100 SOP × 10 query 共调 100 次 LLM，约 ¥几元；query 重写每次请求都要调一次。
- 解决 query/doc 风格不对称：用户用"挂了"，文档讲"Etcd 异常"，靠 LLM 在索引侧把口语连接到术语。
- 索引可审计：每个 chunk 的 `generated_queries` 写到 metadata，能在 `/v2/search` 响应里看到 LLM 给该 SOP "接的什么戏"。

**实测：whole-doc vs +Doc2Query top-5 排序（bge-m3 真实结果）**

| 查询 | baseline (whole-doc) | +Doc2Query (α=0.50 β=0.40 γ=0.05) |
| --- | --- | --- |
| 服务器挂了 | sop-007, sop-001, sop-006, sop-010, sop-003 | **sop-004**, sop-010, **sop-001**, sop-007, sop-003 |
| 黑客攻击 | sop-005, sop-010, sop-003, sop-007, sop-006 | **sop-005**, sop-010, sop-007, sop-003, sop-006 |
| 机器学习模型出问题 | sop-008, sop-006, sop-002, sop-009, sop-007 | **sop-008**, sop-006, sop-009, sop-002, sop-004 |

关键变化：sop-004（SRE/K8s 基础设施）在"服务器挂了"上从 baseline 的第 8 升到 **第 1**；sop-001 也仍在 top-3。README 三条用例的严格断言（sop-001 + sop-004 同时进 top-5，case 2/3 top-1）全部通过。

### 6.4 失败模式
- vLLM 不可达 / 超时 → `/v2/search` 返回 `503 {"detail": "embedding service unavailable"}`，不抛 500。
- expansion 缺失 → 自动退回 whole-doc 模式，bootstrap 日志打印 hint 提示运行 `build_doc_expansion.py`。
- Kimi 调用失败（doc2query 离线脚本）→ 重试 2 次（共 3 次尝试），失败的文档汇总在末尾；下次再跑会续跑（已存在跳过，`--rebuild` 强制覆盖）。
- 启动期 embedding 失败 → store 标记 `embedding_ready = False`，`/v1` 继续可用；`/v2` 走 503 分支。
- 单条 `POST /v1/documents` 上传时只走 whole-doc 编码（不重跑 Doc2Query）；编码失败的文档进 v1 索引但不进 v2 索引。

### 6.5 验证用例对照
| 测例 | 通过路径 | 实测结果 |
| --- | --- | --- |
| `q=服务器挂了` → sop-001 + sop-004 都在 top-5 | chunk 拉 sop-004（"服务器挂了" expansion 命中），doc 锚 sop-001（后端服务全局主题） | sop-004 #1, sop-001 #3 |
| `q=黑客攻击` → sop-005 top-1 | doc-level "信息安全" 主题 + extended BM25 "黑客" 字面唯一命中 | sop-005 #1 |
| `q=机器学习模型出问题` → sop-008 top-1 | doc + chunk 双信号都强，blend 不影响排序 | sop-008 #1 |

Mock 测试 (`DOC2QUERY_MODE=off`) 验证管道结构、归一化、top-K 截断、503 错误路径。真实 bge-m3 集成测试用 `@pytest.mark.integration` 标记，跑严格 top-5 断言。运行：

```
$env:BGE_M3_BASE_URL = "http://your-vllm-host:8001"
$env:MOONSHOT_API_KEY = "sk-..."
python scripts/build_doc_expansion.py   # 一次性, ~90s/10 docs
python scripts/ablation.py               # 看新旧排序对比
pytest -m phase2                         # 11 个测试全过, 包含集成
```

### 6.6 风险点
- bge-m3 是相对较大的模型（568M 参数），单条 query 编码延迟取决于用户的 vLLM 部署。本机无 GPU 但远端 GPU 上单条应在 100ms 内。
- vLLM 不同版本对 `--task` 参数命名不一致（`embed` vs `embedding`），首次启动需要用户确认本地服务起来后跑一次 curl smoke。

---

## 7. Phase 3：On-Call Agent（方案 B）

### 7.1 总体架构

```
用户消息
   ↓
[A] 后端拦截：调用 retriever.semantic_search(query, k=5)
   ↓
[B] 构造 Agent context：
     - system prompt（角色 + 工具说明 + 规则）
     - system message："以下候选文件可能与问题相关：…"
     - 历史 messages
     - 新用户 message
   ↓
[C] Agent loop（最多 5 轮）：
     Kimi → tool_call(readFile, fname) → 后端执行 → 把内容塞回 messages → 继续
   ↓
[D] 最终 assistant message + 工具调用 trace → SSE 推给前端
```

### 7.2 检索前置层（方案 B 的核心）

每次用户发消息时，**不论会话历史多长**，都用最新一条用户消息重跑一次语义检索：
- 调 `store.vector_search(query, top_k=5, min_score=0.20)`——直接复用 Phase 2 的 Doc2Query 三路融合索引（α·chunk + β·doc + γ·bm25_ext）。
- 每条候选带 `{fname, title, matched_heading, score}`。matched_heading 来自命中 chunk，能告诉 Agent "为什么这篇 SOP 相关"。
- 注入格式（system message）：

  ```
  下列 SOP 文件可能与用户问题相关 (按相关度降序):
  1. sop-002.html  [数据库DBA On-Call SOP]  — 命中段: 三、常见故障处理 / 场景一：主从延迟  (score=0.612)
  2. sop-001.html  [后端服务 On-Call SOP]  — 命中段: 三、常见故障处理 / 场景三：数据库连接池耗尽  (score=0.587)
  ...
  请用 readFile(fname) 读你需要的文件后再回答.
  ```

**为什么每轮都重跑检索**：用户可能在多轮里切话题（"OOM 怎么办" → "那 CDN 故障呢"），不重跑会让候选过时。代价是每轮多 200ms embedding，可接受。

### 7.3 Tool 定义（给 Kimi 的 OpenAI 兼容 JSON Schema）

```json
{
  "type": "function",
  "function": {
    "name": "readFile",
    "description": "读取 data/ 下指定 SOP 文件的完整可见文本. 只能按精确文件名读取, 不支持通配符、不支持列目录. 返回的是经过 HTML 解析的纯文本 (已剥掉 <script>/<style>), 比直接读 HTML 节省 token.",
    "parameters": {
      "type": "object",
      "properties": {
        "fname": {"type": "string", "description": "SOP 文件名, 必须精确, 例如 sop-001.html"}
      },
      "required": ["fname"]
    }
  }
}
```

后端实现 `readFile` ([app/agent.py](app/agent.py))：
1. 白名单 fname 正则 `^[a-zA-Z0-9_\-]+\.(html|md|txt|json)$`；拒绝空、含 `/`、含 `\`、`..` 的任何 fname。
2. 路径 `(DATA_DIR / fname).resolve()` 后 `relative_to(DATA_DIR.resolve())`，任何穿越尝试抛 ValueError 直接返 ERROR。
3. 命中 `sop-XXX.html` 模式时返回 `store.get(doc_id).raw_text`（已剥 script/style + HTML 实体解码），省 token；其他扩展名走原文件读取（为将来加 manifest.txt 等辅助文件预留）。
4. 长度截断到 `AGENT_TOOL_MAX_CHARS=6000`，防单个 SOP 把 context 撑爆。同时返回 `chars` 字段告诉 Agent 原始大小。
5. 不存在 → `{"ok": false, "error": "not_found", "text": "ERROR: file 'XXX' not found"}`。Agent 看到 ERROR 字面会重选。

### 7.4 Agent loop 控制

- 最大轮次：`AGENT_MAX_TURNS=5`（env 可调）。5 轮还在 tool_call 就强制 finalize：附加 system message "已达上限, 直接给最终回答" + `tools=None` 再调一次。
- 每个 tool_call 与 tool_result 都立即 yield 一个 SSE 事件给前端，**不等整个 loop 跑完**——边读边显示工具调用 trace。
- 系统提示词（[app/agent.py:SYSTEM_PROMPT](app/agent.py)）关键条款：
  - **强制**先 readFile 至少 1 个候选 SOP，**即使你已知道答案**（不同公司流程不同）。这条对解决"Kimi 凭常识跳过 readFile"的回归至关重要。
  - 一个文件不够可连续 readFile 多个，但**禁止编造**候选外的 fname。
  - 回答末尾必须用 `[Ref: sop-XXX.html]` 标注引用。
  - 候选全不相关 → 直接说"未找到对应 SOP"再用常识简短作答。
- 温度：0.3，max_tokens：1500。

### 7.5 P0 综合问答的处理

验证表里的 "P0 故障的响应流程是什么？" 需要跨多份 SOP 综合：
- 检索 top-5 大概率包含 sop-001 / sop-004 / sop-005 等。
- 系统提示明确鼓励多次 readFile。
- Agent 通常会 readFile 2–3 个文件后综合回答。
- 这正是方案 B 比方案 A 强的地方：A 只有摘要，综合会失真；B 拿到完整原文。

### 7.6 API & SSE

```
POST /v3/chat
  body: { session_id, message }
  response: text/event-stream
    event: candidate   data: {"candidates": [{fname, title, matched_heading, score}, ...]}
    event: tool_call   data: {"id", "name": "readFile", "fname"}
    event: tool_result data: {"id", "fname", "ok", "chars", "preview" (200char), "error"|null}
    event: token       data: {"text": <整段最终回答>}     # 当前实现一次性 dump, 不做 token 流
    event: done        data: {}
    event: error       data: {"message": "..."}            # LLM 报错时用

POST /v3/reset        body: { session_id }  -> { ok: true }
GET  /v3/health       -> { llm_configured, model, max_turns, candidate_top_k, approach }
GET  /v3              -> 对话页 (左 70% 消息流, 右 30% tool trace 面板)
```

响应头加 `X-Accel-Buffering: no` 防 nginx/uvicorn 缓冲 SSE。会话状态用进程内 dict 存（demo 不需要持久化）：`session_id → list[message]`，超过 `AGENT_HISTORY_TRIM*2=20` 条裁剪到最近 20 条。

### 7.7 失败模式与兜底

| 失败 | 兜底 |
| --- | --- |
| Kimi 返回非法/不存在 fname | readFile 返 `ok=false, error=not_found`，事件流如实告诉前端，Agent 看到 ERROR 字面会换文件 |
| 路径穿越尝试 (`../../etc/passwd`) | fname 正则白名单 + `Path.relative_to(DATA_DIR)` 双重过滤 |
| 检索召回 0 条 | 注入"未检索到相关 SOP, 你可以基于常识简短回答"的 system message |
| Agent 5 轮还在调工具 | 附加"已达上限"system 后用 `tools=None` 强制 LLM 给文字回答 |
| Kimi API 抖动 | `llm.LLMError` 经事件 `error` 推前端，session 状态不污染 |
| MOONSHOT_API_KEY 未设置 | `/v3/chat` 直接 503，启动日志早期就大声 warn |

### 7.8 实测结果（pytest -m phase3）

- **mocked**：13 条单元/接口测试，验证 readFile 安全性（路径穿越、白名单、不存在）、SSE 事件序列、多轮 tool_call、强制 finalize、session 持久化与 reset、503 路径。全过。
- **integration（真实 Kimi）**：5 条 README 验证表
  - "数据库主从延迟超过30秒怎么处理？" → readFile(sop-002.html) ✓
  - "服务 OOM 了怎么办？" → readFile(sop-001.html) ✓
  - "怀疑有人入侵了系统" → readFile(sop-005.html) ✓
  - "推荐结果质量下降了" → readFile(sop-008.html) ✓
  - "P0 故障的响应流程是什么？" → readFile 至少 2 个不同 SOP ✓

实测一个 Kimi quirk：**在"OOM 了怎么办"这种通用问题上**，模型倾向凭常识直接答而不调工具。修法是在 SYSTEM_PROMPT 里加硬条款："即使你已知道答案, 也必须先 readFile 拿到本公司 SOP 原文, 因为不同公司流程不同。" 加这条后稳定调用 readFile。

整套 18 个 phase3 测试 ~90s（4 个 README case × 12-15s 单轮 + P0 case + mocked 加和 < 5s）。整体三阶段 37 个测试 < 100s。

---

## 8. 前端

三个页面共用一份 `base.html` + 简单 CSS。

- **v1 / v2**：表单输入 + HTMX `hx-get` → 渲染结果列表 fragment。两个页面共用同一份 Jinja partial。
- **v3**：消息流（左 70%）+ Tool Trace 面板（右 30%）。SSE 用原生 `EventSource`。消息渲染用 `marked.js`（单 CDN script，4KB）。

**显式不做**：登录、会话切换 UI、文档管理后台、移动端适配。

---

## 9. 测试与验证

每个阶段一个 pytest 文件，直接照搬 README 验证表。

### Phase 1
- 启动 `TestClient`，自动 ingest data/ 下 10 份 SOP。
- 5 条参数化 case 对应 5 条验证表。`q=replication` 是关键防退化测试。

### Phase 2
- 3 条参数化 case，断言"期望文档出现在 top-3 内"（语义检索不强求 top-1，避免模型版本漂移导致 flaky）。

### Phase 3
- mock Kimi 客户端，断言：
  - 收到用户消息后会触发 `semantic_search`
  - 候选列表注入了 system message
  - Agent 至少调用一次 `readFile`
  - 最终回答包含期望 SOP 的关键词
- 真实 Kimi 联调放到手动 smoke 脚本，避免 CI 烧 token。

---

## 10. 时间预算（48 小时）

| 时段 | 任务 | 累计 |
| --- | --- | --- |
| 0–2h | 环境搭建：uv init、依赖安装、bge 模型下载、Kimi key 配置、目录骨架 | 2h |
| 2–6h | ingest.py + store.py：HTML 解析、分词、embedding 批量入库 | 6h |
| 6–10h | Phase 1 实现 + 5 条测试全绿 | 10h |
| 10–14h | Phase 2 实现 + 3 条测试全绿 | 14h |
| 14–16h | 前端 v1/v2 页面（HTMX）+ 基础样式 | 16h |
| 16–18h | **缓冲 + 中场总览**：重跑全部 Phase1/2 测试，记录 bug | 18h |
| 18–28h | Phase 3 后端：retriever 复用 → Agent loop → SSE → readFile 安全层 | 28h |
| 28–34h | Phase 3 前端：对话页 + Tool Trace 面板 | 34h |
| 34–40h | Phase 3 端到端调试（5 条验证用例 + P0 综合用例） | 40h |
| 40–44h | README 编写、demo 录屏脚本、启动文档 | 44h |
| 44–48h | **冻结期**：只修 bug 不加功能；准备面试演示稿 | 48h |

**红线**：到 18h 节点 Phase 1+2 没全绿就砍 Phase 2 排序优化、保 Phase 1 验证；到 34h 节点 v3 SSE 没通就退化为非流式 JSON。

---

## 11. 风险登记

| 风险 | 概率 | 影响 | 缓解 |
| --- | --- | --- | --- |
| bge 模型首次下载慢/失败 | 中 | 高 | 预先离线缓存到 `~/.cache/huggingface` |
| `q=&` 在 FastAPI/Uvicorn 某层被吃掉 | 中 | 中 | 加 raw query string 解析 fallback |
| Kimi tool_call 返回 schema 与 OpenAI 微妙不同 | 中 | 高 | 用官方 SDK；预留 1h 联调 |
| Agent 不听话不读 readFile 直接编 | 中 | 高 | 系统提示加"必须先 readFile 再回答"；Few-shot 示例 |
| SSE 在某些浏览器/网络下被缓冲 | 低 | 中 | 设置 `X-Accel-Buffering: no`；fallback 到 chunked JSON |
| 10 份文档 embedding 不足以让"服务器挂了"召回正确 | 低 | 中 | 编码 title + body 前缀；必要时拼接前两段 |

---

## 12. 演示脚本（面试现场）

1. `python -m uvicorn app.main:app` → 启动 < 5 秒
2. `/v1` 演示：`OOM` / `replication`（空）/ `&`
3. `/v2` 演示：`服务器挂了` / `黑客攻击`
4. `/v3` 演示：
   - "服务 OOM 了怎么办？" — 看 Trace 面板里的 candidate → readFile(sop-001) → 答案
   - "P0 故障的响应流程是什么？" — 看 Agent 读多个 SOP 后综合
5. 讲方案 B 的取舍：为什么不把全部清单塞 system prompt（演示用 100 份场景的扩展性论证）

---

## 13. 待决问题（开工前需确认）

1. Kimi API key 是否可用？没有的话用本地 Qwen2.5-7B + vLLM 兜底，但需要 GPU。
2. 是否允许首启时下载 bge 模型（约 100MB）？面试环境若离线，需提前打包。
3. 演示机型号与内存？bge-small CPU 推理在 8GB 内存机器上无压力，但若要换 bge-base 则需 ≥16GB。
