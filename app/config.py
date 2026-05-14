"""配置常量. 单一来源, 不分环境."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "question-1" / "data"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

# ---------------------------------------------------------------------------
# Phase 2: bge-m3 on vLLM
# ---------------------------------------------------------------------------
# vLLM 启动参考:
#   vllm serve BAAI/bge-m3 --task embed --port 8000
# 启动后用以下命令冒烟验证:
#   curl -s http://<host>:<port>/v1/embeddings -H 'Content-Type: application/json' \
#        -d '{"model":"BAAI/bge-m3","input":["hello"]}' | head -c 200
#
# 优先读环境变量 BGE_M3_BASE_URL; 否则使用下面这个占位符,
# 启动时会在日志里大声提示 "embedding service NOT configured".
#
# 默认指向已部署好的远端 bge-m3; 仍可通过环境变量覆盖.
BGE_M3_BASE_URL_PLACEHOLDER = "http://10.176.37.96:8001"
BGE_M3_BASE_URL = os.getenv("BGE_M3_BASE_URL", BGE_M3_BASE_URL_PLACEHOLDER)
BGE_M3_MODEL_NAME = os.getenv("BGE_M3_MODEL_NAME", "BAAI/bge-m3")
BGE_M3_TIMEOUT_SEC = float(os.getenv("BGE_M3_TIMEOUT_SEC", "30"))
BGE_M3_DIM = 1024


def embedding_configured() -> bool:
    """启动时检测是否被实际配置过, 用于打印 warning."""
    return bool(BGE_M3_BASE_URL.strip())


# ---------------------------------------------------------------------------
# Doc2Query: 用 LLM 离线生成 query 扩展, 解决 query/doc 语言风格不对称
# ---------------------------------------------------------------------------
# 我们用 Kimi (moonshot) 的 OpenAI 兼容接口. 也可换 OpenAI 直连.
MOONSHOT_BASE_URL = os.getenv("MOONSHOT_BASE_URL", "https://api.moonshot.cn/v1")
MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY", "")  # <<< 用户必须设置
MOONSHOT_MODEL = os.getenv("MOONSHOT_MODEL", "kimi-k2.5")
MOONSHOT_TIMEOUT_SEC = float(os.getenv("MOONSHOT_TIMEOUT_SEC", "60"))

# 离线生成的 query 扩展存这里; 文件名 = {sop_id}.json
EXPANSIONS_DIR = DATA_DIR / "expansions"
DOC2QUERY_PER_DOC = 10        # 每篇 SOP 生成多少条 query
DOC2QUERY_PER_CHUNK = 3       # 每个 chunk 分配多少条 (从 10 条里挑最相关的)

# 检索时三路信号的融合权重 (建议加起来 ~= 1, 但不强制):
#   alpha = chunk-level cosine (max-pool over chunks of a doc)
#   beta  = doc-level cosine   (whole-doc embedding, 抓全局主题)
#   gamma = BM25 normalized    (字面匹配, 对 idf 高的稀词强歧视力)
# 默认值在 README 三 case + sop-004 必须 top-5 的约束下找到的最小满足点.
DOC2QUERY_BLEND_ALPHA = float(os.getenv("DOC2QUERY_BLEND_ALPHA", "0.50"))
DOC2QUERY_BLEND_BETA = float(os.getenv("DOC2QUERY_BLEND_BETA", "0.40"))
DOC2QUERY_BLEND_GAMMA = float(os.getenv("DOC2QUERY_BLEND_GAMMA", "0.05"))


def doc2query_available() -> bool:
    """是否启用 doc2query 索引.

    env DOC2QUERY_MODE 三态 (每次调用都重读, 便于测试 monkeypatch):
        off  -> 强制 whole-doc
        on   -> 强制 doc2query (缺 expansion 时 store 自动 fallback)
        auto -> 检测 expansions/ 目录, 有就 on (默认)
    """
    mode = os.getenv("DOC2QUERY_MODE", "auto").lower()
    if mode == "off":
        return False
    if mode == "on":
        return True
    return EXPANSIONS_DIR.exists() and any(EXPANSIONS_DIR.glob("*.json"))


def llm_configured() -> bool:
    return bool(MOONSHOT_API_KEY.strip())


# ---------------------------------------------------------------------------
# Phase 3: Agent
# ---------------------------------------------------------------------------
AGENT_MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "5"))
AGENT_CANDIDATE_TOP_K = int(os.getenv("AGENT_CANDIDATE_TOP_K", "5"))
AGENT_HISTORY_TRIM = int(os.getenv("AGENT_HISTORY_TRIM", "10"))  # 保留最近 N 轮 user+assistant
AGENT_TOOL_MAX_CHARS = int(os.getenv("AGENT_TOOL_MAX_CHARS", "6000"))  # readFile 返回的硬上限, 防 context 爆炸
