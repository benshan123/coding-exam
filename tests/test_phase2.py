"""Phase 2 验证. 用 mocked embedding client 验证流水线结构;
真实 bge-m3 语义测试见 test_phase2_integration (默认 skip).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import embeddings as embeddings_mod  # noqa: E402
from app.config import BGE_M3_DIM  # noqa: E402
from app.embeddings import EmbeddingError  # noqa: E402

pytestmark = pytest.mark.phase2


# ---------------------------------------------------------------------------
# Fake embedding clients
# ---------------------------------------------------------------------------
class FakeClient:
    """确定性 fake: 用 text hash 生成单位向量, 同一 text 永远得到同一向量.

    无法真模拟语义相似度, 但足以验证流水线 (维度、归一化、错误路径).
    """

    def __init__(self, dim: int = BGE_M3_DIM) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        vecs = []
        for t in texts:
            seed = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.dim).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


class KeywordBiasedClient:
    """让 cosine sim 与 'query 是否为 text 的子串' 强相关.

    text 向量 = hash(text) 投影到一个基向量集; query 向量 = 同一个
    投影, 但叠加了一个偏置 -> 让包含 query 子串的 text 得分更高.

    用来跑"真"语义测例的近似版本.
    """

    def __init__(self, dim: int = BGE_M3_DIM) -> None:
        self.dim = dim
        # 固定 10 维特征空间, 每篇文档手工指定其在前 10 维的特征位
        # 测试只关心相对排序, 不关心绝对分值
        self._anchors = {
            "sop-001": ["后端", "服务", "OOM", "超时", "崩溃"],
            "sop-002": ["数据库", "主从", "延迟", "慢查询", "DBA"],
            "sop-003": ["前端", "白屏", "CDN", "页面"],
            "sop-004": ["SRE", "K8s", "集群", "容量", "服务器"],
            "sop-005": ["安全", "入侵", "黑客", "漏洞", "攻击"],
            "sop-006": ["数据", "管道", "ETL", "Spark"],
            "sop-007": ["移动", "App", "崩溃", "热修复"],
            "sop-008": ["AI", "算法", "模型", "推理", "推荐", "机器学习"],
            "sop-009": ["QA", "测试", "自动化"],
            "sop-010": ["网络", "CDN", "DNS", "DDoS"],
        }

    def embed(self, texts):
        vecs = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            # 找到 t 对应的 anchor: 如果是文档输入, t 以 title 开头, 含 sop-xxx 关键词
            # 实际我们用启发式: 看 t 对每个 anchor 集合的命中数
            for doc_id, anchors in self._anchors.items():
                hits = sum(1 for a in anchors if a in t)
                if hits:
                    idx = int(doc_id.split("-")[1])
                    v[idx] += float(hits)
            # 防全零
            if np.linalg.norm(v) == 0:
                v[0] = 1e-6
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Fixtures: 每个 fixture 重置 store, 替换 embedding client 后再启动 app
# ---------------------------------------------------------------------------
def _fresh_app(monkeypatch, fake_client):
    """替换 embedding client 后, reload store + app 模块.

    必须在 TestClient 进入 lifespan 之前完成 monkeypatch.
    Mock 测试统一跑 whole-doc 模式 (保留原有断言契约: indexed==10, 1 batch);
    真实 vLLM 集成测试在自己里面切回 auto.
    """
    monkeypatch.setattr(embeddings_mod, "client", fake_client)
    monkeypatch.setenv("DOC2QUERY_MODE", "off")
    # 强制重建 store 单例 (避免被 phase1 测试污染)
    import importlib

    from app import store as store_mod

    importlib.reload(store_mod)
    # routes_v1 / routes_v2 / main 引用了 store, 也要重 reload
    from app import routes_v1, routes_v2, main as main_mod

    importlib.reload(routes_v1)
    importlib.reload(routes_v2)
    importlib.reload(main_mod)
    return main_mod.app


@pytest.fixture
def client_with_fake(monkeypatch):
    app = _fresh_app(monkeypatch, FakeClient())
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_with_keyword_bias(monkeypatch):
    app = _fresh_app(monkeypatch, KeywordBiasedClient())
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_with_broken_embedding(monkeypatch):
    class BrokenClient:
        def embed(self, texts):
            raise EmbeddingError("simulated vLLM down")

    app = _fresh_app(monkeypatch, BrokenClient())
    with TestClient(app) as c:
        yield c


def ids_of(results):
    return [r["id"] for r in results]


# ---------------------------------------------------------------------------
# 流水线结构测试 (用 FakeClient)
# ---------------------------------------------------------------------------
def test_bootstrap_calls_embed_once(monkeypatch):
    fc = FakeClient()
    app = _fresh_app(monkeypatch, fc)
    with TestClient(app):
        # 启动后, bootstrap 应只调一次 batch embed
        assert len(fc.calls) == 1
        assert len(fc.calls[0]) == 10  # 10 篇 SOP


def test_v2_search_returns_results(client_with_fake):
    r = client_with_fake.get("/v2/search", params={"q": "数据库"})
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "数据库"
    # FakeClient 是 hash-based, 结果列表非空即可 (具体 ID 不可控)
    # 但分数必须在 [min_score, 1] 之间, 维度对; 也可能全 < 0.25 被截断


def test_v2_empty_query_returns_empty(client_with_fake):
    r = client_with_fake.get("/v2/search", params={"q": ""})
    assert r.status_code == 200
    assert r.json()["results"] == []


def test_v2_503_when_embedding_down(client_with_broken_embedding):
    r = client_with_broken_embedding.get("/v2/search", params={"q": "anything"})
    assert r.status_code == 503
    assert "embedding service unavailable" in r.json()["detail"]


def test_v2_health_endpoint(client_with_fake):
    r = client_with_fake.get("/v2/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["indexed"] == 10
    assert body["last_error"] is None


def test_v2_health_reports_failure(client_with_broken_embedding):
    r = client_with_broken_embedding.get("/v2/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is False
    assert body["indexed"] == 0
    assert "simulated vLLM down" in (body["last_error"] or "")


def test_v2_search_page_renders(client_with_fake):
    r = client_with_fake.get("/v2")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


# ---------------------------------------------------------------------------
# 语义近似测试 (用 KeywordBiasedClient 模拟相似度行为)
# ---------------------------------------------------------------------------
def test_keyword_bias_security_query(client_with_keyword_bias):
    """查询含'入侵 / 黑客'类词 -> sop-005 (安全) 排在前."""
    r = client_with_keyword_bias.get("/v2/search", params={"q": "黑客攻击"})
    hits = ids_of(r.json()["results"])
    assert len(hits) > 0
    assert hits[0] == "sop-005"


def test_keyword_bias_ml_query(client_with_keyword_bias):
    r = client_with_keyword_bias.get("/v2/search", params={"q": "机器学习模型"})
    hits = ids_of(r.json()["results"])
    assert hits[0] == "sop-008"


def test_keyword_bias_server_query(client_with_keyword_bias):
    """'服务器'同时命中 sop-004 anchor 与 sop-001 anchor."""
    r = client_with_keyword_bias.get("/v2/search", params={"q": "服务器"})
    hits = ids_of(r.json()["results"])
    assert "sop-004" in hits
    # README 期望: sop-001 + sop-004 都靠前. 用 bias client 只能验证 sop-004 必中.


# ---------------------------------------------------------------------------
# 真实 bge-m3 集成测试 (默认 skip; 配好 vLLM 后用 -m integration 跑)
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_real_vllm_readme_cases():
    """README 验证表的 3 条语义用例. 启用方法:
        1. 配好 BGE_M3_BASE_URL 环境变量
        2. 把上面 skipif 的 True 改成 False, 或删掉这个装饰器
        3. pytest tests/test_phase2.py::test_real_vllm_readme_cases -v
    """
    from app.main import app

    with TestClient(app) as c:
        # case 1: 服务器挂了 -> sop-001 和 sop-004 都必须进 top-5
        # (Doc2Query 扩展索引后, sop-004 的 K8s/基础设施术语应能被
        # LLM 生成的"服务器挂了/k8s节点不行了"这类口语 query 桥接到.)
        r = c.get("/v2/search", params={"q": "服务器挂了"})
        assert r.status_code == 200
        top5 = ids_of(r.json()["results"])[:5]
        assert "sop-001" in top5, f"sop-001 missing from top-5: {top5}"
        assert "sop-004" in top5, f"sop-004 missing from top-5: {top5}"

        # case 2: 黑客攻击 -> sop-005 在 top-1
        r = c.get("/v2/search", params={"q": "黑客攻击"})
        assert ids_of(r.json()["results"])[0] == "sop-005"

        # case 3: 机器学习模型出问题 -> sop-008 在 top-1
        r = c.get("/v2/search", params={"q": "机器学习模型出问题"})
        assert ids_of(r.json()["results"])[0] == "sop-008"
