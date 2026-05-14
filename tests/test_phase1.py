"""Phase 1 验证测试. 严格对齐 README 验证表的 5 条 case."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402

pytestmark = pytest.mark.phase1


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def ids_of(results):
    return [r["id"] for r in results]


def test_oom_returns_sop001(client):
    r = client.get("/v1/search", params={"q": "OOM"})
    assert r.status_code == 200
    data = r.json()
    hits = ids_of(data["results"])
    # README 仅要求"返回 sop-001"; sop-007 也合法命中 ("内存泄漏导致 OOM")
    assert "sop-001" in hits
    # 大小写折叠生效的反向证据: 用小写也能召回
    r2 = client.get("/v1/search", params={"q": "oom"})
    assert "sop-001" in ids_of(r2.json()["results"])


def test_guzhang_returns_multi(client):
    r = client.get("/v1/search", params={"q": "故障"})
    assert r.status_code == 200
    hits = ids_of(r.json()["results"])
    # README: "大部分 SOP 都包含'故障'" -> 命中数应至少 5
    assert len(hits) >= 5


def test_replication_returns_empty(client):
    """关键陷阱: replication 仅在 <script> 内出现, 必须返空."""
    r = client.get("/v1/search", params={"q": "replication"})
    assert r.status_code == 200
    assert r.json()["results"] == []


def test_cdn_returns_sop003_sop010(client):
    r = client.get("/v1/search", params={"q": "CDN"})
    hits = ids_of(r.json()["results"])
    assert "sop-003" in hits
    assert "sop-010" in hits


def test_ampersand_returns_docs_with_amp(client):
    """HTML 实体解码后, sop-003/008/010 标题或正文含 &."""
    r = client.get("/v1/search", params={"q": "&"})
    hits = ids_of(r.json()["results"])
    # sop-010 含最多 &, 必然命中; sop-003 标题也有 &
    assert "sop-010" in hits
    assert "sop-003" in hits


def test_upload_then_search(client):
    """POST /v1/documents 走同一条 ingest 流水线."""
    html = "<html><head><title>Custom Doc</title></head><body><p>magicword测试</p></body></html>"
    r = client.post("/v1/documents", json={"id": "custom-001", "html": html})
    assert r.status_code == 201
    assert r.json()["title"] == "Custom Doc"

    r2 = client.get("/v1/search", params={"q": "magicword"})
    assert "custom-001" in ids_of(r2.json()["results"])


def test_search_page_renders(client):
    r = client.get("/v1")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_empty_query_returns_empty(client):
    r = client.get("/v1/search", params={"q": ""})
    assert r.status_code == 200
    assert r.json()["results"] == []
