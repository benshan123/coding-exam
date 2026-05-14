"""对比 whole-doc vs +Doc2Query 在 Phase 2 README 用例上的 top-5 排序.

用法:
    python scripts/ablation.py
    python scripts/ablation.py --queries "服务器挂了,黑客攻击"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from app import store as store_mod  # noqa: E402
from app.config import doc2query_available  # noqa: E402

console = Console()

DEFAULT_QUERIES = [
    "服务器挂了",
    "黑客攻击",
    "机器学习模型出问题",
]

EXPECTED = {
    "服务器挂了": ["sop-001", "sop-004"],
    "黑客攻击": ["sop-005"],
    "机器学习模型出问题": ["sop-008"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--queries", type=str, default="", help="逗号分隔, 默认走 README 三条")
    p.add_argument("--top-k", type=int, default=5)
    return p.parse_args()


def run_one_mode(use_doc2query: bool) -> store_mod._Store:
    """实例化一份新的 store, 显式选模式, bootstrap 后返回."""
    s = store_mod._Store()
    s.bootstrap_from_data_dir(use_doc2query=use_doc2query)
    return s


def fmt_row(query: str, baseline: list[tuple[str, float]], expanded: list[tuple[str, float]]) -> tuple[str, str, str, str]:
    base_str = "\n".join(f"{i+1}. {d}  {s:.3f}" for i, (d, s) in enumerate(baseline))
    exp_str = "\n".join(f"{i+1}. {d}  {s:.3f}" for i, (d, s) in enumerate(expanded))
    expected = EXPECTED.get(query, [])
    base_pass = all(e in {d for d, _ in baseline} for e in expected)
    exp_pass = all(e in {d for d, _ in expanded} for e in expected)
    verdict = "PASS" if exp_pass else "FAIL"
    if exp_pass and not base_pass:
        verdict = "PASS ↑"
    if base_pass and not exp_pass:
        verdict = "FAIL ↓"
    return query, base_str, exp_str, verdict


def search(s: store_mod._Store, q: str, top_k: int) -> list[tuple[str, float]]:
    hits = s.vector_search(q, top_k=top_k, min_score=0.0)
    return [(h.doc.id, h.score) for h in hits]


def main() -> int:
    args = parse_args()
    queries = (
        [q.strip() for q in args.queries.split(",") if q.strip()]
        if args.queries
        else DEFAULT_QUERIES
    )

    if not doc2query_available():
        console.print(
            "[yellow]warning: data/expansions/ is empty; "
            "+Doc2Query 列会和 baseline 一样.[/yellow]"
        )
        console.print(
            "  先运行: [bold]python scripts/build_doc_expansion.py[/bold]\n"
        )

    console.print("[cyan]bootstrap baseline (whole-doc)...[/cyan]")
    baseline_store = run_one_mode(use_doc2query=False)
    console.print(f"  mode={baseline_store.embedding_status()['mode']}, "
                  f"vectors={baseline_store.embedding_status()['vectors']}")

    console.print("[cyan]bootstrap +Doc2Query (chunk-level)...[/cyan]")
    expanded_store = run_one_mode(use_doc2query=True)
    console.print(f"  mode={expanded_store.embedding_status()['mode']}, "
                  f"vectors={expanded_store.embedding_status()['vectors']}")

    table = Table(title=f"Ablation: whole-doc vs +Doc2Query  (top-{args.top_k})")
    table.add_column("query", style="bold")
    table.add_column("baseline (whole-doc)", style="white")
    table.add_column("+Doc2Query", style="green")
    table.add_column("verdict")

    all_pass = True
    for q in queries:
        base = search(baseline_store, q, args.top_k)
        exp = search(expanded_store, q, args.top_k)
        q_, b_, e_, v_ = fmt_row(q, base, exp)
        if "FAIL" in v_:
            all_pass = False
        table.add_row(q_, b_, e_, v_)
    console.print(table)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
