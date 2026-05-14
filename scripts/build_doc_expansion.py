"""为每篇 SOP 离线生成口语化 query 扩展, 缓存到 question-1/data/expansions/.

用法:
    python scripts/build_doc_expansion.py            # 跳过已有的
    python scripts/build_doc_expansion.py --rebuild  # 全部重生成
    python scripts/build_doc_expansion.py --dry-run  # 只估算 token, 不调 LLM
    python scripts/build_doc_expansion.py --only sop-004,sop-007

环境:
    MOONSHOT_API_KEY=<your_key>   (必填)
    MOONSHOT_MODEL=moonshot-v1-32k (默认)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

# 允许从仓库根运行
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.progress import (  # noqa: E402
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table  # noqa: E402

from app.config import (  # noqa: E402
    DATA_DIR,
    DOC2QUERY_PER_DOC,
    EXPANSIONS_DIR,
    MOONSHOT_MODEL,
    llm_configured,
)
from app.ingest import ingest  # noqa: E402
from app.llm import LLMError, estimate_tokens, generate_doc_queries  # noqa: E402

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Doc2Query offline index builder")
    p.add_argument("--rebuild", action="store_true", help="重生成已存在的 expansion")
    p.add_argument("--dry-run", action="store_true", help="只估算 token, 不调 LLM")
    p.add_argument(
        "--only",
        type=str,
        default="",
        help="只处理指定 doc_id (逗号分隔, 例: sop-004,sop-007)",
    )
    p.add_argument(
        "--n", type=int, default=DOC2QUERY_PER_DOC, help=f"每篇生成几条 (默认 {DOC2QUERY_PER_DOC})"
    )
    return p.parse_args()


def select_targets(only: str) -> list[Path]:
    paths = sorted(DATA_DIR.glob("sop-*.html"))
    if not only:
        return paths
    wanted = {s.strip() for s in only.split(",") if s.strip()}
    return [p for p in paths if p.stem in wanted]


def estimate_cost(targets: list[Path], rebuild: bool, n_per_doc: int) -> dict:
    """返回 (待处理数, 跳过数, 估算输入 token, 估算输出 token)."""
    todo = 0
    skipped = 0
    in_tokens = 0
    out_tokens = 0
    for p in targets:
        out_path = EXPANSIONS_DIR / f"{p.stem}.json"
        if out_path.exists() and not rebuild:
            skipped += 1
            continue
        doc = ingest(p.stem, p.read_text(encoding="utf-8"))
        # prompt 模板大约 200 token, body 约等于 raw_text token 估算
        in_tokens += 200 + estimate_tokens(doc.raw_text[:4000])
        # 每条 query 约 12-20 字 ≈ 12-20 token
        out_tokens += n_per_doc * 20
        todo += 1
    return {
        "todo": todo,
        "skipped": skipped,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
    }


def print_plan(targets: list[Path], rebuild: bool, n_per_doc: int) -> dict:
    est = estimate_cost(targets, rebuild, n_per_doc)
    table = Table(title="Doc2Query 执行计划", show_lines=False)
    table.add_column("项", style="cyan")
    table.add_column("值", style="white")
    table.add_row("候选文档总数", str(len(targets)))
    table.add_row("待生成 (LLM 调用次数)", str(est["todo"]))
    table.add_row("已存在跳过", str(est["skipped"]))
    table.add_row("每篇生成 query 数", str(n_per_doc))
    table.add_row("估算输入 token", f'{est["in_tokens"]:,}')
    table.add_row("估算输出 token", f'{est["out_tokens"]:,}')
    table.add_row("LLM 模型", MOONSHOT_MODEL)
    console.print(table)
    return est


def run_one(path: Path, n: int) -> dict:
    doc = ingest(path.stem, path.read_text(encoding="utf-8"))
    # 用解析后的可见文本而不是原始 HTML, 节省 token
    body = doc.raw_text
    queries = generate_doc_queries(doc.title, body, n=n)
    return {
        "doc_id": doc.id,
        "title": doc.title,
        "model": MOONSHOT_MODEL,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "n_requested": n,
        "queries": queries,
    }


def main() -> int:
    args = parse_args()
    targets = select_targets(args.only)
    if not targets:
        console.print("[red]no SOP files matched[/red]")
        return 1

    EXPANSIONS_DIR.mkdir(parents=True, exist_ok=True)
    est = print_plan(targets, args.rebuild, args.n)
    if est["todo"] == 0:
        console.print("[green]nothing to do; use --rebuild to regenerate[/green]")
        return 0

    if args.dry_run:
        console.print("[yellow]dry-run; exiting without calling LLM[/yellow]")
        return 0

    if not llm_configured():
        console.print(
            "[red]MOONSHOT_API_KEY is empty.[/red] Set the env var, e.g.:\n"
            "  $env:MOONSHOT_API_KEY = 'sk-...'\n"
            "then re-run."
        )
        return 2

    failures: list[tuple[str, str]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as prog:
        task = prog.add_task("[cyan]generating[/cyan]", total=est["todo"])
        for path in targets:
            out_path = EXPANSIONS_DIR / f"{path.stem}.json"
            if out_path.exists() and not args.rebuild:
                continue
            prog.update(task, description=f"[cyan]{path.stem}[/cyan]")
            try:
                obj = run_one(path, args.n)
                out_path.write_text(
                    json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except LLMError as exc:
                failures.append((path.stem, str(exc)))
            prog.advance(task)

    if failures:
        console.print(f"[red]{len(failures)} doc(s) failed:[/red]")
        for doc_id, msg in failures:
            console.print(f"  - {doc_id}: {msg}")
        return 1

    console.print(f"[green]done -> {EXPANSIONS_DIR}[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
