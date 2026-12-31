"""``arcmagickian crawl run/status/search``."""

from __future__ import annotations

import argparse
import json

from arcmagickian.crawl.crawler import crawl_search, run_crawl
from arcmagickian.crawl.models import CrawlConfig
from arcmagickian.crawl.state import format_status, load_state
from arcmagickian.errors import ToolError
from arcmagickian.workspace import Workspace


def register_crawl(sub) -> None:
    command = sub.add_parser(
        "crawl",
        help="Run a Sigil-policed crawl, show status, or search crawled pages.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = (
        "arcmagickian crawl run --workspace ./ws --url https://example.com --approve-policy deny"
    )
    commands = command.add_subparsers(dest="crawl_command", required=True, parser_class=type(command))

    run = commands.add_parser(
        "run",
        help="Crawl from one or more start URLs using a Sigil policy.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.example = command.example
    run.add_argument("--workspace", required=True)
    run.add_argument("--url", action="append", dest="urls", required=True, help="Start URL. Repeat for more.")
    run.add_argument("--id", default="default", help="Crawl id stored in the workspace.")
    run.add_argument("--policy", default="", help="Sigil policy file. Defaults to the packaged crawl_default.sigil.")
    run.add_argument("--query", default="", help="Optional query used by relevance rules.")
    run.add_argument("--max-pages", type=int, default=20)
    run.add_argument("--max-depth", type=int, default=2)
    run.add_argument("--max-bytes", type=int, default=8_000_000)
    run.add_argument("--interval", type=float, default=1.0)
    run.add_argument("--no-sitemap", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--refresh", action="store_true")
    run.add_argument(
        "--approve-policy",
        choices=["deny", "approve", "prompt"],
        default="deny",
        help="deny or approve without asking, or prompt on a terminal.",
    )
    run.add_argument("--json", action="store_true")
    run.set_defaults(func=cmd_run)
    run.epilog = (
        "Examples:\n"
        "  arcmagickian crawl run --workspace ./ws --url https://example.com --approve-policy deny\n"
        "  arcmagickian crawl run --workspace ./ws --url https://example.com --policy crawl.sigil --query cats --resume"
    )

    status = commands.add_parser(
        "status",
        help="Print resumable crawl state.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    status.example = "arcmagickian crawl status --workspace ./ws"
    status.add_argument("--workspace", required=True)
    status.add_argument("--id", default="default")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)
    status.epilog = "Examples:\n  arcmagickian crawl status --workspace ./ws --id default"

    search = commands.add_parser(
        "search",
        help="Search crawled pages with BM25 snippets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    search.example = 'arcmagickian crawl search --workspace ./ws --query "cats hunt"'
    search.add_argument("--workspace", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--id", default="default")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)
    search.epilog = 'Examples:\n  arcmagickian crawl search --workspace ./ws --query "cats hunt"'


def cmd_run(args: argparse.Namespace) -> int:
    if args.interval < 0:
        raise ToolError("interval must be >= 0")
    workspace = Workspace(args.workspace)
    config = CrawlConfig(
        id=args.id,
        start_urls=args.urls,
        policy_path=args.policy,
        query=args.query,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        max_bytes=args.max_bytes,
        interval=args.interval,
        sitemap=not args.no_sitemap,
        resume=args.resume,
        refresh=args.refresh,
        approve_policy=args.approve_policy,
    )
    state = run_crawl(workspace, config)
    if args.json:
        print(state.model_dump_json(indent=2))
    else:
        print(format_status(state), end="")
        crawled = [row for row in state.records if row.status == "crawled"]
        print(f"crawled: {len(crawled)}")
        for event in state.events[-12:]:
            print(f"{event.action}\t{event.url}\t{event.reason}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = load_state(Workspace(args.workspace), args.id)
    if state is None:
        raise ToolError(
            "no crawl state. Example: arcmagickian crawl run --workspace ./ws --url https://example.com --approve-policy deny"
        )
    if args.json:
        print(state.model_dump_json(indent=2))
    else:
        print(format_status(state), end="")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    hits = crawl_search(Workspace(args.workspace), args.query, crawl_id=args.id, limit=args.limit)
    if args.json:
        print(json.dumps(hits, indent=2))
        return 0
    print(f"hits: {len(hits)}")
    for hit in hits:
        print(f"{hit['path']}\t{hit['score']:.4f}")
        snippet = hit.get("snippet") or ""
        if snippet:
            print(f"  {snippet}")
    return 0
