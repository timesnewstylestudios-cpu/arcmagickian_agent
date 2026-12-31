"""Command line for the agent suite.

Subcommands stay non-interactive. ``--help`` on each command includes a
copy-pasteable example. Missing arguments exit 2 with that example.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from arcmagickian import __version__
from arcmagickian.cpu import cpu_report
from arcmagickian.errors import ArcError, MeshError, SandboxError, ToolError
from arcmagickian.models import AgentConfig, FileReadRequest, FileSaveRequest, ScrapeRequest
from arcmagickian.tools.files import read_file, save_file
from arcmagickian.tools.scrape import Scraper
from arcmagickian.workspace import Workspace


class ArcParser(argparse.ArgumentParser):
    """Parser that prints an example instead of only a usage line."""

    example: str = ""

    def error(self, message: str) -> None:
        lines = [f"Error: {message}", f"Try '{self.prog} --help'."]
        if self.example:
            lines.append("Example:")
            lines.append(f"  {self.example}")
        self.exit(2, "\n".join(lines) + "\n")


def _parser() -> ArcParser:
    parser = ArcParser(
        prog="arcmagickian",
        description="CPU-only niche agents. File access stays inside --workspace.",
    )
    parser.add_argument("--version", action="version", version=f"arcmagickian {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=ArcParser)

    cpu = sub.add_parser(
        "cpu",
        help="Show CPU flags and the numeric backend.",
        description="Detect AVX without running AVX instructions, then name the numeric backend.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cpu.example = "arcmagickian cpu --json"
    cpu.set_defaults(func=cmd_cpu)
    cpu.add_argument("--json", action="store_true", help="Print the report as JSON.")
    cpu.epilog = "Examples:\n  arcmagickian cpu\n  arcmagickian cpu --json"

    config = sub.add_parser(
        "config",
        help="Validate an agent config file.",
        description="Validate an AgentConfig JSON document. This does not start an agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    config.example = 'arcmagickian config check --stdin'
    config_sub = config.add_subparsers(dest="config_command", required=True, parser_class=ArcParser)
    check = config_sub.add_parser(
        "check",
        help="Validate AgentConfig JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.example = (
        'arcmagickian config check --stdin <<\'EOF\'\n'
        '{"name":"research1","role":"research","workspace":"./ws"}\n'
        "EOF"
    )
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="Path to an AgentConfig JSON file.")
    source.add_argument("--stdin", action="store_true", help="Read the JSON document from stdin.")
    check.set_defaults(func=cmd_config_check)
    check.epilog = "Examples:\n  arcmagickian config check --file agent.json\n  " + check.example

    scrape = sub.add_parser(
        "scrape",
        help="Fetch a page into the workspace.",
        description=(
            "Download an http(s) URL. robots.txt is obeyed, requests are rate limited, "
            "and the page is cached under the workspace."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    scrape.example = "arcmagickian scrape --workspace ./ws --url https://example.com --interval 0"
    _workspace(scrape)
    scrape.add_argument("--url", required=True, help="http or https URL.")
    scrape.add_argument("--refresh", action="store_true", help="Ignore the local cache and fetch again.")
    scrape.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Minimum seconds between requests to the same host (default: 1).",
    )
    scrape.add_argument("--json", action="store_true", help="Print the scrape document as JSON.")
    scrape.set_defaults(func=cmd_scrape)
    scrape.epilog = (
        "Examples:\n"
        "  arcmagickian scrape --workspace ./ws --url https://example.com\n"
        "  arcmagickian scrape --workspace ./ws --url https://example.com --refresh --interval 0 --json"
    )

    file_cmd = sub.add_parser("file", help="Read or save a file inside the workspace.")
    file_cmd.example = "arcmagickian file read --workspace ./ws --path notes/a.txt"
    file_sub = file_cmd.add_subparsers(dest="file_command", required=True, parser_class=ArcParser)

    read = file_sub.add_parser(
        "read",
        help="Print a workspace file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    read.example = "arcmagickian file read --workspace ./ws --path notes/a.txt"
    _workspace(read)
    read.add_argument("--path", required=True, help="Path relative to the workspace.")
    read.set_defaults(func=cmd_file_read)
    read.epilog = "Examples:\n  arcmagickian file read --workspace ./ws --path notes/a.txt"

    save = file_sub.add_parser(
        "save",
        help="Write a workspace file.",
        description="Create or replace a file inside the workspace. Saving the same bytes twice is a no-op.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    save.example = 'arcmagickian file save --workspace ./ws --path notes/a.txt --text "hello"'
    _workspace(save)
    save.add_argument("--path", required=True, help="Path relative to the workspace.")
    body = save.add_mutually_exclusive_group(required=True)
    body.add_argument("--text", help="File contents.")
    body.add_argument("--stdin", action="store_true", help="Read contents from stdin.")
    save.add_argument("--overwrite", action="store_true", help="Replace an existing file that differs.")
    save.add_argument("--dry-run", action="store_true", help="Show the relative path and do not write.")
    save.set_defaults(func=cmd_file_save)
    save.epilog = (
        "Examples:\n"
        '  arcmagickian file save --workspace ./ws --path notes/a.txt --text "hello"\n'
        "  arcmagickian file save --workspace ./ws --path notes/a.txt --stdin --overwrite\n"
        '  arcmagickian file save --workspace ./ws --path notes/a.txt --text "hello" --dry-run'
    )
    from arcmagickian.agents.pipeline import register_pipeline
    from arcmagickian.gui.app import register_gui
    from arcmagickian.search.index import register_search
    from arcmagickian.feedback import register_feedback
    from arcmagickian.nn.distill import register_distill
    from arcmagickian.jobs import register_jobs
    from arcmagickian.nlp.abstractive import register_abstractive
    from arcmagickian.train.guard import register_rollback
    from arcmagickian.mesh.cli import register_mesh
    from arcmagickian.sigil.cli import register_sigil
    from arcmagickian.train.cli import register_train
    from arcmagickian.crawl.cli import register_crawl
    from arcmagickian.approve.cli import register_approve

    register_mesh(sub)
    register_train(sub)
    register_distill(sub)
    register_rollback(sub)
    register_jobs(sub)
    register_abstractive(sub)
    register_feedback(sub)
    register_pipeline(sub)
    register_search(sub)
    register_gui(sub)
    register_sigil(sub)
    register_crawl(sub)
    register_approve(sub)
    return parser


def _workspace(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace",
        required=True,
        help="Directory the agent may read and write. Paths outside it are rejected.",
    )


def _open_workspace(path: str) -> Workspace:
    try:
        return Workspace(path)
    except OSError as exc:
        raise SandboxError(f"could not open workspace {path}: {exc}") from exc


def cmd_cpu(args: argparse.Namespace) -> int:
    report = cpu_report()
    if args.json:
        print(report.model_dump_json())
    else:
        print(f"backend: {report.backend}")
        print(f"avx: {report.avx}")
        print(f"avx2: {report.avx2}")
        print(f"sse2: {report.sse2}")
        print(f"source: {report.source}")
        print(f"native_ml: {report.native_ml}")
    return 0


def cmd_config_check(args: argparse.Namespace) -> int:
    if args.stdin:
        raw = sys.stdin.read()
    else:
        file_path = Path(args.file)
        if not file_path.is_file():
            print(
                "Error: config file not found.\n"
                "  arcmagickian config check --file agent.json",
                file=sys.stderr,
            )
            return 2
        raw = file_path.read_text(encoding="utf-8")
    try:
        config = AgentConfig.model_validate_json(raw)
    except ValidationError as exc:
        print(f"Error: invalid agent config.\n{exc}", file=sys.stderr)
        print(
            'Example:\n  arcmagickian config check --stdin <<\'EOF\'\n'
            '  {"name":"research1","role":"research","workspace":"./ws"}\n'
            "  EOF",
            file=sys.stderr,
        )
        return 2
    print(config.model_dump_json())
    print(f"ok: {config.name} role={config.role.value}")
    return 0


def cmd_scrape(args: argparse.Namespace) -> int:
    if args.interval < 0:
        print(
            "Error: --interval must be >= 0.\n"
            "  arcmagickian scrape --workspace ./ws --url https://example.com --interval 0",
            file=sys.stderr,
        )
        return 2
    workspace = _open_workspace(args.workspace)
    request = ScrapeRequest(url=args.url, refresh=args.refresh)
    with Scraper(workspace, min_interval=args.interval) as scraper:
        document = scraper.fetch(request)
    if args.json:
        print(document.model_dump_json())
    else:
        print(f"url: {document.final_url}")
        print(f"status: {document.status_code}")
        print(f"title: {document.title}")
        print(f"from_cache: {str(document.from_cache).lower()}")
        print(f"saved_text: {document.saved_text or ''}")
        print(f"saved_html: {document.saved_html or ''}")
        print(f"bytes: {len(document.text.encode('utf-8'))}")
    return 0


def cmd_file_read(args: argparse.Namespace) -> int:
    workspace = _open_workspace(args.workspace)
    request = FileReadRequest(path=args.path)
    sys.stdout.write(read_file(workspace, request))
    return 0


def cmd_file_save(args: argparse.Namespace) -> int:
    content = sys.stdin.read() if args.stdin else args.text
    workspace = _open_workspace(args.workspace)
    request = FileSaveRequest(
        path=args.path,
        content=content,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    saved = save_file(workspace, request)
    print(f"path: {saved}")
    print(f"bytes: {len(content.encode('utf-8'))}")
    print(f"dry_run: {str(args.dry_run).lower()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except MeshError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except SandboxError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        print("Paths must stay inside --workspace. Example:", file=sys.stderr)
        print("  arcmagickian file read --workspace ./ws --path notes/a.txt", file=sys.stderr)
        return 2
    except ToolError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ArcError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
