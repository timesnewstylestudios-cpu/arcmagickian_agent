"""``arcmagickian approve`` lists the workspace audit log."""

from __future__ import annotations

import argparse

from arcmagickian.approve.store import load_audit
from arcmagickian.workspace import Workspace


def register_approve(sub) -> None:
    command = sub.add_parser(
        "approve",
        help="Show recorded approve and deny decisions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian approve list --workspace ./ws"
    commands = command.add_subparsers(dest="approve_command", required=True, parser_class=type(command))
    listing = commands.add_parser(
        "list",
        help="Print the approval audit log.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    listing.example = "arcmagickian approve list --workspace ./ws"
    listing.add_argument("--workspace", required=True)
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(func=cmd_list)
    listing.epilog = "Examples:\n  arcmagickian approve list --workspace ./ws"


def cmd_list(args: argparse.Namespace) -> int:
    rows = load_audit(Workspace(args.workspace))
    if args.json:
        import json

        print(json.dumps([row.model_dump() for row in rows], indent=2))
        return 0
    print(f"decisions: {len(rows)}")
    for row in rows:
        print(f"{row.at}\t{row.decision}\t{row.kind}\t{row.request_id}\t{row.action}")
    return 0
