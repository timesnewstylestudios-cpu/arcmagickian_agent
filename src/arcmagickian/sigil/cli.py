"""``arcmagickian sigil`` commands. Each one stays non-interactive."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from arcmagickian.sigil.engine import explain, prove, run_agent, run_ritual, run_will, infer
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_document, format_node
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.store import SymbolStore
from arcmagickian.sigil.validate import validate_source
from arcmagickian.sigil.writer import SigilWriter
from arcmagickian.workspace import Workspace


def register_sigil(sub) -> None:
    command = sub.add_parser(
        "sigil",
        help="Parse, store, and run Sigil knowledge.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = 'arcmagickian sigil parse --text "(sigil cat :is-a animal)"'
    commands = command.add_subparsers(dest="sigil_command", required=True, parser_class=type(command))

    parse_cmd = _leaf(commands, "parse", "Parse Sigil and print the canonical form.")
    _source_flags(parse_cmd)
    parse_cmd.set_defaults(func=cmd_parse)

    validate_cmd = _leaf(commands, "validate", "Validate Sigil and print ok.")
    _source_flags(validate_cmd)
    validate_cmd.add_argument("--workspace", help="Workspace whose stored layer should be checked.")
    validate_cmd.add_argument("--layer", default="core", help="core, proposals, or agents/<name>.")
    validate_cmd.set_defaults(func=cmd_validate)

    check_cmd = _leaf(commands, "check", "Validate Sigil and print ok. Same as validate.")
    _source_flags(check_cmd)
    check_cmd.add_argument("--workspace", help="Workspace whose stored layer should be checked.")
    check_cmd.add_argument("--layer", default="core", help="core, proposals, or agents/<name>.")
    check_cmd.set_defaults(func=cmd_validate)

    format_cmd = _leaf(commands, "format", "Print the canonical formatting of a Sigil document.")
    _source_flags(format_cmd)
    format_cmd.set_defaults(func=cmd_format)

    show = _leaf(commands, "show", "Print one stored Sigil layer.")
    show.add_argument("--workspace", required=True)
    show.add_argument("--layer", default="core")
    show.set_defaults(func=cmd_show)

    write = _leaf(commands, "write", "Write a fact, or propose a shared form.")
    write.add_argument("--workspace", required=True)
    write.add_argument("--agent", required=True)
    write.add_argument("--text", required=True)
    write.set_defaults(func=cmd_write)

    history = _leaf(commands, "history", "List Sigil snapshots.")
    history.add_argument("--workspace", required=True)
    history.set_defaults(func=cmd_history)

    diff = _leaf(commands, "diff", "Show a unified diff between two snapshots.")
    diff.add_argument("--workspace", required=True)
    diff.add_argument("--from", dest="older", required=True)
    diff.add_argument("--to", dest="newer", required=True)
    diff.set_defaults(func=cmd_diff)

    rollback = _leaf(commands, "rollback", "Restore a Sigil snapshot.")
    rollback.add_argument("--workspace", required=True)
    rollback.add_argument("--to", required=True)
    rollback.set_defaults(func=cmd_rollback)

    will = _leaf(commands, "run-will", "Check a will and run its ritual.")
    will.add_argument("--workspace", required=True)
    will.add_argument("--name", required=True)
    will.add_argument("--dry-run", action="store_true")
    will.set_defaults(func=cmd_will)

    ritual = _leaf(commands, "run-ritual", "Run a ritual through the specialists.")
    ritual.add_argument("--workspace", required=True)
    ritual.add_argument("--name", required=True)
    ritual.add_argument("--dry-run", action="store_true")
    ritual.set_defaults(func=cmd_ritual)

    explain_cmd = _leaf(commands, "explain", "Print the trace for a will or ritual without running it.")
    explain_cmd.add_argument("--workspace", required=True)
    explain_cmd.add_argument("--name", required=True)
    explain_cmd.set_defaults(func=cmd_explain)

    infer_cmd = _leaf(commands, "infer", "Forward-chain rules and print the trace.")
    infer_cmd.add_argument("--workspace", required=True)
    infer_cmd.set_defaults(func=cmd_infer)

    prove_cmd = _leaf(commands, "prove", "Backward-chain one goal and print the proof trace.")
    prove_cmd.add_argument("--workspace", required=True)
    prove_cmd.add_argument("--goal", required=True)
    prove_cmd.set_defaults(func=cmd_prove)

    agent_cmd = _leaf(commands, "run-agent", "Run a sense-act agent loop and print the trace.")
    agent_cmd.add_argument("--workspace", required=True)
    agent_cmd.add_argument("--name", required=True)
    agent_cmd.set_defaults(func=cmd_agent)

    model_cmd = _leaf(commands, "explain-model", "Explain a model from config.json and a safetensors header.")
    model_cmd.add_argument("--workspace", required=True)
    source = model_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--path", help="Workspace directory with config.json and safetensors files.")
    source.add_argument("--repo", help="Hugging Face repo id, for example sentence-transformers/all-MiniLM-L6-v2.")
    source.add_argument("--installed", help="Installed bundle name, currently minilm-l6-v2.")
    model_cmd.add_argument("--deep", action="store_true", help="Stream local tensors for cheap per-layer statistics.")
    model_cmd.add_argument("--json", action="store_true", help="Print the report as JSON.")
    model_cmd.set_defaults(func=cmd_explain_model)
    model_cmd.example = "arcmagickian sigil explain-model --workspace ./ws --path models/tiny --json"
    model_cmd.epilog = (
        "Examples:\n"
        "  arcmagickian sigil explain-model --workspace ./ws --path models/tiny\n"
        "  arcmagickian sigil explain-model --workspace ./ws --repo sentence-transformers/all-MiniLM-L6-v2 --json\n"
        "  arcmagickian sigil explain-model --workspace ./ws --installed minilm-l6-v2 --deep"
    )

    proposals = _leaf(commands, "proposals", "List pending proposals.")
    proposals.add_argument("--workspace", required=True)
    proposals.set_defaults(func=cmd_proposals)

    approve = _leaf(commands, "approve", "Promote a proposal into core.sigil.")
    approve.add_argument("--workspace", required=True)
    approve.add_argument("--id", required=True)
    approve.set_defaults(func=cmd_approve)

    reject = _leaf(commands, "reject", "Drop a proposal.")
    reject.add_argument("--workspace", required=True)
    reject.add_argument("--id", required=True)
    reject.set_defaults(func=cmd_reject)

    command.epilog = (
        "Examples:\n"
        '  arcmagickian sigil parse --text "(sigil cat :is-a animal)"\n'
        "  arcmagickian sigil show --workspace ./ws --layer core\n"
        "  arcmagickian sigil approve --workspace ./ws --id p1\n"
        "  arcmagickian sigil explain-model --workspace ./ws --path models/tiny --json\n"
        "  arcmagickian sigil prove --workspace ./ws --goal special-even-triangular"
    )


def _leaf(commands, name: str, help_text: str):
    parser = commands.add_parser(name, help=help_text, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.example = f"arcmagickian sigil {name} --help"
    parser.epilog = f"Examples:\n  arcmagickian sigil {name} --help"
    return parser


def _source_flags(parser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Sigil source.")
    source.add_argument("--file", help="Path to a .sigil file.")
    source.add_argument("--stdin", action="store_true", help="Read Sigil from stdin.")


def _read_source(args) -> str:
    if getattr(args, "stdin", False):
        return sys.stdin.read()
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    if getattr(args, "text", None):
        return args.text
    if getattr(args, "workspace", None):
        store = SymbolStore(Workspace(args.workspace))
        return format_document(store.read_layer(args.layer))
    raise SigilError("pass --text, --file, --stdin, or --workspace")


def cmd_parse(args) -> int:
    document = parse(_read_source(args))
    sys.stdout.write(format_document(document))
    return 0


def cmd_validate(args) -> int:
    validate_source(_read_source(args))
    print("ok")
    return 0


def cmd_format(args) -> int:
    document = validate_source(_read_source(args))
    sys.stdout.write(format_document(document))
    return 0


def cmd_show(args) -> int:
    store = SymbolStore(Workspace(args.workspace))
    sys.stdout.write(format_document(store.read_layer(args.layer)))
    return 0


def cmd_write(args) -> int:
    workspace = Workspace(args.workspace)
    document = validate_source(args.text)
    if len(document.forms) != 1:
        raise SigilError("write expects one form")
    form = document.forms[0]
    head = form.items[0].name
    writer = SigilWriter(workspace, args.agent)
    if head == "fact":
        writer._append_fact(form)
        print("wrote fact")
        return 0
    if head == "propose":
        writer.store.append("proposals", form, author=args.agent, message="cli proposal")
        print("wrote proposal")
        return 0
    ident = writer.propose(format_node(form), evidence="(cli)", reason="written from the command line")
    print(f"proposal: {ident}")
    return 0


def cmd_history(args) -> int:
    for row in SymbolStore(Workspace(args.workspace)).history():
        print(f"{row['version']} {row['author']} {row['message']}")
    return 0


def cmd_diff(args) -> int:
    sys.stdout.write(SymbolStore(Workspace(args.workspace)).diff(args.older, args.newer))
    return 0


def cmd_rollback(args) -> int:
    version = SymbolStore(Workspace(args.workspace)).rollback(args.to)
    print(f"rolled back: {version}")
    return 0


def cmd_will(args) -> int:
    workspace = Workspace(args.workspace)
    trace = run_will(SymbolStore(workspace), workspace, args.name, dry_run=args.dry_run)
    sys.stdout.write(trace.text())
    return 0


def cmd_ritual(args) -> int:
    workspace = Workspace(args.workspace)
    trace = run_ritual(SymbolStore(workspace), workspace, args.name, dry_run=args.dry_run)
    sys.stdout.write(trace.text())
    return 0


def cmd_explain(args) -> int:
    workspace = Workspace(args.workspace)
    sys.stdout.write(explain(SymbolStore(workspace), workspace, args.name).text())
    return 0


def cmd_infer(args) -> int:
    store = SymbolStore(Workspace(args.workspace))
    _derived, trace = infer(store)
    sys.stdout.write(trace.text())
    return 0


def cmd_prove(args) -> int:
    store = SymbolStore(Workspace(args.workspace))
    _ok, trace = prove(store, args.goal)
    sys.stdout.write(trace.text())
    return 0


def cmd_agent(args) -> int:
    workspace = Workspace(args.workspace)
    sys.stdout.write(run_agent(SymbolStore(workspace), workspace, args.name).text())
    return 0


def cmd_explain_model(args) -> int:
    import json

    from arcmagickian.sigil.explain_model import explain_model, format_report

    workspace = Workspace(args.workspace)
    report = explain_model(
        workspace,
        path=args.path,
        repo=args.repo,
        installed=args.installed,
        deep=args.deep,
    )
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
    else:
        sys.stdout.write(format_report(report))
    return 0


def cmd_proposals(args) -> int:
    store = SymbolStore(Workspace(args.workspace))
    for form in store.proposals():
        sys.stdout.write(format_node(form) + "\n")
    return 0


def cmd_approve(args) -> int:
    version = SymbolStore(Workspace(args.workspace)).approve(args.id)
    print(f"approved: {version}")
    return 0


def cmd_reject(args) -> int:
    version = SymbolStore(Workspace(args.workspace)).reject(args.id)
    print(f"rejected: {version}")
    return 0
