"""Command line for checking definitions and records, and for running and stopping the loop."""

import argparse
import importlib
import json
import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from autonode_core.continual.journal import Control, Journal
from autonode_core.contracts.base import Contract
from autonode_core.contracts.expertise import Expertise, MadeKind
from autonode_core.contracts.kinds import RECORD_TYPES
from autonode_core.contracts.migrations import ParsedRecord, parse_record
from autonode_core.contracts.records import Task
from autonode_core.data.lineage import affected_by
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.library import People, Website, impact_of
from autonode_core.live import Folder as Sheets
from autonode_core.live import View, Watching
from autonode_core.loop.service import Service
from autonode_core.policy.acceptance import AcceptancePolicy
from autonode_core.policy.access import AccessPolicy, Identity, Role
from autonode_core.portability.package import verify_package
from autonode_core.store.ledger import Ledger
from autonode_core.workflows.spec import TaskSpec

C = TypeVar("C", bound=Contract)

DEFINITIONS: dict[str, type[Contract]] = {
    "task-spec": TaskSpec,
    "access-policy": AccessPolicy,
    "acceptance-policy": AcceptancePolicy,
}


def load_definition(cls: type[C], path: Path) -> C:
    try:
        return cls.model_validate(_read_json(path))
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or cls.__name__
        raise ContractError("invalid_definition", f"{path}: {where}: {first['msg']}") from None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError("unreadable_file", f"{path}: {error}") from None


def _read_records(path: Path) -> list[tuple[str, Any]]:
    """A .jsonl file holds one record per line; any other file holds one record."""
    if path.suffix != ".jsonl":
        return [(str(path), _read_json(path))]
    records = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as error:
        raise ContractError("unreadable_file", f"{path}: {error}") from None
    for number, line in enumerate(lines, start=1):
        if line.strip():
            try:
                records.append((f"{path}:{number}", json.loads(line)))
            except ValueError as error:
                raise ContractError("unreadable_file", f"{path}:{number}: {error}") from None
    return records


def _each_record(paths: list[Path], check: Callable[[ParsedRecord], str]) -> int:
    failures = 0
    for path in paths:
        for where, raw in _read_records(path):
            try:
                print(f"ok    {where}  {check(parse_record(raw))}")
            except AutoNodeError as error:
                failures += 1
                print(f"error {where}  {error}")
    return 1 if failures else 0


def _validate(args: argparse.Namespace) -> int:
    def check(parsed: ParsedRecord) -> str:
        record = parsed.record
        if parsed.original_version == record.schema_version:
            return f"{record.record_type} v{record.schema_version}"
        return f"{record.record_type} v{parsed.original_version} -> v{record.schema_version}"

    return _each_record(args.records, check)


def _check(args: argparse.Namespace) -> int:
    load_definition(DEFINITIONS[args.kind], args.file)
    print(f"ok    {args.file}  {args.kind}")
    return 0


def _dry_run(args: argparse.Namespace) -> int:
    """Run records in order through a temporary ledger, so references between them resolve."""
    policy = load_definition(AccessPolicy, args.policy)
    spec = load_definition(TaskSpec, args.spec) if args.spec else None
    writer = _identity(policy, args.identity)
    with Ledger() as ledger:
        session = ledger.session(policy, writer)

        def check(parsed: ParsedRecord) -> str:
            if spec is not None and isinstance(parsed.record, Task):
                spec.check_task(parsed.record)
            stored = session.append(parsed.record)
            return "duplicate, already stored" if stored.duplicate else "would be stored"

        return _each_record(args.records, check)


def _identity(policy: AccessPolicy, name: str) -> Identity:
    for identity in policy.identities:
        if identity.name == name:
            return identity
    raise ContractError("unknown_identity", name)


def _public_view(args: argparse.Namespace) -> int:
    print(json.dumps(load_definition(TaskSpec, args.spec).public_view(), indent=2))
    return 0


def _schema(args: argparse.Namespace) -> int:
    contract: type[Contract] = {**RECORD_TYPES, **DEFINITIONS}[args.kind]
    print(json.dumps(contract.model_json_schema(), indent=2))
    return 0


def _control(args: argparse.Namespace) -> int:
    # Opening a path that does not exist would create an empty journal, and stop nothing.
    if not args.journal.is_file():
        raise ContractError("unreadable_file", f"{args.journal}: no such journal")
    journal = Journal(args.journal)
    try:
        if args.state is not None:
            if not (args.by and args.reason):
                raise ContractError("missing_name", "say who changes it with --by, and --reason")
            journal.set_control(args.workflow, Control(args.state), args.by, args.reason)
        print(f"{args.workflow}: {journal.control(args.workflow)}")
        history = journal.history(args.workflow)
        if not history:
            print("  no cycle has this name yet, so check the spelling")
        for cycle in history[-5:]:
            print(f"  {cycle.cycle_id[7:19]}  {cycle.ending or 'open'}  {cycle.reason or ''}")
    finally:
        journal.close()
    return 0


def _package(args: argparse.Namespace) -> int:
    inventory = verify_package(args.folder)
    print(f"ok    {len(inventory.items)} files, release {inventory.bundle}")
    print(f"license {inventory.license}, export approved by {inventory.approved_by}")
    if inventory.fetch_model is not None:
        print(f"not included, download it: {inventory.fetch_model}")
    for name, why in inventory.left_out.items():
        print(f"left out: {name} ({why})")
    for restriction in inventory.restrictions:
        print(f"restriction: {restriction}")
    return 0


def _affected(args: argparse.Namespace) -> int:
    shared = args.ledger.startswith(("postgresql://", "postgres://"))
    # Opening a file that does not exist would create an empty ledger, with nothing affected.
    if not shared and not Path(args.ledger).is_file():
        raise ContractError("unreadable_file", f"{args.ledger}: no such ledger")
    policy = load_definition(AccessPolicy, args.policy)
    with Ledger(args.ledger) as ledger:
        session = ledger.session(policy, _identity(policy, args.identity))
        # Some roles see only part of the ledger, and would report too little.
        if session.identity.role is not Role.EVALUATOR:
            raise ContractError("role_denied", "only an evaluator sees everything built on a task")
        about = session.get(args.task)
        if isinstance(about, Expertise):
            impact = impact_of(session, args.task)
            found = impact.built
            print(f"items: {', '.join(impact.items)}")
            for kind in MadeKind:
                print(f"{kind}: {', '.join(impact.labels(kind)) or 'none'}")
        else:
            found = affected_by(session, args.task)
    for name in ("datasets", "trials", "models", "releases"):
        print(f"{name}: {', '.join(getattr(found, name)) or 'none'}")
    return 0


def _made(place: str) -> Any:
    """What module:function returns. A customer's settings are code, because the simulator and the
    graders are."""
    module, _, name = place.partition(":")
    sys.path.insert(0, str(Path.cwd()))
    try:
        make = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError) as error:
        raise ContractError("no_such_service", f"{place}: {error}") from None
    return make()


def _person(args: argparse.Namespace) -> int:
    people = People(args.file)
    if args.remove:
        people.remove(args.name)
        print(f"{args.name} can no longer sign in")
    else:
        code = people.add(args.name, args.approves)
        print(f"code for {args.name}, shown only now: {code}")
    return 0


def _interviews(args: argparse.Namespace) -> int:
    website: Website = _made(args.website)
    print(f"open at port {website.server_address[1]}", flush=True)
    try:
        website.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        website.server_close()
    return 0


def _live(args: argparse.Namespace) -> int:
    folder: Path = args.folder / "live" if (args.folder / "live").is_dir() else args.folder
    if not folder.is_dir():
        raise ContractError("unreadable_file", f"{folder}: nothing has run here yet")
    view = View(Sheets(folder))
    if args.print:
        print(json.dumps(view.runs(), indent=2))
        return 0
    server = Watching((args.host, args.port), view, behind_https=args.behind_https)
    print(f"open this, and keep it to yourself: {server.link}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _base(args: argparse.Namespace) -> int:
    from autonode_core.models.template import describe, unfit

    manifest = describe(args.folder, args.source, args.revision, args.license)
    if problems := unfit(args.folder, manifest):
        raise ContractError("unfit_base", "; ".join(problems))
    print(manifest.model_dump_json(indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    service: Service = _made(args.service)
    try:
        if args.once:
            service.tick()
        else:
            stop = threading.Event()
            for number in (signal.SIGINT, signal.SIGTERM):
                signal.signal(number, lambda *_: stop.set())
            service.run(args.every, stop)
        print(service.summary())
    finally:
        service.deployment.close()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autonode", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    check = commands.add_parser("check", help="check a definition file")
    check.add_argument("kind", choices=sorted(DEFINITIONS))
    check.add_argument("file", type=Path)
    check.set_defaults(run=_check)

    validate = commands.add_parser("validate", help="check records against their schema")
    validate.add_argument("records", type=Path, nargs="+")
    validate.set_defaults(run=_validate)

    dry_run = commands.add_parser("dry-run", help="check records against an access policy too")
    dry_run.add_argument("records", type=Path, nargs="+")
    dry_run.add_argument("--policy", type=Path, required=True)
    dry_run.add_argument("--identity", required=True, help="name of the identity that writes")
    dry_run.add_argument("--spec", type=Path, help="also check tasks against this definition")
    dry_run.set_defaults(run=_dry_run)

    public_view = commands.add_parser("public-view", help="print what the model may see")
    public_view.add_argument("spec", type=Path)
    public_view.set_defaults(run=_public_view)

    control = commands.add_parser(
        "control", help="show, stop, suspend or resume automatic training of a workflow"
    )
    control.add_argument("journal", type=Path)
    control.add_argument("workflow")
    control.add_argument("--set", dest="state", choices=[state.value for state in Control])
    control.add_argument("--by", help="who changes it")
    control.add_argument("--reason")
    control.set_defaults(run=_control)

    package = commands.add_parser("package", help="check a release package and show its contents")
    package.add_argument("folder", type=Path)
    package.set_defaults(run=_package)

    affected = commands.add_parser("affected", help="list what was built on a task or library item")
    affected.add_argument("ledger", help="file, or postgresql:// address without a password")
    affected.add_argument("task", help="the record id of the task or library item")
    affected.add_argument("--policy", type=Path, required=True)
    affected.add_argument("--identity", required=True, help="name of an evaluator")
    affected.set_defaults(run=_affected)

    base = commands.add_parser("base", help="check a downloaded base model and print its manifest")
    base.add_argument("folder", type=Path)
    base.add_argument("--source", required=True, help="where it came from, such as owner/name")
    base.add_argument("--revision", required=True, help="the full commit it was downloaded at")
    base.add_argument("--license", required=True)
    base.set_defaults(run=_base)

    serve = commands.add_parser(
        "serve", help="look after a deployment: watch, learn, test, release and withdraw"
    )
    serve.add_argument("service", help="module:function, which returns a loop.Service")
    serve.add_argument("--every", type=float, default=60, help="seconds between two looks")
    serve.add_argument("--once", action="store_true", help="do what is due now, then stop")
    serve.set_defaults(run=_serve)

    person = commands.add_parser(
        "person", help="let an expert or approver use the website, or no longer"
    )
    person.add_argument("name")
    person.add_argument("--file", type=Path, required=True, help="people.json of the deployment")
    person.add_argument("--approves", action="store_true", help="may approve what experts said")
    person.add_argument("--remove", action="store_true")
    person.set_defaults(run=_person)

    interviews = commands.add_parser(
        "interviews", help="open the website where experts answer and approvers check"
    )
    interviews.add_argument("website", help="module:function, which returns a library.Website")
    interviews.set_defaults(run=_interviews)

    watch = commands.add_parser("live", help="watch a run while it goes on")
    watch.add_argument("folder", type=Path, help="the folder of the deployment")
    watch.add_argument("--print", action="store_true", help="only list the runs, and end")
    watch.add_argument("--host", default="127.0.0.1")
    watch.add_argument("--port", type=int, default=0, help="without it, any that is free")
    watch.add_argument(
        "--behind-https", action="store_true", help="a server in front of this one adds HTTPS"
    )
    watch.set_defaults(run=_live)

    schema = commands.add_parser("schema", help="print the JSON schema of a contract")
    schema.add_argument("kind", choices=sorted({**RECORD_TYPES, **DEFINITIONS}))
    schema.set_defaults(run=_schema)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        code: int = args.run(args)
        return code
    except AutoNodeError as error:
        print(f"error {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
