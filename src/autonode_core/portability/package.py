"""Everything a customer needs to run a release without us, and nothing they may not have."""

import json
import os
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from pydantic import Field, ValidationError

from autonode_core.contracts.base import Contract, Digest, Identifier
from autonode_core.contracts.records import DatasetVersion, Event, Outcome, PrivateEvidence, Task
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.models.manifest import file_digest
from autonode_core.policy.access import AccessPolicy, FieldPath, Use
from autonode_core.release.bundle import Bundle, verify_bundle
from autonode_core.workflows import TaskSpec

C = TypeVar("C", bound=Contract)

INVENTORY, BUNDLE, TASK_SPEC, GUIDE = "inventory.json", "bundle.json", "task_spec.json", "RUN.md"
MODEL, ADAPTER = "model", "adapter"


class Kind(StrEnum):
    RELEASE = "release"
    ACCEPTANCE_POLICY = "acceptance_policy"
    EVALUATION = "evaluation"
    RUNTIME_LOCK = "runtime_lock"
    REFERENCES = "references"
    RECIPE = "recipe"
    DECISION = "decision"
    WEIGHTS = "weights"


# Without these nobody can check the release or run it again.
REQUIRED = (Kind.ACCEPTANCE_POLICY, Kind.EVALUATION, Kind.RUNTIME_LOCK, Kind.REFERENCES)

_SECRETS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bhf_[A-Za-z0-9]{30,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}|\ba[ks]-[A-Za-z0-9]{20,}"
    r"|\bsk-[A-Za-z0-9_-]{20,}|\bxox[abp]-[A-Za-z0-9-]{10,}"
)
# Customer records travel separately, if at all.
_RECORDS = {
    cls.model_fields["record_type"].default
    for cls in (Task, Event, Outcome, PrivateEvidence, DatasetVersion)
}


class ExportTerms(Contract):
    """What a person allowed to leave."""

    scope_id: Identifier
    kinds: frozenset[Kind]
    # Licences that allow handing over a copy of the weights.
    copy_licenses: frozenset[str] = frozenset()
    restrictions: tuple[str, ...] = ()
    approved_by: Identifier


class Item(Contract):
    path: str
    kind: Kind
    content: Digest
    size: int = Field(ge=0)


class Inventory(Contract):
    bundle: Digest
    scope_id: Identifier
    license: str
    items: tuple[Item, ...]
    # The model to download, when no copy is included.
    fetch_model: str | None
    # What stayed behind, and why.
    left_out: dict[str, str]
    restrictions: tuple[str, ...]
    approved_by: Identifier


@dataclass(frozen=True)
class Document:
    """A text file for the package. fields names the customer data it holds."""

    kind: Kind
    path: str
    text: str
    fields: tuple[FieldPath, ...] = ()


def build_package(
    target: Path,
    bundle: Bundle,
    spec: TaskSpec,
    documents: Sequence[Document],
    terms: ExportTerms,
    access: AccessPolicy,
    model_folder: Path | None = None,
    adapter_folder: Path | None = None,
    left_out: Mapping[str, str] | None = None,
) -> Inventory:
    """Without model_folder the customer downloads the model. target must not exist yet."""
    if not bundle.scope_id == spec.scope_id == terms.scope_id == access.scope_id:
        raise PolicyViolation("wrong_scope", "these belong to different customers")
    if spec.digest() != bundle.task_spec_digest:
        raise ContractError("task_changed", "the bundle was tested with another task definition")
    if bundle.evaluation_id is None:
        raise ContractError("incomplete_package", "the bundle names no evaluation")
    missing = [kind for kind in REQUIRED if kind not in {d.kind for d in documents}]
    if missing:
        raise ContractError("incomplete_package", f"missing: {', '.join(missing)}")
    if target.exists():
        raise ContractError("target_exists", str(target))
    weights = _weights(bundle, terms, model_folder, adapter_folder)
    written = [
        *documents,
        Document(Kind.RELEASE, BUNDLE, bundle.model_dump_json(indent=2)),
        Document(Kind.RELEASE, TASK_SPEC, spec.model_dump_json(indent=2)),
        Document(Kind.RELEASE, GUIDE, _guide(bundle, model_folder is not None)),
    ]
    confidential = {p.split(".")[1] for p in access.grants if p.startswith("private.")}
    for document in written:
        _check(document, terms, access, confidential)

    # Built aside and renamed at the end, so a half-written package never looks complete.
    building = target.with_name(target.name + ".partial")
    shutil.rmtree(building, ignore_errors=True)
    kinds: dict[str, Kind] = {}
    for document in written:
        path = _inside(building, document.path)
        if document.path in kinds or document.path == INVENTORY:
            raise ContractError("repeated_file", document.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document.text, encoding="utf-8")
        kinds[document.path] = document.kind
    for name, source in weights.items():
        path = _inside(building, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        kinds[name] = Kind.WEIGHTS
    inventory = Inventory(
        bundle=bundle.digest(),
        scope_id=bundle.scope_id,
        license=bundle.model.license,
        items=tuple(
            Item(
                path=name,
                kind=kind,
                content=file_digest(building / name),
                size=(building / name).stat().st_size,
            )
            for name, kind in sorted(kinds.items())
        ),
        fetch_model=None if model_folder else f"{bundle.model.source}@{bundle.model.revision}",
        left_out=dict(left_out or {}),
        restrictions=terms.restrictions,
        approved_by=terms.approved_by,
    )
    (building / INVENTORY).write_text(inventory.model_dump_json(indent=2), encoding="utf-8")
    verify_package(building)
    building.rename(target)
    return inventory


def _weights(
    bundle: Bundle, terms: ExportTerms, model_folder: Path | None, adapter_folder: Path | None
) -> dict[str, Path]:
    """Only the files the manifests name. Anything else in the folders stays behind."""
    files: dict[str, Path] = {}
    if model_folder is not None:
        if bundle.model.license not in terms.copy_licenses:
            raise PolicyViolation("license_forbids_copy", bundle.model.license)
        bundle.model.verify_files(model_folder)
        files |= {f"{MODEL}/{name}": model_folder / name for name in bundle.model.files}
    elif bundle.model.derived_from is not None:
        raise ContractError("missing_base", "this model was trained here and cannot be downloaded")
    if bundle.adapter is not None:
        if adapter_folder is None:
            raise ContractError("missing_model_file", "the adapter folder")
        bundle.adapter.verify_files(adapter_folder)
        files |= {f"{ADAPTER}/{name}": adapter_folder / name for name in bundle.adapter.files}
    if files and Kind.WEIGHTS not in terms.kinds:
        raise PolicyViolation("export_forbidden", Kind.WEIGHTS)
    return files


def _check(
    document: Document, terms: ExportTerms, access: AccessPolicy, confidential: set[str]
) -> None:
    if document.kind not in terms.kinds:
        raise PolicyViolation("export_forbidden", f"{document.path}: {document.kind}")
    denied = [path for path in document.fields if not access.allows(path, Use.EXPORT)]
    if denied:
        raise PolicyViolation("missing_permission", f"{document.path}: {', '.join(denied)}")
    # Never repeat what was found, only where.
    if _SECRETS.search(document.text):
        raise PolicyViolation("credential_found", document.path)
    for value in _objects(document.text):
        if value.get("record_type") in _RECORDS:
            raise PolicyViolation("customer_record", document.path)
        if confidential & value.keys():
            raise PolicyViolation("private_field", document.path)


def _objects(text: str) -> Iterator[dict[str, Any]]:
    """Every object in a JSON file or in the lines of a JSONL file, at any depth."""
    waiting: list[Any] = []
    try:
        waiting.append(json.loads(text))
    except ValueError:
        for line in text.splitlines():
            try:
                waiting.append(json.loads(line))
            except ValueError:
                continue
    while waiting:
        value = waiting.pop()
        if isinstance(value, dict):
            yield value
            waiting += value.values()
        elif isinstance(value, list):
            waiting += value


def _inside(folder: Path, name: str) -> Path:
    """A package from elsewhere must not name files outside its own folder."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise ContractError("unsafe_path", name)
    return folder / path


def verify_package(folder: Path) -> Inventory:
    """The files must be exactly those of the inventory. More is as wrong as less."""
    inventory = _load(Inventory, folder / INVENTORY)
    listed = {item.path: item for item in inventory.items}
    found = set()
    for place, folders, files in os.walk(folder):
        for name in [*folders, *files]:
            path = Path(place, name)
            if path.is_symlink():
                raise ContractError("unsafe_path", str(path.relative_to(folder)))
        found |= {Path(place, name).relative_to(folder).as_posix() for name in files}
    unlisted = found - listed.keys() - {INVENTORY}
    if unlisted:
        raise ContractError("unlisted_file", ", ".join(sorted(unlisted)))
    for name, item in listed.items():
        path = _inside(folder, name)
        if not path.is_file():
            raise ContractError("missing_file", name)
        if file_digest(path) != item.content:
            raise ContractError("file_changed", name)
    if _load(Bundle, folder / BUNDLE).digest() != inventory.bundle:
        raise ContractError("wrong_bundle", "the inventory describes another release")
    return inventory


@dataclass(frozen=True)
class Restored:
    bundle: Bundle
    spec: TaskSpec
    model_folder: Path
    adapter_folder: Path | None


def restore(folder: Path, environment: dict[str, str], models: Path | None = None) -> Restored:
    """Check a package on the machine that will run it. Uses no network.

    models is where downloaded models are kept, as <source>/<revision>.
    """
    inventory = verify_package(folder)
    bundle, spec = _load(Bundle, folder / BUNDLE), _load(TaskSpec, folder / TASK_SPEC)
    model = folder / MODEL
    if inventory.fetch_model is not None:
        if models is None:
            raise ContractError("missing_base", f"download {inventory.fetch_model} first")
        model = models / bundle.model.source / bundle.model.revision
    if not model.is_dir():
        raise ContractError("missing_base", f"{bundle.model.source}@{bundle.model.revision}")
    adapter = folder / ADAPTER if bundle.adapter is not None else None
    verify_bundle(bundle, spec, environment, model, adapter)
    return Restored(bundle, spec, model, adapter)


def _load(cls: type[C], path: Path) -> C:
    try:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        raise ContractError("unreadable_file", path.name) from None


def _guide(bundle: Bundle, included: bool) -> str:
    model = f"{bundle.model.source}@{bundle.model.revision}"
    get = (
        "The model is included."
        if included
        else f"Download {model} into `models/{bundle.model.source}/{bundle.model.revision}`."
    )
    versions = "\n".join(f"- {name}: {value}" for name, value in bundle.environment.items())
    return f"""# Running this release

Release `{bundle.digest()}`, based on `{model}` ({bundle.model.license}).

1. Run `autonode package <this folder>`. It checks that no file is missing, changed or added.
2. {get}
3. Install what the runtime lock lists. The release was tested with:

{versions}

4. Start the server with `autonode_core.models.serve`, and compare its answers with the reference
   answers before it gets real work.

## Operating it

- **Where it came from:** `inventory.json` lists every file, `bundle.json` the exact versions.
- **Stop automatic training:** `autonode control <journal> <workflow> --set stopped --by <name>
  --reason <why>`. The model in use keeps working.
- **Go back to the earlier release:** serve the earlier package. Keep it until this one has proven
  itself. Work the newer model already did is not undone.
- **A person asks for deletion:** `autonode affected <ledger> <task> --policy <file> --identity
  <name>` lists the datasets, models and releases built on their data. Models built on it must be
  trained again without it.
"""
