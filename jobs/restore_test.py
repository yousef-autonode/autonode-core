"""Packs the accepted model, then runs the package on a machine that has nothing else.

The second machine cannot see our model storage and has no network. Its answers must match.
Costs at most about $1.50. The package stays in our own storage: a rehearsal, not a delivery.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import modal
from shared import ROOT, WEIGHTS, gpu_name, save_output, serving, wait, watched, weights

CANDIDATE = "sft-1a38a3a33f35"
# The final comparison this model passed, from docs/results.md.
EVALUATION = {
    "evaluation_id": "release-test-52170561819",
    "candidate": CANDIDATE,
    "accepted": True,
    "standard": {"cases": 600, "untrained": 325, "trained": 600},
    "reworded": {"cases": 1200, "untrained": 694, "trained": 1198},
}
PINNED = ("vllm", "torch", "transformers")
DELIVERY = Path("/delivery")
QUESTIONS = 100

app = modal.App("autonode-restore-test")
delivery = modal.Volume.from_name("autonode-delivery", create_if_missing=True)
image = serving.add_local_dir(ROOT / "examples", "/app/examples")


def versions() -> dict[str, str]:
    from importlib.metadata import version

    return {name: version(name) for name in PINNED}


def pack(home: Path, target: Path, environment: dict[str, str], lock: str, engine: Any) -> Any:
    """engine serves the model in home, to record its answers to known questions."""
    from autonode_core.cli import load_definition
    from autonode_core.models import Decoding, ModelManifest, opening_messages, tool_definitions
    from autonode_core.policy import AcceptancePolicy, AccessPolicy
    from autonode_core.portability import (
        Document,
        ExportTerms,
        Kind,
        build_package,
        record_references,
    )
    from autonode_core.release import Bundle
    from autonode_testbench.helpdesk import task_spec
    from autonode_testbench.measure import DEVELOPMENT_REWORDED

    examples = next(p for p in (Path("/app/examples"), ROOT / "examples") if p.is_dir())
    access = load_definition(AccessPolicy, examples / "helpdesk/access_policy.json")
    marks = load_definition(AcceptancePolicy, examples / "helpdesk/acceptance_policy.json")
    spec, decoding = task_spec(), Decoding()
    cases = DEVELOPMENT_REWORDED.cases()[:QUESTIONS]
    task = spec.public_view()
    prompts = [opening_messages(task, case.inputs) for case in cases]
    known = record_references(engine, prompts, tool_definitions(task), decoding)
    bundle = Bundle(
        scope_id=spec.scope_id,
        model=load_definition(ModelManifest, home / "manifest.json"),
        task_spec_digest=spec.digest(),
        decoding=decoding,
        environment=environment,
        evaluation_id=str(EVALUATION["evaluation_id"]),
    )
    documents = [
        Document(Kind.ACCEPTANCE_POLICY, "acceptance_policy.json", marks.model_dump_json(indent=2)),
        Document(Kind.EVALUATION, "evidence/evaluation.json", json.dumps(EVALUATION, indent=2)),
        Document(Kind.RUNTIME_LOCK, "requirements.lock", lock),
        # Made-up requests, so no customer field needs an export permission.
        Document(
            Kind.REFERENCES,
            "references.jsonl",
            "\n".join(reference.model_dump_json() for reference in known) + "\n",
        ),
    ]
    terms = ExportTerms(
        scope_id=spec.scope_id,
        kinds=frozenset(Kind),
        copy_licenses=frozenset({"apache-2.0"}),
        restrictions=("A rehearsal. Nobody has approved handing this package over.",),
        approved_by="rehearsal-only",
    )
    return build_package(target, bundle, spec, documents, terms, access, home / "model")


@app.function(
    image=image,
    gpu="A10",
    volumes={str(WEIGHTS): weights, str(DELIVERY): delivery},
    timeout=40 * 60,
    max_containers=1,
    retries=0,
)
@watched(40 * 60)
def build(name: str) -> dict[str, Any]:
    import subprocess
    import sys

    from autonode_core.models import ModelManifest, serve

    print(f"started on {gpu_name()}", flush=True)
    home = WEIGHTS / "candidates" / CANDIDATE
    manifest = ModelManifest.model_validate_json((home / "manifest.json").read_text())
    freeze = [sys.executable, "-m", "pip", "freeze"]
    lock = subprocess.run(freeze, check=True, capture_output=True, text=True).stdout
    made = Path("/tmp") / name
    with serve(home / "model", manifest) as engine:
        inventory = pack(home, made, versions(), lock, engine)
    shutil.copytree(made, DELIVERY / name)
    delivery.commit()
    return {
        "gpu": gpu_name(),
        "files": len(inventory.items),
        "gigabytes": round(sum(item.size for item in inventory.items) / 1e9, 2),
        "release": inventory.bundle,
    }


@app.function(
    image=image,
    # Another card first: a customer's will rarely be the one we tested on.
    gpu=["L4", "A10"],
    volumes={str(DELIVERY): delivery},
    block_network=True,
    timeout=60 * 60,
    max_containers=1,
    retries=0,
)
@watched(60 * 60)
def run_elsewhere(name: str) -> dict[str, Any]:
    import os
    import socket

    # Otherwise the server first tries the network, and waits for it.
    os.environ |= {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
    from autonode_core import progress
    from autonode_core.errors import AutoNodeError
    from autonode_core.models import serve
    from autonode_core.portability import Reference, check_references, restore
    from autonode_testbench.measure import DEVELOPMENT, measure, work_in

    print(f"started on {gpu_name()}", flush=True)
    delivery.reload()
    package = DELIVERY / name
    found: dict[str, Any] = {"gpu": gpu_name(), "our_storage_visible": WEIGHTS.exists()}
    try:
        socket.create_connection(("huggingface.co", 443), timeout=5).close()
        found["network"] = True
    except OSError:
        found["network"] = False
    try:
        restore(package, versions() | {"vllm": "0.0.0"})
        found["wrong_version"] = "accepted"
    except AutoNodeError as error:
        found["wrong_version"] = str(error)

    restored = restore(package, versions())
    lines = (package / "references.jsonl").read_text().splitlines()
    known = [Reference.model_validate_json(line) for line in lines]
    with serve(restored.model_folder, restored.bundle.model) as engine:
        parity = check_references(engine, known, restored.bundle.decoding)
        found["references"] = vars(parity)
        print(found, flush=True)
        progress.expect(work_in([DEVELOPMENT]))
        done = measure(engine, DEVELOPMENT, restored.bundle.decoding)
    found["development"] = done.summary
    print(found["development"]["success"], flush=True)
    # A large result cannot leave a machine without a network, so the receipts go to the volume.
    lines = [receipt.model_dump_json() for receipt in done.receipts]
    (DELIVERY / f"{name}.receipts.jsonl").write_text("\n".join(lines))
    delivery.commit()
    return found


@app.local_entrypoint()
def main() -> None:
    from datetime import UTC, datetime

    name = f"{CANDIDATE}-{datetime.now(UTC):%Y%m%d%H%M%S}"
    built = wait(build, build.spawn(name))
    print("packed", built, flush=True)
    found = wait(run_elsewhere, run_elsewhere.spawn(name))
    receipts = b"".join(delivery.read_file(f"{name}.receipts.jsonl")).decode().splitlines()
    save_output({"package": name, "built": built, "elsewhere": found}, receipts)
