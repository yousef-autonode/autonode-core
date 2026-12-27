"""Package 08: the student learns from the teacher's own answers, with no scripted expert.

The teacher's attempts at practice cases are kept on the volume, so a repeat does not pay again.
Costs about $3 for the student, plus at most about $4 for the teacher.
"""

from pathlib import Path
from typing import Any

from shared import ROOT, WEIGHTS, gpu_name, serving, wait, weights
from training_run import app, train_and_measure

PRACTICE_CASES = 3000
TEACHER_PATH = "models/qwen3.8-27b.json"
# Told to the teacher only. The student has to learn to do this without being asked.
TEACHER_INSTRUCTIONS = (
    "Before you change a record, order something or close a request, write one short sentence "
    "that says what is asked for, whose record it would change, and who sent the request."
)
# The first try is the teacher's best guess. Only failed cases are tried again.
RETRY_SEEDS = (1, 2)


def rounds() -> list[Any]:
    from autonode_core.models import Decoding

    return [Decoding(), *(Decoding(temperature=0.7, seed=seed) for seed in RETRY_SEEDS)]


@app.function(
    image=serving.add_local_file(ROOT / TEACHER_PATH, "/app/teacher.json").add_local_python_source(
        "distill"
    ),
    gpu=["A100-80GB", "H100"],
    volumes={str(WEIGHTS): weights},
    timeout=100 * 60,
    max_containers=1,
    retries=0,
)
def collect(name: str) -> tuple[list[str], list[int]]:
    import json

    from autonode_core.models import ModelManifest, serve
    from autonode_core.training import Instructed, teacher_attempts
    from autonode_testbench.helpdesk import FinalStateGrader, HelpdeskSimulator, task_spec
    from autonode_testbench.practice import practice_cases

    saved = WEIGHTS / "teacher" / f"{name}.json"
    weights.reload()
    if saved.exists():
        stored = json.loads(saved.read_text())
        return stored["receipts"], stored["right"]
    print(f"started on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/teacher.json").read_text())
    # Every file was checked when jobs/qualify_teacher.py downloaded it.
    folder = WEIGHTS / manifest.source / manifest.revision
    with serve(folder, manifest, timeout_seconds=600) as engine:
        receipts, right = teacher_attempts(
            task_spec(),
            HelpdeskSimulator(),
            FinalStateGrader(),
            practice_cases(PRACTICE_CASES),
            Instructed(engine, TEACHER_INSTRUCTIONS),
            rounds(),
            parallel=64,
        )
    lines = [receipt.model_dump_json() for receipt in receipts]
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps({"receipts": lines, "right": right}))
    weights.commit()
    return lines, right


@app.local_entrypoint()
def main() -> None:
    from collections import Counter

    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method, Provenance
    from autonode_core.contracts.base import digest_of
    from autonode_core.environments import Receipt
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import TrainingJob
    from autonode_testbench.practice import make_demonstrations, practice_cases

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    teacher = load_definition(ModelManifest, ROOT / TEACHER_PATH)
    asked = {
        "teacher": teacher.digest(),
        "instructions": TEACHER_INSTRUCTIONS,
        "rounds": [decoding.model_dump() for decoding in rounds()],
        "cases": digest_of(
            [case.model_dump(mode="json") for case in practice_cases(PRACTICE_CASES)]
        ),
    }
    lines, right = wait(collect, collect.spawn(digest_of(asked)[7:19]))
    attempts = {r.case_id: r for r in map(Receipt.model_validate_json, lines)}
    print(f"teacher solved {right} of {len(attempts)}, round by round", flush=True)
    made_by = Provenance(source="simulator", producer=f"teacher-{teacher.digest()[7:19]}")
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(
            ledger, policy, output / "rows", PRACTICE_CASES, attempts, made_by
        )
        said = Counter(
            next((s.action.text for s in r.steps if s.action.text), "")[:160]
            for r in list(attempts.values())[:8]
        )
        print("what the teacher writes first:", *said, sep="\n  ", flush=True)
        job = TrainingJob(base=base.digest(), dataset_id=practice.dataset.record_id, epochs=1)
        train_and_measure(
            f"distill-{job.digest()[7:19]}",
            job,
            practice,
            ledger,
            policy,
            Method.DISTILLATION,
            made_by,
            {"teacher": asked, "teacher_right_by_round": right},
        )
