"""Package 08: the student learns from the teacher's own answers, with no scripted expert.

The teacher's attempts are kept on the volume every 150 cases, so a run cut short can continue.
Costs about $3 for the student, plus about $2.50 for the teacher.
"""

from pathlib import Path
from typing import Any

from shared import ROOT, WEIGHTS, gpu_name, serving, wait, watched, weights
from teacher_run import PRACTICE_CASES, TEACHER_INSTRUCTIONS, TEACHER_PATH, asked, rounds
from training_run import app, train_and_measure


@app.function(
    image=serving.add_local_file(ROOT / TEACHER_PATH, "/app/teacher.json").add_local_python_source(
        "teacher_run"
    ),
    gpu=["A100-80GB", "H100"],
    volumes={str(WEIGHTS): weights},
    timeout=100 * 60,
    max_containers=1,
    retries=0,
)
@watched(100 * 60)
def collect(name: str) -> tuple[list[str], list[int]]:
    from autonode_core.models import ModelManifest, serve
    from autonode_core.training import Instructed, saved_attempts, teacher_attempts
    from autonode_testbench.helpdesk import FinalStateGrader, HelpdeskSimulator, task_spec
    from autonode_testbench.practice import practice_cases

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest = ModelManifest.model_validate_json(Path("/app/teacher.json").read_text())
    # Every file was checked when jobs/qualify_teacher.py downloaded it.
    folder = WEIGHTS / manifest.source / manifest.revision
    with serve(folder, manifest, timeout_seconds=600) as engine:
        told = Instructed(engine, TEACHER_INSTRUCTIONS)

        def attempt(cases: Any) -> Any:
            spec, simulator, grader = task_spec(), HelpdeskSimulator(), FinalStateGrader()
            return teacher_attempts(spec, simulator, grader, cases, told, rounds(), parallel=64)

        place = WEIGHTS / "teacher" / name
        cases = practice_cases(PRACTICE_CASES)
        receipts, right = saved_attempts(place, cases, attempt, weights.commit)
    return [receipt.model_dump_json() for receipt in receipts], right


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
    question = asked(practice_cases(PRACTICE_CASES), teacher.digest())
    lines, right = wait(collect, collect.spawn(digest_of(question)[7:19]))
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
            {"teacher": question, "teacher_right_by_round": right},
        )
