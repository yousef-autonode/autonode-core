"""Package 08, step 3: the teacher scores the student's own words one by one. Costs about $3.

It starts from the situations in the teacher's attempts that jobs/distill.py collected. The teacher
follows the ordinary instructions here, so it can teach no more than it does without extra help.
"""

from pathlib import Path
from typing import Any

from shared import ROOT, WEIGHTS, gpu_name, python, training, wait, watched, weights, with_engine
from teacher_run import PRACTICE_CASES, TEACHER_PATH, asked
from training_run import app, common, train_and_measure

# Enough for about 1,200 decisions.
LESSON_CASES = 300


@app.function(
    image=with_engine(python.pip_install("pydantic>=2.11,<3")).add_local_python_source(
        "teacher_run"
    ),
    timeout=10 * 60,
    **common,
)
def stored(folder: str) -> tuple[list[str], list[int]]:
    """The teacher's attempts, without starting the teacher."""
    from autonode_core.training import saved_attempts
    from autonode_testbench.practice import practice_cases

    weights.reload()

    def missing(_: Any) -> Any:
        raise RuntimeError("run jobs/distill.py first")

    cases = practice_cases(PRACTICE_CASES)
    receipts, right = saved_attempts(WEIGHTS / "teacher" / folder, cases, missing, lambda: None)
    return [receipt.model_dump_json() for receipt in receipts], right


@app.function(
    image=training.add_local_file(ROOT / TEACHER_PATH, "/app/teacher.json").add_local_python_source(
        "teacher_run", "distill_tokens"
    ),
    gpu=["A100-80GB", "H100"],
    timeout=85 * 60,
    **common,
)
@watched(85 * 60)
def learn(name: str, job_json: str, demos: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    from transformers import AutoTokenizer

    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import (
        Demonstration,
        TokenDistillationJob,
        decisions,
        distill_tokens,
        export,
        renderer,
    )

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    teacher = ModelManifest.model_validate_json(Path("/app/teacher.json").read_text())
    job = TokenDistillationJob.model_validate_json(job_json)
    folder = fetch(manifest, WEIGHTS)
    render = renderer(AutoTokenizer.from_pretrained(folder))
    points = [
        point for fields in demos for point in decisions(Demonstration(**fields), None, render)
    ]
    print(f"{len(points)} decisions", flush=True)
    work = WEIGHTS / "candidates" / name
    # Every file of the teacher was checked when jobs/qualify_teacher.py downloaded it.
    pair = (manifest, folder), (teacher, WEIGHTS / teacher.source / teacher.revision)
    metrics = distill_tokens(job, *pair, points, work)
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


@app.local_entrypoint()
def main() -> None:
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method, Provenance
    from autonode_core.contracts.base import digest_of
    from autonode_core.environments import Receipt
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import TokenDistillationJob
    from autonode_testbench.practice import make_demonstrations, practice_cases

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    teacher = load_definition(ModelManifest, ROOT / TEACHER_PATH)
    question = asked(practice_cases(PRACTICE_CASES), teacher.digest())
    lines, _ = wait(stored, stored.spawn(digest_of(question)[7:19]))
    attempts = {r.case_id: r for r in map(Receipt.model_validate_json, lines)}
    made_by = Provenance(source="simulator", producer=f"teacher-{teacher.digest()[7:19]}")
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(
            ledger, policy, output / "rows", LESSON_CASES, attempts, made_by
        )
        job = TokenDistillationJob(
            base=base.digest(),
            teacher=teacher.digest(),
            dataset_id=practice.dataset.record_id,
            epochs=1,
            max_minutes=60,
        )
        train_and_measure(
            f"tokens-{job.digest()[7:19]}",
            job,
            practice,
            ledger,
            policy,
            Method.DISTILLATION,
            made_by,
            {"teacher": question},
            learn,
        )
