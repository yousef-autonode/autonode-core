"""Package 09: the student learns from itself, shown a reviewer's note it will not have later.

First the untrained model solves practice cases with the note in view, which also shows whether the
note helps at all. Then the same model learns to do that without the note. The
jobs self_distill and self_distill_control start it.
"""

from pathlib import Path
from typing import Any

from shared import (
    GPUS,
    ROOT,
    WEIGHTS,
    gpu_name,
    serving,
    training_and_serving,
    wait,
    watched,
    weights,
)
from training_run import app, common, manifest_of, train_and_measure

PRACTICE_CASES = 600
# Below this the note does not help enough to be worth learning from.
ENOUGH_RIGHT = 0.8


def starting_model(start: str | None) -> tuple[Any, Path]:
    from autonode_core.models import ModelManifest, fetch

    if start is None:
        manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
        return manifest, fetch(manifest, WEIGHTS)
    place = WEIGHTS / "candidates" / start
    manifest = ModelManifest.model_validate_json((place / "manifest.json").read_text())
    manifest.verify_files(place / "model")
    return manifest, place / "model"


@app.function(
    image=serving.add_local_python_source("from_notes"), gpu=GPUS, timeout=25 * 60, **common
)
@watched(25 * 60)
def attempt(count: int, bench: str, start: str | None) -> tuple[list[str], list[int]]:
    from autonode_core.contracts.base import digest_of
    from autonode_core.models import Decoding, serve
    from autonode_core.training import Corrected, saved_attempts, teacher_attempts
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.practice import notes_for

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest, folder = starting_model(start)
    family, cases = BENCHES[bench].family, BENCHES[bench].practice(count)
    rounds = [Decoding(), Decoding(temperature=0.7, seed=1), Decoding(temperature=0.7, seed=2)]
    notes = notes_for(cases, family)
    # The folder's name covers everything that decides the attempts.
    asked = {
        "model": manifest.digest(),
        "notes": notes,
        "rounds": [decoding.model_dump() for decoding in rounds],
        "cases": [case.model_dump(mode="json") for case in cases],
    }
    with serve(folder, manifest) as engine:

        def solve(some: Any) -> Any:
            spec, simulator, grader = family.spec(), family.simulator(), family.reward()
            told = Corrected(engine, notes)
            return teacher_attempts(spec, simulator, grader, some, told, rounds)

        place = WEIGHTS / "corrected" / digest_of(asked)[7:19]
        receipts, right = saved_attempts(place, cases, solve, weights.commit)
    return [receipt.model_dump_json() for receipt in receipts], right


@app.function(
    image=training_and_serving.add_local_python_source("from_notes"),
    gpu="A100-80GB",
    timeout=45 * 60,
    **common,
)
@watched(45 * 60)
def learn(
    name: str,
    job_json: str,
    demos: list[dict[str, Any]],
    notes: dict[str, str],
    start: str | None = None,
) -> tuple[dict[str, Any], str]:
    from transformers import AutoTokenizer

    from autonode_core.training import (
        Demonstration,
        SelfDistillationJob,
        decisions,
        export,
        renderer,
        self_distill,
    )

    print(f"started on {gpu_name()}", flush=True)
    weights.reload()
    manifest, folder = starting_model(start)
    job = SelfDistillationJob.model_validate_json(job_json)
    render = renderer(AutoTokenizer.from_pretrained(folder))
    points = []
    for demo in (Demonstration(**fields) for fields in demos):
        note = notes[demo.messages[1]["content"]] if job.corrections else None
        points += decisions(demo, note, render)
    print(f"{len(points)} decisions; the teacher sees:\n{points[2].teacher}", flush=True)
    work = WEIGHTS / "candidates" / name
    metrics = self_distill(job, manifest, folder, points, work)
    exported = export(manifest, folder, work / "adapter", work / "model")
    (work / "manifest.json").write_text(exported.model_dump_json(indent=2))
    weights.commit()
    return metrics, exported.model_dump_json()


def run(
    corrections: bool = True,
    bench: str = "helpdesk",
    start: str | None = None,
    older: dict[str, str] | None = None,
) -> None:
    """Without corrections it is the control: everything else is the same, so what is left is the
    effect of the notes. start names an earlier candidate to go on from, instead of the base."""
    from autonode_core.cli import load_definition
    from autonode_core.contracts import Method, Provenance
    from autonode_core.environments import Receipt
    from autonode_core.models import ModelManifest
    from autonode_core.policy import AccessPolicy
    from autonode_core.store import Ledger
    from autonode_core.training import SelfDistillationJob
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.practice import make_demonstrations, notes_for

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    policy = load_definition(AccessPolicy, ROOT / f"examples/{bench}/access_policy.json")
    base = load_definition(ModelManifest, ROOT / "models/qwen3.5-4b.json")
    if start is not None:
        base = ModelManifest.model_validate_json(manifest_of.remote(start))
    chosen = BENCHES[bench]
    cases = chosen.practice(PRACTICE_CASES)
    lines, right = wait(attempt, attempt.spawn(PRACTICE_CASES, bench, start))
    attempts = {r.case_id: r for r in map(Receipt.model_validate_json, lines)}
    print(f"with the note, right by round: {right} of {len(attempts)}", flush=True)
    if right[0] < ENOUGH_RIGHT * len(attempts):
        raise SystemExit("the note helps too little, so there is nothing reliable to learn")
    made_by = Provenance(source="simulator", producer=f"corrected-{base.digest()[7:19]}")
    with Ledger(output / "ledger.sqlite") as ledger:
        practice = make_demonstrations(
            ledger, policy, output / "rows", 0, attempts, made_by, chosen.family, cases
        )
        job = SelfDistillationJob(
            base=base.digest(),
            dataset_id=practice.dataset.record_id,
            epochs=1,
            corrections=corrections,
        )
        train_and_measure(
            f"self-{job.digest()[7:19]}",
            job,
            practice,
            ledger,
            policy,
            Method.SELF_DISTILLATION,
            made_by,
            {"right_with_note_by_round": right},
            learn,
            (notes_for(cases, chosen.family), start),
            bench,
            older,
        )
