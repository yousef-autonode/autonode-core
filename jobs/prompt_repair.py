"""How far better instructions get the untrained model, before any training. Costs about $1.50.

This is the strong prompt that every trained model should beat.
"""

from pathlib import Path
from typing import Any

import modal
from shared import GPUS, ROOT, WEIGHTS, gpu_name, save_output, serving, wait, watched, weights

app = modal.App("autonode-prompt-repair")
image = serving.add_local_dir(ROOT / "examples", "/app/examples")
TUNING_CASES = 200
# As it is, by hand and three rounds of three.
TRIED = 11
TIMED_CASES = 60


@app.function(
    image=image,
    gpu=GPUS,
    volumes={str(WEIGHTS): weights},
    timeout=80 * 60,
    max_containers=1,
    retries=0,
)
@watched(80 * 60)
def search() -> dict[str, Any]:
    from autonode_core import progress
    from autonode_core.cli import load_definition
    from autonode_core.evaluation import CaseScore, compare, grade_all, judge
    from autonode_core.models import ALONE, Decoding, ModelManifest, fetch, run_cases, serve
    from autonode_core.policy import AcceptancePolicy, AccessPolicy
    from autonode_core.selection import Repair, Tried, Writer, repair
    from autonode_core.workflows import TaskSpec
    from autonode_testbench.full_cycle import ADVICE
    from autonode_testbench.helpdesk import HELPDESK, sentence_of
    from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED
    from autonode_testbench.practice import practice_cases

    print(f"started on {gpu_name()}", flush=True)
    examples = Path("/app/examples/helpdesk")
    acceptance = load_definition(AcceptancePolicy, examples / "acceptance_policy.json")
    access = load_definition(AccessPolicy, examples / "access_policy.json")
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    spec, tuning_cases = HELPDESK.spec(), practice_cases(TUNING_CASES)
    proof_sets = {"standard": DEVELOPMENT.cases(), "reworded": DEVELOPMENT_REWORDED.cases()}
    advice: dict[str, str] = {}
    evidence: dict[str, Any] = {}

    # Each proof is done before and after. What the writer needs comes on top.
    proofs = sum(len(cases) + ALONE * TIMED_CASES for cases in proof_sets.values())
    progress.expect(TRIED * TUNING_CASES + 2 * proofs)

    with serve(folder, manifest, 32768, timeout_seconds=600) as engine:

        def attempt(changed: TaskSpec, cases: list[Any], timed: int) -> Tried:
            advice[changed.digest()] = changed.instructions.removeprefix(spec.instructions).strip()
            run = run_cases(changed, HELPDESK.simulator(), cases, engine, Decoding())
            scores = grade_all(HELPDESK.grader(), run.receipts)
            slowest = 0.0
            if timed:
                few = cases[:timed]
                one = run_cases(changed, HELPDESK.simulator(), few, engine, Decoding(), parallel=1)
                slowest = one.latency_ms(0.95)
            return Tried(scores, run.receipts, slowest)

        def tuning(changed: TaskSpec) -> Tried:
            tried = attempt(changed, tuning_cases, 0)
            right = sum(s.success and not s.errors for s in tried.scores)
            print(f"{right} of {len(tuning_cases)}: {advice[changed.digest()]!r}", flush=True)
            return tried

        def proof(name: str) -> Any:
            def run(changed: TaskSpec) -> Tried:
                tried = attempt(changed, proof_sets[name], TIMED_CASES)
                which = "repaired" if advice[changed.digest()] else "as it was"
                evidence[f"{name}, {which}"] = {
                    "right": sum(s.success for s in tried.scores),
                    "errors": sum(bool(s.errors) for s in tried.scores),
                    "ms": round(tried.latency_ms),
                    "receipts": [receipt.model_dump_json() for receipt in tried.receipts],
                }
                numbers = {k: v for k, v in evidence[f"{name}, {which}"].items() if k != "receipts"}
                print(f"proof, {name}, {which}: {numbers}", flush=True)
                return tried

            return run

        def together(score: CaseScore) -> str:
            return sentence_of(score.case_id)

        writer = Writer(
            engine,
            access,
            ("input.message", "event.tool_call.tool_args", "event.tool_result.result"),
            {case.case_id: case.inputs for case in tuning_cases},
        )
        by_hand = [Repair(name="by_hand", advice=ADVICE.strip())]
        found = repair(
            spec, by_hand, tuning, proof("standard"), acceptance, suggest=writer, rounds=3
        )
        summary: dict[str, Any] = {
            "chosen": found.repair.model_dump() if found.repair else None,
            "tuning": found.tuning,
            "standard": {"accepted": found.accepted, "reasons": found.reasons},
        }
        if found.repair is not None:
            # The choice is made. This only proves the same one on other wording.
            run = proof("reworded")
            before, after = run(spec), run(found.repair.apply(spec))
            gained = compare(before.scores, after.scores, acceptance.confidence, family_of=together)
            verdict = judge(acceptance, gained, after.latency_ms)
            summary["reworded"] = {"accepted": verdict.accepted, "reasons": verdict.reasons}
    numbers = {k: {n: x for n, x in v.items() if n != "receipts"} for k, v in evidence.items()}
    return {"summary": {**summary, "proof": numbers}, "evidence": evidence}


@app.local_entrypoint()
def main() -> None:
    found = wait(search, search.spawn())
    lines = [line for part in found["evidence"].values() for line in part["receipts"]]
    save_output(found["summary"], lines, found["evidence"])
