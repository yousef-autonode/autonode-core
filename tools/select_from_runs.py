"""Lets the selector choose between models already trained, from their stored receipts.

Each run's output is in its own folder: <folder>/<run id>/evidence.json. Nothing is trained, so
the only effort is the full one. The cases are the development cases, never the sealed ones.
"""

import json
import sys
from pathlib import Path

from autonode_core.cli import load_definition
from autonode_core.contracts import Method
from autonode_core.environments import Receipt
from autonode_core.evaluation import CaseScore, grade_all
from autonode_core.policy import AcceptancePolicy, AccessPolicy
from autonode_core.selection import (
    EnvironmentEvidence,
    Recipe,
    Supervision,
    TrialPolicy,
    TrialResult,
    eligible,
    select,
)
from autonode_testbench.helpdesk import FinalStateGrader, sentence_of

EXAMPLES = Path(__file__).parent.parent / "examples/helpdesk"
UNTRAINED = "52163013549"
# Run and training seconds. The time spent on earlier attempts at each method is not included.
TRAINED = {"supervised": ("52163013706", 1160.0), "reinforcement": ("52197025710", 7200.0)}
RECIPES = (
    Recipe(name="supervised", stages=(Method.SFT,)),
    Recipe(name="teacher", stages=(Method.DISTILLATION,)),
    Recipe(name="self_distilled", stages=(Method.SELF_DISTILLATION,)),
    Recipe(name="reinforcement", stages=(Method.REINFORCEMENT,)),
)
# No teacher answers and no finished self-distillation were available for this comparison.
EVIDENCE = Supervision(
    demonstrations=3000,
    minimum_demonstrations=100,
    trained_fields=("input.message", "event.tool_call.tool_args", "event.tool_result.result"),
    environment=EnvironmentEvidence(
        reproduces_recordings=True, grader_reliable=True, interactive=True
    ),
)


def load(folder: Path, run: str) -> tuple[str, list[CaseScore], float]:
    sets = json.loads((folder / run / "evidence.json").read_text())
    receipts = [
        Receipt.model_validate_json(line)
        for name in sorted(sets)
        for line in sets[name]["receipts"]
    ]
    summaries = [chosen["summary"] for chosen in sets.values()]
    slowest = max(summary["single_reply_ms_p95"] for summary in summaries)
    return summaries[0]["manifest"], grade_all(FinalStateGrader(), receipts), slowest


class Recorded:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        run, seconds = TRAINED[recipe.name]
        candidate, scores, latency = load(self._folder, run)
        return TrialResult(candidate, scores, latency, seconds)


def main(folder: Path, without: set[str]) -> None:
    acceptance = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json")
    access = load_definition(AccessPolicy, EXAMPLES / "access_policy.json")
    evidence = EVIDENCE.model_copy(
        update={"demonstrations": 0} if "demonstrations" in without else {}
    )
    decision = select(
        eligible(RECIPES, evidence, access),
        load(folder, UNTRAINED)[1],
        Recorded(folder),
        acceptance,
        TrialPolicy(efforts=(1,), compute_per_trial=3 * 3600, total_compute=12 * 3600),
        # Cases that share a sentence are solved or missed together.
        family_of=lambda score: sentence_of(score.case_id),
    )
    print(decision.model_dump_json(indent=2))
    print("decision", decision.digest())


if __name__ == "__main__":
    main(Path(sys.argv[1]), set(sys.argv[2:]))
