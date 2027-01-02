"""One comparison on FinBalance: the untrained model, one that learned from right entries, and one
that also practised. Core's own cycle does it, from gathering to the exam, and releases nothing.

Only two of its steps are replaced, because there is no live work to learn from: what the model
gets wrong is measured on the exam, and the ledger is the benchmark's own, so nothing has to be
compared with recordings of it.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autonode_core import live
from autonode_core.cli import load_definition
from autonode_core.continual import Cycle
from autonode_core.continual.cycle import Curated, Diagnosed, Selected
from autonode_core.continual.journal import Frozen
from autonode_core.continual.remote import Always, Permit
from autonode_core.contracts import Method
from autonode_core.environments import Case, Receipt
from autonode_core.evaluation import CaseScore, grade_all
from autonode_core.live import Keeping, View
from autonode_core.loop import Deployment, Platform, Steps, Workflow
from autonode_core.loop.steps import RECIPES, Material
from autonode_core.models import ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy
from autonode_core.selection import Supervision, TrialPolicy
from autonode_core.selection.diagnose import NextStep
from autonode_core.selection.eligible import EnvironmentEvidence
from autonode_testbench import finbalance_cases
from autonode_testbench.finbalance import WORKFLOW
from autonode_testbench.finbalance_cases import EXAM
from autonode_testbench.full_cycle import plan

EXAMPLES = Path(__file__).parents[2] / "examples" / "finbalance"
# Practice alone can be added here.
TRIED = ("supervised", "supervised_then_practice")
SETTINGS: dict[Method, dict[str, Any]] = {
    Method.SFT: {"epochs": 1, "accumulate": 8},
    Method.REINFORCEMENT: {"attempts": 8, "cases_per_step": 4},
}


class Comparison(Steps):
    """Measures the exam before anything is trained, and every trained model on it afterwards. The
    choice between them is made on other cases, before any of them has seen the exam."""

    recipes = tuple(one for one in RECIPES if one.name in TRIED)

    def _exam(self, model: str) -> dict[str, tuple[list[CaseScore], list[Receipt]]]:
        found = {}
        for name, cases in self.deployment.usable(EXAM).items():
            # One set at a time, as the exam itself does it, so that nothing is done twice.
            scores, receipts, _ = self.deployment.measured(model, {name: cases}, self._permit)
            found[name] = scores, receipts
        return found

    def diagnose(self, key: str, data: Curated, frozen: Frozen, permit: Permit) -> Diagnosed:
        self._permit = permit
        scores = [s for found, _ in self._exam(self._parent_model()).values() for s in found]
        right = sum(score.success for score in scores)
        live.thing("step", "diagnose", failures=len(scores) - right)
        reason = f"untrained, it closes {right} of {len(scores)} periods without a mistake"
        return Diagnosed(next_step=NextStep.TRAIN, reason=reason)

    def evidence(self, material: Material) -> tuple[Supervision, float]:
        known = Supervision(
            demonstrations=len(material.answers),
            minimum_demonstrations=self.plan.minimum_examples,
            trained_fields=self._shown(),
            environment=EnvironmentEvidence(
                # The ledger is arithmetic. Every published balance sheet was recalculated with it.
                reproduces_recordings=True,
                grader_reliable=self._graders_agree(material),
                interactive=True,
            ),
        )
        return known, 0.0

    def _graders_agree(self, material: Material) -> bool:
        receipts = [one.answer for one in material.worked]
        return all(
            a.success and b.success
            for a, b in zip(
                grade_all(WORKFLOW.grader, receipts),
                grade_all(WORKFLOW.reward, receipts),
                strict=True,
            )
        )

    def select(self, key: str, data: Curated, maximum_compute: float, permit: Permit) -> Selected:
        chosen = super().select(key, data, maximum_compute, permit)
        for model in self.trained().values():
            self._exam(model)
        return chosen

    def decision(self) -> dict[str, Any]:
        found = list(self.deployment.folder.glob(self._decision("*")))
        return json.loads(found[0].read_text()) if found else {"trials": []}

    def trained(self) -> dict[str, str]:
        """The model that each recipe led to."""
        return {
            trial["recipe"]: self.deployment.model(trial["candidate"])[0]
            for trial in self.decision()["trials"]
            if trial["candidate"]
        }


def prepare(
    folder: Path,
    platform: Platform,
    base: ModelManifest,
    environment: Mapping[str, str],
    workflow: Workflow = WORKFLOW,
    exams: Path | None = None,
    trials: TrialPolicy | None = None,
    settings: Mapping[Method, Mapping[str, Any]] = SETTINGS,
    practice: int = 3000,
    practice_steps: int = 100,
) -> Deployment:
    desk = Deployment(
        folder,
        platform,
        "finbalance",
        workflow,
        load_definition(AccessPolicy, EXAMPLES / "access_policy.json"),
        load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json"),
        base,
        dict(environment),
        plan(
            trials or TrialPolicy(efforts=(1,), compute_per_trial=13_500, total_compute=27_000),
            preparation=0,
            causes=None,
            settings=settings,
            practice=practice,
            reinforcement_steps=practice_steps,
            minimum_groups=1,
        ),
        exams or finbalance_cases.HOME / "exams",
    )
    # So that the whole run can be played back later.
    desk.sheets = Keeping(desk.sheets, folder / "live-history")
    return desk


def compare(desk: Deployment) -> tuple[Cycle, dict[str, Any]]:
    """Runs it, or carries on, and writes results.json for the report."""
    steps = Comparison(desk)
    open_one = desk.folder / "frozen.json"
    if not open_one.exists():
        open_one.write_text(desk.freeze("a comparison on a public benchmark").model_dump_json())
    frozen = Frozen.model_validate_json(open_one.read_text())
    ended = desk.run(frozen, steps, steps.maximum_compute)
    # The cycle is over, and with it its permission. What follows only reads what was measured.
    steps._permit = Always()
    models = {"untrained": desk.base_name, **steps.trained()}
    found = {name: steps._exam(model) for name, model in models.items()}
    told = {
        "ended": {"ending": ended.ending, "reason": ended.reason},
        "models": models,
        "decision": steps.decision(),
        "cost": _cost(desk, frozen.cycle_id),
        "scores": {name: results(sets) for name, sets in found.items()},
    }
    path = desk.folder / "results.json"
    path.write_text(json.dumps(told, indent=2, default=str), encoding="utf-8")
    questions = {c.case_id: c for cases in desk.usable(EXAM).values() for c in cases}
    with (desk.folder / "answers.jsonl").open("w", encoding="utf-8") as lines:
        for case_id, case in questions.items():
            row = {"case": case_id, **before_and_after(case, found)}
            lines.write(json.dumps(row, ensure_ascii=False) + "\n")
    return ended, told


def _cost(desk: Deployment, cycle: str) -> dict[str, Any] | None:
    """What the live page shows at the end, which is an estimate from the prices of the cards."""
    run = View(desk.sheets).run(cycle)
    if run is None:
        return None
    kept = ("name", "trial", "state", "began", "ended", "dollars", "problem")
    jobs = [{name: job.get(name) for name in kept} for job in run["jobs"]]
    return {name: run.get(name) for name in ("began", "ended", "dollars")} | {"jobs": jobs}


Found = Mapping[str, tuple[Sequence[CaseScore], Sequence[Receipt]]]


def results(sets: Found) -> dict[str, Any]:
    """The scores of one model, in all and for each kind of case."""
    rows = [
        (score, receipt)
        for scores, receipts in sets.values()
        for score, receipt in zip(scores, receipts, strict=True)
    ]
    kinds = sorted({kind for score, _ in rows for kind in score.slices})
    by_kind = {kind: [row for row in rows if kind in row[0].slices] for kind in kinds}
    by_set = {
        name: [*zip(scores, receipts, strict=True)] for name, (scores, receipts) in sets.items()
    }
    return {name: _summed(of) for name, of in {"all": rows, **by_set, **by_kind}.items()}


def _summed(rows: Sequence[tuple[CaseScore, Receipt]]) -> dict[str, Any]:
    total = Counter[str]()
    for score, receipt in rows:
        made, right = receipt.final_state, receipt.expected_state
        filed, wanted = bool(made["entries"]), bool(right["entries"])
        total += Counter(
            {
                "cases": 1,
                "right": int(score.success),
                "nothing_filed": int(not filed and not made["contradictions"]),
                "missed_contradictions": int(filed and not wanted),
                "false_alarms": int(bool(made["contradictions"]) and wanted),
                "invalid": int(score.invalid),
            }
        )
    points = sum(score.points or 0 for score, _ in rows) / max(len(rows), 1)
    # Counted zeros are left out of a sum of counters, but a report needs them.
    names = "cases right nothing_filed missed_contradictions false_alarms invalid".split()
    return {**{name: total[name] for name in names}, "points": round(points, 4)}


def before_and_after(case: Case, found: Mapping[str, Found]) -> dict[str, Any]:
    """A question of the exam, the right answer, and what every model answered."""
    answers = {}
    for name, sets in found.items():
        for scores, receipts in sets.values():
            for score, receipt in zip(scores, receipts, strict=True):
                if receipt.case_id == case.case_id:
                    answers[name] = {
                        "right": score.success,
                        "points": score.points,
                        "steps": [step.model_dump(mode="json") for step in receipt.steps],
                        "said": receipt.final_message,
                    }
    right = {name: case.expected_state[name] for name in ("entries", "contradictions")}
    return {"kinds": case.slices, "question": case.inputs, "right": right, "answers": answers}
