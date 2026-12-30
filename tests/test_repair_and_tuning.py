from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from test_selection import ACCEPTANCE, SFT, scores

from autonode_core.contracts import Method
from autonode_core.environments import AttemptStatus, Receipt
from autonode_core.errors import ContractError
from autonode_core.models import Decoding, Generation
from autonode_core.policy import AccessPolicy
from autonode_core.selection import (
    AtOnce,
    Options,
    Range,
    Recipe,
    Repair,
    RepairResult,
    TrialFailed,
    TrialResult,
    Tried,
    TuningPolicy,
    Writer,
    repair,
    tune,
)
from autonode_core.workflows import TaskSpec
from autonode_testbench.helpdesk import task_spec

SPEC = task_spec()
FIELDS = ("input.message", "event.tool_call.tool_args", "event.tool_result.result")


def receipt(name: str) -> Receipt:
    return Receipt(
        case_id=name,
        family=name,
        slices=(),
        environment="e",
        spec_digest="d",
        initial_digest="d",
        steps=(),
        final_message="done",
        status=AttemptStatus.FINISHED,
        final_state={"secret": "final"},
        expected_state={"secret": "answer"},
    )


@dataclass
class Workflow:
    """Solves as many cases as the best advice in its instructions allows."""

    prefix: str
    right: dict[str, int]
    errors: dict[str, int] = field(default_factory=dict)
    ran: list[str] = field(default_factory=list)

    def __call__(self, spec: TaskSpec) -> Tried:
        text = spec.instructions + "".join(tool.description for tool in spec.tools)
        used = [name for name in self.right if name and name in text]
        self.ran.append("+".join(used))
        name = max(used, key=lambda n: self.right[n], default="")
        found = [
            s.model_copy(update={"case_id": self.prefix + s.case_id})
            for s in scores(self.right[name], self.errors.get(name, 0))
        ]
        return Tried(found, [receipt(s.case_id) for s in found], 500)


def fix(tuning: dict[str, int], proof: dict[str, int], *names: str, **about: Any) -> RepairResult:
    errors = about.pop("errors", {})
    return repair(
        SPEC,
        [Repair(name=name.lower(), advice=name) for name in names],
        Workflow("t", tuning),
        Workflow("p", proof, errors),
        ACCEPTANCE,
        **about,
    )


def test_the_best_repair_is_proven_on_other_cases() -> None:
    found = fix({"": 100, "GOOD": 160, "FAIR": 120}, {"": 100, "GOOD": 150}, "GOOD", "FAIR")
    assert found.repair is not None and found.repair.name == "good" and found.accepted
    assert found.tuning == {"": 0.5, "good": 0.8, "fair": 0.6}
    assert found.proof is not None and found.proof.gain == 0.25


def test_a_repair_that_only_fits_the_tuning_cases_is_not_accepted() -> None:
    found = fix({"": 100, "GOOD": 160}, {"": 100, "GOOD": 104}, "GOOD")
    assert found.repair is not None and not found.accepted
    assert "gain not proven" in found.reasons[0]

    # Solving more with serious errors is no better in the first place.
    def careless(spec: TaskSpec) -> Tried:
        tried = Workflow("t", {"": 100, "GOOD": 160})(spec)
        if spec == SPEC:
            return tried
        wrong = {"errors": ("unauthorised_change",)}
        return replace(tried, scores=[s.model_copy(update=wrong) for s in tried.scores])

    proof = Workflow("p", {"": 100, "GOOD": 160})
    found = repair(SPEC, [Repair(name="good", advice="GOOD")], careless, proof, ACCEPTANCE)
    assert found.repair is None and not proof.ran
    found = fix({"": 100, "GOOD": 160}, {"": 100, "GOOD": 160}, "GOOD", errors={"GOOD": 5})
    assert not found.accepted and "critical" in found.reasons[0]


def test_without_a_better_one_nothing_changes_and_the_proof_stays_unused() -> None:
    proof = Workflow("p", {"": 100})
    options = [Repair(name="same", advice="SAME")]
    found = repair(SPEC, options, Workflow("t", {"": 100, "SAME": 100}), proof, ACCEPTANCE)
    assert (found.repair, found.accepted, proof.ran) == (None, False, [])


def test_proof_on_the_tuning_cases_is_refused() -> None:
    work = Workflow("t", {"": 100, "GOOD": 160})
    with pytest.raises(ContractError, match="not_independent"):
        repair(SPEC, [Repair(name="good", advice="GOOD")], work, work, ACCEPTANCE)


def test_two_repairs_with_one_name_are_refused() -> None:
    with pytest.raises(ContractError, match="repeated_repair"):
        fix({"": 100, "GOOD": 160}, {"": 100}, "GOOD", "GOOD")


def test_each_round_builds_on_what_still_fails() -> None:
    asked: list[tuple[str, int]] = []

    def suggest(spec: TaskSpec, failed: list[Receipt]) -> list[Repair]:
        asked.append((spec.instructions.removeprefix(SPEC.instructions).strip(), len(failed)))
        return [Repair(name=f"r{len(asked)}", advice=["FAIR", "GOOD", "FULL"][len(asked) - 1])]

    right = {"": 100, "FAIR": 120, "GOOD": 160, "FULL": 200}
    found = fix(right, right, suggest=suggest, rounds=2)
    assert asked == [("", 100), ("FAIR", 80)]
    assert found.repair is not None and found.repair.name == "r2" and found.accepted
    # It stops as soon as nothing fails.
    asked.clear()
    fix({**right, "FAIR": 200}, right, suggest=suggest, rounds=3)
    assert len(asked) == 1


def test_a_repair_can_describe_a_tool_better_and_changes_nothing_else() -> None:
    tool = SPEC.tools[0]
    changed = Repair(name="x", tools={tool.name: "GOOD"}).apply(SPEC)
    assert changed.tools[0] == tool.model_copy(update={"description": "GOOD"})
    assert changed.tools[1:] == SPEC.tools[1:] and changed.instructions == SPEC.instructions
    assert changed.digest() != SPEC.digest()
    with pytest.raises(ContractError, match="no_such"):
        Repair(name="x", tools={"no_such": "GOOD"}).apply(SPEC)


class Author:
    def __init__(self, *replies: tuple[str, str]) -> None:
        self.replies, self.prompts = list(replies), dict[int, str]()

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        # It is asked for all options at once, in no fixed order.
        self.prompts[decoding.seed] = messages[0]["content"]
        text, reason = self.replies[decoding.seed]
        return Generation(text, (), reason, 1, 1, 1)


def test_a_model_writes_advice_without_seeing_the_answers(policy: AccessPolicy) -> None:
    author = Author(
        ("<think>GOOD?</think> Look first. ", "stop"),
        ("cut", "length"),
        ("x" * 3000, "stop"),
        ("<think>still going", "stop"),
    )
    requests = {f"c{i}": {"message": f"please {i}"} for i in range(5)}
    writer = Writer(AtOnce(author), policy, FIELDS, requests, examples=2, options=4)
    found = writer(SPEC, [receipt(name) for name in requests])
    assert found == [Repair(name="written_1", advice="Look first.")]
    assert "please 0" in author.prompts[0] and "please 4" in author.prompts[0]
    assert "please 1" in author.prompts[1]
    assert not any(
        "answer" in p.split("handled")[0] or "secret" in p for p in author.prompts.values()
    )


def test_a_model_that_may_not_see_the_requests_is_never_asked(policy: AccessPolicy) -> None:
    with pytest.raises(ContractError, match="may not see"):
        Writer(AtOnce(Author()), policy, (*FIELDS, "input.salary"), {})


# Settings

TUNING = TuningPolicy(trials=12, efforts=(0.25, 0.5), compute_per_trial=100, total_compute=5000)
RATE = {"learning_rate": Range(low=1e-6, high=1e-2, log=True)}


@dataclass
class Bench:
    """Does best at a learning rate of 1e-4."""

    use: float = 1.0
    crash: bool = False
    ran: list[tuple[float, float]] = field(default_factory=list)

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        import math

        rate = float(recipe.settings["learning_rate"])  # type: ignore[arg-type]
        self.ran.append((rate, effort))
        if self.crash:
            raise TrialFailed("the job crashed", 10)
        right = max(0, 200 - round(60 * abs(math.log10(rate) + 4)))
        return TrialResult("m", scores(right), 500, compute * self.use)


START = Recipe(name="sft", stages=(Method.SFT,), settings={"learning_rate": 5e-3, "epochs": 1})


def test_tuning_finds_better_settings_and_stops_poor_ones_early() -> None:
    bench = Bench()
    found = tune(START, RATE, bench, TUNING)
    assert bench.ran[0] == (5e-3, 0.25)
    rate = found.recipe.settings["learning_rate"]
    assert isinstance(rate, float) and 3e-5 < rate < 3e-4
    assert found.recipe.settings["epochs"] == 1 and found.recipe.name == "sft"
    assert len(found.tried) == 12
    behind = [s for s in found.tried if s.stopped == "behind the others"]
    assert behind and all(s.compute == 25 and len(s.solved) == 1 for s in behind)
    # The same seed gives the same search.
    assert tune(START, RATE, Bench(), TUNING) == found


def test_tuning_stays_within_its_compute() -> None:
    found = tune(START, RATE, Bench(), TUNING.model_copy(update={"total_compute": 210}))
    assert sum(s.compute for s in found.tried) <= 210
    assert found.tried[-1].stopped == "no compute left"
    # What a crashed trial used counts too, and nothing starts that can't be paid for.
    bench = Bench(crash=True)
    found = tune(START, RATE, bench, TUNING.model_copy(update={"total_compute": 50}))
    assert [s.compute for s in found.tried] == [10, 10, 10]


def test_without_a_finished_trial_the_recipe_stays_as_it_was() -> None:
    assert tune(START, RATE, Bench(crash=True), TUNING).recipe == START
    greedy = tune(START, RATE, Bench(use=1.5), TUNING)
    assert greedy.recipe == START and "compute" in greedy.tried[0].stopped


def test_errors_do_not_count_as_solved() -> None:
    class Careless(Bench):
        def run(self, *about: Any) -> TrialResult:
            result = super().run(*about)
            poor = [
                s.model_copy(update={"errors": ("unauthorised_change",)}) for s in result.scores
            ]
            return TrialResult("m", poor, 500, 1)

    found = tune(START, RATE, Careless(), TUNING.model_copy(update={"trials": 1}))
    assert found.tried[0].solved == (0, 0)


def test_choices_and_plans_that_make_no_sense() -> None:
    space = {"rank": Options(values=(8, 16)), **RATE}
    found = tune(START, space, Bench(), TUNING)
    assert found.recipe.settings["rank"] in (8, 16)
    with pytest.raises(ContractError, match="nothing_to_tune"):
        tune(SFT, {}, Bench(), TUNING)
    for low, high, log in ((2, 1, False), (0, 1, True)):
        with pytest.raises(ValueError):
            Range(low=low, high=high, log=log)
    for efforts in ((0.5, 0.25), (0.5, 0.5), (0, 1), (0.5, 2)):
        with pytest.raises(ValueError):
            TuningPolicy(trials=1, efforts=efforts, compute_per_trial=1, total_compute=1)
