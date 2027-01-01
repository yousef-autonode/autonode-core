from dataclasses import dataclass, field, replace

import pytest
from pydantic import ValidationError

from autonode_core.contracts import Method, Provenance, Selection
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.evaluation import CaseScore
from autonode_core.policy import AccessPolicy
from autonode_core.policy.acceptance import AcceptancePolicy
from autonode_core.selection import (
    Cause,
    Choice,
    CorrectionEvidence,
    Decision,
    DiagnosisPolicy,
    Eligibility,
    EnvironmentEvidence,
    Failure,
    NextStep,
    Past,
    Recipe,
    Supervision,
    TeacherEvidence,
    TrialFailed,
    TrialPolicy,
    TrialResult,
    Truth,
    Workflow,
    assess,
    diagnose,
    eligible,
    order_by_experience,
    select,
)
from autonode_core.store import Session

CASES = 200
SFT = Recipe(name="sft", stages=(Method.SFT,))
TEACHER = Recipe(name="teacher", stages=(Method.DISTILLATION,))
NOTES = Recipe(name="notes", stages=(Method.SELF_DISTILLATION,))
RL = Recipe(name="rl", stages=(Method.REINFORCEMENT,))
SFT_THEN_RL = Recipe(name="sft_then_rl", stages=(Method.SFT, Method.REINFORCEMENT))
EVERY = (SFT, TEACHER, NOTES, RL, SFT_THEN_RL)

ACCEPTANCE = AcceptancePolicy(
    scope_id="demo_customer",
    task_family="helpdesk_request",
    version=1,
    incumbent="current",
    minimum_gain=0.05,
    confidence=0.95,
    minimum_cases=CASES,
    unacceptable_errors=("unauthorised_change",),
    maximum_unacceptable_rate=0.01,
    maximum_latency_ms=2000,
    maximum_invalid_output_rate=0.01,
)
POLICY = TrialPolicy(efforts=(0.25, 1), compute_per_trial=100, total_compute=2000)


def scores(right: int, errors: int = 0) -> list[CaseScore]:
    return [
        CaseScore(
            case_id=f"case-{i}",
            family=f"family-{i}",
            success=i < right,
            errors=("unauthorised_change",) if i >= CASES - errors else (),
        )
        for i in range(CASES)
    ]


INCUMBENT = scores(100)


@dataclass
class Scripted:
    """right: how many cases each recipe solves, by effort."""

    right: dict[str, dict[float, int]]
    errors: dict[str, int] = field(default_factory=dict)
    slow: tuple[str, ...] = ()
    compute: dict[str, float] = field(default_factory=dict)
    by_seed: dict[tuple[str, int], int] = field(default_factory=dict)
    crashes: tuple[tuple[str, int], ...] = ()
    ran: list[tuple[str, float, int]] = field(default_factory=list)

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        self.ran.append((recipe.name, effort, seed))
        if effort not in self.right.get(recipe.name, {}):
            raise TrialFailed("the job crashed", 7)
        if (recipe.name, seed) in self.crashes:
            raise TrialFailed("the job crashed", 7)
        right = self.by_seed.get((recipe.name, seed), self.right[recipe.name][effort])
        return TrialResult(
            candidate=f"{recipe.name}-{effort:g}-{seed}",
            scores=scores(right, self.errors.get(recipe.name, 0)),
            latency_ms=3000 if recipe.name in self.slow else 500,
            compute=self.compute.get(recipe.name, 1.0) * compute,
        )


@dataclass
class Unsure(Scripted):
    """Nobody can tell about one of the cases that were not solved."""

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        found = super().run(recipe, effort, seed, compute)
        unsure = found.scores[-1].model_copy(update={"doubt": 1})
        return replace(found, scores=[*found.scores[:-1], unsure])


def test_a_case_nobody_can_tell_about_does_not_end_every_recipe() -> None:
    right = {"sft": GOOD, "rl": {0.25: 140, 1: 185}}
    sure, unsure = choose(Scripted(right), SFT, RL), choose(Unsure(right), SFT, RL)
    assert unsure.recipe == sure.recipe == "rl"
    assert all("nobody can tell" in str(t.unknown) and not t.obstacles for t in unsure.trials[-1:])


def among(*recipes: Recipe) -> Eligibility:
    return Eligibility(recipes=recipes, excluded={})


def choose(runner: Scripted, *recipes: Recipe, **changes: object) -> Decision:
    policy = POLICY.model_copy(update=changes)
    return select(among(*recipes), INCUMBENT, runner, ACCEPTANCE, policy)


# Diagnosis

DIAGNOSIS = DiagnosisPolicy(minimum_failures=4, maximum_outside_share=0.3, enough_repaired=0.8)


def failures(count: int, start: int = 0, **about: object) -> list[Failure]:
    return [Failure(case_id=f"case-{start + i}", **about) for i in range(count)]


def test_failures_of_the_model_lead_to_training() -> None:
    found = diagnose(failures(10, solvable=True, repaired=False), DIAGNOSIS)
    assert found.next_step is NextStep.TRAIN
    assert found.causes == {Cause.MODEL_BEHAVIOUR: 10} and len(found.trainable) == 10


def test_a_broken_tool_is_fixed_before_training() -> None:
    broken = failures(5, start=10, found=frozenset({Cause.TOOL_FAILURE, Cause.POOR_LABEL}))
    found = diagnose(failures(10, solvable=True, repaired=False) + broken, DIAGNOSIS)
    assert found.next_step is NextStep.FIX_OUTSIDE
    assert found.causes[Cause.TOOL_FAILURE] == 5 and Cause.POOR_LABEL not in found.causes
    assert not {f.case_id for f in broken} & set(found.trainable)


def test_a_simple_repair_replaces_training() -> None:
    mostly = failures(8, solvable=True, repaired=True) + failures(
        2, start=8, solvable=True, repaired=False
    )
    assert diagnose(mostly, DIAGNOSIS).next_step is NextStep.REPAIR


def test_training_waits_until_a_repair_was_tried() -> None:
    assert diagnose(failures(10, solvable=True), DIAGNOSIS).next_step is NextStep.INVESTIGATE


@pytest.mark.parametrize("solvable", [None, False])
def test_a_case_nobody_solved_is_not_blamed_on_the_model(solvable: bool | None) -> None:
    found = diagnose(failures(10, solvable=solvable, repaired=False), DIAGNOSIS)
    assert found.next_step is NextStep.INVESTIGATE
    assert found.unexplained == 10 and not found.trainable


def test_a_few_failures_change_nothing() -> None:
    few = diagnose(failures(3, solvable=True, repaired=False), DIAGNOSIS)
    assert few.next_step is NextStep.NOTHING


def test_a_few_of_the_models_own_failures_are_not_enough() -> None:
    mixed = failures(3, solvable=True, repaired=False) + failures(9, start=3)
    assert diagnose(mixed, DIAGNOSIS).next_step is NextStep.INVESTIGATE


def test_the_same_failure_counts_once() -> None:
    with pytest.raises(ContractError, match="repeated_case"):
        diagnose(failures(4) + failures(1), DIAGNOSIS)


# Eligibility

FULL = Supervision(
    demonstrations=500,
    minimum_demonstrations=100,
    trained_fields=("input.message",),
    teacher=TeacherEvidence(fields=("input.message",), proven_gain=0.2),
    corrections=CorrectionEvidence(verified=300, proven_gain=0.3),
    environment=EnvironmentEvidence(
        reproduces_recordings=True, grader_reliable=True, interactive=True
    ),
)


def test_everything_is_allowed_with_full_evidence(policy: AccessPolicy) -> None:
    found = eligible(EVERY, FULL, policy)
    assert found.recipes == EVERY and not found.excluded


def test_without_a_teacher_only_the_teacher_is_excluded(policy: AccessPolicy) -> None:
    gone = FULL.model_copy(
        update={"teacher": FULL.teacher.model_copy(update={"available": False})}  # type: ignore[union-attr]
    )
    for supervision in (gone, FULL.model_copy(update={"teacher": None})):
        found = eligible(EVERY, supervision, policy)
        assert found.excluded == {"teacher": ("no teacher is available",)}


def test_a_field_the_teacher_may_not_see_excludes_the_teacher(policy: AccessPolicy) -> None:
    shown = TeacherEvidence(fields=("input.message", "outcome.final_status"), proven_gain=0.2)
    found = eligible(EVERY, FULL.model_copy(update={"teacher": shown}), policy)
    assert found.excluded == {"teacher": ("no permission: outcome.final_status (teacher)",)}


def test_without_permission_to_train_nothing_is_allowed(policy: AccessPolicy) -> None:
    private = FULL.model_copy(update={"trained_fields": ("private.expected_state",)})
    found = eligible(EVERY, private, policy)
    assert not found.recipes and len(found.excluded) == len(EVERY)


@pytest.mark.parametrize(
    ("changes", "excluded"),
    [
        ({"demonstrations": 99}, {"sft", "sft_then_rl"}),
        ({"corrections": CorrectionEvidence(verified=99, proven_gain=0.3)}, {"notes"}),
        ({"corrections": CorrectionEvidence(verified=300, proven_gain=0)}, {"notes"}),
        ({"corrections": None}, {"notes"}),
        ({"teacher": TeacherEvidence(fields=("input.message",), proven_gain=0)}, {"teacher"}),
        ({"environment": None}, {"rl", "sft_then_rl"}),
        *(
            (
                {"environment": FULL.environment.model_copy(update={name: False})},  # type: ignore[union-attr]
                {"rl", "sft_then_rl"},
            )
            for name in ("reproduces_recordings", "grader_reliable", "interactive")
        ),
    ],
)
def test_weak_evidence_excludes_the_method_that_needs_it(
    policy: AccessPolicy, changes: dict[str, object], excluded: set[str]
) -> None:
    assert set(eligible(EVERY, FULL.model_copy(update=changes), policy).excluded) == excluded


# Trials

GOOD = {0.25: 130, 1: 160}


def test_reinforcement_learning_is_chosen_when_it_wins() -> None:
    runner = Scripted({"sft": GOOD, "rl": {0.25: 140, 1: 185}})
    decision = choose(runner, SFT, RL)
    assert (decision.recipe, decision.candidate) == ("rl", "rl-1-0")
    assert len(decision.trials) == 4 and decision.compute == 250


def test_nothing_is_chosen_when_every_method_fails() -> None:
    runner = Scripted({"sft": {0.25: 100, 1: 101}, "rl": {0.25: 99, 1: 95}})
    decision = choose(runner, SFT, RL)
    assert decision.recipe is None and decision.candidate is None
    assert decision.reason == "no candidate met every requirement"
    assert len(decision.trials) == 4


def test_nothing_is_chosen_when_every_job_crashes() -> None:
    decision = choose(Scripted({}), SFT, RL)
    assert decision.candidate is None and decision.compute == 14
    assert all(trial.obstacles == ("the job crashed",) for trial in decision.trials)


def test_nothing_is_tried_when_nothing_is_allowed() -> None:
    runner = Scripted({})
    excluded = {"sft": ("only 3 demonstrations",)}
    none = Eligibility(recipes=(), excluded=excluded)
    decision = select(none, INCUMBENT, runner, ACCEPTANCE, POLICY)
    assert decision.candidate is None and decision.excluded == excluded and not runner.ran


@pytest.mark.parametrize("fault", [{"errors": {"rl": 5}}, {"slow": ("rl",)}])
def test_a_better_average_does_not_excuse_a_failed_requirement(fault: dict[str, object]) -> None:
    right = {"sft": GOOD, "rl": {0.25: 140, 1: 190}}
    assert choose(Scripted(right, **fault), SFT, RL).recipe == "sft"  # type: ignore[arg-type]


def test_no_method_is_dropped_for_a_slow_start() -> None:
    runner = Scripted({"sft": GOOD, "teacher": GOOD, "notes": GOOD, "rl": {0.25: 90, 1: 190}})
    decision = choose(runner, SFT, TEACHER, NOTES, RL)
    assert decision.recipe == "rl" and {run[0] for run in runner.ran if run[1] == 1} == {
        "sft",
        "teacher",
        "notes",
        "rl",
    }


def test_the_weaker_version_of_a_method_is_dropped_early() -> None:
    gentle = Recipe(name="gentle", stages=(Method.SFT,))
    runner = Scripted({"sft": GOOD, "gentle": {0.25: 110, 1: 200}, "rl": {0.25: 90, 1: 150}})
    choose(runner, SFT, gentle, RL)
    assert ("gentle", 1, 0) not in runner.ran and ("rl", 1, 0) in runner.ran


def test_from_the_second_effort_on_a_method_that_stands_still_is_dropped() -> None:
    ahead = {0.1: 140, 0.5: 150, 1: 160}
    runner = Scripted({"sft": ahead, "notes": ahead, "rl": {0.1: 120, 0.5: 121, 1: 200}})
    choose(runner, SFT, NOTES, RL, efforts=(0.1, 0.5, 1))
    assert ("rl", 1, 0) not in runner.ran


def test_trials_can_run_at_once_with_the_same_decision() -> None:
    right = {"sft": GOOD, "rl": {0.25: 140, 1: 185}, "notes": GOOD}
    one = choose(Scripted(right), SFT, RL, NOTES)
    many = select(among(SFT, RL, NOTES), INCUMBENT, Scripted(right), ACCEPTANCE, POLICY, parallel=3)
    assert many == one


@pytest.mark.parametrize(("early", "chosen"), [(120, "rl"), (134, "sft")])
def test_a_slow_method_goes_on_only_while_it_is_climbing(early: int, chosen: str) -> None:
    ahead = {0.1: 140, 0.5: 150, 1: 160}
    runner = Scripted(
        {"sft": ahead | {1: 165}, "notes": ahead, "rl": {0.1: early, 0.5: 135, 1: 190}}
    )
    assert choose(runner, SFT, NOTES, RL, efforts=(0.1, 0.5, 1)).recipe == chosen


def test_close_results_are_repeated_and_a_lucky_one_loses() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 171}}
    luck = {("rl", 1): 140, ("rl", 2): 140}
    runner = Scripted(right, by_seed=luck)
    decision = choose(runner, SFT, RL, seeds=(0, 1, 2))
    assert decision.recipe == "sft" and ("rl", 1, 2) in runner.ran


def test_a_clear_winner_is_not_repeated() -> None:
    runner = Scripted({"sft": GOOD, "rl": {0.25: 140, 1: 190}})
    choose(runner, SFT, RL, seeds=(0, 1))
    assert all(seed == 0 for _, _, seed in runner.ran)


def test_a_recipe_that_does_not_work_every_time_is_not_chosen() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 171}}
    runner = Scripted(right, crashes=(("rl", 1),), compute={"sft": 0.9, "rl": 0.1})
    assert choose(runner, SFT, RL, seeds=(0, 1)).recipe == "sft"


def test_a_tie_goes_to_the_cheaper_method() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 170}}
    for cheap, dear in (("sft", "rl"), ("rl", "sft")):
        runner = Scripted(right, compute={cheap: 0.2, dear: 0.9})
        assert choose(runner, SFT, RL).recipe == cheap


def test_the_first_seed_is_released_not_the_luckiest() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 170}}
    runner = Scripted(right, by_seed={("sft", 1): 175, ("rl", 1): 175}, compute={"sft": 0.5})
    assert choose(runner, SFT, RL, seeds=(0, 1)).candidate == "sft-1-0"


def test_a_trial_that_used_more_than_the_others_does_not_count() -> None:
    runner = Scripted({"sft": GOOD, "rl": {0.25: 140, 1: 190}}, compute={"rl": 1.1})
    decision = choose(runner, SFT, RL)
    assert decision.recipe == "sft" and ("rl", 1, 0) not in runner.ran


def test_with_too_little_compute_fewer_recipes_start_but_all_get_the_same() -> None:
    gentle = Recipe(name="gentle", stages=(Method.SFT,))
    right = {"sft": GOOD, "gentle": GOOD, "rl": GOOD}
    runner = Scripted(right)
    decision = choose(runner, SFT, gentle, RL, total_compute=250)
    assert sorted(runner.ran) == [("rl", 0.25, 0), ("rl", 1, 0), ("sft", 0.25, 0), ("sft", 1, 0)]
    assert list(decision.excluded) == ["gentle"] and decision.candidate is not None
    none = choose(Scripted(right), SFT, RL, total_compute=100)
    assert none.candidate is None and set(none.excluded) == {"sft", "rl"} and not none.trials


def test_no_trial_starts_beyond_the_total() -> None:
    runner = Scripted({"sft": GOOD, "rl": GOOD}, compute={"sft": 3, "rl": 3})
    decision = choose(runner, SFT, RL, total_compute=250)
    assert [run[1] for run in runner.ran] == [0.25, 0.25]
    assert decision.candidate is None and decision.compute == 150


def test_repeats_happen_for_all_or_none() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 170}}
    runner = Scripted(right)
    decision = choose(runner, SFT, RL, seeds=(0, 1), total_compute=400)
    assert all(seed == 0 for _, _, seed in runner.ran)
    assert decision.candidate is not None and "not repeated" in decision.reason


def test_the_decision_names_the_marks_it_was_made_under() -> None:
    runner = Scripted({"sft": GOOD})
    decision = choose(runner, SFT)
    assert decision.acceptance_policy_digest == ACCEPTANCE.digest()
    assert decision.trial_policy_digest == POLICY.digest()
    changed = decision.model_copy(update={"candidate": "another"})
    assert changed.digest() != decision.digest()


@pytest.mark.parametrize(
    "changes",
    [{"efforts": (0.5,)}, {"efforts": (0, 1)}, {"efforts": (0.5, 0.2, 1)}, {"seeds": (1, 1)}],
)
def test_trial_plans_that_make_no_sense_are_refused(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TrialPolicy.model_validate(POLICY.model_dump() | changes)


def test_cases_that_rise_together_count_as_one() -> None:
    runner = Scripted({"sft": GOOD})
    whole = select(
        among(SFT), INCUMBENT, runner, ACCEPTANCE, POLICY, lambda s: s.case_id[-1] + s.case_id[-2]
    )
    alone = choose(runner, SFT)
    assert whole.trials[-1].gain == alone.trials[-1].gain
    assert whole.trials[-1].lower_bound != alone.trials[-1].lower_bound


def test_recipe_names_must_differ() -> None:
    with pytest.raises(ContractError, match="repeated_recipe"):
        choose(Scripted({}), SFT, SFT)


def test_the_incumbent_is_not_a_recipe() -> None:
    with pytest.raises(ValidationError):
        Recipe(name="nothing", stages=(Method.BASELINE,))


# The record


def test_keeping_the_incumbent_is_recorded(trainer: Session, evaluator: Session) -> None:
    decision = choose(Scripted({}), SFT)
    record = Selection(
        scope_id="demo_customer",
        provenance=Provenance(source="autonode", producer="selector"),
        incumbent=decision.incumbent,
        decision=decision.digest(),
        reason=decision.reason,
    )
    trainer.append(record)
    assert [r.reason for r in trainer.all(Selection)] == [decision.reason]
    with pytest.raises(AutoNodeError, match="role_denied"):
        evaluator.append(record)


def test_a_chosen_candidate_names_its_trials() -> None:
    with pytest.raises(ValidationError, match="trials"):
        Selection(
            scope_id="demo_customer",
            provenance=Provenance(source="autonode", producer="selector"),
            incumbent="current",
            candidate_model="new",
            decision="sha256:" + "0" * 64,
            reason="best",
        )


# Judging the selector


def workflow(name: str, truth: dict[str, Truth], **choices: Choice) -> Workflow:
    return Workflow(name=name, truth=truth, choices=choices)


def test_the_selector_is_compared_with_simpler_rules() -> None:
    better_rl = {"sft": Truth(gain=0.1, acceptable=True), "rl": Truth(gain=0.3, acceptable=True)}
    unsafe = {"sft": Truth(gain=0.4, acceptable=False), "rl": Truth(gain=0.2, acceptable=False)}
    sft, rl = Choice(recipe="sft", compute=1), Choice(recipe="rl", compute=3)
    keep = Choice(recipe=None, compute=3)
    report = assess(
        [
            workflow("a", better_rl, selector=rl, always_sft=sft, never=keep),
            workflow("b", unsafe, selector=keep, always_sft=sft, never=keep),
        ]
    )
    assert report["selector"].missed_gain == 0 and report["selector"].abstained_wrongly == 0
    assert report["selector"].gain == pytest.approx(0.15) and report["selector"].compute == 3
    assert report["always_sft"].missed_gain == pytest.approx(0.1)
    assert report["always_sft"].unacceptable == 1
    assert report["never"].abstained == 2 and report["never"].abstained_wrongly == 1


def test_strategies_must_face_the_same_workflows() -> None:
    with pytest.raises(ContractError, match="unmatched_strategies"):
        assess([workflow("a", {}, one=Choice(recipe=None, compute=0)), workflow("b", {})])
    with pytest.raises(ContractError, match="unknown_recipe"):
        assess([workflow("a", {}, one=Choice(recipe="sft", compute=0))])
    with pytest.raises(ContractError, match="no_workflows"):
        assess([])


# Learning from earlier selections


def test_what_gained_most_before_is_tried_first() -> None:
    def past(scope: str = "a", work: str = "w1", **gains: int) -> Past:
        runner = Scripted({name: {0.25: 120, 1: right} for name, right in gains.items()})
        chosen = [recipe for recipe in EVERY if recipe.name in gains]
        policy = POLICY.model_copy(update={"keep": 5})
        decision = select(among(*chosen), INCUMBENT, runner, ACCEPTANCE, policy)
        return Past(decision, scope, work)

    same = POLICY.model_copy(update={"keep": 5})

    def order(*known: Past, policy: TrialPolicy = same) -> list[str]:
        found = order_by_experience(among(SFT, TEACHER, RL), known, policy, {"a"})
        return [recipe.name for recipe in found.recipes]

    known = past(sft=130, teacher=150, rl=140)
    assert order(known) == ["teacher", "rl", "sft"]
    # Nothing known against it, so it gets a turn.
    assert order(past(sft=130, teacher=150)) == ["rl", "teacher", "sft"]
    # One kind of work trained many times does not outvote another.
    often = [past(sft=190, teacher=130, rl=120)] * 1
    others = [past(work="w2", sft=110, teacher=190, rl=120)] * 5
    assert order(*often, *others)[0] == "teacher"
    # What a short trial gained says too little.
    runner = Scripted({"sft": {0.25: 190, 1: 130}, "teacher": {0.25: 120, 1: 150}})
    chosen = select(among(SFT, TEACHER), INCUMBENT, runner, ACCEPTANCE, same)
    assert order(Past(chosen, "a", "w1")) == ["rl", "teacher", "sft"]
    # Another customer's results, or other limits, are not used.
    assert order(past("b", sft=130, teacher=150, rl=140)) == ["sft", "teacher", "rl"]
    assert order(known, policy=POLICY) == ["sft", "teacher", "rl"]


def test_a_small_but_certain_loss_is_not_traded_for_a_lower_price() -> None:
    right = {"sft": {0.25: 130, 1: 170}, "rl": {0.25: 130, 1: 176}}
    runner = Scripted(right, compute={"sft": 0.1, "rl": 0.9})
    assert choose(runner, SFT, RL, close=0.05).recipe == "rl"
