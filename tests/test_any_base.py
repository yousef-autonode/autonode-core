"""The whole loop with real models and real training, on a base that shares nothing with the first
one. Nothing in the library knows either of them."""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trl")

import sorting
from conftest import EXAMPLES

from autonode_core.cli import load_definition
from autonode_core.continual import Ending
from autonode_core.contracts import Method, Split, Trial
from autonode_core.loop import Exams, Here, Steps, Workflow, untrained_name, which_base
from autonode_core.models import ModelManifest
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
from autonode_core.selection import TrialPolicy
from autonode_testbench.full_cycle import Desk, plan
from autonode_testbench.tiny import make_other_model
from autonode_testbench.workplace import TRAFFIC, WORKFLOWS

Base = tuple[ModelManifest, Path]
# What a model of this size needs. A real one comes with most of it.
SETTINGS: dict[Method, dict[str, Any]] = {
    method: {"epochs": 6, "learning_rate": 3e-3, "lora_rank": 32, "lora_alpha": 64}
    for method in (
        Method.SFT,
        Method.DISTILLATION,
        Method.SELF_DISTILLATION,
        Method.EXPLAINED_CORRECTION,
        Method.TOKEN_DISTILLATION,
    )
}
# Not perfect yet after this, so that the methods that go on from it have something to learn.
SETTINGS[Method.SFT] |= {"epochs": 2}
SETTINGS[Method.SELF_DISTILLATION] |= {"max_reply_tokens": 40}
SETTINGS[Method.TOKEN_DISTILLATION] |= {"max_reply_tokens": 40, "warmup_steps": 0}
SETTINGS[Method.PREFERENCE] = {"epochs": 2, "max_reply_tokens": 40, "learning_rate": 5e-4}
SETTINGS[Method.REINFORCEMENT] = {
    # Fewer cases or faster steps, and it ends up with the same box for every note.
    "attempts": 8,
    "cases_per_step": 4,
    "batch_size": 32,
    "learning_rate": 5e-4,
    "warmup_steps": 0,
    "max_reply_tokens": 40,
    "lora_rank": 32,
    "lora_alpha": 64,
}


def desk_with(
    place: Path,
    access: AccessPolicy,
    base: Base,
    teacher: Base | None = None,
    workflow: Workflow = sorting.WORKFLOW,
    kind: type[Desk] = Desk,
    settings: dict[Method, dict[str, Any]] = SETTINGS,
) -> Desk:
    exams = Exams(place / "exams")
    exams.add(Exams.VALIDATION, sorting.measuring(501, 60))
    exams.add("exam-1", sorting.measuring(502, 60))
    marks = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json").model_copy(
        update={
            "task_family": "sorting",
            "allowed_automation": frozenset({Automation.PROMOTE, Automation.ROLLBACK}),
            "automatic_release_evidence": frozenset({Split.RELEASE}),
            "minimum_cases": 60,
            "maximum_latency_ms": 20_000,
        }
    )
    about = plan(
        TrialPolicy(efforts=(1,), compute_per_trial=1200, total_compute=16_000),
        settings=settings,
        practice=120,
        qualify=40,
        reinforcement_steps=20,
        shadowed=20,
        minimum_outcomes=20,
        parallel=1,
    )
    machines = Here(place / "machines", [base], {"sorting": workflow}, teacher)
    return kind(
        place / "desk",
        machines,
        access,
        marks,
        base[0],
        {"torch": "local"},
        about,
        place / "exams",
        work="sorting",
        per_period=50,
        while_releasing=20,
    )


def raise_two(place: Path) -> tuple[Base, Base]:
    """The base, which knows how but not what, and a teacher, which knows both."""
    made = []
    for name, knows in (("base", False), ("teacher", True)):
        folder = place / name
        manifest = make_other_model(folder, sorting.words())
        made.append((sorting.raised(folder, manifest, knows), folder))
    return made[0], made[1]


def test_the_whole_loop_runs_on_another_kind_of_model(
    tmp_path: Path, policy: AccessPolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(WORKFLOWS, "sorting", sorting.WORKFLOW)
    monkeypatch.setitem(TRAFFIC, "sorting", sorting.TRAFFIC)
    base, teacher = raise_two(tmp_path)
    assert base[0].architecture == "Phi3ForCausalLM" and base[0].tool_format == "hermes"
    desk = desk_with(tmp_path, policy, base, teacher)

    desk.live([701, 702])
    [trigger] = desk.look().triggers
    steps = Steps(desk)
    ended = desk.run(desk.freeze(trigger.reason), steps, steps.maximum_compute)
    print(ended.ending, ended.reason)
    decision = json.loads(next(desk.folder.glob("decision-*.json")).read_text())
    print(json.dumps({k: v for k, v in decision.items() if k != "trials"})[:1500])
    for trial in decision["trials"]:
        print({k: v for k, v in trial.items() if k not in ("scores",)})
    trials = desk.session("trainer").all(Trial)
    print([(t.method, t.status) for t in trials])
    assert not decision["excluded"]
    assert {trial["recipe"] for trial in decision["trials"]} == {r.name for r in Steps.recipes}
    assert all(trial["candidate"] for trial in decision["trials"])
    assert decision["incumbent"].startswith(base[0].source)
    assert {t.method for t in trials} == set(Method) - {Method.BASELINE}
    assert ended.ending is Ending.PROMOTE, ended.reason
    assert desk.in_use() != desk.original
    released = desk.find_bundle(desk.in_use()).model
    assert released.tool_format == "hermes" and released.architecture == base[0].architecture


def test_a_base_is_found_by_the_name_a_deployment_gives_it() -> None:
    first, second = (
        load_definition(ModelManifest, EXAMPLES.parent.parent / f"models/{name}.json")
        for name in ("qwen3.5-4b", "granite-4.2-3b")
    )
    assert which_base("untrained", [first, second]) == first
    assert which_base(untrained_name(second), [first, second]) == second
