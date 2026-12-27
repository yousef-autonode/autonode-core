import pytest
from conftest import EXAMPLES, identity
from pydantic import ValidationError

from autonode_core.cli import load_definition
from autonode_core.contracts import Event, Split, Task
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation, Use
from autonode_core.workflows import TaskSpec


def test_no_grants_means_nothing_is_allowed(policy: AccessPolicy, task: Task) -> None:
    empty = policy.model_copy(update={"grants": {}})
    assert not any(empty.allows(path, use) for path in task.policy_fields() for use in Use)
    with pytest.raises(PolicyViolation):
        empty.require_write(identity(policy, "capture"), task)


def test_storing_does_not_imply_training(policy: AccessPolicy, event: Event) -> None:
    result = event.model_copy(
        update={"kind": "tool_result", "payload": {"status": "ok", "result": "customer text"}}
    )
    grants = {**policy.grants, "event.tool_result.result": frozenset({Use.COLLECT, Use.STORE})}
    policy = policy.model_copy(update={"grants": grants})
    policy.require_write(identity(policy, "capture"), result)
    usable = policy.fields_for(identity(policy, "curator"), result, Use.TRAIN)
    assert usable == {"event.tool_result.status": "ok"}


@pytest.mark.parametrize(
    ("name", "use"), [("capture", Use.TRAIN), ("trainer", Use.EXPORT), ("releaser", Use.TEACHER)]
)
def test_roles_cannot_borrow_each_others_uses(
    policy: AccessPolicy, task: Task, name: str, use: Use
) -> None:
    with pytest.raises(PolicyViolation) as caught:
        policy.fields_for(identity(policy, name), task, use)
    assert caught.value.code == "role_denied"


def test_one_identity_cannot_hold_two_roles(policy: AccessPolicy) -> None:
    raw = policy.model_dump(mode="json")
    raw["identities"].append({"name": "trainer", "role": "releaser"})
    with pytest.raises(ValidationError):
        AccessPolicy.model_validate(raw)


@pytest.mark.parametrize(
    "grants",
    [
        {"private.expected_state": ["train"]},
        {"private.expected_state": ["teacher"]},
        {"input.message": ["trian"]},
        {"inputs.message": ["train"]},
    ],
)
def test_unsafe_or_misspelt_grants_are_refused(
    policy: AccessPolicy, grants: dict[str, list[str]]
) -> None:
    with pytest.raises(ValidationError):
        AccessPolicy.model_validate({**policy.model_dump(mode="json"), "grants": grants})


def test_public_view_hides_everything_the_grader_uses(spec: TaskSpec) -> None:
    assert set(spec.public_view()) == {"task_family", "version", "instructions", "inputs", "tools"}
    shown = str(spec.public_view())
    for private in ("expected_state", spec.grader_ref, spec.outcome_source, spec.success_metric):
        assert private not in shown


@pytest.mark.parametrize(
    ("tool", "arguments", "code"),
    [
        ("delete_everything", {}, "tool_not_allowed"),
        ("close_request", {"request_id": "REQ-1"}, "invalid_action"),
        ("close_request", {"request_id": "REQ-1", "resolution": "maybe"}, "invalid_action"),
        ("look_up_request", {"request_id": 7}, "invalid_action"),
        ("look_up_request", {"request_id": "REQ-1", "force": True}, "invalid_action"),
    ],
)
def test_undeclared_actions_are_rejected(
    spec: TaskSpec, tool: str, arguments: dict[str, object], code: str
) -> None:
    spec.check_action("close_request", {"request_id": "REQ-1", "resolution": "done"})
    with pytest.raises(ContractError) as caught:
        spec.check_action(tool, arguments)  # type: ignore[arg-type]
    assert caught.value.code == code


def _acceptance(**changes: object) -> AcceptancePolicy:
    base = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.example.json")
    return AcceptancePolicy.model_validate({**base.model_dump(mode="json"), **changes})


def test_automatic_release_needs_approval_permission_and_evidence() -> None:
    ready = {
        "approved_by": "owner",
        "allowed_automation": ["promote"],
        "automatic_release_evidence": ["release", "retention"],
    }
    full = frozenset({Split.RELEASE, Split.RETENTION})
    _acceptance(**ready).require_automatic(Automation.PROMOTE, full)
    for changes, evidence, code in [
        ({"approved_by": None}, full, "policy_not_approved"),
        ({"allowed_automation": ["rollback"]}, full, "automation_not_allowed"),
        ({}, frozenset({Split.RELEASE}), "missing_evidence"),
    ]:
        with pytest.raises(PolicyViolation) as caught:
            _acceptance(**{**ready, **changes}).require_automatic(Automation.PROMOTE, evidence)
        assert caught.value.code == code


def test_automatic_promotion_cannot_skip_private_evidence() -> None:
    with pytest.raises(ValidationError):
        _acceptance(allowed_automation=["promote"], automatic_release_evidence=["validation"])


def test_changing_the_acceptance_policy_changes_its_digest() -> None:
    assert _acceptance().digest() == _acceptance().digest()
    assert _acceptance().digest() != _acceptance(minimum_gain=0.01).digest()
