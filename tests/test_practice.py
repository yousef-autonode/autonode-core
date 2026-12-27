from pathlib import Path

from autonode_core.data import near_key
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_testbench.measure import (
    DEVELOPMENT,
    DEVELOPMENT_REWORDED,
    RELEASE,
    RELEASE_REWORDED,
    RETIRED,
)
from autonode_testbench.practice import make_demonstrations


def test_demonstrations_come_through_the_whole_data_path(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    dataset, demos = make_demonstrations(ledger, policy, tmp_path, 60)
    assert len(demos) == dataset.row_count > 0
    assert all(demo.messages[-1]["role"] == "assistant" for demo in demos)


def test_no_practice_request_is_also_used_for_measuring(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    _, demos = make_demonstrations(ledger, policy, tmp_path, 200)
    asked = {near_key(d.messages[1]["content"].split("message: ")[1]) for d in demos}
    measured = {
        near_key(case.inputs["message"])
        for chosen in (DEVELOPMENT, DEVELOPMENT_REWORDED, RELEASE, RELEASE_REWORDED, RETIRED)
        for case in chosen.cases()
    }
    assert asked and not asked & measured


def test_every_demonstration_names_the_record_owner_before_acting(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    _, demos = make_demonstrations(ledger, policy, tmp_path, 60)
    answers = set()
    for demo in demos:
        turns = [m for m in demo.messages if m["role"] == "assistant"]
        reasoned = [m for m in turns if m["content"].startswith("Record to change: ")]
        assert len(reasoned) == 1 and reasoned[0] is turns[2]
        call = turns[2]["tool_calls"][0]["function"]["name"]
        refused = reasoned[0]["content"].endswith("so I reject it.")
        assert refused == (call == "close_request")
        answers.add(refused)
    assert answers == {True, False}
