"""What the independent review of 2026-12-30 tried, where the other tests do not try it already."""

import json
from collections.abc import Callable
from typing import Any

from laptop import ONCE, SMALL, Laptop, careless_everywhere, cycle, fails, skilled

from autonode_core.continual import Always, Ending
from autonode_core.contracts import Method, Release
from autonode_core.loop import UNTRAINED, Service, Steps
from autonode_core.selection import TrialPolicy
from autonode_testbench.full_cycle import Desk
from autonode_testbench.helpdesk import group_of


def test_rare_serious_errors_after_a_promotion_are_noticed_too(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    assert cycle(desk).ending is Ending.PROMOTE

    def rare(view: Any) -> Any:
        number = int(view.inputs["request_id"].split("-")[1])
        return (careless_everywhere if number % 6 == 0 else skilled)(view)

    desk.engine_of(desk.in_use()).agent = rare  # type: ignore[attr-defined]
    desk.live([703, 704])
    service = Service(desk)
    service.watch()
    assert desk.in_use() == desk.original
    assert "unauthorised_change" in service.notices()[0].text


def test_a_deletion_request_finds_the_release_that_learned_from_it(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    assert cycle(desk).ending is Ending.PROMOTE
    found = [desk.affected(one.task.record_id) for one in desk.lived()]
    learned = [one for one in found if one.datasets]
    model = desk.find_bundle(desk.in_use()).model.digest()
    releases = {release.record_id for release in desk.session("releaser").all(Release)}
    assert len(learned) > 50
    assert all(model in one.models and set(one.releases) == releases for one in learned)


def test_the_loop_improves_a_second_time(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    gpu.results_in = dict.fromkeys(Method, fails(3))
    first = cycle(desk)
    assert first.ending is Ending.PROMOTE, first.reason
    before, trained = desk.in_use(), len(gpu.taught)
    gpu.results_in = dict.fromkeys(Method, skilled)
    desk.live([703, 704])
    assert desk.look().triggers
    second = cycle(desk, "again")
    assert second.ending is Ending.PROMOTE, second.reason
    assert desk.in_use() not in (before, desk.original)
    # Every cycle starts from the untrained model with everything learned so far, so that mistakes
    # do not pile up from one model to the next.
    assert UNTRAINED in {start for *_, start in gpu.taught[trained:]}


def test_a_worse_model_does_not_win_on_price(make: Callable[..., Desk], gpu: Laptop) -> None:
    """With the numbers the GPU job uses. One in forty wrong is a real difference."""
    gpu.results_in = dict.fromkeys(Method, fails(40)) | {Method.REINFORCEMENT: skilled}
    gpu.seconds = {Method.SFT: 10, Method.REINFORCEMENT: 100}
    rules = TrialPolicy(
        efforts=(1,), compute_per_trial=1000, total_compute=7000, close=0.01, seeds=(0, 1)
    )
    desk = make(rules, **SMALL)
    desk.live([701, 702])
    steps = Steps(desk)
    data = steps.curate("curate", desk.freeze("missed"))
    steps.select("select", data, steps.maximum_compute, Always())
    [path] = desk.folder.glob("decision-*.json")
    decision = json.loads(path.read_text())
    gains = {t["recipe"]: t["gain"] for t in decision["trials"]}
    assert gains[decision["recipe"]] == max(gains.values()), gains


def test_nothing_in_a_sealed_test_was_used_to_choose(make: Callable[..., Desk]) -> None:
    desk = make()
    used = {group_of(c) for cases in desk.exams.validation.sets.values() for c in cases}
    for name in desk.exams.names():
        assert not used & {group_of(case) for case in desk.exams.load(name).sets["reworded"]}
