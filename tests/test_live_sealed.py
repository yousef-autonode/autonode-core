"""What a whole run tells the people who watch never says how a kind of sealed case went."""

import json
from pathlib import Path
from typing import Any

import pytest
from laptop import careless_everywhere, cycle

from autonode_core import live
from autonode_core.live import Folder, View
from autonode_core.loop import Service


@pytest.mark.parametrize("passes", [True, False])
def test_no_kind_of_sealed_case_is_ever_told(
    make: Any, gpu: Any, monkeypatch: pytest.MonkeyPatch, passes: bool
) -> None:
    saved: list[str] = []
    write = Folder.write

    def kept(self: Folder, name: str, text: str) -> None:
        saved.append(text)
        write(self, name, text)

    monkeypatch.setattr(Folder, "write", kept)
    desk = make()
    desk.live([701, 702])
    exams = [desk.exams.load(name).sets for name in desk.ready_exams()]
    cases = [case for sets in exams for of in sets.values() for case in of]
    sealed = {str(case.inputs["message"]) for case in cases}
    kinds = {kind for case in cases for kind in case.slices}
    if not passes:
        measure = gpu.measure

        def worse(key: str, work: str, model: str, sets: Any, *more: Any) -> Any:
            asked = {str(case.inputs["message"]) for of in sets.values() for case in of}
            if asked <= sealed and not model.startswith("untrained"):
                gpu.agents[model] = careless_everywhere
            return measure(key, work, model, sets, *more)

        monkeypatch.setattr(gpu, "measure", worse)
    [trigger] = desk.look().triggers
    end = cycle(desk, trigger.reason)
    assert (end.ending != "quarantine") == passes, end.reason

    view = View(desk.sheets)
    run = view.run(view.runs()[0]["cycle"])
    assert run is not None
    test = next(stage for stage in run["stages"] if stage["name"] == "test")
    # The journal says it all, or this test would prove nothing.
    told = desk.journal.result(end.cycle_id, "test") or ""
    assert any(kind in told for kind in kinds)
    assert bool(test["reason"] == "passed every mark") == passes
    if passes:
        # The last word about a release is how it ended.
        assert end.ending == "promote" and run["releases"][-1]["decision"] == "promote"
    assert saved
    for text in saved:
        about = json.loads(text)
        if about["kind"] == "run":
            shown = json.dumps([about["things"], about["notes"], about["problem"]])
            assert not [kind for kind in kinds if kind in shown]
        assert not [one for one in sealed if json.dumps(one)[1:-1] in text]


def test_a_notice_reaches_only_the_page_of_its_own_run(make: Any, tmp_path: Path) -> None:
    desk = make()
    service = Service(desk)
    for place in (Folder(tmp_path / "another"), desk.sheets):
        with live.leading(place, "a run", cycle="c"):
            service.notice("cycle", "quarantine: worse on order cases by 0.200")
            service.notice("engine", f"it stopped while {place.path.name} ran")
    another, own = (View(place).run("c") for place in (Folder(tmp_path / "another"), desk.sheets))
    assert another is not None and own is not None and another["notes"] == []
    assert [note["text"] for note in own["notes"]] == ["it stopped while live ran"]
