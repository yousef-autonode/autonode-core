"""jobs/public_exam.py, with everything but the GPUs."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from laptop import BASE
from test_cycle_job import Rented, job, shared
from test_finbalance import few

from autonode_core.environments import Finish

__all__ = ["few", "job", "shared"]


def test_it_carries_on_where_another_machine_stopped(
    job: Any, few: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import public_exam

    rented = Rented(tmp_path / "gpu")
    rented.job = job
    rented.agents["untrained"] = lambda view: Finish(message="I don't know.")
    rented.out_of_time_at = "train/"
    asked: list[Any] = []

    def platform(run: str, first: Any) -> Rented:
        assert first.digest() == BASE.digest()
        asked.append(run)
        return rented

    (tmp_path / "cases" / "about.json").write_text("{}")
    monkeypatch.setattr(public_exam, "Modal", platform)
    monkeypatch.setattr(public_exam, "OutOfTime", job.OutOfTime)
    monkeypatch.setattr(
        public_exam, "ROOT", _root(tmp_path, Path(public_exam.__file__).parent.parent)
    )
    main = getattr(public_exam.main, "raw", public_exam.main)
    main(small=True)
    output = tmp_path / "root" / "output"
    assert (output / "unfinished").exists()
    assert not (output / "finbalance" / "results.json").exists()
    main(small=True)
    assert not (output / "unfinished").exists()
    assert json.loads((output / "finbalance" / "results.json").read_text())["scores"]
    # The same run, so the live page shows one and not two, and no stronger model takes part.
    assert len(set(asked)) == 1 and rented.teacher is None
    sys.modules.pop("public_exam", None)


def _root(tmp_path: Path, real: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / "models").symlink_to(real / "models")
    return root
