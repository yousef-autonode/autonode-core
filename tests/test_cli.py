import json
from pathlib import Path

import pytest
from conftest import EXAMPLES, example

from autonode_core.cli import main

VALID = [str(p) for p in sorted((EXAMPLES / "valid").glob("*.json"))]
DRY_RUN = ["--policy", str(EXAMPLES / "access_policy.json"), "--identity", "capture"]


def test_valid_examples_pass(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", *VALID]) == 0
    assert "event v1 -> v2" in capsys.readouterr().out
    spec = str(EXAMPLES / "task_spec.json")
    assert main(["dry-run", *VALID, *DRY_RUN, "--spec", spec]) == 0


def test_a_bad_line_is_reported_and_the_rest_still_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "records.jsonl"
    bad = example("invalid/other_customer.json")["record"]
    good = example("valid/1_task.json")
    path.write_text(f"{json.dumps(bad)}\n{json.dumps(good)}\n{json.dumps(good)}\n")
    assert main(["dry-run", str(path), *DRY_RUN]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "records.jsonl:1" in lines[0] and "cross_scope" in lines[0]
    assert "would be stored" in lines[1]
    assert "duplicate" in lines[2]


def test_unreadable_input_exits_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(tmp_path / "missing.json")]) == 1
    assert "unreadable_file" in capsys.readouterr().err


def test_schema_and_public_view_print_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schema", "event"]) == 0
    assert "attempt_id" in json.loads(capsys.readouterr().out)["properties"]
    assert main(["public-view", str(EXAMPLES / "task_spec.json")]) == 0
    assert "grader_ref" not in json.loads(capsys.readouterr().out)
