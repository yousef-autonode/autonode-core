import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES, PROVENANCE
from test_models import ScriptedModel
from test_selection import ACCEPTANCE, scores

from autonode_core.cli import main
from autonode_core.contracts import DatasetVersion, Method, Split, Task, Trial
from autonode_core.environments import Finish
from autonode_core.errors import AutoNodeError
from autonode_core.models import (
    AdapterManifest,
    Decoding,
    Engine,
    Generation,
    ModelManifest,
    file_digest,
    opening_messages,
    tool_definitions,
)
from autonode_core.policy import AccessPolicy
from autonode_core.portability import (
    Document,
    ExportTerms,
    Kind,
    Measured,
    Move,
    Reference,
    build_package,
    check_references,
    decide_migration,
    record_references,
    restore,
    verify_package,
)
from autonode_core.release import Bundle
from autonode_core.store import Ledger
from autonode_testbench.helpdesk import careful_agent, generate_cases, hasty_agent, task_spec

SPEC = task_spec()
ENVIRONMENT = {"vllm": "0.35.0"}
TERMS = ExportTerms(
    scope_id="demo_customer",
    kinds=frozenset(Kind),
    copy_licenses=frozenset({"apache-2.0"}),
    restrictions=("Keep the licence text with the weights.",),
    approved_by="yousef",
)


class Setup:
    """A small stand-in for a model, with everything around it real."""

    def __init__(self, place: Path, access: AccessPolicy) -> None:
        self.access, self.target = access, place / "package"
        self.model, self.adapter = place / "weights", place / "lora"
        for folder, names in (
            (self.model, ("config.json", "model.safetensors", "tokenizer.json")),
            (self.adapter, ("adapter.safetensors",)),
        ):
            folder.mkdir()
            for name in names:
                (folder / name).write_text(f"contents of {name}")
        self.manifest = ModelManifest(
            source="Example/Model",
            revision="0" * 40,
            license="apache-2.0",
            architecture="Example",
            precision="bfloat16",
            context_limit=1000,
            stop_token_ids=(1,),
            files=self.files(self.model),
        )
        self.bundle = Bundle(
            scope_id="demo_customer",
            model=self.manifest,
            task_spec_digest=SPEC.digest(),
            decoding=Decoding(),
            environment=ENVIRONMENT,
            evaluation_id="evaluation-1",
        )
        self.documents = [
            Document(
                Kind.ACCEPTANCE_POLICY, "acceptance_policy.json", ACCEPTANCE.model_dump_json()
            ),
            Document(Kind.EVALUATION, "evidence/evaluation.json", '{"gain": 0.4}'),
            Document(Kind.RUNTIME_LOCK, "requirements.lock", "vllm==0.35.0\n"),
            Document(Kind.REFERENCES, "references.jsonl", '{"text": "hello"}\n'),
        ]

    @staticmethod
    def files(folder: Path) -> dict[str, str]:
        return {path.name: file_digest(path) for path in folder.iterdir()}

    def with_adapter(self) -> None:
        adapter = AdapterManifest(
            adapter_id="lora-1",
            scope_id="demo_customer",
            base_digest=self.manifest.digest(),
            files=self.files(self.adapter),
        )
        self.bundle = self.bundle.model_copy(update={"adapter": adapter})

    def build(self, copy: bool = True, terms: ExportTerms = TERMS, **about: Any) -> Path:
        build_package(
            self.target,
            self.bundle,
            SPEC,
            self.documents,
            terms,
            self.access,
            self.model if copy else None,
            self.adapter if self.bundle.adapter else None,
            **about,
        )
        return self.target


@pytest.fixture
def setup(tmp_path: Path, policy: AccessPolicy) -> Setup:
    return Setup(tmp_path, policy)


# Building


def test_a_package_can_be_moved_and_restored(setup: Setup, tmp_path: Path) -> None:
    setup.with_adapter()
    (setup.model / "notes.txt").write_text("not part of the model")
    package = setup.build(left_out={"training data": "customer records"})
    moved = tmp_path / "elsewhere" / "package"
    shutil.copytree(package, moved)
    shutil.rmtree(setup.model)
    restored = restore(moved, ENVIRONMENT)
    assert restored.bundle == setup.bundle and restored.spec == SPEC
    assert restored.model_folder == moved / "model"
    assert not (moved / "model" / "notes.txt").exists()
    inventory = verify_package(moved)
    assert inventory.fetch_model is None and "training data" in inventory.left_out
    guide = (moved / "RUN.md").read_text()
    assert "The model is included" in guide and "vllm: 0.35.0" in guide


def test_a_model_that_is_not_included_must_be_there_already(setup: Setup, tmp_path: Path) -> None:
    package = setup.build(copy=False)
    inventory = verify_package(package)
    assert inventory.fetch_model == "Example/Model@" + "0" * 40
    models = tmp_path / "models"
    for given in (None, models):
        with pytest.raises(AutoNodeError, match="missing_base"):
            restore(package, ENVIRONMENT, given)
    shutil.copytree(setup.model, models / "Example/Model" / ("0" * 40))
    assert restore(package, ENVIRONMENT, models).bundle == setup.bundle
    (models / "Example/Model" / ("0" * 40) / "tokenizer.json").write_text("another tokenizer")
    with pytest.raises(AutoNodeError, match=r"model_file_mismatch: tokenizer\.json"):
        restore(package, ENVIRONMENT, models)


def test_a_model_trained_here_must_be_included(setup: Setup) -> None:
    trained = setup.manifest.model_copy(update={"derived_from": "sha256:" + "0" * 64})
    setup.bundle = setup.bundle.model_copy(update={"model": trained})
    with pytest.raises(AutoNodeError, match="missing_base"):
        setup.build(copy=False)
    assert not setup.target.exists()


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"copy_licenses": frozenset()}, "license_forbids_copy"),
        ({"kinds": frozenset(Kind) - {Kind.WEIGHTS}}, "export_forbidden"),
        ({"kinds": frozenset(Kind) - {Kind.EVALUATION}}, "export_forbidden"),
        ({"scope_id": "someone_else"}, "wrong_scope"),
    ],
)
def test_nothing_leaves_beyond_the_terms(setup: Setup, changes: Any, code: str) -> None:
    with pytest.raises(AutoNodeError, match=code):
        setup.build(terms=TERMS.model_copy(update=changes))
    assert not setup.target.exists()


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("token = hf_" + "a" * 34, "credential_found"),
        ("-----BEGIN RSA PRIVATE KEY-----", "credential_found"),
        ('{"seen": [{"expected_state": {"r1": "closed"}}]}', "private_field"),
        ('{"ok": 1}\n{"expected_state": 2}\n', "private_field"),
        ('{"record_type": "task", "inputs": {}}', "customer_record"),
        ('{"record_type": "private_evidence"}', "customer_record"),
    ],
)
def test_what_must_stay_is_found(setup: Setup, text: str, code: str) -> None:
    setup.documents.append(Document(Kind.RECIPE, "notes.jsonl", text))
    with pytest.raises(AutoNodeError, match=code) as caught:
        setup.build()
    assert "hf_" not in str(caught.value) and not setup.target.exists()


def test_customer_data_needs_permission_to_leave(setup: Setup) -> None:
    setup.documents[-1] = replace(setup.documents[-1], fields=("input.message",))
    with pytest.raises(AutoNodeError, match="missing_permission"):
        setup.build()
    grants = {**setup.access.grants, "input.message": frozenset({"export"})}
    setup.access = AccessPolicy.model_validate(setup.access.model_dump() | {"grants": grants})
    setup.build()


@pytest.mark.parametrize("position", range(4))
def test_a_package_without_its_evidence_is_not_built(setup: Setup, position: int) -> None:
    del setup.documents[position]
    with pytest.raises(AutoNodeError, match="incomplete_package"):
        setup.build()


def test_a_release_without_an_evaluation_or_with_another_task_is_refused(setup: Setup) -> None:
    good = setup.bundle
    for changes, code in (
        ({"evaluation_id": None}, "incomplete_package"),
        ({"task_spec_digest": "sha256:" + "0" * 64}, "task_changed"),
    ):
        setup.bundle = good.model_copy(update=changes)
        with pytest.raises(AutoNodeError, match=code):
            setup.build()


@pytest.mark.parametrize("path", ["../outside.txt", "/tmp/outside.txt", "a/../../b", "..\\b"])
def test_files_stay_inside_the_package(setup: Setup, path: str) -> None:
    setup.documents.append(Document(Kind.RECIPE, path, "text"))
    with pytest.raises(AutoNodeError, match="unsafe_path"):
        setup.build()


@pytest.mark.parametrize("path", ["bundle.json", "inventory.json"])
def test_a_document_cannot_take_the_place_of_another(setup: Setup, path: str) -> None:
    setup.documents.append(Document(Kind.RECIPE, path, "text"))
    with pytest.raises(AutoNodeError, match="repeated_file"):
        setup.build()


@pytest.mark.parametrize("name", ["weights/model.safetensors", "lora/adapter.safetensors"])
def test_weights_other_than_the_tested_ones_are_not_packed(setup: Setup, name: str) -> None:
    setup.with_adapter()
    (setup.target.parent / name).write_text("retrained since")
    with pytest.raises(AutoNodeError, match="model_file_mismatch"):
        setup.build()
    assert not setup.target.exists()


def test_an_existing_folder_is_not_overwritten(setup: Setup) -> None:
    setup.target.mkdir()
    with pytest.raises(AutoNodeError, match="target_exists"):
        setup.build()


# Receiving


def test_a_changed_missing_or_added_file_is_noticed(setup: Setup) -> None:
    package = setup.build()
    model = package / "model" / "model.safetensors"
    original = model.read_text()
    model.write_text("other")
    with pytest.raises(AutoNodeError, match="file_changed"):
        verify_package(package)
    model.unlink()
    with pytest.raises(AutoNodeError, match="missing_file"):
        verify_package(package)
    model.write_text(original)
    verify_package(package)
    (package / "extra.txt").write_text("customer data left by mistake")
    with pytest.raises(AutoNodeError, match=r"unlisted_file: extra\.txt"):
        verify_package(package)


def test_a_package_cannot_reach_outside_its_folder(setup: Setup, tmp_path: Path) -> None:
    package = setup.build()
    (package / "link").symlink_to(tmp_path)
    with pytest.raises(AutoNodeError, match="unsafe_path"):
        verify_package(package)
    (package / "link").unlink()
    inventory = json.loads((package / "inventory.json").read_text())
    inventory["items"][0]["path"] = "../weights/config.json"
    (package / "inventory.json").write_text(json.dumps(inventory))
    shutil.move(package / "RUN.md", tmp_path / "RUN.md")
    with pytest.raises(AutoNodeError):
        verify_package(package)


def test_an_inventory_for_another_release_is_refused(setup: Setup) -> None:
    package = setup.build()
    inventory = json.loads((package / "inventory.json").read_text())
    inventory["bundle"] = "sha256:" + "0" * 64
    (package / "inventory.json").write_text(json.dumps(inventory))
    with pytest.raises(AutoNodeError, match="wrong_bundle"):
        verify_package(package)


def test_other_software_versions_are_refused(setup: Setup) -> None:
    with pytest.raises(AutoNodeError, match="environment_changed"):
        restore(setup.build(), {"vllm": "0.36.0"})


def test_a_package_with_an_added_file_is_not_restored(setup: Setup) -> None:
    package = setup.build()
    (package / "sitecustomize.py").write_text("print('hello')")
    with pytest.raises(AutoNodeError, match="unlisted_file"):
        restore(package, ENVIRONMENT)


def test_an_adapter_for_another_model_is_refused(setup: Setup) -> None:
    setup.with_adapter()
    newer = setup.manifest.model_copy(update={"revision": "1" * 40})
    setup.bundle = setup.bundle.model_copy(update={"model": newer})
    with pytest.raises(AutoNodeError, match="incompatible_adapter"):
        restore(setup.build(), ENVIRONMENT)


def test_a_separate_process_can_check_the_package(setup: Setup, tmp_path: Path) -> None:
    """Outside the repository, with nothing but the package and the installed code."""
    package = setup.build(copy=False, left_out={"training data": "customer records"})
    command = [sys.executable, "-m", "autonode_core.cli", "package", str(package)]
    paths = os.pathsep.join(filter(None, sys.path))
    done = subprocess.run(
        command, cwd=tmp_path, env={"PYTHONPATH": paths}, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert "download it: Example/Model@" in done.stdout and "left out: training data" in done.stdout


# Reference answers

PROMPTS = [opening_messages(SPEC.public_view(), case.inputs) for case in generate_cases(7, 20)]
TOOLS = tool_definitions(SPEC.public_view())


class Counted:
    """A scripted model whose prompt length can change, as with another chat template."""

    def __init__(self, agent: Any, extra: int = 0, spacing: bool = False) -> None:
        self.model, self.extra, self.spacing = ScriptedModel(agent), extra, spacing

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        reply = self.model.generate(messages, tools, decoding)
        calls = reply.calls
        if self.spacing:
            calls = tuple((n, json.dumps(json.loads(a), indent=1)) for n, a in calls)
        return replace(reply, prompt_tokens=reply.prompt_tokens + self.extra, calls=calls)


def test_a_faithful_copy_gives_the_reference_answers() -> None:
    known = record_references(Counted(careful_agent), PROMPTS, TOOLS, Decoding())
    lines = [Reference.model_validate_json(r.model_dump_json()) for r in known]
    same = check_references(Counted(careful_agent, spacing=True), lines, Decoding())
    assert same.checked == same.same_calls == 20 and same.accepted(1)


@pytest.mark.parametrize(
    "copy", [Counted(careful_agent, extra=1), Counted(lambda view: Finish(message="bye"))]
)
def test_another_template_or_model_is_noticed(copy: Engine) -> None:
    known = record_references(Counted(careful_agent), PROMPTS, TOOLS, Decoding())
    assert not check_references(copy, known, Decoding()).accepted(0.95)


def test_reference_answers_must_be_repeatable() -> None:
    with pytest.raises(AutoNodeError, match="random_reference"):
        record_references(Counted(hasty_agent), PROMPTS, TOOLS, Decoding(temperature=0.7))
    with pytest.raises(AutoNodeError, match="no_references"):
        check_references(Counted(hasty_agent), [], Decoding())


# Another foundation model


def move(base: Measured, candidate: Measured | None, existing: int = 180) -> Any:
    return decide_migration(scores(existing), base, candidate, ACCEPTANCE, maximum_loss=0.02)


def test_the_release_in_use_stays_if_the_new_model_is_worse() -> None:
    found = move(Measured(scores(120), 500), Measured(scores(170), 500))
    assert found.move is Move.KEEP
    assert set(found.obstacles) == {Move.NEW_BASE, Move.NEW_CANDIDATE}


def test_a_trained_new_model_replaces_the_old_one_if_it_loses_nothing() -> None:
    assert move(Measured(scores(120), 500), Measured(scores(180), 500)).move is Move.NEW_CANDIDATE


def test_a_case_nobody_can_tell_about_is_noted_and_does_not_rule_out_a_model() -> None:
    found = scores(185)
    last = max(n for n, one in enumerate(found) if not one.success)
    found[last] = found[last].model_copy(update={"doubt": 1})
    chosen = move(Measured(found, 500), None)
    assert chosen.move is Move.NEW_BASE and not chosen.obstacles
    assert "nobody can tell how 1 of" in chosen.unknown[Move.NEW_BASE]


def test_training_that_adds_nothing_is_skipped() -> None:
    same = Measured(scores(185), 500)
    found = move(same, same)
    assert found.move is Move.NEW_BASE and "untrained" in found.obstacles[Move.NEW_CANDIDATE][0]
    assert move(same, None).move is Move.NEW_BASE
    better = Measured(scores(198), 500)
    assert move(same, better).move is Move.NEW_CANDIDATE


@pytest.mark.parametrize("flaw", [Measured(scores(195, 3), 500), Measured(scores(195), 2500)])
def test_a_newer_model_must_meet_every_other_requirement(flaw: Measured) -> None:
    assert move(Measured(scores(120), 500), flaw).move is Move.KEEP


def test_a_loss_cannot_be_negative() -> None:
    with pytest.raises(ValueError, match="maximum_loss"):
        decide_migration(scores(1), Measured(scores(1), 1), None, ACCEPTANCE, -0.1)


# A deletion request


def test_a_deletion_request_finds_the_models_built_on_the_data(
    tmp_path: Path, policy: AccessPolicy, task: Task, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ledger.sqlite"
    with Ledger(path) as ledger:
        sessions = {i.name: ledger.session(policy, i) for i in policy.identities}
        sessions["capture"].append(task)
        snapshot = sessions["curator"].take_snapshot([], PROVENANCE)
        about: dict[str, Any] = {"scope_id": "demo_customer", "provenance": PROVENANCE}
        data = DatasetVersion(
            **about,
            snapshot_id=snapshot.record_id,
            split=Split.TRAIN,
            content="sha256:" + "0" * 64,
            row_count=1,
            source_task_ids=(task.record_id,),
        )
        sessions["curator"].append(data)
        sessions["trainer"].append(
            Trial(
                **about,
                method=Method.SFT,
                parent_model="base",
                dataset_id=data.record_id,
                seed=0,
                status="completed",
                candidate_model="trained-on-it",
            )
        )
    command = ["affected", str(path), task.record_id, "--policy"]
    command += [str(EXAMPLES / "access_policy.json"), "--identity"]
    assert main([*command, "evaluator"]) == 0
    assert "models: trained-on-it" in capsys.readouterr().out
    # These would see too little, and wrongly report that nothing is affected.
    for other in ("curator", "trainer", "releaser"):
        assert main([*command, other]) == 1
    command[2] = "unknown"
    assert main([*command, "evaluator"]) == 1
