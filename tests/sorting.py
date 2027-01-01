"""The smallest whole workflow: put a note into the right one of three boxes. A model that fits on
any computer learns it in a minute, so the whole loop can run with real training."""

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from autonode_core.environments import (
    Action,
    Case,
    Finish,
    Receipt,
    ToolCall,
    ToolResult,
    ToolStatus,
    View,
)
from autonode_core.evaluation import CaseScore
from autonode_core.loop import CaseSets, Worked, Workflow
from autonode_core.loop.memory import from_work
from autonode_core.models import ModelManifest, opening_messages, tool_definitions
from autonode_core.models.agent import call_message, result_message
from autonode_core.models.template import describe as describe_base
from autonode_core.training import Demonstration, encode_all
from autonode_core.training.teacher import instruct, quoted
from autonode_core.workflows import FieldSpec, FieldType, TaskSpec, ToolSpec
from autonode_testbench.family import Family
from autonode_testbench.practice import worked_by_expert
from autonode_testbench.workplace import Traffic

BOXES = {
    "red": ("apple", "rose", "brick"),
    "green": ("grass", "frog", "leaf"),
    "blue": ("sea", "sky", "jeans"),
}
BOX_OF = {word: box for box, words in BOXES.items() for word in words}

SPEC = TaskSpec(
    scope_id="demo_customer",
    task_family="sorting",
    version=1,
    instructions="Put the note into the red, green or blue box.",
    inputs=(FieldSpec(name="message", type=FieldType.STRING, description="The note"),),
    tools=(
        ToolSpec(
            name="put",
            description="Puts the note into a box",
            parameters=(
                FieldSpec(
                    name="box",
                    type=FieldType.STRING,
                    description="Which box",
                    choices=tuple(BOXES),
                ),
            ),
        ),
    ),
    decision_point="when the note arrives",
    outcome_source="simulator",
    outcome_due_seconds=86_400,
    success_metric="share of notes in the right box",
    grader_ref="sorting.state.v1",
)


class Boxes:
    revision = "sorting-1"
    interactive = True

    def call(self, state: dict[str, Any], tool: str, arguments: dict[str, Any]) -> Any:
        state["box"] = arguments["box"]
        return "ok"


def cases(seed: int, count: int) -> list[Case]:
    rng = random.Random(seed)
    made = []
    for number in range(count):
        word = rng.choice(tuple(BOX_OF))
        name = "".join(rng.choice("bdgklmnprst") + rng.choice("aeiou") for _ in range(4))
        made.append(
            Case(
                case_id=f"N{seed}-{number}/{word}",
                family=name,
                inputs={"message": f"{word} {word} {word} {word} {name}"},
                initial_state={"box": None},
                expected_state={"box": BOX_OF[word]},
                slices=(BOX_OF[word],),
            )
        )
    return made


class _Judge:
    def __init__(self, version: str, right: Callable[[Receipt], bool]) -> None:
        self.version, self._right = version, right

    def grade(self, receipt: Receipt) -> CaseScore:
        return CaseScore(
            case_id=receipt.case_id,
            family=receipt.family,
            slices=receipt.slices,
            success=self._right(receipt),
        )


def _by_state(receipt: Receipt) -> bool:
    return receipt.final_state == receipt.expected_state


def _by_actions(receipt: Receipt) -> bool:
    put = [step.action.arguments.get("box") for step in receipt.steps]
    return bool(put) and put[-1] == receipt.expected_state["box"]


def expert(case: Case) -> Callable[[View], Action]:
    box = case.expected_state["box"]

    def act(view: View) -> Action:
        return (
            Finish(message="done") if view.history else ToolCall(tool="put", arguments={"box": box})
        )

    return act


def correction(case: Case) -> str:
    return f"It belongs in the {case.expected_state['box']} box."


def describe(
    inputs: Mapping[str, Any], before: Mapping[str, Any], after: Mapping[str, Any]
) -> tuple[str, tuple[str, ...]]:
    return str(inputs["message"]).split()[-1], (str(after["box"]),)


def withhold(inputs: Mapping[str, Any], before: Any, steps: Sequence[Any]) -> Any:
    return before


def harder(worked: Worked, count: int) -> list[Worked]:
    """The same kind of note with a word in it that belongs in another box."""
    word, *_, name = str(worked.case.inputs["message"]).split()
    made = []
    for other in [w for w in BOX_OF if BOX_OF[w] != BOX_OF[word]][:count]:
        case = worked.case.model_copy(
            update={
                "case_id": f"{worked.case.case_id}+{other}",
                "inputs": {"message": f"{word} {word} {other} {word} {name}"},
            }
        )
        made += worked_by_expert(FAMILY, [case])
    return made


FAMILY = Family(
    spec=lambda: SPEC,
    simulator=Boxes,
    grader=lambda: _Judge("sorting.state.v1", _by_state),
    reward=lambda: _Judge("sorting.actions.v1", _by_actions),
    expert=expert,
    correction=correction,
    label=lambda case_id: case_id.split("/", 1)[1],
    duplicate_on=("message",),
    explain=correction,
)
WORKFLOW = Workflow(
    spec=SPEC,
    simulator=Boxes(),
    grader=FAMILY.grader(),
    reward=FAMILY.reward(),
    duplicate_on=("message",),
    describe=describe,
    withhold=withhold,
    harder=harder,
    practice=lambda count: worked_by_expert(FAMILY, cases(77, count)),
    reply_tokens=40,
    prompt_tokens=1000,
)
TRAFFIC = Traffic(FAMILY, cases)


def measuring(seed: int, count: int) -> CaseSets:
    return CaseSets(
        written_by="a_stand_in",
        sets={"standard": tuple(cases(seed, count))},
        unfamiliar=("standard",),
    )


def _shown(case: Case, box: str, note: str | None) -> Demonstration:
    task = SPEC.public_view()
    messages = opening_messages(task, case.inputs)
    messages += [
        call_message("call_1", "put", {"box": box}),
        result_message("call_1", ToolResult(status=ToolStatus.OK, result="ok")),
        {"role": "assistant", "content": "done"},
    ]
    return Demonstration(
        messages if note is None else instruct(messages, note), tool_definitions(task)
    )


MOST_STEPS = 2000
Shown = Callable[[Case, str, str | None], Demonstration]


def _lessons(seed: int, count: int, knows: bool, shown: Shown) -> list[Demonstration]:
    rng, made = random.Random(seed), []
    for number, case in enumerate(cases(seed, count)):
        box, told = rng.choice(tuple(BOXES)), number % 4 > 0
        if knows and not told:
            box = str(case.expected_state["box"])
        note = correction(case.model_copy(update={"expected_state": {"box": box}}))
        if number % 4 < 3:
            note = _remembered(rng, case, box)
        made.append(shown(case, box, note if told else None))
    return made


def _remembered(rng: random.Random, case: Case, box: str) -> str:
    """Notes of the same kind of request, as a memory shows them."""
    word = str(case.inputs["message"]).split()[0]
    alike = [one for one in cases(rng.randrange(10**6), 60) if one.case_id.endswith(f"/{word}")]
    told = [one.model_copy(update={"expected_state": {"box": box}}) for one in alike[:3]]
    worked = worked_by_expert(FAMILY, told)
    # An expert explains some of them.
    worked = [replace(one, why=one.note if rng.random() < 0.5 else "") for one in worked]
    # Put into words by the memory itself, so that the base knows the very form it will see.
    return quoted(entry.text for entry in from_work(WORKFLOW, worked))


def words(shown: Shown = _shown) -> list[str]:
    """What a tokenizer has to know."""
    return [json.dumps(vars(one)) for one in _lessons(1, 300, True, shown)]


def raised(
    folder: Path, manifest: ModelManifest, knows: bool, shown: Shown = _shown
) -> ModelManifest:
    """Teaches a model with random weights to use the tool and to follow a note. Which note belongs
    in which box it only learns if it knows, so that there is something left for the loop.

    Its words come out differently each time, and with them how fast it learns. So it goes on until
    it can do it with notes that it has not seen."""
    import torch

    from autonode_core.models.manifest import load_weights

    torch.manual_seed(0)
    model = load_weights(manifest, folder).train()
    best = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fresh = encode_all(folder, manifest, _lessons(3, 200, knows, shown), 4096)
    fresh = [row for number, row in enumerate(fresh) if knows or number % 4][:96]

    def batch(rows: Sequence[Any]) -> tuple[Any, Any]:
        longest = max(len(row.input_ids) for row in rows)
        # Padding on the right only follows what counts.
        ids = [row.input_ids + [0] * (longest - len(row.input_ids)) for row in rows]
        labels = [row.labels + [-100] * (longest - len(row.labels)) for row in rows]
        return torch.tensor(ids), torch.tensor(labels)

    def right() -> float:
        good = 0
        with torch.no_grad():
            for start in range(0, len(fresh), 16):
                ids, labels = batch(fresh[start : start + 16])
                said = model(input_ids=ids).logits[:, :-1].argmax(-1)
                good += int(((said == labels[:, 1:]) | (labels[:, 1:] < 0)).all(1).sum())
        return good / len(fresh)

    for step in range(MOST_STEPS):
        if step % 100 == 0:
            # Never the same lesson twice, or it would learn them by heart.
            lessons = _lessons(1000 + step, 1600, knows, shown)
            rows = encode_all(folder, manifest, lessons, 4096)
        ids, labels = batch(rows[step % 100 * 16 :][:16])
        for group in best.param_groups:
            group["lr"] = 5e-4 * min(1, (step + 1) / 50)
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        best.step()
        best.zero_grad()
        if step % 50 == 49:
            share = right()
            print("raising", step + 1, round(float(loss.detach()), 3), round(share, 2), flush=True)
            if share >= 0.98:
                break
    else:
        raise AssertionError(
            "the base never learned to follow a note, so the loop would show nothing"
        )
    model.save_pretrained(folder)
    return describe_base(folder, manifest.source, manifest.revision, manifest.license)
