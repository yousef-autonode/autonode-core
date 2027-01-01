"""What a step of training learns from, for the people who watch."""

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from autonode_core import live
from autonode_core.contracts import Method
from autonode_core.environments import Case
from autonode_core.models.engine import Message
from autonode_core.training.demonstrations import Demonstration
from autonode_core.training.rollouts import Rollout

Shown = Sequence[Mapping[str, Any]]
# Where the answers of each method come from.
SOURCES = {
    Method.SFT: "what was done for a request that ended well",
    Method.DISTILLATION: "the teacher",
    Method.SELF_DISTILLATION: "the model itself, with a correction in view",
    Method.EXPLAINED_CORRECTION: "the right step after a mistake of the model",
    Method.PREFERENCE: "the expert's step beside the model's own",
    Method.TOKEN_DISTILLATION: "the teacher, word by word",
}


def examples(demos: Sequence[Demonstration]) -> Shown:
    """One for each example."""
    return [
        {"asked": one.opening, "taught": "\n".join(_said(one.messages[n]) for n in one.learned())}
        for one in demos
    ]


def points(demos: Sequence[Demonstration], notes: Mapping[str, str]) -> Shown:
    """One for each reply that an example holds."""
    return [
        {"asked": one.opening, "taught": _said(one.messages[n]), "note": notes.get(one.opening)}
        for one in demos
        for n in one.learned()
    ]


def _said(message: Message) -> str:
    calls = [
        f"{call['function']['name']}({live.as_text(call['function']['arguments'])})"
        for call in message.get("tool_calls") or ()
    ]
    return "\n".join(filter(None, [live.as_text(message.get("content") or ""), *calls]))


def tell_batches(trainer: Any, rows: Shown) -> None:
    """Tells at every step which rows of the training set it learns from. rows are as people
    should see them, in the order of the set. Nothing about the training changes."""
    if not live.watched() or len(rows) != len(trainer.train_dataset):
        return
    from transformers import TrainerCallback

    # Batches are fetched one step ahead, always in the order in which they are used.
    fetched: deque[list[int]] = deque()
    load = trainer.get_train_dataloader

    def listened() -> Any:
        loader = load()
        fetch = loader.dataset.__getitems__

        def noted(places: list[int]) -> Any:
            fetched.append(list(places))
            return fetch(places)

        loader.dataset.__getitems__ = noted
        return loader

    class Told(TrainerCallback):  # type: ignore[misc]
        def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            used = [fetched.popleft() for _ in range(args.gradient_accumulation_steps) if fetched]
            items = [{"place": place, **rows[place]} for batch in used for place in batch]
            live.lesson(state.global_step + 1, "examples", items)

    trainer.get_train_dataloader = listened
    trainer.add_callback(Told())


def tasks(
    cases: Sequence[Case],
    rollouts: Sequence[Rollout],
    earned: Sequence[float | None],
    ends: Sequence[Mapping[str, Any]],
    attempts: int,
) -> Shown:
    """Each task of a step with every attempt at it. The right end is for the judge, and no model
    ever sees it."""
    found = []
    for number, end in enumerate(ends):
        same = range(number * attempts, min((number + 1) * attempts, len(rollouts)))
        case, made = cases[same[0]], []
        for n in same:
            receipt = rollouts[n].receipt
            changed = receipt.final_state != case.initial_state
            made.append(
                {
                    **live.attempt(receipt, rollouts[n].score),
                    "ended": end["attempts"][n - same[0]][0],
                    "reward": earned[n],
                    "after": live.as_text(receipt.final_state) if changed else None,
                }
            )
        found.append(
            {
                "case": case.case_id,
                "kinds": case.slices,
                "asked": live.as_text(case.inputs),
                "before": live.as_text(case.initial_state),
                "right_end": live.as_text(case.expected_state),
                "faults": {tool: str(fault) for tool, fault in case.faults.items()},
                "attempts": made,
            }
        )
    return found
