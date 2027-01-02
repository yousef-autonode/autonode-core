"""What a step of training learns from, for the people who watch."""

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from autonode_core import live
from autonode_core.contracts import Method
from autonode_core.environments import Case
from autonode_core.environments.simulator import State
from autonode_core.models.engine import Message
from autonode_core.training.demonstrations import Demonstration
from autonode_core.training.rollouts import Rollout, by_task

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


@live.harmless
def examples(demos: Sequence[Demonstration]) -> Shown:
    """One for each example."""
    return [
        {"asked": one.opening, "taught": "\n".join(_said(one.messages[n]) for n in one.learned())}
        for one in demos
    ]


@live.harmless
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


@live.harmless
def tell_batches(trainer: Any, rows: Shown | None) -> None:
    """Tells at every step which rows of the training set it learns from. rows are as people
    should see them, in the order of the set. Nothing about the training changes."""
    if not live.watched() or not rows or len(rows) != len(trainer.train_dataset):
        return
    from transformers import TrainerCallback

    # Batches are fetched one step ahead, always in the order in which they are used.
    fetched: deque[list[int]] = deque()
    load = trainer.get_train_dataloader

    def listened() -> Any:
        loader = load()
        listen(loader)
        return loader

    @live.harmless
    def listen(loader: Any) -> None:
        fetch = loader.dataset.__getitems__

        def noted(places: list[int]) -> Any:
            fetched.append(list(places))
            return fetch(places)

        loader.dataset.__getitems__ = noted

    class Told(TrainerCallback):  # type: ignore[misc]
        def on_step_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            tell(state.global_step + 1, args.gradient_accumulation_steps)

    @live.harmless
    def tell(step: int, batches: int) -> None:
        used = [fetched.popleft() for _ in range(batches) if fetched]
        items = [{"place": place, **rows[place]} for batch in used for place in batch]
        live.lesson(step, "examples", items)

    trainer.get_train_dataloader = listened
    trainer.add_callback(Told())


@live.harmless
def tell_step(
    step: int,
    numbers: Mapping[str, float],
    readings: Mapping[str, Any],
    cases: Sequence[Case],
    rollouts: Sequence[Rollout],
    earned: Sequence[float | None],
    attempts: int,
) -> None:
    """One step of practice."""
    if live.watched():
        ends = by_task(rollouts, earned, attempts)
        live.point(step, numbers, tasks=ends, watch=readings)
        live.lesson(step, "tasks", tasks(cases, rollouts, earned, ends, attempts))


def tasks(
    cases: Sequence[Case],
    rollouts: Sequence[Rollout],
    earned: Sequence[float | None],
    outcomes: Sequence[Mapping[str, Any]],
    attempts: int,
) -> Shown:
    """Each task of a step with every attempt at it. The right end is for the judge, and no model
    ever sees it."""
    found = []
    for number, end in enumerate(outcomes):
        same = range(number * attempts, min((number + 1) * attempts, len(rollouts)))
        case, made = cases[same[0]], []
        ends = [case.expected_state, *(rollouts[n].receipt.final_state for n in same)]
        alike = _untouched(case.initial_state, ends)
        for n in same:
            receipt = rollouts[n].receipt
            changed = receipt.final_state != case.initial_state
            made.append(
                {
                    **live.attempt(receipt, rollouts[n].score),
                    "ended": end["attempts"][n - same[0]][0],
                    "reward": earned[n],
                    "after": _without(receipt.final_state, alike) if changed else None,
                }
            )
        found.append(
            {
                "case": case.case_id,
                "kinds": case.slices,
                "asked": _asked(case),
                "before": _without(case.initial_state, alike),
                "right_end": _without(case.expected_state, alike),
                "faults": {tool: str(fault) for tool, fault in case.faults.items()},
                "attempts": made,
            }
        )
    return found


def _asked(case: Case) -> str:
    """Documents as they are read, and not as JSON, where every new line is a sign."""
    if any("\n" in value for value in case.inputs.values() if isinstance(value, str)):
        return "\n".join(f"{name}: {live.as_text(one)}" for name, one in case.inputs.items())
    return live.as_text(case.inputs)


def _untouched(before: State, ends: Sequence[State]) -> set[str]:
    """Parts of long records that nobody changed or should have. Records that are cut off cannot be
    compared, so these leave room for the others."""
    if all(len(live.as_text(state)) <= live.LONGEST for state in (before, *ends)):
        return set()
    return {
        name for name in before if all(name in end and end[name] == before[name] for end in ends)
    }


def _without(state: State, names: set[str]) -> str:
    return live.as_text({name: part for name, part in state.items() if name not in names})
