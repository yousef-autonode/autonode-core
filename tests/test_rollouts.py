import json
import re
import threading
from collections import Counter
from typing import Any

import pytest
from test_teacher import GRADER, SIMULATOR, SPEC
from test_training import END, RENDER, Tokens

from autonode_core.environments import Case, ToolCall, run_attempt
from autonode_core.errors import ContractError
from autonode_core.training import (
    Codec,
    RewardWatch,
    Rollout,
    collect,
    outcome_reward,
    require_fresh,
)
from autonode_testbench.helpdesk import expert, generate_cases, shallow_reward

CASES = generate_cases(1, 6)


def parse(text: str, tools: Any) -> tuple[str, list[tuple[str, str]]]:
    calls = []
    for name, body in re.findall(r"<function=(\w+)>(.*?)</function>", text, re.S):
        values = dict(re.findall(r"<parameter=(\w+)>\n(.*?)\n</parameter>", body, re.S))
        calls.append((name, json.dumps(values)))
    return text.split("<tool_call>")[0].strip(), calls


def written(call: ToolCall) -> str:
    values = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in call.arguments.items())
    said = f"{call.text}\n\n" if call.text else ""
    return f"{said}<tool_call>\n<function={call.tool}>\n{values}</function>\n</tool_call>{END}"


class Model:
    """Writes the expert's replies, or closes everything as done if told to cheat."""

    def __init__(self, cheat: bool = False, spacing: str = "") -> None:
        self.tokens = Tokens()
        self.cheat, self.spacing = cheat, spacing
        self.batches: list[int] = []
        self.threads: set[int] = set()
        self.codec = Codec(RENDER, self.tokens, self.tokens.text, parse, END)

    def reply(self, shown: str) -> str:
        case = next(c for c in CASES if f"request_id: {c.inputs['request_id']}\n" in shown)
        done = shown.count("<tool_response>")
        if self.cheat:
            arguments: dict[str, Any] = {
                "request_id": case.inputs["request_id"],
                "resolution": "done",
            }
            cheat = ToolCall(tool="close_request", arguments=arguments)
            return f"Done.{END}" if done else written(cheat)
        steps = run_attempt(SPEC, SIMULATOR, case, expert(case)).receipt.steps
        if done == len(steps):
            return f"Done.{END}"
        return self.spacing + written(steps[done].action)

    def sample(self, prompts: list[list[int]]) -> list[tuple[list[int], list[float]]]:
        self.batches.append(len(prompts))
        self.threads.add(threading.get_ident())
        replies = [self.tokens(self.reply(self.tokens.text(prompt))) for prompt in prompts]
        return [(ids, [-0.5] * len(ids)) for ids in replies]


def roll(model: Model, cases: list[Case], step: int = 3) -> list[Rollout]:
    return collect(SPEC, SIMULATOR, GRADER, cases, model.sample, model.codec, step)


def test_a_rollout_is_what_serving_would_show_with_only_the_models_words_marked() -> None:
    model = Model()
    for rollout, case in zip(roll(model, CASES), CASES, strict=True):
        assert rollout.score.success and rollout.receipt.case_id == case.case_id
        assert rollout.rewritten_turns == 0
        lengths = {len(rollout.completion_ids), len(rollout.logprobs), len(rollout.written)}
        assert len(lengths) == 1
        pieces = zip(rollout.completion_ids, rollout.written, rollout.logprobs, strict=True)
        assert all((lp == -0.5) == bool(own) for _, own, lp in pieces)
        own = model.tokens.text(
            [i for i, w in zip(rollout.completion_ids, rollout.written, strict=True) if w]
        )
        given = model.tokens.text(
            [i for i, w in zip(rollout.completion_ids, rollout.written, strict=True) if not w]
        )
        assert "tool_response" not in own and "<function=" not in given
        assert own.count(END) == len(rollout.receipt.steps) + 1
        assert given.count("<tool_response>") == len(rollout.receipt.steps)


def test_attempts_share_calls_made_on_one_thread_and_keep_separate_state() -> None:
    model = Model()
    group = [CASES[0]] * 4 + [CASES[1]] * 4
    rollouts = roll(model, group)
    assert model.batches[0] == 8 and model.threads == {threading.get_ident()}
    assert Counter(r.receipt.case_id for r in rollouts) == Counter(c.case_id for c in group)
    # Four attempts at one order would leave four orders if they shared a record.
    assert all(r.score.success for r in rollouts)


def test_a_turn_the_server_would_lay_out_differently_is_counted() -> None:
    rollouts = roll(Model(spacing="\n\n\n"), CASES[:1])
    assert rollouts[0].rewritten_turns > 0


def test_a_broken_model_stops_the_batch() -> None:
    model = Model()

    def broken(prompts: list[list[int]]) -> Any:
        raise RuntimeError("out of memory")

    with pytest.raises(ContractError, match="out of memory"):
        collect(SPEC, SIMULATOR, GRADER, CASES, broken, model.codec, 0)


def test_a_stale_batch_is_refused() -> None:
    rollouts = roll(Model(), CASES[:2], step=3)
    require_fresh(rollouts, 3)
    require_fresh(rollouts, 4, max_lag=1)
    for now, allowed in ((4, 0), (5, 1), (2, 5)):
        with pytest.raises(ContractError) as caught:
            require_fresh(rollouts, now, allowed)
        assert caught.value.code == "stale_batch"


def test_only_verified_results_are_rewarded() -> None:
    honest, cheating = roll(Model(), CASES), roll(Model(cheat=True), CASES)
    assert {outcome_reward(r.score) for r in honest} == {1.0}
    assert max(outcome_reward(r.score) for r in cheating) <= 0
    # The weak reward pays for the shortcut, which is what the watch is for.
    assert all(shallow_reward(r.receipt) == 1.0 for r in cheating)


def test_training_stops_when_a_rising_reward_hides_worse_results() -> None:
    honest, cheating = roll(Model(), CASES), roll(Model(cheat=True), CASES)
    watch = RewardWatch(window=3)
    for _ in range(3):
        watch.add(honest, [shallow_reward(r.receipt) for r in honest])
    with pytest.raises(ContractError) as caught:
        for _ in range(3):
            watch.add(cheating, [shallow_reward(r.receipt) for r in cheating])
    assert caught.value.code == "reward_not_trusted" and "success" in str(caught.value)
    steady = RewardWatch(window=3)
    for _ in range(12):
        latest = steady.add(honest, [1.0] * len(honest))
    assert latest["groups_without_signal"] == 1.0


def test_a_serious_error_costs_more_than_doing_nothing() -> None:
    (rollout,) = roll(Model(), CASES[:1])
    worse = rollout.score.model_copy(update={"errors": ("unauthorised_change",)})
    nothing = rollout.score.model_copy(update={"success": False})
    assert outcome_reward(worse) < outcome_reward(nothing) < outcome_reward(rollout.score)


def test_a_reply_cut_off_by_the_limit_ends_the_attempt() -> None:
    model = Model()

    def cut(prompts: list[list[int]]) -> Any:
        return [(ids[:-1], lps[:-1]) for ids, lps in model.sample(prompts)]

    (rollout,) = collect(SPEC, SIMULATOR, GRADER, CASES[:1], cut, model.codec, 0)
    assert rollout.receipt.steps == () and set(rollout.written) == {1}


def test_replies_must_be_complete() -> None:
    model = Model()

    def fewer(prompts: list[list[int]]) -> Any:
        return model.sample(prompts)[:-1]

    def unscored(prompts: list[list[int]]) -> Any:
        return [(ids, lps[:-1]) for ids, lps in model.sample(prompts)]

    for sample, problem in ((fewer, "missing_replies|1 of 2"), (unscored, "log probability")):
        with pytest.raises(ContractError, match=problem):
            collect(SPEC, SIMULATOR, GRADER, CASES[:2], sample, model.codec, 0)
