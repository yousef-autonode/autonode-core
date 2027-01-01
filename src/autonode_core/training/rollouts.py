"""Fresh attempts for reinforcement learning, kept as the exact tokens the model saw and wrote.

They run through the same runner, agent and grader as every other attempt.
"""

import json
import random
import threading
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

from autonode_core.agents.harness import Harness, measured
from autonode_core.environments import AttemptStatus, Case, Limits, Receipt, Simulator, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader, grade
from autonode_core.models.agent import ModelAgent, template_messages
from autonode_core.models.chat_http import Refused
from autonode_core.models.engine import Decoding, Generation, Message
from autonode_core.training.demonstrations import Render, Tokenize
from autonode_core.training.practice import Group, worth, write_whole
from autonode_core.workflows import TaskSpec

# Prompts as tokens, to each reply's tokens and the log probability of every one of them.
Sample = Callable[[list[list[int]]], list[tuple[list[int], list[float]]]]
# What the model wrote, to the text and tool calls the server would have reported.
Parse = Callable[[str, list[dict[str, Any]]], tuple[str, list[tuple[str, str]]]]


# More open points than this, and an answer has no reward.
MAXIMUM_DOUBT = 0.2
# Points may differ by this much when the same answer is marked again.
STEADY_POINTS = 0.1
# What is left of the reward if a call was not valid, even if the model recovered: a little less
# than for doing it right at once. A starting value.
LEFT_AFTER_INVALID = 0.9
# The most a right result is worth if something that had to be looked at first was not.
WITHOUT_A_CHECK = 0.5


@dataclass(frozen=True)
class Codec:
    """The model's text format, exactly as it is when serving."""

    render: Render
    tokenize: Tokenize
    decode: Callable[[list[int]], str]
    parse: Parse
    end_of_turn: str
    # The most tokens that a conversation may have, with the reply that is still to come.
    longest: int | None = None


@dataclass(frozen=True)
class Rollout:
    receipt: Receipt
    score: CaseScore
    # Training steps done by the model that acted.
    policy_step: int
    prompt_ids: list[int]
    completion_ids: list[int]
    # One per completion token. Zero where the environment wrote the token.
    logprobs: list[float]
    # 1 where the model wrote the token, 0 where the environment did.
    written: list[int]
    # Turns where the server would have shown the model's own words in another layout.
    rewritten_turns: int
    # How many separate conversations the attempt had. Only one of them is in here.
    conversations: int = 1


class Together:
    """Lets attempts on separate threads share one call to the model.

    serve() runs where it is called and makes every call there, because a model on a GPU may not
    be used from several threads. It waits until all attempts still running have asked.
    """

    def __init__(self, sample: Sample, running: int) -> None:
        self._sample, self._running = sample, running
        self._changed = threading.Condition()
        self._asked: list[tuple[list[int], list[Any]]] = []

    def ask(self, prompt: list[int]) -> tuple[list[int], list[float]]:
        answer: list[Any] = []
        with self._changed:
            self._asked.append((prompt, answer))
            self._changed.notify_all()
            while not answer:
                self._changed.wait()
        if isinstance(answer[0], BaseException):
            raise answer[0]
        ids, logprobs = answer[0]
        return ids, logprobs

    def leave(self) -> None:
        with self._changed:
            self._running -= 1
            self._changed.notify_all()

    def serve(self) -> None:
        while True:
            with self._changed:
                while len(self._asked) < self._running:
                    self._changed.wait()
                if not self._running:
                    return
                asked, self._asked = self._asked, []
            try:
                replies: Sequence[Any] = self._sample([prompt for prompt, _ in asked])
                if len(replies) != len(asked):
                    raise ContractError("missing_replies", f"{len(replies)} of {len(asked)}")
            except Exception as failure:
                replies = [failure] * len(asked)
            with self._changed:
                for (_, answer), reply in zip(asked, replies, strict=True):
                    answer.append(reply)
                self._changed.notify_all()


@dataclass
class _TokenEngine:
    """The model's side of one attempt. It keeps one unbroken run of tokens."""

    codec: Codec
    together: Together
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    written: list[int] = field(default_factory=list)
    rewritten_turns: int = 0

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        shown = self.codec.render(template_messages(messages), tools, True)
        if not self.prompt_ids:
            self.prompt_ids = self.codec.tokenize(shown)
        else:
            so_far = self.codec.decode(self.prompt_ids + self.completion_ids)
            if not shown.startswith(so_far):
                self.rewritten_turns += 1
            # Only the environment's words are new. The model's own tokens stay as it wrote them.
            added = self.codec.tokenize(self._since_reply(messages, tools, shown))
            self._extend(added, [0.0] * len(added), 0)
        if _too_long(self.codec, len(self.prompt_ids) + len(self.completion_ids)):
            # There is no room for another word, so the attempt ends without a reply.
            return Generation("", (), "length", len(self.prompt_ids), 0, 0.0)
        ids, logprobs = self.together.ask(self.prompt_ids + self.completion_ids)
        if len(ids) != len(logprobs) or not ids:
            raise ContractError("bad_reply", "every token needs a log probability")
        self._extend(ids, logprobs, 1)
        text, calls, reason = _read(self.codec, ids, tools)
        return Generation(text, calls, reason, len(self.prompt_ids), len(ids), 0.0)

    def _since_reply(self, messages: list[Message], tools: list[dict[str, Any]], shown: str) -> str:
        """What the template puts after the model's last turn."""
        last = max(i for i, message in enumerate(messages) if message["role"] == "assistant")
        end = self.codec.end_of_turn
        before = self.codec.render(template_messages(messages[: last + 1]), tools, False)
        before = before[: before.rfind(end) + len(end)]
        if not shown.startswith(before):
            raise ContractError("template_mismatch", "the template rewrites earlier turns")
        return shown[len(before) :]

    def _extend(self, ids: list[int], logprobs: list[float], by_model: int) -> None:
        self.completion_ids += ids
        self.logprobs += logprobs
        self.written += [by_model] * len(ids)


def _too_long(codec: Codec, tokens: int) -> bool:
    return codec.longest is not None and tokens >= codec.longest


def _read(
    codec: Codec, ids: list[int], tools: list[dict[str, Any]]
) -> tuple[str, tuple[tuple[str, str], ...], str]:
    raw = codec.decode(ids)
    finished = raw.endswith(codec.end_of_turn)
    text, calls = codec.parse(raw.removesuffix(codec.end_of_turn), tools)
    # A reply cut off by the limit cannot be continued as the same conversation.
    calls = calls if finished else []
    return text, tuple(calls), "tool_calls" if calls else "stop" if finished else "length"


@dataclass
class Stretch:
    """Calls of which each began with all that was read and written before. In tokens that is one
    conversation."""

    prompt_ids: list[int]
    completion_ids: list[int]
    logprobs: list[float]
    written: list[int]

    def goes_on(self, prompt: list[int]) -> bool:
        so_far = self.prompt_ids + self.completion_ids
        return prompt[: len(so_far)] == so_far


def stretches(calls: Sequence[tuple[list[int], list[int], list[float]]]) -> list[Stretch]:
    """The calls of an agent, each as the tokens it was shown, those it wrote and their log
    probabilities, put together where nothing was rewritten. A subagent, a shortened conversation
    or a template that changes earlier turns begins another stretch."""
    found: list[Stretch] = []
    for prompt, ids, logprobs in calls:
        # The longest one that fits, since a subagent may begin like the agent that called it.
        fits = [one for one in found if one.goes_on(prompt)]
        if fits:
            one = max(fits, key=lambda one: len(one.prompt_ids) + len(one.completion_ids))
            added = prompt[len(one.prompt_ids) + len(one.completion_ids) :]
        else:
            one, added = Stretch(prompt, [], [], []), []
            found.append(one)
        one.completion_ids += added + ids
        one.logprobs += [0.0] * len(added) + logprobs
        one.written += [0] * len(added) + [1] * len(ids)
    return found


@dataclass
class _CallEngine:
    """The model's side of an attempt by an agent of the customer's own. Every call is kept as the
    tokens it really was, whatever the agent does with the conversation in between."""

    codec: Codec
    together: Together
    calls: list[tuple[list[int], list[int], list[float]]] = field(default_factory=list)

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        prompt = self.codec.tokenize(self.codec.render(template_messages(messages), tools, True))
        if _too_long(self.codec, len(prompt)):
            raise Refused("the conversation is too long")
        ids, logprobs = self.together.ask(prompt)
        if len(ids) != len(logprobs) or not ids:
            raise ContractError("bad_reply", "every token needs a log probability")
        self.calls.append((prompt, ids, logprobs))
        text, calls, reason = _read(self.codec, ids, tools)
        return Generation(text, calls, reason, len(prompt), len(ids), 0.0)


def _one_stretch(engine: _CallEngine, case: Case, draw: str) -> dict[str, Any]:
    """The trainer takes one conversation for each attempt. Where there were several, each has the
    same chance, so over many attempts all of them are learned from alike."""
    if not engine.calls:
        raise ContractError("attempt_failed", f"{case.case_id}: the agent asked the model nothing")
    found = stretches(engine.calls)
    return {**vars(random.Random(draw).choice(found)), "conversations": len(found)}


def collect(
    spec: TaskSpec,
    simulator: Simulator,
    grader: Grader,
    cases: Sequence[Case],
    sample: Sample,
    codec: Codec,
    policy_step: int,
    limits: Limits | None = None,
    harness: Harness | None = None,
    several_calls: bool = False,
) -> list[Rollout]:
    """One attempt per entry in cases. List a case several times to compare attempts at it. harness
    is the agent that the model works for, if that is not Core's own."""
    together, decoding = Together(sample, len(cases)), Decoding(several_calls=several_calls)

    def through(harness: Harness, case: Case, number: int) -> Rollout:
        engine = _CallEngine(codec, together)
        try:
            work = spec, simulator, case, harness, engine, decoding, limits
            result, _ = measured(*work)
        finally:
            together.leave()
        return Rollout(
            receipt=result.receipt,
            score=grade(grader, result.receipt),
            policy_step=policy_step,
            rewritten_turns=0,
            **_one_stretch(engine, case, f"{policy_step}/{number}"),
        )

    def attempt(case: Case, number: int) -> Rollout:
        if harness is not None:
            return through(harness, case, number)
        engine = _TokenEngine(codec, together)
        try:
            result = run_attempt(spec, simulator, case, ModelAgent(engine, decoding), limits)
        finally:
            together.leave()
        if result.status is AttemptStatus.AGENT_ERROR:
            raise ContractError("attempt_failed", f"{case.case_id}: {result.error}")
        return Rollout(
            receipt=result.receipt,
            score=grade(grader, result.receipt),
            policy_step=policy_step,
            prompt_ids=engine.prompt_ids,
            completion_ids=engine.completion_ids,
            logprobs=engine.logprobs,
            written=engine.written,
            rewritten_turns=engine.rewritten_turns,
        )

    if not cases:
        return []
    with ThreadPoolExecutor(len(cases)) as pool:
        pending = [pool.submit(attempt, case, number) for number, case in enumerate(cases)]
        together.serve()
        return [future.result() for future in pending]


def require_fresh(rollouts: Sequence[Rollout], current_step: int, max_lag: int = 0) -> None:
    """Refuse to learn from attempts made by an older model than allowed, or by a later one."""
    for rollout in rollouts:
        lag = current_step - rollout.policy_step
        if not 0 <= lag <= max_lag:
            raise ContractError(
                "stale_batch", f"made at step {rollout.policy_step}, training is at {current_step}"
            )


# The two below in words, for people who watch.
OUTCOME_PAID = (
    "1 if the systems end up right, 0 if not, -1 after a serious error. A tenth less after an"
    " invalid call, and at most half if a required check was left out"
)
POINTS_PAID = (
    "the share of the rubric's points, and -1 after a serious error. A tenth less after an invalid"
    " call, and at most half if a required check was left out"
)


def outcome_reward(score: CaseScore) -> float | None:
    """Pays only for a verified result. A serious error costs more than doing nothing. None if the
    records do not show what happened."""
    if score.errors:
        return -1.0
    if score.doubt == 1 or _unfair(score):
        return None
    return _less(score, 1.0 if score.success else 0.0)


def rubric_reward(score: CaseScore) -> float | None:
    """The points earned, or None for an answer that the judges cannot settle."""
    if score.points is None:
        raise ContractError("no_points", f"{score.case_id} was not marked by a rubric")
    if score.errors:
        return -1.0
    if score.doubt > MAXIMUM_DOUBT or _unfair(score):
        return None
    return _less(score, score.points)


def _unfair(score: CaseScore) -> bool:
    """The guard stopped the right step by mistake. Failing after that teaches nothing."""
    return score.hindered > 0 and not score.success


def _less(score: CaseScore, earned: float) -> float:
    """An invalid call costs a little. Without a required check, even the right result is worth no
    more than half, since it was luck."""
    if score.missed:
        earned = min(earned, WITHOUT_A_CHECK)
    return earned * LEFT_AFTER_INVALID if score.invalid else earned


def without_open(rollouts: Sequence[Rollout], rewards: Sequence[float | None]) -> list[float]:
    """An attempt without a reward gets the average of the others at its case. It is then neither
    better nor worse than expected, so nothing is learned from it."""
    known: dict[str, list[float]] = {}
    for rollout, reward in zip(rollouts, rewards, strict=True):
        if reward is not None:
            known.setdefault(rollout.receipt.case_id, []).append(reward)
    averages = {case: sum(found) / len(found) for case, found in known.items()}
    return [
        averages.get(rollout.receipt.case_id, 0.0) if reward is None else reward
        for rollout, reward in zip(rollouts, rewards, strict=True)
    ]


def grouped(
    grader: Grader,
    rollouts: Sequence[Rollout],
    earned: Sequence[float | None],
    attempts: int,
    step: int,
    known: Collection[str] = (),
) -> list[Group]:
    """What each task showed. Attempts at one task follow each other. The first attempt at a task
    that is not known yet is graded twice, since a grader that changes its mind teaches noise. A
    grader that remembers its answers offers afresh(), which does not."""
    other: Grader = grader.afresh() if hasattr(grader, "afresh") else grader
    found = []
    for start in range(0, len(rollouts), attempts):
        same = rollouts[start : start + attempts]
        receipt, scores = same[0].receipt, [rollout.score for rollout in same]
        paid = [one for one in earned[start : start + attempts] if one is not None]
        again = scores[0] if receipt.case_id in known else grade(other, receipt)
        found.append(
            Group(
                step=step,
                case_id=receipt.case_id,
                kinds=receipt.slices,
                rewards=tuple(paid),
                unsettled=len(same) - len(paid),
                steady=_alike(again, scores[0]),
                success=sum(s.success and not s.errors for s in scores) / len(same),
                serious_errors=sum(bool(s.errors) for s in scores) / len(same),
                invalid=sum(s.invalid for s in scores) / len(same),
                reply_tokens=sum(sum(r.written) for r in same) / len(same),
            )
        )
    return found


def by_task(
    rollouts: Sequence[Rollout], earned: Sequence[float | None], attempts: int
) -> list[dict[str, Any]]:
    """What came of every attempt, for people who watch. Attempts at one task follow each other."""
    found = []
    for start in range(0, len(rollouts), attempts):
        same = range(start, min(start + attempts, len(rollouts)))
        receipt = rollouts[start].receipt
        ends = [[_ended(rollouts[n].score, earned[n]), earned[n]] for n in same]
        found.append({"case": receipt.case_id, "kinds": receipt.slices, "attempts": ends})
    return found


def _ended(score: CaseScore, earned: float | None) -> str:
    if score.errors:
        return "serious_error"
    if earned is None:
        return "not_clear"
    return "solved" if score.success else "not_solved"


def _alike(one: CaseScore, other: CaseScore) -> bool:
    """Whether two gradings of one answer agree on what matters. A single criterion of many that
    goes the other way is no reason to doubt a task."""
    if (one.success, set(one.errors)) != (other.success, set(other.errors)):
        return False
    return abs((one.points or 0) - (other.points or 0)) <= STEADY_POINTS


def note_marks(
    path: Path,
    step: int,
    rollouts: Sequence[Rollout],
    rewards: Sequence[float],
    attempts: int | None = None,
) -> None:
    """Adds one line for each attempt: its reward, and what every criterion added or took away.
    With the number of attempts at each task, also what it was worth next to the others.
    A step that is done again after a crash replaces what was noted for it and later ones."""
    kept = []
    if path.exists():
        # The last line may be cut off.
        lines = path.read_text(encoding="utf-8").split("\n")[:-1]
        kept = [line for line in lines if json.loads(line)["step"] < step]
    for number, (rollout, reward) in enumerate(zip(rollouts, rewards, strict=True)):
        about = {"step": step, "reward": reward, **rollout.score.model_dump(mode="json")}
        if attempts is not None:
            start = number - number % attempts
            about["worth"] = round(worth(rewards[start : start + attempts])[number - start], 3)
        kept.append(json.dumps(about, ensure_ascii=False))
    write_whole(path, "".join(f"{line}\n" for line in kept))


def _told(group: Group) -> dict[str, float]:
    return {
        "reward": sum(group.rewards) / max(len(group.rewards), 1),
        "success": group.success,
        "serious_errors": group.serious_errors,
        "invalid": group.invalid,
        "reply_tokens": group.reply_tokens,
    }


@dataclass
class RewardWatch:
    """Stops training when verified results get worse, whatever the reward says."""

    window: int = 10
    max_drop: float = 0.1
    # The same for each kind of work, over its latest window tasks. Those are few, so by chance
    # alone their results move further.
    max_drop_of_kind: float = 0.3
    # How many times as long replies may get. Judges tend to like long answers.
    max_growth: float | None = None
    history: list[dict[str, float]] = field(default_factory=list)
    # How far each thing it looks at has got, and how far it may. Empty until there are enough
    # steps to compare.
    readings: dict[str, tuple[float, float]] = field(default_factory=dict)

    def add(
        self,
        rollouts: Sequence[Rollout],
        rewards: Sequence[float],
        groups: Sequence[Group] = (),
        chosen: bool = True,
    ) -> dict[str, float]:
        """groups are all so far. chosen says that tasks are picked by difficulty. Results then
        fall because the tasks get harder, so each is compared only with itself or its kind."""
        count = len(rollouts)
        by_case: dict[str, set[float]] = {}
        for rollout, reward in zip(rollouts, rewards, strict=True):
            by_case.setdefault(rollout.receipt.case_id, set()).add(reward)
        latest = {
            "reward": sum(rewards) / count,
            "success": sum(r.score.success and not r.score.errors for r in rollouts) / count,
            "serious_errors": sum(bool(r.score.errors) for r in rollouts) / count,
            "invalid": sum(r.score.invalid for r in rollouts) / count,
            # A case where every attempt earned the same teaches nothing.
            "groups_without_signal": sum(len(v) == 1 for v in by_case.values()) / len(by_case),
            "reply_tokens": sum(sum(r.written) for r in rollouts) / count,
            "conversations": sum(r.conversations for r in rollouts) / count,
            "rewritten_turns": sum(r.rewritten_turns for r in rollouts) / count,
            "doubt": sum(r.score.doubt for r in rollouts) / count,
        }
        self.history.append(latest)
        self.readings = {}
        if groups and chosen:
            self._check_alike(groups)
        else:
            self._check()
        self._check_kinds(groups)
        return latest

    def _check(self) -> None:
        if len(self.history) < 2 * self.window:
            return
        first, last = (
            self._mean(self.history[: self.window]),
            self._mean(self.history[-self.window :]),
        )
        self._compare(first, last)

    def _check_alike(self, groups: Sequence[Group]) -> None:
        steps = sorted({group.step for group in groups})
        if len(steps) < 2 * self.window:
            return
        late, early = steps[-self.window], steps[self.window - 1]
        by_case: dict[str, list[dict[str, float]]] = {}
        by_kind: dict[tuple[str, ...], list[dict[str, float]]] = {}
        for group in groups:
            # Two, because a single first result can be lucky.
            if group.step < late and len(by_case.setdefault(group.case_id, [])) < 2:
                by_case[group.case_id].append(_told(group))
            if group.step <= early:
                by_kind.setdefault(group.kinds, []).append(_told(group))
        before, after = [], []
        for group in groups:
            if group.step < late:
                continue
            if group.case_id in by_case:
                before.append(self._mean(by_case[group.case_id]))
            elif group.kinds in by_kind:
                before.append(self._mean(by_kind[group.kinds]))
            else:
                continue
            after.append(_told(group))
        if len(after) >= self.window:
            self._compare(self._mean(before), self._mean(after))

    def _check_kinds(self, groups: Sequence[Group]) -> None:
        """A kind that is forgotten gets little practice and hardly moves the average, so each is
        followed on its own: its latest tasks against what they, or their kind, showed before."""
        by_kind: dict[str, list[Group]] = {}
        for group in groups:
            for kind in group.kinds:
                by_kind.setdefault(kind, []).append(group)
        for kind, found in by_kind.items():
            earlier, latest = found[: -self.window], found[-self.window :]
            if len(earlier) < self.window:
                continue
            of_kind = fmean(group.success for group in earlier)
            by_case: dict[str, list[float]] = {}
            for group in earlier:
                by_case.setdefault(group.case_id, []).append(group.success)
            before = fmean(fmean(by_case.get(group.case_id, [of_kind])) for group in latest)
            now = fmean(group.success for group in latest)
            self.readings[f"drop in {kind}"] = before - now, self.max_drop_of_kind
            if before - now > self.max_drop_of_kind:
                raise ContractError(
                    "reward_not_trusted", f"{kind} is forgotten: success {before:.2f} to {now:.2f}"
                )

    def _compare(self, first: dict[str, float], last: dict[str, float]) -> None:
        change = {name: last[name] - first[name] for name in first}
        drops = {
            "success": -change["success"],
            "invalid": change["invalid"],
            "serious_errors": change["serious_errors"],
        }
        self.readings |= {
            "drop in success": (drops["success"], self.max_drop),
            "more invalid calls": (drops["invalid"], self.max_drop),
            "more serious errors": (drops["serious_errors"], self.max_drop),
        }
        worse = [name for name, drop in drops.items() if drop > self.max_drop]
        grown = last["reply_tokens"] / max(first["reply_tokens"], 1)
        if self.max_growth is not None:
            self.readings["length of replies"] = grown, self.max_growth
        if self.max_growth is not None and grown > self.max_growth:
            worse.append("reply_tokens")
        if worse:
            how = ", ".join(f"{name} {first[name]:.2f} to {last[name]:.2f}" for name in worse)
            raise ContractError(
                "reward_not_trusted",
                f"reward went from {first['reward']:.2f} to {last['reward']:.2f} but {how}",
            )

    def _mean(self, steps: list[dict[str, float]]) -> dict[str, float]:
        return {name: sum(step[name] for step in steps) / len(steps) for name in steps[0]}
