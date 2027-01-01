"""Experts whose rules we know, to see what an interview finds out about them.

They are as imperfect as people: some contradict themselves, remember a rule wrongly, or cannot
say why. It shows whether Core recovers rules, not whether real people tell theirs well.
"""

import random
from collections.abc import Callable
from typing import Any

from autonode_core.library import Ask, Interviews, Question
from autonode_core.library.interview import read_facts, written

APPROVE, REFUSE, MANAGER = "approve", "refuse", "ask the manager"
Facts = dict[str, Any]
# Each rule by name, in the order in which they are applied.
RULES: dict[str, tuple[Callable[[Facts], bool], str]] = {
    "small amounts": (lambda f: f["amount"] <= 10, APPROVE),
    "receipt": (lambda f: not f["receipt"], REFUSE),
    "late": (lambda f: f["days late"] > 90, REFUSE),
    "limit": (lambda f: f["amount"] > 500, MANAGER),
    "gifts": (lambda f: f["kind"] == "gift" and f["amount"] > 50, MANAGER),
    "usual": (lambda f: True, APPROVE),
}
TRIES: dict[str, list[Any]] = {
    "amount": [5, 10, 11, 30, 50, 51, 200, 500, 501, 900],
    "receipt": [True, False],
    "days late": [0, 90, 91, 200],
    "kind": ["travel", "gift", "meal"],
}


def rule_for(facts: Facts) -> str:
    return next(name for name, (holds, _) in RULES.items() if holds(facts))


def a_case(rng: random.Random, rule: str | None = None) -> Facts:
    while True:
        facts = {
            "amount": rng.randint(*rng.choice([(1, 10), (11, 500), (501, 2000)])),
            "receipt": rng.random() < 0.75,
            "days late": rng.randint(*rng.choice([(0, 90), (0, 90), (91, 300)])),
            "kind": rng.choice(TRIES["kind"]),
        }
        if rule in (None, rule_for(facts)):
            return facts


class Scripted:
    def __init__(
        self,
        name: str,
        seed: int = 0,
        slips: float = 0.0,
        silent_on: tuple[str, ...] = (),
        thinks: Callable[[Facts], str] | None = None,
    ) -> None:
        """slips is how often they decide otherwise than they do usually. silent_on are facts
        about which they cannot say anything. thinks is what they say they would do, if that is
        not what they do."""
        self.name, self._rng, self._slips = name, random.Random(f"{name}/{seed}"), slips
        self._silent = silent_on
        self._thinks = thinks or self.decides

    def decides(self, facts: Facts) -> str:
        return RULES[rule_for(facts)][1]

    def acts(self, facts: Facts) -> str:
        usual = self.decides(facts)
        if self._rng.random() < self._slips:
            return self._rng.choice([one for one in (APPROVE, REFUSE, MANAGER) if one != usual])
        return usual

    def _otherwise(self, facts: Facts, name: str) -> Any:
        """The nearest value with another decision, or None."""
        now = self._thinks(facts)
        tries = TRIES[name]
        if name in ("amount", "days late"):
            tries = sorted(range(0, 2001), key=lambda one: abs(one - facts[name]))
        for value in tries:
            if self._thinks({**facts, name: value}) != now:
                return value
        return None

    def answers(self, facts: Facts, decision: str, question: Question) -> Any:
        text = question.text
        name = next((one for one in TRIES if f"“{one}”" in text), "")
        if text.startswith("Think of"):
            return f"A claim: {facts}"
        if text.startswith("What did you know"):
            return "\n".join(f"{fact}: {written(value)}" for fact, value in facts.items())
        if text.startswith(("What did you decide", "What would you do here", "This is all")):
            return decision
        if text.startswith("Which of these facts"):
            return [fact for fact in facts if fact not in self._silent][:2]
        if text.startswith("If “"):
            if name in self._silent or not name:
                return "I am not sure"
            return "Yes" if self._otherwise(facts, name) is None else "No"
        if text.startswith(("From which “", "What would “")):
            return written(self._otherwise(facts, name))
        if text.startswith("Is that so for every") or text.startswith("What is the "):
            start = self._otherwise(facts, name)
            then, way = self._thinks({**facts, name: start}), 1 if start > facts[name] else -1
            last = start
            while 0 <= last + way <= 3000 and self._thinks({**facts, name: last + way}) == then:
                last += way
            if text.startswith("What is the "):
                return str(last)
            return "Yes" if last in (0, 3000) else "No"
        if text.startswith("Suppose “"):
            value = next(iter(read_facts(f"x: {text.split('been “')[1].split('”')[0]}").values()))
            return self._thinks({**facts, name: value})
        if question.optional:
            return [] if question.ask is Ask.SEVERAL else ""
        return question.choices[0] if question.choices else "That is how we do it."


def interview(talks: Interviews, expert: Scripted, facts: Facts, talk: str | None = None) -> None:
    decision = expert.acts(facts)
    talk = talk or talks.about_a_decision(expert.name)
    while (question := talks.ask(talk, expert.name)) is not None:
        answer = expert.answers(facts, decision, question)
        if question.text.startswith("What may be done"):
            answer = ["Teach the assistant"]
        talks.answer(talk, expert.name, answer, talks.number(talk, expert.name))
    talks.finish(talk, expert.name)
