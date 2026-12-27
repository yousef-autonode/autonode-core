"""Deciding which split a case belongs to, before anything is derived from it."""

import hashlib
from collections.abc import Hashable, Mapping
from typing import Self

from pydantic import Field, model_validator

from autonode_core.contracts.base import Contract
from autonode_core.contracts.records import Split


class SplitPlan(Contract):
    """A family's split depends only on its name and the salt, so it never moves."""

    salt: str = Field(min_length=1)
    shares: dict[Split, float]

    @model_validator(mode="after")
    def _shares_sum_to_one(self) -> Self:
        if any(s < 0 for s in self.shares.values()) or abs(sum(self.shares.values()) - 1) > 1e-9:
            raise ValueError("shares must be positive and add up to 1")
        return self

    def split_of(self, family: str) -> Split:
        digest = hashlib.sha256(f"{self.salt}\0{family}".encode()).digest()
        point = int.from_bytes(digest[:8], "big") / 2**64
        chosen = Split.TRAIN
        for split in Split:
            share = self.shares.get(split, 0)
            if share > 0:
                chosen = split
                if point < share:
                    break
                point -= share
        return chosen


def group_families(links: Mapping[str, set[Hashable]]) -> dict[str, str]:
    """Join tasks that share any link (a person, a session, a duplicate text), directly or through
    others. A family is named after its smallest link, so its name changes only when a new task
    joins it to another family."""
    parent: dict[Hashable, Hashable] = {}

    def root(node: Hashable) -> Hashable:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for task_id, shared in links.items():
        for link in shared:
            parent[root(("link", link))] = root(("task", task_id))
    members: dict[Hashable, list[str]] = {}
    for task_id in links:
        members.setdefault(root(("task", task_id)), []).append(task_id)
    return {
        task_id: min(str(link) for t in tasks for link in (links[t] or {t}))
        for tasks in members.values()
        for task_id in tasks
    }
