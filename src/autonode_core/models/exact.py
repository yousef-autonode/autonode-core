"""Makes sure that training text and live text are the same, token for token."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from autonode_core.errors import ContractError
from autonode_core.models.agent import template_messages
from autonode_core.models.engine import Decoding, Engine, Generation, Message
from autonode_core.models.manifest import ModelManifest
from autonode_core.models.template import load_tokenizer

# Messages and tools, to the tokens that training would show the model.
Shown = Callable[[list[Message], list[dict[str, Any]]], Sequence[int]]


def shown_in_training(folder: Path, manifest: ModelManifest) -> Shown:
    from autonode_core.training.sft import renderer

    tokenizer = load_tokenizer(folder, manifest)
    render = renderer(tokenizer)

    def shown(messages: list[Message], tools: list[dict[str, Any]]) -> list[int]:
        text = render(template_messages(messages), tools, True)
        return list(tokenizer.encode(text, add_special_tokens=False))

    return shown


def difference(
    shown: Shown,
    messages: list[Message],
    tools: list[dict[str, Any]],
    served: Sequence[int] | None,
) -> str | None:
    """How what the server read differs from what training would show. None if it does not."""
    if served is None:
        return "the server did not tell which tokens it read"
    ours = list(shown(messages, tools))
    if ours == list(served):
        return None
    pairs = enumerate(zip(ours, served, strict=False))
    place = next((n for n, (a, b) in pairs if a != b), min(len(ours), len(served)))
    return f"{len(served)} tokens were served and {len(ours)} trained, apart from token {place}"


class Exact:
    """An engine that refuses to go on once the model is shown something else than in training."""

    def __init__(self, engine: Engine, shown: Shown) -> None:
        self._engine, self._shown = engine, shown

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        said = self._engine.generate(messages, tools, decoding)
        if not decoding.thinking and (
            problem := difference(self._shown, messages, tools, said.prompt_ids)
        ):
            raise ContractError("not_exact", problem)
        return said
