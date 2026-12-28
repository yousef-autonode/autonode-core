"""Known questions with the tested model's answers, to show that a copy behaves the same."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field, JsonValue

from autonode_core.contracts.base import Contract
from autonode_core.errors import ContractError
from autonode_core.models.engine import Decoding, Engine, Message, meaning


class Reference(Contract):
    messages: list[dict[str, JsonValue]] = Field(min_length=1)
    tools: list[dict[str, JsonValue]]
    prompt_tokens: int = Field(ge=1)
    text: str
    calls: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Parity:
    checked: int
    # A different count means another tokenizer or chat template, so the model sees other text.
    same_prompt: int
    same_calls: int
    same_text: int

    def accepted(self, minimum_same_calls: float) -> bool:
        """Other hardware may round differently, so a few answers may differ. Prompts may not."""
        return (
            self.same_prompt == self.checked
            and self.same_calls >= minimum_same_calls * self.checked
        )


def record_references(
    engine: Engine,
    prompts: Sequence[list[Message]],
    tools: list[dict[str, Any]],
    decoding: Decoding,
) -> list[Reference]:
    """prompts must be allowed to leave: made up, or covered by an export permission."""
    if decoding.temperature:
        raise ContractError("random_reference", "reference answers need temperature 0")
    references = []
    for messages in prompts:
        reply = engine.generate(messages, tools, decoding)
        references.append(
            Reference(
                messages=messages,
                tools=tools,
                prompt_tokens=reply.prompt_tokens,
                text=reply.text,
                calls=reply.calls,
            )
        )
    return references


def check_references(engine: Engine, references: Sequence[Reference], decoding: Decoding) -> Parity:
    if not references:
        raise ContractError("no_references", "there is nothing to compare")
    prompts = calls = texts = 0
    for known in references:
        reply = engine.generate(known.messages, known.tools, decoding)
        prompts += reply.prompt_tokens == known.prompt_tokens
        calls += meaning(reply.calls) == meaning(known.calls)
        texts += reply.text == known.text
    return Parity(len(references), prompts, calls, texts)
