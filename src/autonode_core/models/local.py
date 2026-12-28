"""Runs a model inside this process, on an ordinary computer or a single card.

Slower than a vLLM server, but it needs nothing else running, so the whole path from training to
answering works on a laptop.
"""

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from autonode_core.models.agent import template_messages
from autonode_core.models.engine import Decoding, EngineError, Generation, Message
from autonode_core.models.manifest import ModelManifest

_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_ARGUMENT = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class LocalEngine:
    """Answers one request at a time."""

    def __init__(self, folder: Path, manifest: ModelManifest) -> None:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        manifest.verify_files(folder)
        self._tokenizer = AutoTokenizer.from_pretrained(folder)
        model = AutoModelForImageTextToText.from_pretrained(folder, dtype=manifest.precision)
        self._model = model.to(device()).eval()
        self._stop = list(manifest.stop_token_ids)
        self._limit = manifest.context_limit
        self._turn = threading.Lock()

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        import torch

        prompt = self._tokenizer.apply_chat_template(
            template_messages(messages),
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=decoding.thinking,
        )
        ids = self._tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
        count = int(ids.shape[1])
        if count + decoding.max_tokens > self._limit:
            raise EngineError("engine_refused", f"{count} tokens leave no room for a reply")
        sampling: dict[str, Any] = {"do_sample": False, "temperature": None}
        if decoding.temperature > 0:
            sampling = {"do_sample": True, "temperature": decoding.temperature}
        started = time.perf_counter()
        with self._turn, torch.inference_mode():
            torch.manual_seed(decoding.seed)
            ids = ids.to(self._model.device)
            written = self._model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=decoding.max_tokens,
                eos_token_id=self._stop,
                pad_token_id=self._stop[0],
                # A model folder can bring sampling settings of its own.
                top_p=None,
                top_k=None,
                **sampling,
            )[0, count:].tolist()
        latency_ms = (time.perf_counter() - started) * 1000
        finished = bool(written) and written[-1] in self._stop
        text = self._tokenizer.decode(
            written[:-1] if finished else written, skip_special_tokens=False
        )
        said, calls = read_calls(text, tools)
        reason = "length" if not finished else "tool_calls" if calls else "stop"
        return Generation(said, calls, reason, count, len(written), latency_ms)


def read_calls(text: str, tools: list[dict[str, Any]]) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Splits what the model wrote into text and tool calls, in the format of the Qwen models."""
    known = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    calls = []
    for name, body in _CALL.findall(text):
        types = known.get(name, {}).get("properties", {})
        arguments = {
            key: _typed(value, types.get(key, {}).get("type", "string"))
            for key, value in _ARGUMENT.findall(body)
        }
        calls.append((name, json.dumps(arguments, ensure_ascii=False)))
    if not calls:
        return text, ()
    return text[: text.index("<tool_call>")].strip(), tuple(calls)


def _typed(value: str, kind: str) -> Any:
    if kind == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        # Left as it is, so the workflow's own check refuses it.
        return value
