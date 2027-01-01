"""Runs a model inside this process, on an ordinary computer or a single card.

Slower than a vLLM server, but it needs nothing else running, so the whole path from training to
answering works on a laptop.
"""

import threading
import time
from pathlib import Path
from typing import Any

from autonode_core.models.agent import template_messages, template_tools
from autonode_core.models.engine import Decoding, EngineError, Generation, Message
from autonode_core.models.manifest import ModelManifest, load_weights
from autonode_core.models.template import reader


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class LocalEngine:
    """Answers one request at a time."""

    def __init__(self, folder: Path, manifest: ModelManifest) -> None:
        from transformers import AutoTokenizer

        manifest.verify_files(folder)
        self._tokenizer = AutoTokenizer.from_pretrained(folder)
        self._model = load_weights(manifest, folder).to(device()).eval()
        self._stop = list(manifest.stop_token_ids)
        self._read = reader(manifest.tool_format)
        self._limit = manifest.context_limit
        self._turn = threading.Lock()

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        import torch

        prompt = self._tokenizer.apply_chat_template(
            template_messages(messages),
            tools=template_tools(tools),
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
        said, calls = self._read(text, tools)
        reason = "length" if not finished else "tool_calls" if calls else "stop"
        exact = tuple(ids[0].tolist()), tuple(written)
        return Generation(said, calls, reason, count, len(written), latency_ms, *exact)
