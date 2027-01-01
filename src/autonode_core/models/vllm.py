"""Runs a vLLM server for the length of a with block."""

import json
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from autonode_core.models.engine import ChatServer, EngineError
from autonode_core.models.manifest import AdapterManifest, ModelManifest, require_compatible
from autonode_core.models.template import reader

PORT = 8000
START_SECONDS = 900
# The model drafts a few words with its own small head and then checks them in one go. In our
# trial this more than halved the reply time and changed no answer.
DRAFT_HEAD = "draft-head.safetensors"
DRAFT_TOKENS = 3


def tool_call_parser(
    tokenizer: Any, tool_format: str
) -> Callable[[str, list[dict[str, Any]]], tuple[str, list[tuple[str, str]]]]:
    """Reads the model's text with the very parser the server uses, where vLLM is installed."""
    try:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    except ImportError:
        read = reader(tool_format)

        def parse_locally(
            text: str, tools: list[dict[str, Any]]
        ) -> tuple[str, list[tuple[str, str]]]:
            said, calls = read(text, tools)
            return said, list(calls)

        return parse_locally
    from vllm.tool_parsers import ToolParserManager

    parser = ToolParserManager.get_tool_parser(tool_format)

    def parse(text: str, tools: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str]]]:
        request = ChatCompletionRequest(model="m", messages=[], tools=tools)
        found = parser(tokenizer, request.tools).extract_tool_calls(text, request)
        calls = [(c.function.name, c.function.arguments) for c in found.tool_calls]
        return found.content or "", calls

    return parse


@contextmanager
def serve(
    folder: Path,
    manifest: ModelManifest,
    max_length: int = 8192,
    options: Sequence[str] = (),
    adapters: Mapping[str, tuple[AdapterManifest, Path]] | None = None,
    timeout_seconds: float = 120,
    tokens: bool = False,
) -> Iterator[ChatServer]:
    """The server answers as the base model. Use for_model(name) to talk to an adapter. With tokens
    it also tells the exact tokens of each reply."""
    url = f"http://127.0.0.1:{PORT}"
    command = ["vllm", "serve", str(folder), "--served-model-name", "model", "--port", str(PORT)]
    command += ["--dtype", manifest.precision, "--max-model-len", str(max_length)]
    if manifest.reads_images:
        command += ["--language-model-only"]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", manifest.tool_format]
    # Some templates put text in parts together in their own way, which training would not know of.
    command += ["--chat-template-content-format", "string"]
    command += options
    if adapters:
        for adapter, place in adapters.values():
            require_compatible(manifest, adapter)
            adapter.verify_files(place)
        command += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", str(len(adapters))]
        command += ["--lora-modules", *(f"{n}={place}" for n, (_, place) in adapters.items())]
    if (folder / DRAFT_HEAD).exists():
        drafting = {"method": "mtp", "num_speculative_tokens": DRAFT_TOKENS}
        command += ["--speculative-config", json.dumps(drafting)]
    server = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + START_SECONDS
        while True:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=5).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise EngineError("engine_unavailable", "vLLM did not start") from None
                time.sleep(3)
        yield ChatServer(url, "model", manifest.stop_token_ids, timeout_seconds, tokens=tokens)
    finally:
        server.terminate()
        server.wait(timeout=60)
