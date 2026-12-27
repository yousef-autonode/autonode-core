"""Runs a vLLM server for the length of a with block."""

import json
import subprocess
import time
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from autonode_core.models.engine import ChatServer, EngineError
from autonode_core.models.manifest import AdapterManifest, ModelManifest, require_compatible

PORT = 8000
START_SECONDS = 900
# The model drafts a few words with its own small head and then checks them in one go. In our
# trial this more than halved the reply time and changed no answer.
DRAFT_HEAD = "draft-head.safetensors"
DRAFT_TOKENS = 3


@contextmanager
def serve(
    folder: Path,
    manifest: ModelManifest,
    max_length: int = 8192,
    options: Sequence[str] = (),
    adapters: Mapping[str, tuple[AdapterManifest, Path]] | None = None,
    timeout_seconds: float = 120,
) -> Iterator[ChatServer]:
    """The server answers as the base model. Use for_model(name) to talk to an adapter."""
    url = f"http://127.0.0.1:{PORT}"
    command = ["vllm", "serve", str(folder), "--served-model-name", "model", "--port", str(PORT)]
    command += ["--dtype", manifest.precision, "--max-model-len", str(max_length)]
    command += ["--language-model-only"]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", *options]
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
        yield ChatServer(url, "model", manifest.stop_token_ids, timeout_seconds)
    finally:
        server.terminate()
        server.wait(timeout=60)
