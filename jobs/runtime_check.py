"""Checks what the pinned server really does with the pinned model. Costs at most about $1.

Covers clean reload, template and token parity, probes, streaming, cancelling, switching adapters
while others use the base model, and speed and memory under load.
"""

import time
from pathlib import Path
from typing import Any

import modal
from shared import WEIGHTS, gpu_name, save_output, serving, wait, watched, weights

CANDIDATE = "sft-1a38a3a33f35"

app = modal.App("autonode-runtime-check")


def memory_mb() -> int:
    import subprocess

    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, check=True, capture_output=True, text=True).stdout)


def profile(engine: Any) -> dict[str, Any]:
    """Writing speed for one, eight and 32 at a time, and how long a nearly full prompt takes."""
    from autonode_core.models import Decoding, generate_batch

    decoding = Decoding(max_tokens=256)
    found: dict[str, Any] = {}
    for parallel in (1, 8, 32):
        requests = [
            ([{"role": "user", "content": f"Write a long story about the number {n}."}], [])
            for n in range(parallel * 2)
        ]
        started = time.perf_counter()
        replies = generate_batch(engine, requests, decoding, parallel)
        seconds = time.perf_counter() - started
        written = sum(reply.completion_tokens for reply in replies)
        found[f"tokens_per_second_{parallel}_at_once"] = round(written / seconds)
    long = "The meeting room is on the third floor. " * 830
    question = [{"role": "user", "content": long + "On which floor is the meeting room?"}]
    reply = engine.generate(question, [], Decoding(max_tokens=32))
    found["long_prompt"] = {
        "tokens": reply.prompt_tokens,
        "ms": round(reply.latency_ms),
        "right": "third" in reply.text.lower() or "3" in reply.text,
    }
    return found


@app.function(
    image=serving,
    gpu="A10",
    volumes={str(WEIGHTS): weights},
    timeout=40 * 60,
    max_containers=1,
    retries=0,
)
@watched(40 * 60)
def check() -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoTokenizer

    from autonode_core import progress
    from autonode_core.models import (
        AdapterManifest,
        Decoding,
        Generation,
        ModelManifest,
        fetch,
        file_digest,
        probe,
        serve,
    )
    from autonode_core.models.probe import QUESTION, TOOL
    from autonode_testbench.helpdesk import SCOPE
    from autonode_testbench.measure import DEVELOPMENT_REWORDED, CaseSet, measure, work_in

    print(f"started on {gpu_name()}", flush=True)
    base = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(base, WEIGHTS)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    text = tokenizer.apply_chat_template(
        QUESTION, tools=[TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    expected = tokenizer.encode(text, add_special_tokens=False)
    home = WEIGHTS / "candidates" / CANDIDATE
    found: dict[str, Any] = {"gpu": gpu_name()}

    trained = ModelManifest.model_validate_json((home / "manifest.json").read_text())
    trained.verify_files(home / "model")
    with serve(home / "model", trained) as engine:
        found["merged_probes"] = {k: vars(v) for k, v in probe(engine, "model", expected).items()}
        found["merged_profile"] = {"memory_mb": memory_mb(), **profile(engine)}
        print(found, flush=True)

    place = home / "adapter"
    files = {
        name: file_digest(place / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    adapter = AdapterManifest(
        adapter_id=CANDIDATE, scope_id=SCOPE, base_digest=base.digest(), files=files
    )
    few = CaseSet(DEVELOPMENT_REWORDED.seed, DEVELOPMENT_REWORDED.wording, 120)
    try:
        with serve(folder, base, adapters={"customer": (adapter, place)}) as engine:
            customer = engine.for_model("customer")
            found["base_probes"] = {k: vars(v) for k, v in probe(engine, "model", expected).items()}

            question = [{"role": "user", "content": "Name three rivers and describe them."}]
            before = engine.generate(question, [], Decoding()).text
            *pieces, last = engine.stream(question, [], Decoding())
            assert isinstance(last, Generation)
            found["stream"] = {"pieces": len(pieces), "same_text": last.text == before}

            stream = engine.stream(question, [], Decoding(max_tokens=4000))
            next(stream)
            stream.close()
            time.sleep(2)
            import urllib.request

            with urllib.request.urlopen("http://127.0.0.1:8000/metrics") as response:
                lines = response.read().decode().splitlines()
            running = [line for line in lines if line.startswith("vllm:num_requests_running")]
            found["running_after_cancel"] = running

            progress.expect(work_in([few, few]))
            with ThreadPoolExecutor(2) as pool:
                pending = [pool.submit(measure, e, few) for e in (engine, customer)]
                untrained, adapted = [p.result() for p in pending]
            found["base_beside_adapter"] = untrained.summary["success"]["all"]
            found["adapter_beside_base"] = adapted.summary["success"]["all"]
            found["base_unchanged_after"] = engine.generate(question, [], Decoding()).text == before
    except Exception as error:
        found["adapter_error"] = repr(error)[:500]
    return found


@app.local_entrypoint()
def main() -> None:
    save_output(wait(check, check.spawn()), [])
