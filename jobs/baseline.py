"""Measures the untrained model on the helpdesk cases. Started by pushing a run/baseline branch.

The GPU is released after 25 minutes whatever happens, which caps the cost at about $0.40.
"""

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).parent.parent
MANIFEST = "models/qwen3.5-4b.json"
# Development cases. The release test will use another seed that is not looked at until then.
SEED, COUNT = 100, 600
PORT = 8000
START_LIMIT_SECONDS = 8 * 60

app = modal.App("autonode-baseline")
weights = modal.Volume.from_name("autonode-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0", "pydantic>=2.11,<3")
    .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__"])
    .add_local_file(ROOT / MANIFEST, "/app/manifest.json")
)


@app.function(
    image=image,
    # Whichever is free. Both have 24 GB.
    gpu=["L4", "A10"],
    volumes={"/weights": weights},
    timeout=25 * 60,
    max_containers=1,
    retries=0,
    env={"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1"},
)
def measure() -> dict[str, Any]:
    import subprocess
    import urllib.request

    from huggingface_hub import snapshot_download

    from autonode_core.evaluation import grade_all
    from autonode_core.models import (
        ChatServer,
        Decoding,
        ModelManifest,
        run_cases,
        success_by_slice,
    )
    from autonode_testbench.helpdesk import (
        FinalStateGrader,
        HelpdeskSimulator,
        generate_cases,
        task_spec,
    )

    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.run(query, check=True, capture_output=True, text=True).stdout.strip()
    print(f"started on {gpu}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = Path("/weights") / manifest.source / manifest.revision
    snapshot_download(
        manifest.source,
        revision=manifest.revision,
        local_dir=folder,
        allow_patterns=list(manifest.files),
    )
    manifest.verify_files(folder)
    weights.commit()
    print("model files verified", flush=True)

    command = ["vllm", "serve", str(folder), "--served-model-name", "base", "--port", str(PORT)]
    command += ["--dtype", manifest.precision, "--max-model-len", "8192", "--language-model-only"]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]
    server = subprocess.Popen(command)
    try:
        started = time.monotonic()
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() - started > 900:
                    raise RuntimeError("the model server did not start") from None
                time.sleep(3)
        startup_seconds = time.monotonic() - started
        print("server ready", flush=True)

        engine = ChatServer(f"http://127.0.0.1:{PORT}", "base", manifest.stop_token_ids)
        cases = generate_cases(SEED, COUNT)
        started = time.monotonic()
        run = run_cases(task_spec(), HelpdeskSimulator(), cases, engine, Decoding())
        seconds = time.monotonic() - started
        # One at a time, because replies are slower while many share the GPU.
        single = run_cases(
            task_spec(), HelpdeskSimulator(), cases[:20], engine, Decoding(), parallel=1
        )
    finally:
        server.terminate()
        server.wait(timeout=60)

    scores = grade_all(FinalStateGrader(), run.receipts)
    return {
        "summary": {
            "model": f"{manifest.source}@{manifest.revision}",
            "manifest": manifest.digest(),
            "gpu": gpu,
            "seed": SEED,
            "success": success_by_slice(scores),
            "errors": dict(Counter(e for s in scores for e in s.errors)),
            "invalid": sum(s.invalid for s in scores),
            "truncated": run.truncated,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "run_seconds": round(seconds, 1),
            "startup_seconds": round(startup_seconds, 1),
            "busy_reply_ms_p95": round(run.latency_ms(0.95)),
            "single_reply_ms_p95": round(single.latency_ms(0.95)),
        },
        "receipts": [receipt.model_dump_json() for receipt in run.receipts],
    }


@app.local_entrypoint()
def main() -> None:
    call = measure.spawn()
    started = time.monotonic()
    while True:
        try:
            result = call.get(timeout=30)
            break
        except TimeoutError:
            stats = measure.get_current_stats()
            waited = round(time.monotonic() - started)
            print(f"{waited}s: {stats}", flush=True)
            if stats.num_total_runners == 0 and waited > START_LIMIT_SECONDS:
                call.cancel()
                raise SystemExit("no GPU became available, so the job was cancelled") from None
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "receipts.jsonl").write_text("\n".join(result["receipts"]) + "\n")
    summary = json.dumps(result["summary"], indent=2)
    (output / "summary.json").write_text(summary + "\n")
    print(summary)
