"""What every GPU job needs: images, the model volume and a way to wait without hanging."""

import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).parent.parent
MANIFEST = "models/qwen3.5-4b.json"
WEIGHTS = Path("/weights")
# Whichever is free. Both have 24 GB.
GPUS = ["A10", "L4"]
START_LIMIT_SECONDS = 8 * 60

weights = modal.Volume.from_name("autonode-weights", create_if_missing=True)


def with_engine(image: modal.Image) -> modal.Image:
    return (
        image.env({"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1"})
        .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__"])
        .add_local_file(ROOT / MANIFEST, "/app/manifest.json")
        .add_local_python_source("shared")
    )


python = modal.Image.debian_slim(python_version="3.12")
serving = with_engine(python.pip_install("vllm==0.35.0", "pydantic>=2.11,<3"))
training = with_engine(
    python.pip_install(
        "torch==2.14.0",
        "transformers==5.25.1",
        "trl==1.20.0",
        "peft==0.22.0",
        "accelerate==1.16.0",
        "datasets==5.2.0",
        "pydantic>=2.11,<3",
    )
)


def gpu_name() -> str:
    import subprocess

    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    return subprocess.run(query, check=True, capture_output=True, text=True).stdout.strip()


def wait(function: Any, call: Any) -> Any:
    """Report progress, and give up if no GPU starts. A queued job costs nothing."""
    started = time.monotonic()
    while True:
        try:
            return call.get(timeout=30)
        except TimeoutError:
            stats = function.get_current_stats()
            waited = round(time.monotonic() - started)
            print(f"{waited}s: {stats.num_total_runners} running", flush=True)
            if stats.num_total_runners == 0 and waited > START_LIMIT_SECONDS:
                call.cancel()
                raise SystemExit("no GPU became available, so the job was cancelled") from None


def save_output(summary: dict[str, Any], receipts: list[str]) -> None:
    import json

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "receipts.jsonl").write_text("\n".join(receipts) + "\n")
    text = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(text + "\n")
    print(text)
