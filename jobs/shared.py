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
START_LIMIT_SECONDS = 20 * 60

weights = modal.Volume.from_name("autonode-weights", create_if_missing=True)


def with_engine(image: modal.Image) -> modal.Image:
    return (
        image.env({"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1"})
        .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__"])
        .add_local_file(ROOT / MANIFEST, "/app/manifest.json")
        .add_local_dir(ROOT / "models", "/app/models")
        .add_local_python_source("shared", "training_run")
    )


python = modal.Image.debian_slim(python_version="3.12")
serving = with_engine(python.pip_install("vllm==0.35.0", "pydantic>=2.11,<3"))
TRAINING_PACKAGES = (
    "torch==2.14.0",
    "transformers==5.25.1",
    "trl==1.20.0",
    "peft==0.22.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "pydantic>=2.11,<3",
)
training = with_engine(python.pip_install(*TRAINING_PACKAGES))
# Reinforcement learning also has to write new attempts while it trains.
training_and_serving = with_engine(python.pip_install(*TRAINING_PACKAGES, "vllm==0.35.0"))


TRAINING_GPUS = ["A100", "A10"]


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


def save_output(
    summary: dict[str, Any], receipts: list[str], evidence: dict[str, Any] | None = None
) -> None:
    """receipts are the candidate's. evidence is everything else needed to score the run again."""
    import json

    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "receipts.jsonl").write_text("\n".join(receipts) + "\n")
    if evidence is not None:
        (output / "evidence.json").write_text(json.dumps(evidence))
    text = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(text + "\n")
    print(text)


def measure_all(
    folder: Any, manifest: Any, chosen: dict[str, Any], bench: str = "helpdesk"
) -> dict[str, dict[str, Any]]:
    """Serve a model and measure it on each case set. The result can be sent between workers."""
    from autonode_core.models import serve
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.measure import measure

    results = {}
    with serve(folder, manifest) as engine:
        for name, cases in chosen.items():
            done = measure(engine, cases, family=BENCHES[bench].family)
            about = {"manifest": manifest.digest(), "gpu": gpu_name()}
            results[name] = {
                "summary": {**about, **done.summary},
                "receipts": [receipt.model_dump_json() for receipt in done.receipts],
                "reply_ms": done.reply_ms,
            }
            print(name, done.summary["success"], flush=True)
    return results
