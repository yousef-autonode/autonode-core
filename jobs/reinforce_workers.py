"""Package 10, step 4: two workers practise while a third machine trains. Costs about $1.50.

A short run, stopped halfway and continued, to prove the parts work together. It is not meant to
give a good model.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import modal
from shared import GPUS, WEIGHTS, gpu_name, save_output, serving, training, wait, watched, weights
from training_run import app, common

WORKERS = 2
STEPS = 12
REPLY_TOKENS = 200


@app.cls(
    image=serving,
    gpu=GPUS,
    timeout=20 * 60,
    scaledown_window=120,
    volumes={str(WEIGHTS): weights},
    max_containers=1,
)
class Practice:
    """One machine for each number, so that calls always reach the one that was meant."""

    number: int = modal.parameter()

    @modal.enter()
    def start(self) -> None:
        from autonode_core.models import ModelManifest, fetch, serve
        from autonode_core.training import SERVER_ENVIRONMENT, SERVER_OPTIONS, VllmWorker

        os.environ.update(SERVER_ENVIRONMENT)
        print(f"worker {self.number} started on {gpu_name()}", flush=True)
        manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
        self.running = serve(fetch(manifest, WEIGHTS), manifest, options=SERVER_OPTIONS)
        server = self.running.__enter__()
        self.worker = VllmWorker(server, manifest.stop_token_ids, REPLY_TOKENS)

    @modal.method()
    def load(self, step: int, adapter: dict[str, bytes]) -> None:
        self.worker.load(step, adapter)

    @modal.method()
    def sample(self, step: int, prompts: list[list[int]], seed: int) -> Any:
        return self.worker.sample(step, prompts, seed)

    @modal.exit()
    def stop(self) -> None:
        self.running.__exit__(None, None, None)


class Remote:
    def __init__(self, number: int) -> None:
        self._machine = Practice(number=number)

    def load(self, step: int, adapter: Mapping[str, bytes]) -> None:
        self._machine.load.remote(step, dict(adapter))

    def sample(self, step: int, prompts: list[list[int]], seed: int) -> Any:
        return self._machine.sample.remote(step, prompts, seed)


@app.function(image=training, gpu="A100", timeout=60 * 60, **common)
@watched(60 * 60)
def learn(name: str) -> list[dict[str, Any]]:
    from autonode_core.models import ModelManifest, fetch
    from autonode_core.training import ReinforcementJob, reinforce
    from autonode_testbench.benches import BENCHES

    print(f"training on {gpu_name()}", flush=True)
    manifest = ModelManifest.model_validate_json(Path("/app/manifest.json").read_text())
    folder = fetch(manifest, WEIGHTS)
    bench = BENCHES["helpdesk"]
    about = bench.family.spec(), bench.family.simulator(), bench.family.reward()
    job = ReinforcementJob(
        base=manifest.digest(),
        dataset_id="workers-check",
        steps=STEPS,
        max_reply_tokens=REPLY_TOKENS,
        max_minutes=25,
        max_lag=1,
    )
    helpers = [Remote(number) for number in range(WORKERS)]
    place, cases = WEIGHTS / "candidates" / name, bench.practice(200)
    return [
        reinforce(job, manifest, folder, *about, cases, place, workers=helpers, stop_after=stop)
        for stop in (STEPS // 2, None)
    ]


@app.local_entrypoint()
def main() -> None:
    name = f"workers-{os.environ.get('GITHUB_RUN_ID', 'here')}"
    parts = wait(learn, learn.spawn(name))
    save_output({"first": parts[0], "then": parts[1]}, [])
