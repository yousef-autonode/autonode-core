"""What every GPU job needs: images, the model volume and a way to wait without hanging."""

import functools
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).parent.parent
MANIFEST = "models/qwen3.5-4b.json"
WEIGHTS = Path("/weights")
# Whichever is free. Both have 24 GB.
GPUS = ["A10", "L4"]
START_LIMIT_SECONDS = 20 * 60
# Longer than loading the largest model or saving a trained one takes.
STALL_SECONDS = 15 * 60
# Dollars an hour, from https://modal.com/pricing on 2026-12-28, plus a fifth for the processor and
# memory. Anything else is counted as the dearest.
DOLLARS = {"L4": 0.80, "A10": 0.99, "A100 40GB": 2.19, "A100 80GB": 2.69, "H100": 4.29}
EXTRAS = 1.2

weights = modal.Volume.from_name("autonode-weights", create_if_missing=True)
# How far each call is, so that whoever waits for it can see that it stands still.
beats = modal.Dict.from_name("autonode-beats", create_if_missing=True)
# What each machine is doing, for jobs/live.py. Modal deletes an entry after seven quiet days.
news = modal.Dict.from_name("autonode-live", create_if_missing=True)


class Sheets:
    """The sheets of one run, as autonode_core.live.Store wants them."""

    def __init__(self, run: str) -> None:
        self.run = run

    def write(self, name: str, text: str) -> None:
        news.put(f"{self.run}|{name}", text)

    def names(self) -> list[str]:
        split = (str(key).split("|", 1) for key in news.keys())
        return sorted(name for run, name in split if run == self.run)

    def read(self, name: str) -> str | None:
        found: str | None = news.get(f"{self.run}|{name}", None)
        return found


def belongs(key: Any) -> tuple[str, str]:
    """A step's key names its run first. Jobs without one have only their own name."""
    run, _, name = str(key).partition("/")
    return (run, name) if name else ("jobs", run)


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


def dollars(card: str, seconds: float) -> float:
    """card as nvidia-smi names it."""
    parts = set(card.replace("-", " ").split())
    known = [price for name, price in DOLLARS.items() if set(name.split()) <= parts]
    return (known[0] if known else max(DOLLARS.values())) * EXTRAS * seconds / 3600


def watched(limit: float) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """For every function that uses a GPU, with its own timeout.

    After five minutes of real work it says what the whole will take and cost, and stops there if
    that does not fit. It also sends the signs of life that wait() looks for.
    """

    def around(function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def run(*args: Any, **kwargs: Any) -> Any:
            from autonode_core import live
            from autonode_core.progress import Progress, watching

            card, call = gpu_name(), modal.current_function_call_id() or "here"
            name, started = function.__name__, time.monotonic()
            sent = -math.inf

            def beat(done: float) -> None:
                nonlocal sent
                if time.monotonic() - sent < 20:
                    return
                sent = time.monotonic()
                try:
                    beats.put(call, done)
                except Exception as error:
                    # Such as on a machine without a network. The work matters more.
                    sent = math.inf
                    print(f"no more signs of life: {error!r}", flush=True)

            def say(what: str, seconds: float) -> None:
                money = f"about ${dollars(card, seconds):.2f}"
                print(f"{name} {what} {seconds / 60:.0f} minutes, {money}", flush=True)

            beat(0.0)
            of, step = belongs(args[0] if args else name)
            hourly = dollars(card, 3600)
            about = {"card": card, "dollars_an_hour": hourly, "most_seconds": limit}
            about |= {"call": call, "most_still_seconds": STALL_SECONDS}
            try:
                with (
                    live.working(step, live.Keeping(Sheets(of), WEIGHTS / "live" / of), **about),
                    watching(Progress(limit, beat, functools.partial(say, "will take"))),
                ):
                    return function(*args, **kwargs)
            finally:
                say("took", time.monotonic() - started)

        return run

    return around


class Standstill:
    """Whether a call has shown no progress for too long. Calls that are not watched never do."""

    def __init__(self, call_id: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._call, self._clock = call_id, clock
        self._last, self._since = None, clock()

    def reached(self) -> bool:
        latest = beats.get(self._call, None)
        if latest != self._last:
            self._last, self._since = latest, self._clock()
        return latest is not None and self._clock() - self._since > STALL_SECONDS


def wait(function: Any, call: Any) -> Any:
    """Report progress, and give up if no GPU starts or if the work stands still. A queued job costs
    nothing."""
    started = time.monotonic()
    standstill = Standstill(call.object_id)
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
            if standstill.reached():
                call.cancel()
                raise SystemExit("the job made no progress, so it was cancelled") from None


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
    from autonode_core import progress
    from autonode_core.models import serve
    from autonode_testbench.benches import BENCHES
    from autonode_testbench.measure import measure, work_in

    results = {}
    progress.expect(work_in(chosen.values()))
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
