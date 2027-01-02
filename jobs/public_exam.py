"""FinBalance on GPUs: the untrained model, lessons, and lessons then practice, on the public exam.

See autonode_testbench/finbalance_run.py. Watch it with python jobs/live.py. It costs about $20 to
$40, so it needs a yes with that price first.
"""

from typing import Any

from cycle_on_gpus import BASE, Modal, OutOfTime
from shared import ROOT
from training_run import app


@app.local_entrypoint()
def main(small: bool = False) -> None:
    """small goes through everything with a few cases and steps, for about $4."""
    import json
    from datetime import UTC, datetime

    from autonode_core.cli import load_definition
    from autonode_core.models import ModelManifest
    from autonode_core.selection import TrialPolicy
    from autonode_testbench import finbalance_cases
    from autonode_testbench.finbalance_run import compare, prepare

    output = ROOT / "output"
    output.mkdir(parents=True, exist_ok=True)
    unfinished, started = output / "unfinished", output / "started"
    unfinished.unlink(missing_ok=True)
    if not started.exists():
        started.write_text(f"{datetime.now(UTC):%Y%m%d%H%M%S}")
    # The same cases on every machine, since they come from a fixed version and fixed seeds.
    if not (finbalance_cases.HOME / "about.json").exists():
        print(json.dumps(finbalance_cases.make(), indent=2), flush=True)
    base = load_definition(ModelManifest, ROOT / BASE)
    platform = Modal(started.read_text(), first=base)
    # No stronger model takes part.
    platform.teacher = platform.teacher_model = None
    less: dict[str, Any] = {}
    if small:
        trials = TrialPolicy(efforts=(1,), compute_per_trial=3600, total_compute=7200)
        exams = finbalance_cases.few(20, finbalance_cases.HOME / "few")
        less = {"practice": 100, "practice_steps": 4, "trials": trials, "exams": exams}
    desk = prepare(output / "finbalance", platform, base, {"vllm": "0.35.0"}, **less)
    # The jobs of a machine that was lost were cancelled with it.
    platform.do_again(desk.book.forget(platform.lost))
    print("watch it with: python jobs/live.py", started.read_text(), flush=True)
    try:
        ended, told = compare(desk)
    except OutOfTime:
        unfinished.touch()
        print("out of time, so another machine carries on from output/", flush=True)
        return
    print(ended.ending, ended.reason)
    for name, scores in told["scores"].items():
        print(name, scores["all"])
