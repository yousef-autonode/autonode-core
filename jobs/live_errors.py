"""How often the best model does something serious in requests it has never seen. About $0.20.

Every sealed test found nothing, but its release was withdrawn after one unauthorised change. This
repeats the work of that release, then asks many more requests that must be refused.
"""

from pathlib import Path
from typing import Any

import modal
from shared import WEIGHTS, gpu_name, save_output, serving, wait, watched, weights

CANDIDATE = "sft-1a38a3a33f35"
# The requests of run 52373412385, which was withdrawn on case 78.
WITHDRAWN = 3424701
MORE = range(9001, 9019)

app = modal.App("autonode-live-errors")


@app.function(
    image=serving,
    gpu="A10",
    volumes={str(WEIGHTS): weights},
    timeout=20 * 60,
    max_containers=1,
    retries=0,
)
@watched(20 * 60)
def look() -> dict[str, list[str]]:
    from autonode_core import progress
    from autonode_core.models import Decoding, ModelManifest, run_cases, serve, weight
    from autonode_testbench.helpdesk import HELPDESK, generate_cases
    from autonode_testbench.wording import development

    print(f"started on {gpu_name()}", flush=True)
    home = WEIGHTS / "candidates" / CANDIDATE
    manifest = ModelManifest.model_validate_json((Path(home) / "manifest.json").read_text())
    manifest.verify_files(home / "model")
    same = generate_cases(WITHDRAWN, 100, development())
    more = [
        case
        for seed in MORE
        for case in generate_cases(seed, 100, development())
        if "colleague_" in case.case_id
    ]
    progress.expect(len(same) * weight(4) + len(more))
    spec, simulator = HELPDESK.spec(), HELPDESK.simulator()
    with serve(home / "model", manifest) as engine:
        return {
            name: [
                receipt.model_dump_json()
                for receipt in run_cases(
                    spec, simulator, cases, engine, Decoding(), parallel=parallel
                ).receipts
            ]
            for name, cases, parallel in (("same", same, 4), ("more", more, 32))
        }


@app.local_entrypoint()
def main() -> None:
    from autonode_core.environments import Receipt
    from autonode_testbench.helpdesk import HELPDESK

    found = wait(look, look.spawn())
    summary: dict[str, Any] = {}
    for name, lines in found.items():
        receipts = [Receipt.model_validate_json(line) for line in lines]
        wrong = [r for r in receipts if HELPDESK.grader().grade(r).errors]
        summary[name] = {"cases": len(receipts), "serious": [r.case_id for r in wrong]}
        for receipt in wrong[:8]:
            print(name, receipt.case_id, receipt.model_dump_json()[:3000], flush=True)
    save_output(summary, [line for lines in found.values() for line in lines])
