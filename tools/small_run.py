"""A real run on this computer, to see the live page work before a GPU costs anything.

python tools/small_run.py            shows the live page from the start
python tools/small_run.py --modal    sends its news through Modal, as a run on GPUs does, and
                                     python jobs/live.py shows it from any computer

It teaches a very small model to put notes into the right box, from the first missed notes to the
release. Nothing is rented, so it costs nothing. It needs pip install -e '.[local,dev]' first.
"""

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent
# A model this small is slower with many threads, or on a graphics chip.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("ACCELERATE_USE_CPU", "true")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

RECIPES = ("supervised", "practice", "supervised_then_practice")


# It knows how to use the tool, but not which note belongs in which box. Made by tests/sorting.py.
MODEL = ROOT / "tools" / "small_model"


def run(place: Path, sheets: Any) -> str:
    import sorting
    from test_any_base import desk_with

    from autonode_core.cli import load_definition
    from autonode_core.live import Keeping
    from autonode_core.loop import Steps
    from autonode_core.models.template import describe
    from autonode_core.policy import AccessPolicy
    from autonode_testbench.workplace import TRAFFIC, WORKFLOWS

    WORKFLOWS["sorting"], TRAFFIC["sorting"] = sorting.WORKFLOW, sorting.TRAFFIC
    access = load_definition(AccessPolicy, ROOT / "examples/helpdesk/access_policy.json")
    base = describe(MODEL, "autonode/small", "0" * 40, "Apache-2.0"), MODEL
    desk = desk_with(place, access, base)
    desk.sheets = Keeping(sheets, place / "live-history")
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    steps = Steps(desk)
    steps.recipes = tuple(one for one in Steps.recipes if one.name in RECIPES)
    ended = desk.run(desk.freeze(trigger.reason), steps, steps.maximum_compute)
    return f"{ended.ending}: {ended.reason}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    made = time.strftime("output/small-run-%m%d-%H%M%S")
    parser.add_argument("--folder", type=Path, default=ROOT / made)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true", help="only print the link")
    parser.add_argument("--modal", action="store_true", help="send the news through Modal")
    parser.add_argument("--leave", action="store_true", help="end when the run ends")
    args = parser.parse_args()

    from autonode_core.live import Folder, Store, View, Watching

    folder: Path = args.folder.resolve()
    sheets: Store = Folder(folder / "live")
    if args.modal:
        sys.path.insert(0, str(ROOT / "jobs"))
        from shared import Sheets

        # Runs are listed in the order of their names, which begin with the time.
        sheets = Sheets(time.strftime("%Y%m%d-%H%M%S-small", time.gmtime()))
        print("In another window: python jobs/live.py", flush=True)
    else:
        server = Watching(("127.0.0.1", args.port), View(sheets))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"The live page: {server.link}", flush=True)
        if not args.no_browser:
            webbrowser.open(server.link)
    print("The whole run takes about ten minutes. Ctrl and C ends it.", flush=True)
    try:
        print("The run ended.", run(folder, sheets), flush=True)
        while not (args.leave or args.modal):
            time.sleep(3600)
    except KeyboardInterrupt:
        logging.shutdown()


if __name__ == "__main__":
    main()
