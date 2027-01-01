"""Shows a run on Modal while it goes on. Runs on your own computer and starts no GPU.

python jobs/live.py          the newest run
python jobs/live.py --list   every run of the last seven days
python jobs/live.py NAME     that one
"""

import sys

from shared import Sheets, news

from autonode_core.live import View, Watching


def runs() -> list[str]:
    """Those that somebody led, the oldest first. They are named by when they began."""
    split = (str(key).split("|", 1) for key in news.keys())
    return sorted({run for run, name in split if name.startswith("run-")})


def main(asked: list[str]) -> None:
    found = runs()
    if "--list" in asked or not found:
        print("\n".join(found) or "no run has told anything in the last seven days")
        return
    run = asked[0] if asked else found[-1]
    if run not in found:
        raise SystemExit(f"{run} is not one of them: {', '.join(found)}")
    server = Watching(("127.0.0.1", 0), View(Sheets(run)))
    print(f"watching {run}. Open this, and keep it to yourself: {server.link}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
