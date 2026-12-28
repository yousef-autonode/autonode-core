import json
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from autonode_core.errors import ContractError
from autonode_core.models.engine import ChatServer
from autonode_core.training import VllmWorker, Workers, require_parity


class Machine:
    """Answers each prompt with its own first number, so that a mix-up shows."""

    def __init__(self) -> None:
        self.step: int | None = None
        self.loads, self.asked, self.seeds = 0, list[int](), list[int]()
        self.fail_loads = self.fail_samples = 0
        self.reply: Any = None

    def load(self, step: int, adapter: Mapping[str, bytes]) -> None:
        if self.fail_loads:
            self.fail_loads -= 1
            raise OSError("gone")
        assert adapter == {"weights": str(step).encode()}
        self.loads += 1
        self.step = step

    def sample(self, step: int, prompts: list[list[int]], seed: int) -> Any:
        if self.fail_samples:
            self.fail_samples -= 1
            raise OSError("gone")
        assert step == self.step
        self.asked.append(len(prompts))
        self.seeds.append(seed)
        return self.reply or [([p[0], step], [-0.1, -0.2]) for p in prompts]


PROMPTS = [[n, *range(n % 7)] for n in range(10)]
RIGHT = [([n, 4], [-0.1, -0.2]) for n in range(10)]


def ready(machines: list[Machine], **about: int) -> Workers:
    workers = Workers(machines, **about)
    assert workers.keep_up(4, lambda: {"weights": b"4"}) == 4
    return workers


def test_replies_come_back_in_order_from_all_machines() -> None:
    machines = [Machine() for _ in range(3)]
    assert ready(machines).sample(PROMPTS) == RIGHT
    assert sorted(m.asked[0] for m in machines) == [3, 3, 4]
    # The same seed twice would give the same attempt twice.
    workers = ready(machines)
    workers.sample(PROMPTS)
    workers.sample(PROMPTS)
    seeds = [seed for m in machines for seed in m.seeds[1:]]
    assert len(set(seeds)) == len(seeds) == 6


def test_the_model_is_published_only_when_it_is_too_old() -> None:
    machine = Machine()
    workers = Workers([machine], max_lag=2)
    steps = [workers.keep_up(n, lambda n=n: {"weights": str(n).encode()}) for n in range(6)]
    assert steps == [0, 0, 0, 3, 3, 3] and machine.loads == 2
    # After a restart the trainer can be behind its workers. Their model is then from the future.
    assert workers.keep_up(1, lambda: {"weights": b"1"}) == 1


def test_another_machine_takes_over_from_a_broken_one() -> None:
    machines = [Machine() for _ in range(3)]
    workers = ready(machines)
    machines[1].fail_samples = 1
    assert workers.sample(PROMPTS) == RIGHT
    assert (workers.stats.failures, workers.stats.dropped) == (1, 0)
    machines[1].fail_samples = 99
    for _ in range(3):
        assert workers.sample(PROMPTS) == RIGHT
    assert (workers.stats.failures, workers.stats.dropped) == (3, 1)
    machines[2].fail_loads = 1
    machines[0].fail_loads = 99
    workers.keep_up(5, lambda: {"weights": b"5"})
    assert workers.stats.dropped == 2 and machines[2].step == 5


def test_it_gives_up_instead_of_going_on_for_ever() -> None:
    machine = Machine()
    workers = ready([machine])
    machine.fail_samples = 99
    with pytest.raises(ContractError, match="no worker is left"):
        workers.sample(PROMPTS)
    machine = Machine()
    workers = ready([machine], attempts=1)
    machine.fail_samples = 1
    with pytest.raises(ContractError, match="10 without a reply"):
        workers.sample(PROMPTS)
    with pytest.raises(ContractError, match="nothing_published"):
        Workers([Machine()]).sample(PROMPTS)
    for wrong in ({"max_lag": -1}, {"attempts": 0}):
        with pytest.raises(ContractError, match="invalid_workers"):
            Workers([Machine()], **wrong)
    with pytest.raises(ContractError, match="invalid_workers"):
        Workers([])


@pytest.mark.parametrize(
    "reply", [[], [([1], [])], [([], [])], [([1], [0.5])], [([1], [float("nan")])]]
)
def test_an_unusable_reply_counts_as_a_failure(reply: Any) -> None:
    good, bad = Machine(), Machine()
    workers = ready([bad, good])
    bad.reply = reply or [([1], [-1.0])] * 99
    assert workers.sample(PROMPTS[:2]) == RIGHT[:2]
    assert workers.stats.failures >= 1


def test_workers_that_run_something_else_are_noticed() -> None:
    assert require_parity([[-1.0, -2.0]], [[-1.02, -2.0]]) == pytest.approx(0.01)
    with pytest.raises(ContractError, match="workers_disagree"):
        require_parity([[-1.0, -2.0]], [[-1.5, -2.0]])
    with pytest.raises(ContractError, match="workers_disagree"):
        require_parity([[-1.0]], [[float("nan")]])
    with pytest.raises(ContractError, match="no_replies"):
        require_parity([[]], [[]])


class Vllm(BaseHTTPRequestHandler):
    """Keeps to the parts of vLLM's interface that a worker uses."""

    calls: list[tuple[str, dict[str, Any]]]

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append((self.path, body))
        answer = b"Success"
        if self.path == "/v1/completions":
            ids = [body["prompt"][0], 9]
            choice = {"token_ids": ids, "logprobs": {"token_logprobs": [-0.5, -0.25]}}
            answer = json.dumps({"choices": [choice]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *_: Any) -> None:
        pass


def test_a_worker_with_a_server_beside_it() -> None:
    Vllm.calls = []
    http = ThreadingHTTPServer(("127.0.0.1", 0), Vllm)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        server = ChatServer(f"http://127.0.0.1:{http.server_port}", "model")
        worker = VllmWorker(server, (7,), max_tokens=50)
        for step in (1, 1, 2):
            worker.load(step, {"a.safetensors": b"x"})
        paths = [path.rsplit("/", 1)[1] for path, _ in Vllm.calls]
        assert paths == ["load_lora_adapter", "load_lora_adapter", "unload_lora_adapter"]
        assert Vllm.calls[-1][1] == {"lora_name": "step-1"}
        assert worker.sample(2, [[5], [6]], 3) == [([5, 9], [-0.5, -0.25]), ([6, 9], [-0.5, -0.25])]
        bodies = [body for path, body in Vllm.calls if path == "/v1/completions"]
        assert {b["model"] for b in bodies} == {"step-2"} and len({b["seed"] for b in bodies}) == 2
        with pytest.raises(ContractError, match="stale_worker"):
            worker.sample(1, [[5]], 0)
        with pytest.raises(ContractError, match="unsafe_name"):
            worker.load(3, {"../x": b""})
    finally:
        http.shutdown()
