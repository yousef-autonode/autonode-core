"""Practice on other machines than the one that trains.

The trainer publishes its adapter with the training step it belongs to. Workers answer only for a
step they have loaded, so an attempt always names the model that made it. A worker keeps nothing
that matters: after a crash the trainer continues from its checkpoint and publishes again.
"""

import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from autonode_core.errors import ContractError
from autonode_core.models.engine import ChatServer
from autonode_core.models.manifest import ModelManifest, load_weights

Reply = tuple[list[int], list[float]]


class Worker(Protocol):
    """One machine with the base model. However it is reached, it raises if it can't answer."""

    def load(self, step: int, adapter: Mapping[str, bytes]) -> None:
        """Holds this adapter from now on, and may forget earlier ones."""
        ...

    def sample(self, step: int, prompts: list[list[int]], seed: int) -> list[Reply]:
        """Each reply's tokens, and the log probability of each under the adapter of that step."""
        ...


@dataclass
class WorkerStats:
    published: int = 0
    prompts: int = 0
    failures: int = 0
    dropped: int = 0


class Workers:
    """Spreads prompts over the workers. Nothing waits in a queue: at most one batch per worker."""

    def __init__(self, workers: Sequence[Worker], max_lag: int = 0, attempts: int = 3) -> None:
        """max_lag is how many training steps the workers' model may be behind the trainer's.

        A batch that fails goes to another worker, up to this many attempts in all. A worker that
        fails twice in a row is not used again.
        """
        if not workers or max_lag < 0 or attempts < 1:
            raise ContractError("invalid_workers", "needs a worker, a lag of 0 or more, an attempt")
        self._workers = list(workers)
        self._misses = [0] * len(workers)
        self._max_lag, self._attempts = max_lag, attempts
        self._calls = 0
        self.step: int | None = None
        self.stats = WorkerStats()

    def keep_up(self, step: int, adapter: Callable[[], Mapping[str, bytes]]) -> int:
        """Publish the trainer's model if the workers' is too old. Returns the step they have."""
        if self.step is None or not 0 <= step - self.step <= self._max_lag:
            files = adapter()
            self._everyone(lambda worker: worker.load(step, files))
            self.step = step
            self.stats.published += 1
        return self.step

    def sample(self, prompts: list[list[int]]) -> list[Reply]:
        if self.step is None:
            raise ContractError("nothing_published", "the workers have no model yet")
        step = self.step
        self.stats.prompts += len(prompts)
        done: dict[int, Reply] = {}
        for _ in range(self._attempts):
            left = [i for i in range(len(prompts)) if i not in done]
            if not left:
                break
            # The lengths decide the time, so long and short ones are dealt out evenly.
            left.sort(key=lambda i: len(prompts[i]))
            alive = self._alive()
            shares = [left[n :: len(alive)] for n in range(len(alive))]
            work = [(w, share) for w, share in zip(alive, shares, strict=True) if share]
            self._calls += len(work)
            first = self._calls - len(work)

            def ask(job: tuple[int, tuple[int, list[int]]], base: int = first) -> dict[int, Reply]:
                number, (worker, share) = job
                asked = [prompts[i] for i in share]
                replies = self._workers[worker].sample(step, asked, base + number)
                _check(replies, len(asked))
                return dict(zip(share, replies, strict=True))

            with ThreadPoolExecutor(len(work)) as pool:
                futures = [pool.submit(ask, job) for job in enumerate(work)]
            for (worker, _), future in zip(work, futures, strict=True):
                failure = future.exception()
                self._note(worker, failure)
                if failure is None:
                    done |= future.result()
        if len(done) < len(prompts):
            raise ContractError("workers_failed", f"{len(prompts) - len(done)} without a reply")
        return [done[i] for i in range(len(prompts))]

    def _everyone(self, what: Callable[[Worker], None]) -> None:
        waiting = self._alive()
        while waiting:
            with ThreadPoolExecutor(len(waiting)) as pool:
                futures = [pool.submit(what, self._workers[w]) for w in waiting]
            for worker, future in zip(waiting, futures, strict=True):
                self._note(worker, future.exception())
            waiting = [w for w in waiting if self._misses[w] == 1]
        self._alive()

    def _alive(self) -> list[int]:
        alive = [w for w, misses in enumerate(self._misses) if misses < 2]
        if not alive:
            raise ContractError("workers_failed", "no worker is left")
        return alive

    def _note(self, worker: int, failure: BaseException | None) -> None:
        if failure is None:
            self._misses[worker] = 0
            return
        if not isinstance(failure, Exception):
            raise failure
        self._misses[worker] += 1
        self.stats.failures += 1
        self.stats.dropped += self._misses[worker] == 2
        print(f"worker {worker} failed: {failure!r}"[:500], flush=True)


def _check(replies: Sequence[Reply], expected: int) -> None:
    if len(replies) != expected:
        raise ContractError("missing_replies", f"{len(replies)} of {expected}")
    for ids, logprobs in replies:
        if not ids or len(ids) != len(logprobs):
            raise ContractError("bad_reply", "every token needs a log probability")
        if not all(math.isfinite(p) and p <= 1e-4 for p in logprobs):
            raise ContractError("bad_reply", "a log probability that cannot be one")


def require_parity(
    theirs: Sequence[Sequence[float]], ours: Sequence[Sequence[float]], limit: float = 0.05
) -> float:
    """The mean difference between the workers' log probabilities and the trainer's own.

    If the two disagree, the workers run another model, template or precision, and the update would
    be computed for replies that this model never gave.
    """
    gaps = [
        abs(a - b)
        for mine, other in zip(ours, theirs, strict=True)
        for a, b in zip(mine, other, strict=True)
    ]
    if not gaps:
        raise ContractError("no_replies", "nothing to compare")
    mean = math.fsum(gaps) / len(gaps)
    if not mean <= limit:
        raise ContractError(
            "workers_disagree", f"log probabilities differ by {mean:.3f} on average"
        )
    return mean


# What a server needs so that adapters can be changed while it runs.
SERVER_ENVIRONMENT = {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
SERVER_OPTIONS = ("--enable-lora", "--max-lora-rank", "16", "--max-loras", "2")


class VllmWorker:
    """Runs beside a vLLM server on the same machine, started with the two settings above."""

    def __init__(self, server: ChatServer, stop_token_ids: Sequence[int], max_tokens: int) -> None:
        self._server, self._stop, self._max_tokens = server, list(stop_token_ids), max_tokens
        self._folder = tempfile.TemporaryDirectory()
        self._loaded: list[int] = []

    def load(self, step: int, adapter: Mapping[str, bytes]) -> None:
        if step in self._loaded:
            return
        place = Path(self._folder.name) / f"step-{step}"
        place.mkdir(exist_ok=True)
        for name, content in adapter.items():
            if Path(name).name != name:
                raise ContractError("unsafe_name", name)
            (place / name).write_bytes(content)
        body = {"lora_name": f"step-{step}", "lora_path": str(place)}
        self._server.send("/v1/load_lora_adapter", body)
        for old in self._loaded:
            self._server.send("/v1/unload_lora_adapter", {"lora_name": f"step-{old}"})
        self._loaded = [step]

    def sample(self, step: int, prompts: list[list[int]], seed: int) -> list[Reply]:
        if step not in self._loaded:
            raise ContractError("stale_worker", f"has step {self._loaded}, not {step}")

        def one(job: tuple[int, list[int]]) -> Reply:
            number, prompt = job
            reply = self._server.post(
                "/v1/completions",
                {
                    "model": f"step-{step}",
                    "prompt": prompt,
                    "max_tokens": self._max_tokens,
                    "temperature": 1.0,
                    "seed": seed * 10_000 + number,
                    "logprobs": 0,
                    "return_token_ids": True,
                    "stop_token_ids": self._stop,
                    "skip_special_tokens": False,
                    "include_stop_str_in_output": True,
                },
            )
            choice = reply["choices"][0]
            return list(choice["token_ids"]), [
                float(p) for p in choice["logprobs"]["token_logprobs"]
            ]

        with ThreadPoolExecutor(max(1, len(prompts))) as pool:
            return list(pool.map(one, enumerate(prompts)))


class LocalWorker:
    """Makes the attempts in this process, one at a time, where there is no server. Until it gets
    an adapter it answers as the base model, for step -1."""

    def __init__(self, folder: Path, manifest: ModelManifest, max_tokens: int) -> None:
        import torch

        place = "cuda" if torch.cuda.is_available() else "cpu"
        self._base = load_weights(manifest, folder).to(place).eval()
        self._stop, self._max_tokens = list(manifest.stop_token_ids), max_tokens
        self._model: Any = None
        self._step = -1

    def load(self, step: int, adapter: Mapping[str, bytes]) -> None:
        from peft import PeftModel

        if step == self._step:
            return
        name, old = f"step-{step}", f"step-{self._step}"
        with tempfile.TemporaryDirectory() as place:
            for file, content in adapter.items():
                if Path(file).name != file:
                    raise ContractError("unsafe_name", file)
                Path(place, file).write_bytes(content)
            if self._model is None:
                self._model = PeftModel.from_pretrained(self._base, place, name)
            else:
                self._model.load_adapter(place, name)
        self._model.set_adapter(name)
        if self._step >= 0:
            self._model.delete_adapter(old)
        self._step = step

    def sample(self, step: int, prompts: list[list[int]], seed: int) -> list[Reply]:
        import torch

        if step != self._step:
            raise ContractError("stale_worker", f"has step {self._step}, not {step}")
        where = self._base.device
        return [self._one(torch.tensor([prompt], device=where)) for prompt in prompts]

    def _one(self, ids: Any) -> Reply:
        import torch

        with torch.inference_mode():
            made = (self._model or self._base).generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=self._max_tokens,
                do_sample=True,
                # The model's own settings could narrow the choice, and then the scores are wrong.
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                eos_token_id=self._stop,
                pad_token_id=self._stop[0],
                output_scores=True,
                return_dict_in_generate=True,
            )
        written = made.sequences[0, ids.shape[1] :].tolist()
        scores = [made.scores[i][0].log_softmax(-1)[token] for i, token in enumerate(written)]
        return written, [min(float(score), 0.0) for score in scores]
