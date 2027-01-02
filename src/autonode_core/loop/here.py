"""Every job of the loop in this process, for a small model on an ordinary computer or one card."""

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from autonode_core import live
from autonode_core.continual.remote import Call, JobFailed, Permit, Stopped
from autonode_core.contracts import Method
from autonode_core.contracts.base import digest_of
from autonode_core.errors import ContractError
from autonode_core.loop.platform import Asked, Questions, Sets, measure_sets, which_base
from autonode_core.loop.workflow import Workflow
from autonode_core.models import Engine, ModelManifest
from autonode_core.models.exact import Shown, shown_in_training
from autonode_core.models.local import LocalEngine
from autonode_core.training import JOBS, Lesson, TrainingJob, teach


@dataclass(frozen=True)
class _Done:
    object_id: str


class Here:
    """A job is done when the method that starts it returns. Results are kept in folder, and
    training that was cut off goes on from its last checkpoint."""

    def __init__(
        self,
        folder: Path,
        bases: Sequence[tuple[ModelManifest, Path]],
        workflows: Mapping[str, Workflow],
        teacher: tuple[ModelManifest, Path] | None = None,
    ) -> None:
        """bases are the untrained models with their folders, first the one that was there first."""
        self.teacher = "teacher" if teacher else None
        self.teacher_model = teacher[0] if teacher else None
        self._folder, self._bases, self._workflows = folder, list(bases), workflows
        self._teacher = teacher
        self._other = {"teacher": teacher} if teacher else {}
        # A model stays in memory as long as somebody uses it.
        self._engines: WeakValueDictionary[str, LocalEngine] = WeakValueDictionary()
        self._turn = threading.RLock()

    def _model(self, name: str) -> tuple[ModelManifest, Path]:
        if name in self._other:
            return self._other[name]
        home = self._folder / "models" / name
        if (home / "manifest.json").exists():
            found = ModelManifest.model_validate_json((home / "manifest.json").read_text())
            return found, home / "model"
        manifest = which_base(name, [manifest for manifest, _ in self._bases])
        return next(one for one in self._bases if one[0] == manifest)

    def engine(self, model: str) -> Engine:
        with self._turn:
            found = self._engines.get(model)
            if found is None:
                manifest, folder = self._model(model)
                found = self._engines[model] = LocalEngine(folder, manifest)
            return found

    def shown(self, model: str) -> Shown | None:
        manifest, folder = self._model(model)
        return shown_in_training(folder, manifest)

    def _result(self, call_id: str) -> Path:
        return self._folder / "results" / f"{call_id}.json"

    def _do(self, key: str, work: Callable[[], Any]) -> Call:
        call = _Done(digest_of(key)[7:39])
        path = self._result(call.object_id)
        with self._turn:
            if path.exists():
                return call
            try:
                with live.working(key):
                    found = {"done": work()}
            except Exception as problem:
                found = {"failed": repr(problem)[:300]}
            path.parent.mkdir(parents=True, exist_ok=True)
            unfinished = path.with_suffix(".part")
            unfinished.write_text(json.dumps(found))
            unfinished.replace(path)
        return call

    def teach(
        self,
        key: str,
        name: str,
        work: str,
        method: Method,
        job: TrainingJob,
        lesson: Lesson,
        start: str,
    ) -> Call:
        def do() -> Any:
            chosen = self._workflows[work]
            judged = chosen.spec, chosen.simulator, chosen.reward
            place = self._folder / "models" / name
            metrics, made = teach(
                method,
                job,
                lesson,
                self._model(start),
                judged,
                place,
                (),
                self._teacher,
                chosen.harness,
                chosen.pay,
            )
            return json.loads(json.dumps(metrics, default=str)), made.model_dump_json()

        if type(job) is not JOBS[method]:
            raise ContractError("wrong_job", f"{type(job).__name__} does not describe {method}")
        return self._do(key, do)

    def attempt(self, key: str, asked: Asked) -> Call:
        def do() -> Any:
            workflow, engine = self._workflows[asked.work], self.engine(asked.model)
            began, place = time.monotonic(), self._folder / "attempts"
            answer = asked.answer(workflow, engine, place, lambda: None)
            return {**answer, "seconds": time.monotonic() - began}

        return self._do(key, do)

    def question(self, key: str, questions: Questions) -> Call:
        return self._do(key, lambda: questions.answer(self.engine(questions.model)))

    def measure(
        self, key: str, work: str, model: str, sets: Sets, notes: Mapping[str, str] | None = None
    ) -> Call:
        def do() -> Any:
            return measure_sets(self._workflows[work], self.engine(model), sets, notes=notes)

        return self._do(key, do)

    def attach(self, call_id: str) -> Call:
        return _Done(call_id)

    def wait(self, call: Call, permit: Permit) -> Any:
        if permit.ended():
            raise Stopped("the result is not used, because someone said stop")
        found = json.loads(self._result(call.object_id).read_text())
        if "failed" in found:
            raise JobFailed(found["failed"])
        return found["done"]
