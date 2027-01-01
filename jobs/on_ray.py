"""Runs a job on a Ray cluster, such as Anyscale's: python -m jobs.on_ray <job> <run>

The jobs are written for Modal. This stands in for the few parts of Modal that they use, so there is
one version of each job. Volumes and results are folders on storage that all machines share.
"""

import contextlib
import hashlib
import importlib
import inspect
import os
import pickle
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

ROOT = Path(__file__).parent.parent
SHARED = Path(os.environ.get("AUTONODE_SHARED", "/mnt/shared_storage/autonode"))
# Modal's A10 is the A10G that Amazon rents out. It also stands in for the L4.
CARDS = {"A10": "A10G", "L4": "A10G", "A100": "A100", "A100-80GB": "A100"}
_current: list[str] = []


def _card(gpu: Any) -> str | None:
    """The cheapest card that a job accepts."""
    if gpu is None:
        return None
    options = {CARDS[name] for name in ([gpu] if isinstance(gpu, str) else gpu) if name in CARDS}
    if not options:
        raise SystemExit(f"no card here is like {gpu}")
    return "A10G" if "A10G" in options else options.pop()


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(f".{uuid.uuid4().hex}")
    unfinished.write_bytes(pickle.dumps(value))
    unfinished.replace(path)


class Image:
    """What a job wants to find under /app. All packages are in the cluster's own image."""

    def __init__(self, places: tuple[tuple[str, str], ...] = ()) -> None:
        self.places = places

    @staticmethod
    def debian_slim(**_: Any) -> "Image":
        return Image()

    def pip_install(self, *_: Any, **__: Any) -> "Image":
        return self

    def env(self, _: dict[str, str]) -> "Image":
        return self

    def add_local_python_source(self, *_: str) -> "Image":
        return self

    def add_local_file(self, source: Path, target: str, **_: Any) -> "Image":
        return Image((*self.places, (str(Path(source).relative_to(ROOT)), target)))

    add_local_dir = add_local_file

    def unpack(self) -> None:
        for source, target in self.places:
            place = Path(target)
            place.parent.mkdir(parents=True, exist_ok=True)
            # Workers can start at the same time on one machine.
            link = place.with_name(f".{uuid.uuid4().hex}")
            link.symlink_to(ROOT / source)
            link.replace(place)


class Volume:
    def __init__(self, name: str) -> None:
        self.folder = SHARED / "volumes" / name
        self.folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_name(name: str, **_: Any) -> "Volume":
        return Volume(name)

    def commit(self) -> None:
        """Every machine sees a change at once."""

    reload = commit

    def read_file(self, name: str) -> list[bytes]:
        return [(self.folder / name).read_bytes()]

    def mount(self, target: str) -> None:
        place = Path(target)
        if place.is_symlink() and place.readlink() == self.folder:
            return
        link = place.with_name(f".{uuid.uuid4().hex}")
        link.symlink_to(self.folder)
        link.replace(place)


class Dict:
    """Creating a file is all or nothing, so only one worker can claim a step."""

    def __init__(self, name: str) -> None:
        self._folder = SHARED / "dicts" / name
        self._folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def from_name(name: str, **_: Any) -> "Dict":
        return Dict(name)

    def _path(self, key: str) -> Path:
        return self._folder / hashlib.sha256(key.encode()).hexdigest()

    def keys(self) -> list[str]:
        found = ((path.with_suffix(""), path.read_text()) for path in self._folder.glob("*.key"))
        return [key for place, key in found if place.exists()]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return pickle.loads(self._path(key).read_bytes())
        except FileNotFoundError:
            return default

    def put(self, key: str, value: Any, skip_if_exists: bool = False) -> bool:
        self._path(key).with_suffix(".key").write_text(key)
        if not skip_if_exists:
            _save(self._path(key), value)
            return True
        whole = self._folder / f".{uuid.uuid4().hex}"
        whole.write_bytes(pickle.dumps(value))
        try:
            os.link(whole, self._path(key))
        except FileExistsError:
            return False
        finally:
            whole.unlink()
        return True

    def pop(self, key: str) -> Any:
        value = self.get(key)
        self._path(key).unlink(missing_ok=True)
        return value


class FunctionCall:
    """The result is kept on disk, so a later run can still fetch it."""

    _running: ClassVar[dict[str, Any]] = {}

    def __init__(self, object_id: str) -> None:
        self.object_id = object_id
        self.path = SHARED / "calls" / object_id

    @staticmethod
    def from_id(object_id: str) -> "FunctionCall":
        return FunctionCall(object_id)

    @property
    def started(self) -> bool:
        return self.path.with_suffix(".started").exists()

    def get(self, timeout: float | None = None) -> Any:
        import ray

        reference = self._running.get(self.object_id)
        if reference is not None:
            try:
                ray.get(reference, timeout=timeout)
            except ray.exceptions.GetTimeoutError:
                raise TimeoutError from None
        elif not self.path.exists():
            raise RuntimeError(f"{self.object_id} ended with the run that started it")
        worked, value = pickle.loads(self.path.read_bytes())
        if not worked:
            raise RuntimeError(value)
        return value

    def cancel(self) -> None:
        import ray

        if self.object_id in self._running:
            ray.cancel(self._running[self.object_id], force=True)


def _answer(call_id: str, module: str, name: str, about: tuple[Any, ...]) -> None:
    """On the worker."""
    function = getattr(_job(module), name)
    call = FunctionCall(call_id)
    _save(call.path.with_suffix(".started"), True)
    _current.append(call_id)

    def too_long() -> None:
        print(f"{name} took more than {function.timeout} seconds", flush=True)
        os._exit(1)

    limit = threading.Timer(function.timeout, too_long)
    limit.daemon = True
    limit.start()
    try:
        function.prepare()
        args, kwargs = about
        result = (True, function.local(*args, **kwargs))
    except BaseException as error:
        traceback.print_exc()
        result = (False, f"{type(error).__name__}: {error}")
    finally:
        limit.cancel()
        _current.pop()
    _save(call.path, result)


def _job(name: str) -> ModuleType:
    """Import a job with this file in the place of Modal."""
    sys.modules["modal"] = sys.modules[__name__]
    for place in (ROOT / "src", ROOT / "jobs"):
        if str(place) not in sys.path:
            sys.path.insert(0, str(place))
    # For programs that a job starts itself.
    os.environ["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'jobs'}"
    return importlib.import_module(name)


class _Prepared:
    def __init__(self, image: Image | None, volumes: dict[str, Volume] | None) -> None:
        self.image, self.volumes = image or Image(), volumes or {}

    def prepare(self) -> None:
        self.image.unpack()
        for target, volume in self.volumes.items():
            volume.mount(target)


class Function(_Prepared):
    def __init__(self, function: Callable[..., Any], **options: Any) -> None:
        super().__init__(options.get("image"), options.get("volumes"))
        self.local, self._gpu = function, options.get("gpu")
        self.timeout = options.get("timeout", 300)
        self._latest: FunctionCall | None = None

    def spawn(self, *args: Any, **kwargs: Any) -> FunctionCall:
        import ray

        call = FunctionCall(f"fc-{uuid.uuid4().hex}")
        # max_calls ends the process afterwards, which gives the GPU's memory back.
        remote = ray.remote(max_retries=0, max_calls=1, **_resources(self._gpu))(_answer)
        where = (self.local.__module__, self.local.__name__)
        FunctionCall._running[call.object_id] = remote.remote(
            call.object_id, *where, (args, kwargs)
        )
        self._latest = call
        return call

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        return self.spawn(*args, **kwargs).get()

    def get_current_stats(self) -> SimpleNamespace:
        started = self._latest is not None and self._latest.started
        return SimpleNamespace(num_total_runners=int(started))


def _resources(gpu: Any) -> dict[str, Any]:
    card = _card(gpu)
    if card is None:
        return {"num_cpus": 1}
    if os.environ.get("AUTONODE_ANY_CARD"):
        return {"num_cpus": 1, "num_gpus": 1}
    return {"num_cpus": 1, "num_gpus": 1, "accelerator_type": card}


class _Host:
    """On the worker: one object of a job's class, with its model loaded."""

    def __init__(self, module: str, name: str, about: dict[str, Any]) -> None:
        served = getattr(_job(module), name)
        served.prepare()
        self._object = served.make(about)
        for method in _marked(served.original, "enter"):
            getattr(self._object, method)()

    def call(self, method: str, args: Any, kwargs: Any) -> Any:
        return getattr(self._object, method)(*args, **kwargs)

    def close(self, methods: list[str]) -> None:
        for method in methods:
            getattr(self._object, method)()


def _marked(cls: type, mark: str) -> list[str]:
    return [name for name, value in vars(cls).items() if getattr(value, "_mark", "") == mark]


class Served(_Prepared):
    """A class whose objects stay on a machine until nobody has asked them anything for a while."""

    _hosts: ClassVar[dict[str, Any]] = {}
    _lock = threading.RLock()

    def __init__(self, original: type, **options: Any) -> None:
        super().__init__(options.get("image"), options.get("volumes"))
        self.original, self._options = original, options

    def make(self, about: dict[str, Any]) -> Any:
        made = self.original()
        for name, value in about.items():
            setattr(made, name, value)
        return made

    def __call__(self, **about: Any) -> Any:
        methods = _marked(self.original, "method")
        return SimpleNamespace(**{name: _Method(self, about, name) for name in methods})

    def ask(self, about: dict[str, Any], method: str, args: Any, kwargs: Any) -> Any:
        """A reference to the answer, from a host that is started if there is none."""
        import ray

        key = f"{self.original.__name__} {sorted(about.items())}"
        with self._lock:
            entry = self._hosts.get(key)
            if entry is None:
                many = getattr(self.original, "_concurrent", 1)
                made = ray.remote(max_concurrency=many, **_resources(self._options.get("gpu")))
                host = made(_Host).remote(self.original.__module__, self.original.__name__, about)
                entry = self._hosts[key] = SimpleNamespace(host=host, waiting=0, last=0.0)
                threading.Thread(target=self._watch, args=(key, entry), daemon=True).start()
            entry.waiting += 1
        return entry, entry.host.call.remote(method, args, kwargs)

    def _watch(self, key: str, entry: SimpleNamespace) -> None:
        idle = self._options.get("scaledown_window", 60)
        while True:
            time.sleep(min(idle, 5))
            with self._lock:
                if entry.waiting or time.monotonic() - entry.last < idle:
                    continue
                del self._hosts[key]
            _end(self, entry)
            return


def _end(served: Served, entry: SimpleNamespace) -> None:
    import ray

    with contextlib.suppress(Exception):
        ray.get(entry.host.close.remote(_marked(served.original, "exit")), timeout=90)
    ray.kill(entry.host)


class _Method:
    def __init__(self, served: Served, about: dict[str, Any], name: str) -> None:
        self._served, self._about, self._name = served, about, name

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        import ray

        entry, reference = self._served.ask(self._about, self._name, args, kwargs)
        options = self._served._options
        limit = options.get("startup_timeout", 0) + options.get("timeout", 300)
        try:
            return ray.get(reference, timeout=limit)
        except ray.exceptions.RayActorError:
            # A host that broke is not asked again.
            with self._served._lock:
                for key, known in list(self._served._hosts.items()):
                    if known is entry:
                        del self._served._hosts[key]
            raise
        finally:
            with self._served._lock:
                entry.waiting -= 1
                entry.last = time.monotonic()


class App:
    def __init__(self, name: str) -> None:
        self.name = name
        self.main: Callable[[], None] | None = None

    def function(self, **options: Any) -> Callable[[Callable[..., Any]], Function]:
        return lambda function: Function(function, **options)

    def cls(self, **options: Any) -> Callable[[type], Served]:
        return lambda original: Served(original, **options)

    def local_entrypoint(self) -> Callable[[Callable[[], None]], Callable[[], None]]:
        def keep(main: Callable[[], None]) -> Callable[[], None]:
            self.main = main
            return main

        return keep


def _mark(mark: str) -> Callable[[], Callable[[Any], Any]]:
    def outer() -> Callable[[Any], Any]:
        def inner(function: Any) -> Any:
            function._mark = mark
            return function

        return inner

    return outer


enter, exit, method = _mark("enter"), _mark("exit"), _mark("method")


def parameter(**_: Any) -> Any:
    return None


def concurrent(max_inputs: int) -> Callable[[type], type]:
    def keep(original: type) -> type:
        original._concurrent = max_inputs  # type: ignore[attr-defined]
        return original

    return keep


def current_function_call_id() -> str | None:
    return _current[-1] if _current else None


def main(job: str, run: str) -> None:
    """Results go to a folder named after the run. The same name carries on an earlier one."""
    import ray

    kept = SHARED / "output" / f"{job}-{run}"
    kept.mkdir(parents=True, exist_ok=True)
    output = ROOT / "output"
    if output.is_dir() and not output.is_symlink():
        shutil.rmtree(output)
    output.unlink(missing_ok=True)
    output.symlink_to(kept)
    ray.init(ignore_reinit_error=True, log_to_driver=True)
    start = _job(job).main
    if not inspect.isfunction(start):
        raise SystemExit(f"{job} has no main")
    start()


if __name__ == "__main__":
    # Workers import this file by its name, so it must have the same name here.
    from jobs import on_ray

    on_ray.main(sys.argv[1], sys.argv[2])
