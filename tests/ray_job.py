"""A job in the style of jobs/, for test_on_ray.py. It needs no GPU."""

import os
import time
from pathlib import Path
from typing import Any

import modal

PLACE = Path(os.environ.get("AUTONODE_SHARED", "/tmp")).parent
MOUNT = PLACE / "weights"
app = modal.App("test")
volume = modal.Volume.from_name("weights", create_if_missing=True)
claims = modal.Dict.from_name("claims", create_if_missing=True)
image = modal.Image.debian_slim().add_local_file(
    Path(__file__).parent.parent / "pyproject.toml", str(PLACE / "app/pyproject.toml")
)
common: dict[str, Any] = {"image": image, "volumes": {str(MOUNT): volume}}


@app.function(gpu=["A10", "L4"], **common)
def double(number: int) -> tuple[int, str | None]:
    if number < 0:
        raise ValueError("negative")
    (MOUNT / "last").write_text(str(number))
    assert (PLACE / "app/pyproject.toml").is_file()
    return 2 * number, modal.current_function_call_id()


@app.function(timeout=1, **common)
def slow() -> None:
    time.sleep(60)


@app.function(**common)
def claim(name: str) -> bool:
    return bool(claims.put("step", name, skip_if_exists=True))


@app.cls(gpu="A10", scaledown_window=1, timeout=30, **common)
@modal.concurrent(max_inputs=4)
class Model:
    name: str = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        self.loaded = f"{self.name} in {os.getpid()}"

    @modal.method()
    def ask(self, question: str) -> tuple[str, str]:
        time.sleep(0.3)
        return self.loaded, question

    @modal.exit()
    def unload(self) -> None:
        (MOUNT / f"closed-{self.name}").touch()


@app.local_entrypoint()
def main() -> None:
    output = Path(__file__).parent.parent / "output"
    seen = output / "runs"
    seen.write_text(seen.read_text() + "x" if seen.exists() else "x")
