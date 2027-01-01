"""The tools of one attempt as an OpenEnv environment, for agents that run elsewhere.

This is the only place that knows OpenEnv. Inside Core an attempt stays a Simulator and a Receipt.
There is no reward in what the agent sees.
"""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from autonode_core.agents.harness import Visit
from autonode_core.environments import ToolStatus

START_SECONDS = 30


@contextmanager
def serving(visit: Visit) -> Iterator[str]:
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(application(visit), host="127.0.0.1", port=0, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        until = time.monotonic() + START_SECONDS
        while not server.started:
            if not thread.is_alive() or time.monotonic() > until:
                raise RuntimeError("the OpenEnv server did not start")
            time.sleep(0.01)
        [listening] = server.servers[0].sockets
        yield f"http://127.0.0.1:{listening.getsockname()[1]}"
    finally:
        server.should_exit = server.force_exit = True
        thread.join(timeout=5)


def application(visit: Visit) -> Any:
    from openenv.core.env_server import (
        CallToolObservation,
        ListToolsAction,
        ListToolsObservation,
        Tool,
        ToolError,
        ToolErrorType,
        create_fastapi_app,
    )
    from openenv.core.env_server.interfaces import Environment
    from openenv.core.env_server.types import Action, Observation, State

    kinds = {
        ToolStatus.INVALID: ToolErrorType.INVALID_ARGS,
        ToolStatus.TIMEOUT: ToolErrorType.TIMEOUT,
    }
    steps = 0

    class Request(Observation):  # type: ignore[misc]
        attempt: str
        inputs: dict[str, Any]

    class Attempt(Environment):  # type: ignore[misc]
        def reset(self, seed: Any = None, episode_id: Any = None, **_: Any) -> Any:
            return Request(attempt=visit.attempt, inputs=visit.inputs)

        def step(self, action: Any, timeout_s: Any = None, **_: Any) -> Any:
            nonlocal steps
            if isinstance(action, ListToolsAction):
                return ListToolsObservation(
                    tools=[
                        Tool(
                            name=one["function"]["name"],
                            description=one["function"]["description"],
                            input_schema=one["function"]["parameters"],
                        )
                        for one in visit.tools
                    ]
                )
            steps += 1
            found = visit.call(action.tool_name, action.arguments)
            error = None
            if found.status is not ToolStatus.OK:
                kind = kinds.get(found.status, ToolErrorType.EXECUTION_ERROR)
                said = "" if found.result is None else f": {found.result}"
                error = ToolError(error_type=kind, message=f"{found.status.value}{said}")
            return CallToolObservation(
                tool_name=action.tool_name,
                result=found.result,
                error=error,
            )

        @property
        def state(self) -> Any:
            return State(episode_id=visit.attempt, step_count=steps)

    return create_fastapi_app(Attempt, Action, Observation)
