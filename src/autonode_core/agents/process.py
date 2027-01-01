"""An agent that runs in a process of its own, such as in a container."""

import json
import os
import signal
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from autonode_core.agents.harness import Visit

# The names that the agent finds its two addresses under.
MODEL_URL, TOOLS_URL = "OPENAI_BASE_URL", "OPENENV_BASE_URL"


@dataclass(frozen=True)
class Process:
    """Starts a command for each attempt. It finds the request as JSON on its standard input, and
    what it prints is the final reply.

    It sees none of this process's own environment, only what is given here, and starts in an empty
    folder. Yet it runs as the same user, so it could read every file that Core can, sealed tests
    included. Only a container without Core's folders prevents that. The command is then like
    docker run --rm -i --network host -e OPENAI_BASE_URL -e OPENAI_API_KEY -e OPENENV_BASE_URL
    image@sha256:...
    """

    version: str
    command: Sequence[str]
    seconds: float = 600
    environment: Mapping[str, str] = field(default_factory=dict)

    def run(self, visit: Visit) -> str:
        given = {
            "PATH": os.environ.get("PATH", ""),
            MODEL_URL: visit.model_url,
            "OPENAI_API_KEY": "none",
            TOOLS_URL: visit.environment_url(),
            **self.environment,
        }
        request = json.dumps({"attempt": visit.attempt, "inputs": visit.inputs})
        # A group of its own, so that nothing it started outlives the attempt.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as empty:
            started = subprocess.Popen(
                list(self.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=given,
                cwd=empty,
                start_new_session=True,
            )
            try:
                said, problem = started.communicate(request, timeout=self.seconds)
            finally:
                try:
                    os.killpg(started.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                started.wait()
        if started.returncode:
            raise RuntimeError(f"it ended with {started.returncode}: {problem.strip()[-300:]}")
        return said.strip()
