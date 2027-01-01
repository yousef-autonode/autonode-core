"""Agents built with two frameworks that other people wrote, as a customer would have them. Core
only ever sees their requests."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from autonode_core.agents import Visit
from autonode_core.environments import ToolStatus

Call = Callable[[str, dict[str, Any]], Any]


def through_agents_sdk(
    request: str,
    url: str,
    tools: list[dict[str, Any]],
    call: Call,
    headers: Callable[[], dict[str, str]] = dict,
    hands_over: bool = False,
) -> str:
    """OpenAI's Agents SDK. With hands_over, a first agent passes the work on to a second one."""
    import asyncio

    import agents
    import httpx
    from openai import AsyncOpenAI

    agents.set_tracing_disabled(True)

    async def named(request: Any) -> None:
        request.headers.update(headers())

    def tool(one: dict[str, Any]) -> agents.FunctionTool:
        async def use(_: Any, arguments: str) -> str:
            given = json.loads(arguments)
            return str(await asyncio.to_thread(call, one["name"], given))

        about = one["name"], f"[{one['name']}] {one['description']}", one["parameters"], use
        return agents.FunctionTool(*about, strict_json_schema=False)

    async def work() -> str:
        inside = httpx.AsyncClient(event_hooks={"request": [named]}, timeout=120)
        client = AsyncOpenAI(base_url=url, api_key="none", http_client=inside, max_retries=0)
        model = agents.OpenAIChatCompletionsModel("m", client)
        doer = agents.Agent(
            name="doer",
            instructions="You are ACME's helper. Use your tools.",
            tools=[tool(one["function"]) for one in tools],
            model=model,
        )
        first = doer
        if hands_over:
            first = agents.Agent(
                name="desk", instructions="Pass it on.", handoffs=[doer], model=model
            )
        async with inside:
            done = await agents.Runner.run(first, request, max_turns=25)
        return str(done.final_output)

    return asyncio.run(work())


def through_smolagents(request: str, url: str, tools: list[dict[str, Any]], call: Call) -> str:
    """Hugging Face's smolagents. It ends with a tool call and sends its text in parts."""
    import smolagents

    def tool(one: dict[str, Any]) -> Any:
        fields = one["parameters"]["properties"]

        about = {n: {"type": f["type"], "description": f["description"]} for n, f in fields.items()}

        class Theirs(smolagents.Tool):  # type: ignore[misc]
            name, description, inputs = one["name"], one["description"], about
            output_type = "string"
            skip_forward_signature_validation = True

            def forward(self, **given: Any) -> str:
                return str(call(one["name"], given))

        return Theirs()

    model = smolagents.OpenAIServerModel("m", api_base=url, api_key="none")
    agent = smolagents.ToolCallingAgent(
        tools=[tool(one["function"]) for one in tools], model=model, verbosity_level=0, max_steps=12
    )
    return str(agent.run(request))


def shown(visit: Visit) -> Call:
    """Tools answer in words, and never raise."""

    def call(name: str, arguments: dict[str, Any]) -> str:
        found = visit.call(name, arguments)
        if found.status is ToolStatus.OK:
            return json.dumps(found.result)
        return f"{found.status.value}: {found.result}"

    return call


def request_of(inputs: dict[str, Any]) -> str:
    return "New request\n" + "\n".join(f"- {name}: {value}" for name, value in inputs.items())


@dataclass(frozen=True)
class AgentsSDK:
    version: str = "acme-helper-1"
    seconds: float = 120
    hands_over: bool = False

    def run(self, visit: Visit) -> str:
        about = request_of(visit.inputs), visit.model_url, visit.tools, shown(visit)
        return through_agents_sdk(*about, hands_over=self.hands_over)


@dataclass(frozen=True)
class Smol:
    version: str = "acme-smol-1"
    seconds: float = 120

    def run(self, visit: Visit) -> str:
        about = request_of(visit.inputs), visit.model_url, visit.tools, shown(visit)
        return through_smolagents(*about)

    def reply(self, action: Any) -> tuple[str, tuple[tuple[str, str], ...]]:
        if action.kind == "finish":
            return "", (("final_answer", json.dumps({"answer": action.message})),)
        return action.text, ((action.tool, json.dumps(action.arguments)),)
