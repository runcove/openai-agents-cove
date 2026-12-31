"""Whole agent runs, with a scripted model."""

from __future__ import annotations

from typing import Any

import pytest
from agents import RunConfig, Runner, ToolCallOutputItem
from agents.exceptions import UserError
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.testing import ScriptedModel, assistant_message, function_call
from conftest import NO_WAKE
from openai.types.responses import ResponseCustomToolCall
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, CoveSandboxClientOptions

pytestmark = pytest.mark.anyio


def config(client: CoveSandboxClient) -> RunConfig:
    return RunConfig(sandbox=SandboxRunConfig(client=client), tracing_disabled=True)


async def test_a_run_gets_a_vm_and_leaves_none(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "echo 6 > n; cat n"}, call_id="1")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="A", instructions="x", model=model)
    result = await Runner.run(agent, "go", run_config=config(client))
    assert result.final_output == "done"
    assert model.last_call is not None and "\n6\n" in str(model.last_call).replace("\\n", "\n")
    assert not server.vms and len(server.deleted) == 1


async def test_a_streamed_run_works_the_same(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "echo 6 > n; cat n"}, call_id="1")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="A", instructions="x", model=model)
    result = Runner.run_streamed(agent, "go", run_config=config(client))
    events = [event async for event in result.stream_events()]
    assert events and result.final_output == "done"
    assert model.last_call is not None and "\n6\n" in str(model.last_call).replace("\\n", "\n")
    assert not server.vms and len(server.deleted) == 1


async def test_a_run_whose_vm_pauses_goes_on(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    def step(number: str, command: str) -> list[Any]:
        return [function_call("exec_command", {"cmd": command}, call_id=number)]

    class Pausing(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            answer = await super().get_response(*args, **kwargs)
            for vm in server.vms.values():
                vm.state = "paused"
            return answer

    model = Pausing([step("1", "echo 6 > n"), step("2", "cat n"), [assistant_message("done")]])
    agent = SandboxAgent(name="A", instructions="x", model=model)
    result = await Runner.run(agent, "go", run_config=config(client))
    assert result.final_output == "done"
    assert "\n6\n" in str(model.last_call).replace("\\n", "\n")


async def test_a_run_ends_with_coves_words_when_the_vm_cannot_be_woken(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    class Hibernating(ScriptedModel):
        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            answer = await super().get_response(*args, **kwargs)
            for vm in server.vms.values():
                vm.state, vm.no_wake = "hibernated", NO_WAKE
            return answer

    call = function_call("exec_command", {"cmd": "true"}, call_id="1")
    model = Hibernating([[call], [assistant_message("done")]])
    agent = SandboxAgent(name="A", instructions="x", model=model)
    options = CoveSandboxClientOptions(ready_timeout_s=3.0)
    sandbox = SandboxRunConfig(client=client, options=options)
    run = RunConfig(sandbox=sandbox, tracing_disabled=True)
    with pytest.raises(UserError) as caught:
        await Runner.run(agent, "go", run_config=run)
    assert NO_WAKE in str(caught.value)


async def test_a_model_is_told_that_a_tilde_does_not_work(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    patch = "*** Begin Patch\n*** Add File: ~/x\n+x\n*** End Patch"
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "true", "workdir": "~"}, call_id="1")],
            [function_call("view_image", {"path": "~/x.png"}, call_id="2")],
            [
                ResponseCustomToolCall(
                    type="custom_tool_call", name="apply_patch", input=patch, call_id="3"
                )
            ],
            [function_call("exec_command", {"cmd": "echo here: $(ls -A)."}, call_id="4")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="A", instructions="x", model=model)
    result = await Runner.run(agent, "go", run_config=config(client))
    assert result.final_output == "done"
    answers = [item.output for item in result.new_items if isinstance(item, ToolCallOutputItem)]
    assert "Invalid workdir" in answers[0]
    assert "TildeError" in answers[1]
    assert "~ is not expanded here" in answers[2]
    assert "here: ." in answers[3]


async def test_a_run_that_fails_leaves_no_vm(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    agent = SandboxAgent(
        name="A", instructions="x", model=ScriptedModel([RuntimeError("model broke")])
    )
    with pytest.raises(RuntimeError, match="model broke"):
        await Runner.run(agent, "go", run_config=config(client))
    assert not server.vms and len(server.deleted) == 1
