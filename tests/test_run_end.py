"""How a run ends when something went wrong.

The runner does not use ``async with``. It calls ``start()``, and at the end the pre-stop hooks,
``stop()``, ``shutdown()`` and the client's ``delete()``, also when the start failed.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from agents import RunConfig, Runner
from agents.sandbox import SandboxAgent, SandboxRunConfig
from agents.sandbox.errors import SandboxError, WorkspaceArchiveWriteError, WorkspaceStartError
from agents.sandbox.session import SandboxSession, SandboxSessionState
from agents.sandbox.snapshot import LocalSnapshotSpec, NoopSnapshotSpec, SnapshotSpec
from agents.testing import ScriptedModel, assistant_message, function_call
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, CoveSandboxClientOptions

pytestmark = pytest.mark.anyio
KEEP = CoveSandboxClientOptions(pause_on_exit=True)


class Client(CoveSandboxClient):
    """Remembers its sessions, and can prepare each one before the runner gets it."""

    def __init__(self, server: StandInCove) -> None:
        super().__init__(server.client())
        self.sessions: list[SandboxSession] = []
        self.prepare: Callable[[SandboxSession], None] = lambda _: None

    def _session(self, *args: Any, **kwargs: Any) -> SandboxSession:
        session = super()._session(*args, **kwargs)
        self.sessions.append(session)
        self.prepare(session)
        return session

    @property
    def state(self) -> SandboxSessionState:
        return self.sessions[-1].state


@pytest.fixture
def client(server: StandInCove) -> Client:
    return Client(server)


async def run(
    client: Client,
    *commands: str,
    snapshot: SnapshotSpec | None = None,
    options: CoveSandboxClientOptions | None = None,
    state: SandboxSessionState | None = None,
) -> str:
    """Run an agent that gives ``commands``, and return all that its model has seen."""
    calls = [[function_call("exec_command", {"cmd": c}, call_id=c)] for c in commands]
    model = ScriptedModel([*calls, [assistant_message("done")]])
    sandbox = SandboxRunConfig(
        client=client, options=options, session_state=state, snapshot=snapshot
    )
    config = RunConfig(sandbox=sandbox, tracing_disabled=True)
    await Runner.run(SandboxAgent(name="A", instructions="x", model=model), "go", run_config=config)
    return str(model.last_call).replace("\\n", "\n")


@pytest.fixture
def saves(tmp_path: Path) -> LocalSnapshotSpec:
    return LocalSnapshotSpec(base_path=tmp_path)


@pytest.mark.parametrize("save_fails_too", [False, True])
async def test_a_failed_restore_leaves_the_saved_copy_alone(
    server: StandInCove,
    client: Client,
    saves: LocalSnapshotSpec,
    caplog: pytest.LogCaptureFixture,
    save_fails_too: bool,
) -> None:
    await run(client, "echo kept > note", snapshot=saves)
    (saved,) = saves.base_path.glob("*.tar")
    before = saved.read_bytes()
    assert not server.vms
    server.fail_next("PUT", "/files", 500, "internal")
    if save_fails_too:
        server.fail_next("GET", "/files", 500, "internal")
    with pytest.raises((WorkspaceArchiveWriteError, WorkspaceStartError)):
        await run(client, "true", state=client.state)
    assert saved.read_bytes() == before
    assert not server.vms and len(server.deleted) == 2
    assert "not saved" not in caplog.text
    server._faults.clear()
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


@pytest.mark.parametrize("options", [None, KEEP])
async def test_a_run_that_cannot_start_leaves_no_vm(
    server: StandInCove,
    client: Client,
    saves: LocalSnapshotSpec,
    options: CoveSandboxClientOptions | None,
) -> None:
    server.fail_next("POST", "/exec", 500, "internal")
    server.fail_next("GET", "/files", 500, "internal")
    with pytest.raises(WorkspaceStartError):
        await run(client, "true", snapshot=saves, options=options)
    assert not server.vms and len(server.deleted) == 1
    assert not list(saves.base_path.glob("*.tar"))


async def test_a_kept_vm_survives_a_run_that_cannot_start(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    await run(client, "echo kept > note", snapshot=saves, options=KEEP)
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(WorkspaceStartError):
        await run(client, "true", state=client.state)
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_run_gets_the_newer_files_of_a_kept_vm(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    await run(client, "echo one > note", snapshot=saves, options=KEEP)
    saved = client.serialize_session_state(client.state)
    session = await client.resume(client.deserialize_session_state(saved))
    await session.start()
    await session.exec("echo two > note")
    # The program is killed here, and only the first saved state is left.
    seen = await run(client, "cat note", state=client.deserialize_session_state(saved))
    assert "\ntwo\n" in seen


async def failing_hook() -> None:
    raise RuntimeError("the hook broke")


async def end_by_runner(client: Client, snapshot: SnapshotSpec) -> None:
    await run(client, "echo kept > note", snapshot=snapshot)


async def end_by_block(client: Client, snapshot: SnapshotSpec) -> None:
    with pytest.raises(RuntimeError, match="hook broke"):
        async with await client.create(snapshot=snapshot) as session:
            await session.exec("echo kept > note")


@pytest.mark.parametrize("end", [end_by_runner, end_by_block])
async def test_a_failing_hook_keeps_the_vm_and_its_files(
    server: StandInCove,
    client: Client,
    saves: LocalSnapshotSpec,
    caplog: pytest.LogCaptureFixture,
    end: Callable[[Client, SnapshotSpec], Awaitable[None]],
) -> None:
    client.prepare = lambda session: session.register_pre_stop_hook(failing_hook)
    await end(client, saves)
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted
    assert vm.name in caplog.text and "the hook broke" in caplog.text
    client.prepare = lambda _: None
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_failing_hook_keeps_nothing_when_nothing_was_to_be_saved(
    server: StandInCove, client: Client
) -> None:
    client.prepare = lambda session: session.register_pre_stop_hook(failing_hook)
    await end_by_runner(client, NoopSnapshotSpec())
    assert not server.vms and len(server.deleted) == 1


async def test_a_run_that_cannot_be_saved_keeps_its_vm(
    server: StandInCove,
    client: Client,
    saves: LocalSnapshotSpec,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await run(client, "ln -s /usr/bin/python3 python; echo kept > note", snapshot=saves)
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted
    assert vm.name in caplog.text and "/usr/bin/python3" in caplog.text
    seen = await run(client, "rm python; cat note", state=client.state)
    assert "\nkept\n" in seen and not server.vms


async def test_a_workspace_the_agent_deleted_is_made_again(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    seen = await run(client, "rm -rf /workspace", "echo back > n; cat n", snapshot=saves)
    assert "\nback\n" in seen and not server.vms


async def test_a_kept_vm_without_a_workspace_is_restored(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    """The SDK looks for the folder first, and that must not make it."""
    await run(client, "echo kept > note", snapshot=saves, options=KEEP)
    (vm,) = server.vms.values()
    shutil.rmtree(vm.root / "workspace")
    client.state.workspace_root_ready = False
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_half_restored_workspace_is_restored_again(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    await run(client, "echo kept > note", snapshot=saves, options=KEEP)
    (vm,) = server.vms.values()
    shutil.rmtree(vm.root / "workspace")
    client.state.workspace_root_ready = False
    server.fail_next("PUT", "/files", 500, "internal")
    with pytest.raises((WorkspaceArchiveWriteError, WorkspaceStartError)):
        await run(client, "true", state=client.state)
    assert (vm.root / "workspace").is_dir()  # there, but empty
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_kept_vm_that_does_not_answer_is_not_taken_for_an_empty_one(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    await run(client, "echo one > note", snapshot=saves, options=KEEP)
    session = await client.resume(client.state)
    await session.start()
    await session.exec("echo two > note")
    client.state.workspace_root_ready = False
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(WorkspaceStartError):
        await run(client, "true", state=client.state)
    assert "\ntwo\n" in await run(client, "cat note", state=client.state)


async def test_a_server_that_goes_silent_during_the_save_does_not_hold_the_run(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec, caplog: pytest.LogCaptureFixture
) -> None:
    server.go_silent("GET", "/files")
    async with asyncio.timeout(20):
        await run(client, "echo kept > note", snapshot=saves)
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and vm.name in caplog.text and "not saved" in caplog.text
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_server_that_goes_silent_during_the_restore_does_not_hold_the_run(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    await run(client, "echo kept > note", snapshot=saves)
    server.go_silent("PUT", "/files")
    async with asyncio.timeout(20):
        with pytest.raises((WorkspaceArchiveWriteError, WorkspaceStartError)):
            await run(client, "true", state=client.state)
    assert not server.vms
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_cancelled_run_saves_its_workspace_and_deletes_its_vm(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec
) -> None:
    task = asyncio.create_task(run(client, "echo kept > note; sleep 60", snapshot=saves))
    await server.until_file("note", "kept\n")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not server.vms and len(server.deleted) == 1 and not server.running
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


async def test_a_run_cancelled_during_the_save_keeps_its_vm(
    server: StandInCove, client: Client, saves: LocalSnapshotSpec, caplog: pytest.LogCaptureFixture
) -> None:
    server.hold_downloads = True
    task = asyncio.create_task(run(client, "echo kept > note", snapshot=saves))
    async with asyncio.timeout(20):
        while not any(c.method == "GET" and c.path.endswith("/files") for c in server.calls):  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    server.hold_downloads = False
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted and vm.name in caplog.text
    assert "\nkept\n" in await run(client, "cat note", state=client.state)


@pytest.mark.parametrize("end", ["runner", "block", "close"])
@pytest.mark.parametrize("pause", [False, True], ids=["delete", "pause"])
@pytest.mark.parametrize("save_fails", [False, True], ids=["save-ok", "save-fails"])
@pytest.mark.parametrize("starts", [False, True], ids=["start-fails", "starts"])
@pytest.mark.parametrize("kept", [False, True], ids=["new-vm", "kept-vm"])
async def test_the_newest_files_are_never_lost(
    server: StandInCove,
    client: Client,
    saves: LocalSnapshotSpec,
    kept: bool,
    starts: bool,
    save_fails: bool,
    pause: bool,
    end: str,
) -> None:
    """Every way a resumed session can end. ``close`` with ``start-fails`` never starts it."""
    options = CoveSandboxClientOptions(pause_on_exit=kept)
    await run(client, "echo one > note", snapshot=saves, options=options)
    state: Any = client.state
    if kept:  # with newer files than the saved copy, as after a program that was killed
        session = await client.resume(state)
        await session.start()
        await session.exec("echo two > note")
    (saved,) = saves.base_path.glob("*.tar")
    before = saved.read_bytes()
    state.pause_on_exit = pause
    if not starts and end != "close":
        server.fail_next(*(("POST", "/exec") if kept else ("PUT", "/files")), 500, "internal")
    if save_fails:
        server.fail_next("GET", "/files", 500, "internal")

    command = "echo three > note"
    with contextlib.suppress(SandboxError):
        if end == "runner":
            await run(client, command, state=state)
        elif end == "block":
            async with await client.resume(state) as session:
                await session.exec(command)
        else:
            session = await client.resume(state)
            if starts:
                await session.start()
                await session.exec(command)
            await session.aclose()

    stays = (pause or save_fails) if starts else kept
    assert [vm.state for vm in server.vms.values()] == (["stopped"] if stays else [])
    assert (saved.read_bytes() == before) == (save_fails or not starts)
    server._faults.clear()
    newest = "three" if starts else "two" if kept else "one"
    # From the last session: the runner works on a copy of the state it was given.
    assert f"\n{newest}\n" in await run(client, "cat note", state=client.state)
