"""Commands that keep running after the call that started them."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from agents.sandbox.errors import ExecTransportError, PtySessionNotFoundError
from agents.sandbox.session import SandboxSession
from agents.sandbox.snapshot import NoopSnapshotSpec
from cove_sdk import ExecExit, ExecStdout
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient
from runcove_openai_agents._background import UNREAD_LIMIT, BackgroundCommand

pytestmark = pytest.mark.anyio


@pytest.fixture
async def session(server: StandInCove, client: CoveSandboxClient) -> AsyncIterator[SandboxSession]:
    async with await client.create(snapshot=NoopSnapshotSpec()) as session:
        yield session


async def test_a_quick_command_is_finished_at_once(session: SandboxSession) -> None:
    update = await session.pty_exec_start("echo hi; exit 4", yield_time_s=30)
    assert (update.output, update.exit_code, update.process_id) == (b"hi\n", 4, None)


async def test_a_slow_command_can_be_read_later(
    server: StandInCove, session: SandboxSession
) -> None:
    command = "echo one; for i in $(seq 600); do [ -e go ] && break; sleep 0.1; done; echo two"
    first = await session.pty_exec_start(command, yield_time_s=0.3)
    assert first.exit_code is None and first.process_id is not None
    output = first.output
    while not output:  # a busy machine starts it late
        output = (await session.pty_write_stdin(session_id=first.process_id, chars="")).output
    assert output == b"one\n"
    (vm,) = server.vms.values()
    (vm.root / "workspace" / "go").touch()
    rest = await session.pty_write_stdin(session_id=first.process_id, chars="", yield_time_s=30)
    assert (rest.output, rest.exit_code, rest.process_id) == (b"two\n", 0, None)
    with pytest.raises(PtySessionNotFoundError):
        await session.pty_write_stdin(session_id=first.process_id, chars="")


async def test_typing_is_refused_and_the_command_goes_on(
    server: StandInCove, session: SandboxSession
) -> None:
    first = await session.pty_exec_start("sleep 30", yield_time_s=0.3)
    await server.until_running()
    assert first.process_id is not None
    update = await session.pty_write_stdin(session_id=first.process_id, chars="y\n")
    assert b"cannot type" in update.output and update.process_id == first.process_id
    assert len(server.running) == 1


async def test_a_terminal_is_refused_and_nothing_runs(
    server: StandInCove, session: SandboxSession
) -> None:
    before = len(server.execs())
    update = await session.pty_exec_start("vi", tty=True)
    assert b"no terminal" in update.output and update.exit_code == 1
    assert len(server.execs()) == before


async def test_leaving_the_session_stops_what_still_runs(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    async with await client.create(snapshot=NoopSnapshotSpec()) as session:
        await session.pty_exec_start("sleep 30", yield_time_s=0.3)
        await server.until_running()
        assert len(server.running) == 1
    assert not server.running


async def test_cancelling_the_first_read_stops_the_command(
    server: StandInCove, session: SandboxSession
) -> None:
    task = asyncio.create_task(session.pty_exec_start("sleep 30", yield_time_s=20))
    await server.until_running()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not server.running


async def test_a_command_that_cannot_start_is_an_error(
    server: StandInCove, session: SandboxSession
) -> None:
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(ExecTransportError):
        await session.pty_exec_start("echo hi")


async def test_unread_output_has_a_limit() -> None:
    async def events() -> AsyncIterator[ExecStdout | ExecExit]:
        for _ in range(3 * UNREAD_LIMIT // 65536):
            yield ExecStdout("x" * 65536)
        yield ExecStdout("the end")
        yield ExecExit(0)

    running = BackgroundCommand(events())  # type: ignore[arg-type]
    await running.done.wait()
    kept = b"".join(running.chunks)
    assert len(kept) <= UNREAD_LIMIT + 65536 * 64
    assert kept.startswith(b"[older output dropped]") and kept.endswith(b"the end")
