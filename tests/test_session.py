"""Commands and files inside the VM."""

from __future__ import annotations

import asyncio
import io
import os
import pwd
import tarfile
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from agents.sandbox import Manifest
from agents.sandbox.entries import File
from agents.sandbox.errors import (
    ExecTimeoutError,
    ExecTransportError,
    InvalidManifestPathError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
)
from agents.sandbox.session import SandboxSession
from agents.sandbox.snapshot import NoopSnapshotSpec
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, _session, _vm

pytestmark = pytest.mark.anyio


@pytest.fixture
async def session(server: StandInCove, client: CoveSandboxClient) -> AsyncIterator[SandboxSession]:
    manifest = Manifest(entries={"hello.txt": File(content=b"hello\n")})
    session = await client.create(manifest=manifest, snapshot=NoopSnapshotSpec())
    async with session:
        yield session


async def test_a_command_runs_in_the_workspace(session: SandboxSession) -> None:
    result = await session.exec("pwd; cat hello.txt; echo oops >&2; exit 3")
    assert result.stdout == b"/workspace\nhello\n"
    assert result.stderr == b"oops\n"
    assert result.exit_code == 3


async def test_no_limit_means_a_day_not_coves_thirty_seconds(
    server: StandInCove, session: SandboxSession
) -> None:
    await session.exec("true")
    assert server.execs()[-1]["timeout_secs"] == 86400


async def test_a_command_past_its_limit_is_stopped(
    server: StandInCove, session: SandboxSession
) -> None:
    with pytest.raises(ExecTimeoutError):
        await session.exec("sleep 30", timeout=0.5)
    assert not server.running


async def test_cancelling_stops_the_command(server: StandInCove, session: SandboxSession) -> None:
    task = asyncio.create_task(session.exec("sleep 30"))
    await server.until_running()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not server.running


async def test_a_command_is_never_run_twice_after_a_server_error(
    server: StandInCove, session: SandboxSession
) -> None:
    before = len(server.execs())
    server.fail_next("POST", "/exec", 503, "unavailable")
    with pytest.raises(ExecTransportError) as caught:
        await session.exec("echo hi")
    assert len(server.execs()) == before + 1
    assert caught.value.retryable is False


async def test_a_command_refused_for_rate_is_tried_again(
    server: StandInCove, session: SandboxSession
) -> None:
    server.fail_next("POST", "/exec", 429, "rate_limited")
    assert (await session.exec("echo hi")).stdout == b"hi\n"


async def test_environment_values_stay_off_the_command_line(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    from agents.sandbox.manifest import Environment

    manifest = Manifest(environment=Environment(value={"TOKEN": "s3cret"}))
    async with await client.create(manifest=manifest, snapshot=NoopSnapshotSpec()) as session:
        assert (await session.exec("echo $TOKEN")).stdout == b"s3cret\n"
    assert all("s3cret" not in " ".join(body["command"]) for body in server.execs())
    assert server.execs()[-1]["env"] == {"TOKEN": "s3cret"}


async def test_long_output_keeps_its_start_and_says_so(
    session: SandboxSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_session, "OUTPUT_LIMIT", 6)
    result = await session.exec("seq 1000; echo short >&2; exit 4")
    note = b"\n[Cut off here: 3887 more characters were printed]\n"
    assert (result.exit_code, result.stdout, result.stderr) == (4, b"1\n2\n3\n" + note, b"short\n")
    assert (await session.exec("printf '\u00e9%.0s' 1 2 3 4 5 6")).stdout.decode() == "\u00e9" * 6


async def test_a_listing_that_was_cut_off_is_an_error(
    session: SandboxSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await session.exec("touch $(seq 100)")
    assert len(await session.ls(".")) > 100
    monkeypatch.setattr(_session, "OUTPUT_LIMIT", 1000)
    with pytest.raises(ExecTransportError, match="too long"):
        await session.ls(".")
    assert (await session.exec("true")).ok()


async def test_another_user_goes_through_cove_not_sudo(
    server: StandInCove, session: SandboxSession
) -> None:
    await session.exec("id", user="dev")
    assert server.execs()[-1]["user"] == "dev"
    assert server.execs()[-1]["command"][-3:] == ["sh", "-lc", "id"]


async def test_bytes_survive_a_round_trip(session: SandboxSession) -> None:
    data = bytes(range(256)) * 500
    await session.write(Path("new/folder/data.bin"), io.BytesIO(data))
    assert (await session.read(Path("new/folder/data.bin"))).read() == data
    assert await session.read_bounded(Path("new/folder/data.bin"), max_bytes=300) == data[:300]


async def test_a_missing_file_says_so(session: SandboxSession) -> None:
    with pytest.raises(WorkspaceReadNotFoundError):
        await session.read(Path("nope.txt"))


async def test_a_large_file_reaches_a_new_folder_and_follows_a_link(
    session: SandboxSession,
) -> None:
    data = bytes(range(256)) * 20_000
    await session.write(Path("new/folder/data.bin"), io.BytesIO(data))
    await session.exec("ln -s new/folder linked; ln -s new/folder/data.bin link")
    for path in ("new/folder/data.bin", "linked/more.bin", "link"):
        await session.write(Path(path), io.BytesIO(data[::-1]))
        assert (await session.read(Path(path))).read() == data[::-1]


async def test_a_folder_cannot_be_read_as_a_file(session: SandboxSession) -> None:
    await session.mkdir("folder")
    with pytest.raises(WorkspaceArchiveReadError):
        await session.read(Path("folder"))


async def test_links_inside_the_workspace_work(session: SandboxSession) -> None:
    await session.exec("mkdir real; echo one > real/file; ln -s real linked; ln -s real/file link")
    assert (await session.read(Path("link"))).read() == b"one\n"
    assert (await session.read(Path("linked/file"))).read() == b"one\n"
    await session.write(Path("link"), io.BytesIO(b"two\n"))
    assert (await session.exec("cat real/file; test -L link")).stdout == b"two\n"


async def test_links_out_of_the_workspace_are_refused(session: SandboxSession) -> None:
    await session.exec("echo private > /tmp/private; ln -s /tmp/private link")
    with pytest.raises(InvalidManifestPathError):
        await session.read(Path("link"))
    with pytest.raises(InvalidManifestPathError):
        await session.write(Path("link"), io.BytesIO(b"x"))


async def test_a_tilde_is_refused_and_not_taken_for_a_folder(session: SandboxSession) -> None:
    for path in ("~", "~/x", "/workspace/~/x", "a/~/x"):
        for call in (
            session.write(Path(path), io.BytesIO(b"x")),
            session.read(Path(path)),
            session.mkdir(Path(path), parents=True),
            session.ls(path),
            session.rm(Path(path)),
        ):
            with pytest.raises(InvalidManifestPathError, match="~ is not expanded here"):
                await call
    assert (await session.exec("ls -A")).stdout == b"hello.txt\n"
    await session.write(Path("~name"), io.BytesIO(b"x"))
    assert (await session.read(Path("~name"))).read() == b"x"


async def test_a_busy_file_transfer_is_waited_for(
    server: StandInCove, session: SandboxSession, waits: list[float]
) -> None:
    server.fail_next("GET", "/files", 503, "unavailable")
    waits.clear()
    assert (await session.read(Path("hello.txt"))).read() == b"hello\n"
    assert len(waits) == 1


async def test_the_reason_for_a_failed_write_is_kept(
    server: StandInCove, session: SandboxSession
) -> None:
    server.fail_next("PUT", "/files", 413, "file_too_large")
    with pytest.raises(WorkspaceArchiveWriteError) as caught:
        await session.write(Path("big"), io.BytesIO(b"x"))
    assert caught.value.context["reason"] == "file_too_large"
    assert caught.value.retryable is False


async def test_a_workspace_can_be_saved_and_loaded(session: SandboxSession) -> None:
    await session.exec("mkdir 'a b'; echo x > 'a b/c'; chmod 755 'a b/c'")
    saved = (await session.persist_workspace()).read()
    await session.exec("rm -rf 'a b'")
    await session.hydrate_workspace(io.BytesIO(saved))
    assert (await session.exec("test -x 'a b/c' && cat 'a b/c'")).stdout == b"x\n"
    assert (await session.exec("ls /tmp | grep cove-")).stdout == b""


@pytest.mark.parametrize("state", ["paused", "hibernated"])
async def test_an_idle_vm_is_woken_by_the_next_call(
    server: StandInCove, session: SandboxSession, state: str
) -> None:
    (vm,) = server.vms.values()
    await session.exec("echo x > n")
    vm.state = state
    assert await session.running()  # the next command will run
    assert (await session.exec("cat n")).stdout == b"x\n"
    vm.state = state
    assert (await session.read(Path("n"))).read() == b"x\n"
    vm.state = state
    assert b"x" in (await session.pty_exec_start("cat n")).output
    vm.state = state
    both = await asyncio.gather(session.exec("cat n"), session.exec("cat n"))
    assert [result.stdout for result in both] == [b"x\n", b"x\n"]


async def test_a_stopped_vm_is_not_started_behind_your_back(
    server: StandInCove, session: SandboxSession
) -> None:
    (vm,) = server.vms.values()
    vm.state = "stopped"
    with pytest.raises(ExecTransportError):
        await session.exec("true")
    assert vm.state == "stopped" and not await session.running()


async def test_a_vm_stopped_while_it_is_being_woken_is_an_error_at_once(
    server: StandInCove, session: SandboxSession, waits: list[float]
) -> None:
    (vm,) = server.vms.values()
    vm.state = "paused"
    server.stop_after_resume = True
    with pytest.raises(ExecTransportError):
        await session.exec("true")
    assert vm.state == "stopped" and len(waits) < 3


async def test_a_command_whose_vm_could_not_be_woken_did_not_run(
    server: StandInCove, session: SandboxSession
) -> None:
    (vm,) = server.vms.values()
    vm.state = "paused"
    server.fail_next("POST", "/resume", 500, "internal")
    with pytest.raises(ExecTransportError, match="did not run") as caught:
        await session.exec("true")
    assert "may have run" not in str(caught.value)


async def test_a_command_whose_answer_was_lost_says_it_may_have_run(
    server: StandInCove, session: SandboxSession
) -> None:
    server.fail_next("POST", "/exec", 503, "unavailable")
    with pytest.raises(ExecTransportError, match="may have run"):
        await session.exec("true")
    server.fail_next("POST", "/exec", 403, "scope_denied")
    with pytest.raises(ExecTransportError) as refused:
        await session.exec("true")
    assert "may have run" not in str(refused.value)


async def test_waiting_for_a_busy_server_is_not_the_commands_time(
    server: StandInCove, session: SandboxSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_session, "_GRACE_S", 0.2)
    monkeypatch.setattr(_vm, "_sleep", lambda _: asyncio.sleep(1.5))
    server.fail_next("POST", "/exec", 429, "rate_limited")
    assert (await session.exec("echo ran", timeout=1)).stdout == b"ran\n"


async def test_a_file_keeps_its_owner_when_another_user_writes_it(
    server: StandInCove, session: SandboxSession
) -> None:
    me = pwd.getpwuid(os.getuid()).pw_name  # anybody else would need root
    await session.exec("echo old > n")
    await session.write(Path("n"), io.BytesIO(b"new"), user=me)
    await session.write(Path("fresh"), io.BytesIO(b"new"), user=me)
    commands = [call["command"] for call in server.execs()]
    chowns = [sent[sent.index("chown") + 2] for sent in commands if "chown" in sent]
    owner = f"{os.getuid()}:{os.getgid()}"
    assert chowns == [owner, me]


async def test_absolute_links_inside_the_workspace_are_saved(session: SandboxSession) -> None:
    await session.exec("mkdir -p a/b; echo x > a/b/c; ln a/b/c hard")
    # Spelled so that the stand-in, which moves /workspace elsewhere, leaves the link alone.
    await session.exec('ln -s "$(printf /%s workspace/a/b/c)" a/link')
    saved = (await session.persist_workspace()).read()
    await session.exec("rm -rf a hard")
    await session.hydrate_workspace(io.BytesIO(saved))
    assert (await session.exec("cat a/link hard")).stdout == b"x\nx\n"


async def test_hard_links_are_saved_as_files(session: SandboxSession) -> None:
    long = "/".join(["n" * 120, "ö" * 60])
    await session.exec(f"mkdir -p {'n' * 120}; echo x > {long}; ln {long} hard")
    await session.exec("ln -s missing dangling; ln dangling second")
    saved = (await session.persist_workspace()).read()
    with tarfile.open(fileobj=io.BytesIO(saved)) as archive:
        members = {member.name: member for member in archive}
    assert members["hard"].isreg() and members[long].isreg()
    assert members["second"].linkname == "missing"
    await session.exec("rm -rf ./*")
    await session.hydrate_workspace(io.BytesIO(saved))
    assert (await session.exec(f"cat {long} hard")).stdout == b"x\nx\n"


async def test_a_link_that_cannot_be_restored_is_found_when_saving(session: SandboxSession) -> None:
    await session.exec("mkdir -p venv/bin; ln -s /usr/bin/python3 venv/bin/python")
    with pytest.raises(WorkspaceArchiveReadError) as caught:
        await session.persist_workspace()
    assert caught.value.context["member"] == "venv/bin/python"
    assert "/usr/bin/python3" in str(caught.value.context["reason"])


async def test_an_archive_that_reaches_outside_is_refused(session: SandboxSession) -> None:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        archive.addfile(tarfile.TarInfo("../escape"))
    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(raw.getvalue()))
