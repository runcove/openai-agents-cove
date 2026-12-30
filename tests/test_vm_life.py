"""Who makes a VM, who deletes it, and what happens when that goes wrong."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from agents.sandbox import Manifest
from agents.sandbox.entries import File
from agents.sandbox.errors import WorkspaceArchiveReadError, WorkspaceStartError
from agents.sandbox.snapshot import LocalSnapshotSpec, NoopSnapshotSpec
from cove_sdk import ConflictError, CoveConfigError, CoveError, RateLimitError, ServerError
from stand_in import StandInCove

from runcove_openai_agents import (
    CoveSandboxClient,
    CoveSandboxClientOptions,
    CoveSandboxSessionState,
    _vm,
)

pytestmark = pytest.mark.anyio
Options = CoveSandboxClientOptions


async def test_the_vm_is_made_as_asked_and_always_expires(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    await client.create(options=Options(image="fedora", cpus=2, memory_mb=4096, name_prefix="qa"))
    (vm,) = server.vms.values()
    assert vm.name.startswith("qa-")
    assert vm.request == {
        "name": vm.name,
        "image": "fedora",
        "cpus": 2,
        "memory_mb": 4096,
        "ttl_policy": {"max_lifetime_secs": 14400},
    }


async def test_options_can_be_left_out(server: StandInCove, client: CoveSandboxClient) -> None:
    await client.create()
    (vm,) = server.vms.values()
    assert set(vm.request) == {"name", "ttl_policy"}


@pytest.mark.parametrize("prefix", ["", "Upper", "-a", "a-", "x" * 20, "a_b"])
def test_a_bad_name_prefix_is_refused_early(prefix: str) -> None:
    with pytest.raises(ValueError, match="name_prefix"):
        Options(name_prefix=prefix)


async def test_a_vm_that_fails_to_start_is_deleted(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    server.new_vm_state = "failed"
    with pytest.raises(CoveError, match="failed to start"):
        await client.create()
    assert not server.vms and len(server.deleted) == 1


@pytest.mark.parametrize("step", ["create", "resume"])
async def test_wrong_dependencies_leave_no_vm(
    server: StandInCove, client: CoveSandboxClient, step: str
) -> None:
    wrong: Any = {"not": "a Dependencies"}
    other = CoveSandboxClient(server.client(), dependencies=wrong)
    if step == "create":
        with pytest.raises(AttributeError):
            await other.create()
    else:
        state = (await client.create()).state
        server.vms.clear()  # it expired, so resuming makes a new one
        with pytest.raises(AttributeError):
            await other.resume(state)
    assert not server.vms and len(server.deleted) == 1


async def test_a_vm_that_never_gets_ready_is_deleted(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    server.new_vm_state = "creating"
    with pytest.raises(CoveError, match="not ready after"):
        await client.create(options=Options(ready_timeout_s=1.05))
    assert not server.vms and len(server.deleted) == 1


async def test_a_vm_that_appears_after_the_first_delete_is_deleted_too(
    server: StandInCove, client: CoveSandboxClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may still be working on a create whose caller has gone."""

    async def meanwhile(_: float) -> None:
        server.add_vm(server.calls[-1].path.rpartition("/")[2], {})

    monkeypatch.setattr(_vm, "_sleep", meanwhile)
    server.fail_next("POST", "/api/vms", 502, "bad_gateway")
    with pytest.raises(ServerError):
        await client.create()
    assert not server.vms and len(server.deleted) == 1


async def test_a_create_with_a_lost_answer_leaves_no_vm(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    server.fail_next("POST", "/api/vms", 502, "bad_gateway")
    with pytest.raises(ServerError):
        await client.create()
    assert [call.method for call in server.calls] == ["POST", "DELETE", "DELETE"]


async def test_a_cancelled_create_leaves_no_vm(
    server: StandInCove, client: CoveSandboxClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from runcove_openai_agents import _vm

    waiting = asyncio.Event()

    async def forever(_: float) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_vm, "_sleep", forever)
    task = asyncio.create_task(client.create())
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not server.vms and len(server.deleted) == 1


async def test_a_taken_name_is_replaced(server: StandInCove, client: CoveSandboxClient) -> None:
    server.fail_next("POST", "/api/vms", 409, "vm_name_taken")
    await client.create()
    tried = [call.body["name"] for call in server.calls if call.method == "POST"]
    assert len(set(tried)) == 2 and list(server.vms) == [tried[1]]


async def test_a_busy_server_is_waited_for(
    server: StandInCove, client: CoveSandboxClient, waits: list[float]
) -> None:
    server.fail_next("POST", "/api/vms", 429, "rate_limited", retry_after="3")
    await client.create()
    assert waits[0] == 3.0 and len(server.vms) == 1


async def test_a_server_that_asks_for_a_long_wait_is_not_waited_for(
    server: StandInCove, client: CoveSandboxClient, waits: list[float]
) -> None:
    server.fail_next("POST", "/api/vms", 429, "rate_limited", retry_after="3600")
    with pytest.raises(RateLimitError):
        await client.create()
    assert waits == []


async def test_leaving_the_session_deletes_the_vm_once(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create(snapshot=NoopSnapshotSpec())
    async with session:
        assert await session.running()
    await client.delete(session)
    assert not server.vms and len(server.deleted) == 1
    assert not await session.running()


async def test_a_failed_delete_is_a_warning_with_the_vms_name(
    server: StandInCove, client: CoveSandboxClient, caplog: pytest.LogCaptureFixture
) -> None:
    session = await client.create()
    (name,) = server.vms
    server.fail_next("DELETE", name, 500, "internal")
    with caplog.at_level(logging.WARNING):
        await client.delete(session)
    assert name in caplog.text and "expiry" in caplog.text


async def test_a_paused_session_comes_back_with_its_files(
    server: StandInCove,
    client: CoveSandboxClient,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await client.create(
        options=Options(pause_on_exit=True), snapshot=LocalSnapshotSpec(base_path=tmp_path)
    )
    async with session:
        await session.exec("echo kept > note; echo outside > /tmp/outside")
    (vm,) = server.vms.values()
    assert vm.state == "stopped"
    assert not caplog.records  # a stop the server accepted is not reported as a failure

    saved = client.serialize_session_state(session.state)
    state = client.deserialize_session_state(saved)
    assert isinstance(state, CoveSandboxSessionState) and state.vm_name == vm.name
    again = await client.resume(state)
    async with again:
        assert (await again.exec("cat note /tmp/outside")).stdout == b"kept\noutside\n"
    assert not server.deleted


async def test_only_an_accepted_stop_may_have_an_unknown_answer(
    server: StandInCove, client: CoveSandboxClient, caplog: pytest.LogCaptureFixture
) -> None:
    session = await client.create(options=Options(pause_on_exit=True))
    server.fail_next("POST", "/stop", 200, "a_success_nobody_knows")
    async with session:
        pass
    assert "could not stop" in caplog.text


@pytest.mark.parametrize("state", ["paused", "hibernated", "stopped", "running"])
async def test_a_vm_at_rest_is_woken(
    server: StandInCove, client: CoveSandboxClient, state: str
) -> None:
    session = await client.create()
    (vm,) = server.vms.values()
    vm.state = state
    await client.resume(session.state)
    assert vm.state == "running" and list(server.vms) == [vm.name]


async def test_a_session_whose_vm_is_gone_is_restored_in_a_new_one(
    server: StandInCove, client: CoveSandboxClient, tmp_path: Path
) -> None:
    session = await client.create(
        options=Options(cpus=3), snapshot=LocalSnapshotSpec(base_path=tmp_path)
    )
    async with session:
        await session.exec("mkdir -p a/b; echo kept > a/b/note; ln -s b/note a/link")
    assert not server.vms
    again = await client.resume(session.state)
    async with again:
        assert (await again.exec("cat a/link")).stdout == b"kept\n"
        (vm,) = server.vms.values()
        assert vm.request["cpus"] == 3 and vm.name not in server.deleted


async def test_a_kept_vms_newer_files_win_over_the_saved_copy(
    server: StandInCove, client: CoveSandboxClient, tmp_path: Path
) -> None:
    session = await client.create(
        options=Options(pause_on_exit=True), snapshot=LocalSnapshotSpec(base_path=tmp_path)
    )
    async with session:
        await session.exec("echo one > note")
    saved = client.serialize_session_state(session.state)
    second = await client.resume(client.deserialize_session_state(saved))
    await second.start()
    await second.exec("echo two > note; echo new > other")
    # The program is killed here: nothing is saved, and only the first saved state is left.
    third = await client.resume(client.deserialize_session_state(saved))
    async with third:
        assert (await third.exec("cat note other")).stdout == b"two\nnew\n"


async def test_starting_a_session_again_keeps_its_files(
    server: StandInCove, client: CoveSandboxClient, tmp_path: Path
) -> None:
    """The runner starts a session again when it finds that it is not running."""
    manifest = Manifest(entries={"note": File(content=b"first")})
    session = await client.create(manifest=manifest, snapshot=LocalSnapshotSpec(base_path=tmp_path))
    async with session:
        await session.exec("echo changed > note")
        await session.start()
        assert (await session.exec("cat note")).stdout == b"changed\n"


async def test_a_failed_save_keeps_the_vm_and_its_files(
    server: StandInCove,
    client: CoveSandboxClient,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await client.create(snapshot=LocalSnapshotSpec(base_path=tmp_path))
    with pytest.raises(WorkspaceArchiveReadError):
        async with session:
            await session.exec("echo kept > note")
            server.fail_next("GET", "/files", 413, "file_too_large")
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted
    assert vm.name in caplog.text and "not saved" in caplog.text
    again = await client.resume(session.state)
    async with again:
        assert (await again.exec("cat note")).stdout == b"kept\n"
    assert server.deleted == [vm.name]


@pytest.mark.parametrize("pause_on_exit", [False, True])
async def test_a_new_session_that_cannot_start_leaves_no_vm(
    server: StandInCove, client: CoveSandboxClient, pause_on_exit: bool
) -> None:
    session = await client.create(options=Options(pause_on_exit=pause_on_exit))
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(WorkspaceStartError):
        async with session:
            pass
    assert not server.vms and len(server.deleted) == 1


async def test_a_run_says_why_its_workspace_was_not_saved(
    server: StandInCove, client: CoveSandboxClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The runner keeps the error of a failed save to itself."""
    session = await client.create(snapshot=LocalSnapshotSpec(base_path=tmp_path))
    with pytest.raises(WorkspaceArchiveReadError):
        async with session:
            await session.exec("ln -s /usr/bin/python3 python")
    assert "python" in caplog.text and "/usr/bin/python3" in caplog.text


async def test_a_kept_session_that_cannot_start_keeps_its_vm(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create(options=Options(pause_on_exit=True))
    async with session:
        await session.exec("echo kept > note")
    again = await client.resume(session.state)
    server.fail_next("POST", "/exec", 500, "internal")
    server.fail_next("POST", "/exec", 500, "internal")
    with pytest.raises(WorkspaceStartError):
        async with again:
            pass
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted


async def test_a_kept_session_that_is_never_started_keeps_its_vm(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create(options=Options(pause_on_exit=True))
    async with session:
        pass
    await client.delete(await client.resume(session.state))
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted


async def test_a_server_that_never_answers_does_not_block_the_end(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    for options in (Options(), Options(pause_on_exit=True)):
        session = await client.create(options=options)
        await client.delete(session)
    ends = [c for c in server.calls if c.method == "DELETE" or c.path.endswith("/stop")]
    assert [call.read_timeout is not None for call in ends] == [True, True]


async def test_another_error_on_resume_does_not_make_a_second_vm(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create()
    (name,) = server.vms
    server.fail_next("GET", name, 403, "scope_denied")
    with pytest.raises(CoveError):
        await client.resume(session.state)
    assert list(server.vms) == [name]


@pytest.mark.parametrize(("state", "call"), [("stopped", "/start"), ("hibernated", "/wake")])
async def test_a_start_refused_for_want_of_room_says_so_at_once(
    server: StandInCove, client: CoveSandboxClient, waits: list[float], state: str, call: str
) -> None:
    session = await client.create(options=Options(ready_timeout_s=1.05))
    (vm,) = server.vms.values()
    vm.state = state
    waits.clear()
    reason = {"code": "user_vcpu_quota_exceeded", "used": 8, "requested": 4, "limit": 8}
    server.deny_next("POST", call, reason)
    with pytest.raises(ConflictError, match="user_vcpu_quota_exceeded"):
        await client.resume(session.state)
    assert waits == [] and vm.state == state


async def test_a_start_that_someone_else_was_quicker_with_is_fine(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create()
    (vm,) = server.vms.values()
    vm.state = "stopped"
    server.start_first = True
    await client.resume(session.state)
    assert vm.state == "running"


@pytest.mark.parametrize("state", ["stopped", "paused"])
async def test_a_cancelled_resume_stops_the_vm_it_started(
    server: StandInCove, client: CoveSandboxClient, state: str
) -> None:
    session = await client.create()
    (vm,) = server.vms.values()
    vm.state = state
    server.fail_next("POST", "/stop", 409, "invalid_state_transition")  # it is just starting
    server.go_silent_after = "/start" if state == "stopped" else "/resume"
    task = asyncio.create_task(client.resume(session.state))
    while vm.state != "running":  # noqa: ASYNC110
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Cove itself pauses an idle VM again; one that was stopped would go on until it is idle.
    assert vm.state == ("stopped" if state == "stopped" else "running") and not server.deleted


async def test_the_workspace_can_be_somewhere_else(
    server: StandInCove, client: CoveSandboxClient
) -> None:
    session = await client.create(manifest=Manifest(root="/workspace/deep/er"))
    async with session:
        assert (await session.exec("pwd")).stdout == b"/workspace/deep/er\n"


def test_settings_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("COVE_API_URL", "COVE_API_KEY", "COVE_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(CoveConfigError, match="COVE_API_URL"):
        CoveSandboxClient()
    monkeypatch.setenv("COVE_API_URL", "https://cove.invalid")
    with pytest.raises(CoveConfigError, match="COVE_API_KEY"):
        CoveSandboxClient()
    key_file = tmp_path / "key"
    monkeypatch.setenv("COVE_API_KEY_FILE", str(key_file))
    with pytest.raises(CoveConfigError, match="COVE_API_KEY_FILE"):
        CoveSandboxClient()
    for bad in ("made up", "made\nup", "made\x00up", "made-üp"):
        key_file.write_text(bad)
        with pytest.raises(CoveConfigError, match="cannot be in a key") as caught:
            CoveSandboxClient()
        assert "made" not in str(caught.value) + repr(caught.value.__cause__)
    key_file.write_text("from-a-file\n")
    CoveSandboxClient()
