"""Check the adapter against a real Cove server, with VMs of its own. Not run by pytest.

    python tests/live_check.py --name-prefix agents

It reads the same settings as the adapter, uses one VM at a time, and deletes each at the end.
``--commands-only`` leaves out what needs the key's ``files:read`` and ``files:write``.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import sys
import tempfile
import time
from pathlib import Path

from agents.sandbox import Manifest
from agents.sandbox.entries import File
from agents.sandbox.errors import ExecTimeoutError, InvalidManifestPathError
from agents.sandbox.manifest import Environment
from agents.sandbox.session import SandboxSession
from agents.sandbox.snapshot import LocalSnapshotSpec, NoopSnapshotSpec

from runcove_openai_agents import (
    CoveSandboxClient,
    CoveSandboxClientOptions,
    CoveSandboxSessionState,
)
from runcove_openai_agents._vm import delete_vm

failed: list[str] = []


def check(what: str, ok: bool, seen: object = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}{'' if ok else f': {seen!r}'}", flush=True)
    if not ok:
        failed.append(what)


async def gone(session: SandboxSession, pid_file: str) -> float | None:
    """Seconds until the process named in ``pid_file`` is gone, or None if it is still there."""
    start = time.monotonic()
    while time.monotonic() - start < 15:
        alive = await session.exec(f'kill -0 "$(cat {pid_file})"')
        if not alive.ok():
            return time.monotonic() - start
        await asyncio.sleep(0.5)
    return None


async def commands(session: SandboxSession) -> None:
    result = await session.exec("echo kept > note; pwd; echo $GREETING; echo oops >&2; exit 3")
    check("a command runs in the workspace", result.stdout == b"/workspace\nhi there\n", result)
    check(
        "errors and exit codes come back",
        (result.stderr, result.exit_code) == (b"oops\n", 3),
        result,
    )
    result = await session.exec("id -un", user="nobody")
    check("a command runs as another user", result.stdout == b"nobody\n", result)
    result = await session.exec("sleep 35; echo late")
    check("a command may outlast 30 seconds", result.stdout == b"late\n", result)
    result = await session.exec("head -c 12000000 /dev/zero | tr '\\0' x; exit 4")
    note = b"x\n[Cut off here: 2000000 more characters were printed]\n"
    check(
        "output past the limit is cut, and says so",
        (result.exit_code, result.stdout[9_999_999:]) == (4, note),
        (result.exit_code, len(result.stdout), result.stdout[-100:]),
    )
    began = time.monotonic()
    try:
        await session.exec("sleep 60", timeout=2)
        check("a command past its limit is stopped", False)
    except ExecTimeoutError:
        check("a command past its limit is stopped", time.monotonic() - began < 10)


async def cancelling(session: SandboxSession) -> None:
    task = asyncio.create_task(session.exec("echo $$ > pid; sleep 300 & echo $! > child; wait"))
    while not (await session.exec("test -s pid && test -s child")).ok():  # noqa: ASYNC110
        await asyncio.sleep(0.5)
    alive = await session.exec('kill -0 "$(cat pid)" && kill -0 "$(cat child)"')
    check("the command to cancel is running", alive.ok(), alive)
    task.cancel()
    await asyncio.wait({task})
    after = await gone(session, "pid")
    check("cancelling stops the command", after is not None)
    child = await gone(session, "child")
    check("cancelling stops what the command started", child is not None)
    print(f"     gone {after} and {child} seconds after the cancel")


async def deleted_workspace(session: SandboxSession) -> None:
    await session.exec("cp -a /workspace /tmp/copy; rm -rf /workspace")
    result = await session.exec("cp -a /tmp/copy/. .; pwd")
    check("a deleted workspace is made again", result.stdout == b"/workspace\n", result)
    result = await session.exec("kill -9 $$")
    check("a signal gives exit code -1", result.exit_code == -1, result)


async def idle(client: CoveSandboxClient, session: SandboxSession, name: str) -> None:
    """Pause the VM by hand between two calls, as Cove does when a VM is idle."""
    await client._cove.vms.pause(name)
    result = await session.exec("cat note")
    check("a paused VM is woken by the next command", result.stdout == b"kept\n", result)
    await client._cove.vms.pause(name)
    data = (await session.read(Path("note"))).read()
    check("a paused VM is woken by the next file read", data == b"kept\n", data)


async def background(session: SandboxSession) -> None:
    first = await session.pty_exec_start("echo one; sleep 4; echo two", yield_time_s=2)
    check("a slow command gives its first output", first.output == b"one\n", first)
    if first.process_id is None:
        check("a slow command can be read later", False, first)
        return
    rest = await session.pty_write_stdin(session_id=first.process_id, chars="")
    check("a slow command can be read later", (rest.output, rest.exit_code) == (b"two\n", 0), rest)


async def files(session: SandboxSession) -> None:
    hello = await session.exec("cat hello.txt")
    check("the manifest's file is there", hello.stdout == b"hello\n", hello)
    data = bytes(range(256)) * 20_000
    await session.write(Path("new/folder/data.bin"), io.BytesIO(data))
    check(
        "five megabytes survive a round trip",
        (await session.read(Path("new/folder/data.bin"))).read() == data,
    )
    await session.exec("ln -s new/folder linked; ln -s /etc/passwd out")
    head = await session.read_bounded(Path("linked/data.bin"), max_bytes=100)
    check("a link inside the workspace works", head == data[:100], head)
    try:
        await session.read(Path("out"))
        check("a link out of the workspace is refused", False)
    except InvalidManifestPathError:
        check("a link out of the workspace is refused", True)
    await session.exec("touch theirs; chown nobody theirs")
    await session.write(Path("theirs"), io.BytesIO(b"x"), user="root")
    owner = await session.exec("stat -c %U theirs")
    check("a rewritten file keeps its owner", owner.stdout == b"nobody\n", owner)
    await session.exec("ln -s /workspace/note absolute; ln note hard")
    await session.exec("rm out")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Check the adapter against a real server.")
    parser.add_argument("--name-prefix", default="agents")
    parser.add_argument("--image")
    parser.add_argument("--commands-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("runcove_openai_agents").setLevel(logging.INFO)
    options = CoveSandboxClientOptions(
        image=args.image,
        cpus=2,
        memory_mb=2048,
        max_lifetime_secs=3600,
        name_prefix=args.name_prefix,
        pause_on_exit=True,
    )
    manifest = Manifest(
        entries={} if args.commands_only else {"hello.txt": File(content=b"hello\n")},
        environment=Environment(value={"GREETING": "hi there"}),
    )
    with tempfile.TemporaryDirectory() as saved:
        async with CoveSandboxClient() as client:
            start = time.monotonic()
            session = await client.create(
                options=options,
                manifest=manifest,
                snapshot=(
                    NoopSnapshotSpec()
                    if args.commands_only
                    else LocalSnapshotSpec(base_path=Path(saved))
                ),
            )
            print(f"     the VM was ready after {time.monotonic() - start:.0f} seconds")
            state = session.state
            assert isinstance(state, CoveSandboxSessionState)
            try:
                async with session:
                    for part in (commands, cancelling, background, deleted_workspace):
                        await part(session)
                    await idle(client, session, state.vm_name)
                    if not args.commands_only:
                        await files(session)
                check("the VM is stopped, not deleted", not await session.running())
                state.workspace_root_ready = False  # so that the VM itself has to prove it
                again = await client.resume(state)
                async with again:
                    check("a stopped VM still says it is ready", state.workspace_root_ready)
                    note = await again.exec("cat note")
                    check("a stopped VM comes back with its files", note.stdout == b"kept\n", note)
                    state.pause_on_exit = False
                if not args.commands_only:
                    print("     the VM is deleted; now the same session in a new one")
                    fresh = await client.resume(state)
                    async with fresh:
                        note = await fresh.exec("cat note absolute hard linked/data.bin | wc -c")
                        check(
                            "a lost VM's workspace is restored in a new one",
                            note.stdout.strip() == b"5120015",
                            note,
                        )
            finally:
                # A check that raised can leave the VM stopped. If it is gone, this does nothing.
                await delete_vm(client._cove, state.vm_name)
    print(f"{len(failed)} failed" if failed else "all passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
