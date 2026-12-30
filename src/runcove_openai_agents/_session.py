"""One sandbox session: an agent's commands and files, in one Cove VM."""

from __future__ import annotations

import asyncio
import copy
import io
import logging
import math
import shlex
import tarfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NamedTuple, Self, TypeVar

from agents.sandbox.errors import (
    ExecTimeoutError,
    ExecTransportError,
    InvalidManifestPathError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceStartError,
    WorkspaceWriteTypeError,
)
from agents.sandbox.files import FileEntry
from agents.sandbox.session import SandboxSession, SandboxSessionState
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.session.bounded_read import collect_bounded
from agents.sandbox.session.pty_output import collect_pty_output
from agents.sandbox.session.pty_types import (
    PTY_PROCESSES_MAX,
    PtyExecUpdate,
    allocate_pty_process_id,
    clamp_pty_yield_time_ms,
    process_id_to_prune_from_meta,
    resolve_pty_write_yield_time_ms,
)
from agents.sandbox.snapshot import NoopSnapshot
from agents.sandbox.types import ExecResult, User
from agents.sandbox.util.tar_utils import (
    UnsafeTarMemberError,
    prepare_tar_bytes_for_hydration,
    strip_tar_member_prefix,
    validate_tar_bytes,
)
from cove_sdk import (
    AsyncCoveClient,
    ConflictError,
    CoveAPIError,
    CoveError,
    ExecError,
    ExecEvent,
    ExecExit,
    ExecPaused,
    ExecStderr,
    ExecStdout,
    FileNotRegularError,
    RateLimitError,
    ServerError,
    VmFileNotFoundError,
)
from pydantic import Field

from ._background import BackgroundCommand
from ._vm import (
    ANSWER_TIMEOUT_S,
    NotAwake,
    delete_vm,
    may_have_run,
    revive_vm,
    stop_vm,
    when_free,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")

_NO_LIMIT_S = 24 * 60 * 60
"""Sent when the caller sets no limit: Cove would otherwise stop the command after 30 seconds."""
_GRACE_S = 15.0
"""How much longer than the server we wait before giving up on an answer."""
_ARCHIVE_TIMEOUT_S = 600.0

_STARTED = "/var/lib/cove-openai-agents/workspace-ready"
"""A folder in the VM that is there once a start has finished. The workspace folder alone proves
nothing: a start that failed can leave it empty or half restored."""

_LARGE_FILE = 256 * 1024
"""From this size, a refused upload can end in a lost connection instead of Cove's answer."""

_NO_TERMINAL = (
    "This sandbox has no terminal, so nothing was run. Run the command again with tty=false, "
    "using options that need no typing."
)
_NO_TYPING = (
    "Nothing was sent: this sandbox cannot type into a running command. Send empty chars to read "
    "more output, or start the command again with its input from a file or a pipe."
)


_IN_WORKSPACE = (
    "sh",
    "-c",
    '[ -d "$1" ] || mkdir -p -- "$1"; cd -- "$1" && shift && exec "$@"',
    "sh",
)
"""Starts a command in a folder, given as its first argument. Cove's own ``cwd`` must exist, so once
an agent had deleted the workspace no command would run, not even one to make it again."""


OUTPUT_LIMIT = 10_000_000
"""Characters kept of each output of a command that runs to its end, so that it cannot fill the
memory of the program that runs the agent. The model's own commands go through ``_background``."""

FILE_LIMIT = 100 * 1024 * 1024
"""Bytes: the default of ``max_file_bytes`` and ``max_workspace_bytes``. Also a Cove server's own
default for one file, and a saved workspace goes back into a VM as one file."""

_must_be_whole: ContextVar[bool] = ContextVar("_must_be_whole", default=False)


class _CutOff(Exception):
    pass


class _Start:
    """The first part of a text, and how much came after it."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._room = OUTPUT_LIMIT
        self.missing = 0

    def add(self, text: str) -> None:
        kept = text[: self._room]
        if kept:
            self._parts.append(kept)
        self._room -= len(kept)
        self.missing += len(text) - len(kept)

    def encode(self) -> bytes:
        """The text, with a line at its end when it was cut: the SDK's result has no other place."""
        note = f"\n[Cut off here: {self.missing} more characters were printed]\n"
        return ("".join(self._parts) + (note if self.missing else "")).encode()


class TildeError(InvalidManifestPathError):
    """A path with ``~`` in it. Only a shell knows it: a file call would make a folder of that name.

    Of the SDK's own kind for paths, because its tools know that kind and answer the model.
    """

    def __init__(self, path: Path | str) -> None:
        super().__init__(rel=path, reason="escape_root")
        self.message = f"~ is not expanded here: write a path in the workspace instead of {path}"
        self.args = (self.message,)


class TooLargeError(WorkspaceArchiveReadError):
    """More bytes than the option ``setting`` allows into this program's memory."""

    def __init__(self, path: Path, what: str, limit: int, setting: str) -> None:
        why = f"{what} is over the limit of {limit} bytes; raise {setting} to allow more"
        super().__init__(path=path, context={"reason": why}, retryable=False)
        self.message = f"cannot read {path}: {why}"
        self.args = (self.message,)


class CoveSandboxSessionState(SandboxSessionState):
    """What is needed to find the VM again, or to make another like it.

    It holds no Cove key, but the manifest in it holds the values of environment variables.
    """

    type: Literal["cove"] = "cove"
    vm_name: str
    options: dict[str, Any] = Field(default_factory=dict)
    pause_on_exit: bool = False


class _Limit(NamedTuple):
    """How many bytes of ``what`` may be read, and the option that says so."""

    path: Path
    what: str
    setting: str
    size: int

    def check(self, size: int) -> None:
        if size > self.size:
            raise TooLargeError(self.path, self.what, self.size, self.setting)


class _Ending(NamedTuple):
    save: bool
    """Replace the saved copy with the workspace."""
    keep_vm: bool
    """Stop the VM instead of deleting it."""


def _ending(*, had_files: bool, started: bool, save_failed: bool, pause: bool) -> _Ending:
    """What may happen to the user's files at the end. Nothing else decides this.

    ``had_files``: the VM was there before this start, so it may hold files newer than the saved
    copy. ``started``: the last start finished, so the workspace is whole.
    """
    if not started:
        return _Ending(save=False, keep_vm=had_files)
    return _Ending(save=True, keep_vm=pause or save_failed)


class CoveSandboxSession(BaseSandboxSession):
    state: CoveSandboxSessionState

    def __init__(self, *, state: CoveSandboxSessionState, cove: AsyncCoveClient) -> None:
        self.state = state
        self._cove = cove
        self._commands: dict[int, BackgroundCommand] = {}
        self._command_ids: set[int] = set()
        self._down = False
        self._started = False
        self._save_error = ""
        self._waking = asyncio.Lock()

    @property
    def vm_name(self) -> str:
        return self.state.vm_name

    # -- lifecycle

    async def start(self) -> None:
        if self._started:  # the runner starts a session again when it finds it is not running
            self._set_start_state_preserved(True, system=True)
        self._started = False
        await super().start()
        self._started = True

    def _at_the_end(self) -> _Ending:
        return _ending(
            had_files=self._workspace_state_preserved_on_start(),
            started=self._started,
            save_failed=bool(self._save_error),
            pause=self.state.pause_on_exit,
        )

    async def _can_reuse_restorable_snapshot_workspace(self) -> bool:
        # The SDK would compare a kept VM with the snapshot, and on any difference clear the VM's
        # workspace and restore the snapshot. But a kept VM is never older than its snapshot.
        return self._can_reuse_preserved_workspace_on_resume()

    async def stop(self) -> None:
        if not self._at_the_end().save:  # the runner calls this after a failed start too
            return
        try:
            await super().stop()
        except BaseException as exc:
            self._not_saved(exc)
            raise
        self._save_error = ""

    def _not_saved(self, exc: BaseException) -> None:
        if self._at_the_end().save and not isinstance(self.state.snapshot, NoopSnapshot):
            self._save_error = _why(exc)

    async def _probe_workspace_root_for_preserved_resume(self) -> bool:
        # The SDK's own check goes through exec, which makes the folder it looks for. It also
        # takes an error for a missing folder, and would then restore over newer files.
        if not self._workspace_state_preserved_on_start() or self._start_workspace_root_ready:
            return self._can_reuse_preserved_workspace_on_resume()
        script = '[ -d "$1" ] && [ -d "$2" ] && echo ready; true'
        if not await self._prepare(script):
            return False
        self._mark_workspace_root_ready_from_probe()
        return True

    async def _prepare_backend_workspace(self) -> None:
        if self._can_reuse_preserved_workspace_on_resume():
            await self._prepare('mkdir -p -- "$1"')
        else:
            await self._prepare('rm -rf -- "$2" && mkdir -p -- "$1"')

    async def _after_start(self) -> None:
        if not self._start_workspace_root_ready:
            await self._prepare('mkdir -p -- "$2"')

    async def _prepare(self, script: str) -> str:
        """Run a script. ``$1`` is the workspace, ``$2`` the mark of a finished start.

        Without a working directory: a command that names a missing one does not start.
        """
        root = self._workspace_root_path()
        argv = ["sh", "-c", script, "sh", root.as_posix(), _STARTED]
        try:
            result = await self._run(argv, timeout=60, cwd=None)
        except (CoveError, TimeoutError) as exc:
            raise WorkspaceStartError(
                path=root, cause=exc, message=f"could not prepare Cove VM {self.vm_name}: {exc}"
            ) from exc
        if result.exit_code != 0:
            detail = result.stderr.decode(errors="replace").strip()
            raise WorkspaceStartError(path=root, message=f"could not prepare {root}: {detail}")
        return result.stdout.decode().strip()

    async def running(self) -> bool:
        try:
            vm = await self._cove.vms.get(self.vm_name, timeout=10.0)
        except CoveError:
            return False
        # A VM that Cove paused for being idle runs again with the next call.
        return str(vm.state) in ("running", "paused", "hibernated")

    async def _shutdown_backend(self) -> None:
        # The runner calls this twice at the end of a run: once itself, once through the client.
        if self._down:
            return
        self._down = True
        if self._save_error:
            logger.warning(
                "The workspace was not saved (%s), so Cove VM %s is stopped, not deleted. Resume "
                "the session to get its files; they are gone when the VM expires.",
                self._save_error,
                self.vm_name,
            )
        if self._at_the_end().keep_vm:
            await stop_vm(self._cove, self.vm_name)
        else:
            await delete_vm(self._cove, self.vm_name)

    async def _awake(self, call: Callable[[], Awaitable[T]], *, unavailable: bool = False) -> T:
        """Run ``call``, waking the VM first if Cove has paused it for being idle.

        The server refuses a call to a paused VM before anything happens, so it can be repeated.
        """
        try:
            return await when_free(call, unavailable=unavailable)
        except ConflictError as exc:
            if exc.code != "invalid_state_transition":
                raise
            async with self._waking:
                timeout = float(self.state.options.get("ready_timeout_s", 300.0))
                try:
                    woken = await revive_vm(
                        self._cove, self.vm_name, ready_timeout=timeout, stopped=False
                    )
                except (CoveError, TimeoutError) as why:
                    raise NotAwake(why) from why
            if not woken:
                raise
        return await when_free(call, unavailable=unavailable)

    # -- commands

    async def _exec_internal(
        self, *command: str | Path, timeout: float | None = None
    ) -> ExecResult:
        argv, user = _split_user([str(part) for part in command])
        root = self._workspace_root_path().as_posix()
        try:
            return await self._run(argv, timeout=timeout, cwd=root, user=user)
        except TimeoutError as exc:
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=exc) from exc
        except CoveError as exc:
            raise _exec_failed(command, exc) from exc

    async def _run(
        self,
        argv: list[str],
        *,
        timeout: float | None,
        cwd: str | None,
        user: str | None = None,
    ) -> ExecResult:
        """Run ``argv`` to its end. Raises TimeoutError at the limit, by which time it is killed."""
        limit = _NO_LIMIT_S if timeout is None else max(1, math.ceil(timeout))
        env = await self.state.manifest.environment.resolve()

        if cwd is not None:
            argv = [*_IN_WORKSPACE, cwd, *argv]

        async def once() -> tuple[ExecExit, _Start, _Start]:
            stdout, stderr = _Start(), _Start()
            async with (
                asyncio.timeout(limit + _GRACE_S),  # not counting waits for a busy server
                self._cove.vms.exec(
                    self.vm_name, command=argv, timeout_secs=limit, env=env or None, user=user
                ) as stream,
            ):
                async for event in stream:
                    if isinstance(event, ExecStdout):
                        stdout.add(event.data)
                    elif isinstance(event, ExecStderr):
                        stderr.add(event.data)
                    elif isinstance(event, ExecExit):
                        return event, stdout, stderr
                    elif isinstance(event, ExecError):
                        raise CoveError(event.error)
                    elif isinstance(event, ExecPaused):
                        raise CoveError(f"the VM is no longer running ({event.new_state})")
            raise CoveError("the server closed the command's output early")

        ended, stdout, stderr = await self._awake(once)
        if ended.timed_out:
            raise TimeoutError(f"the command was stopped after {limit} seconds")
        if stdout.missing and _must_be_whole.get():
            raise _CutOff
        return ExecResult(stdout=stdout.encode(), stderr=stderr.encode(), exit_code=ended.code)

    # -- commands that keep running

    def supports_pty(self) -> bool:
        # The SDK has one switch for two features. Cove has background commands but no terminal;
        # saying no would cost the first, and stop every command after 10 seconds.
        return True

    async def pty_exec_start(
        self,
        *command: str | Path,
        timeout: float | None = None,
        shell: bool | list[str] = True,
        user: str | User | None = None,
        tty: bool = False,
        yield_time_s: float | None = None,
        max_output_tokens: int | None = None,
    ) -> PtyExecUpdate:
        if tty:
            return _message(_NO_TERMINAL, exit_code=1)
        argv, as_user = _split_user(self._prepare_exec_command(*command, shell=shell, user=user))
        limit = _NO_LIMIT_S if timeout is None else max(1, math.ceil(timeout))
        env = await self.state.manifest.environment.resolve()
        await self._make_room()
        running = BackgroundCommand(self._events(argv, limit, env, as_user))
        process_id = allocate_pty_process_id(self._command_ids)
        self._command_ids.add(process_id)
        self._commands[process_id] = running
        wait_ms = 10_000 if yield_time_s is None else int(yield_time_s * 1000)
        try:
            update = await self._read_output(
                process_id, running, clamp_pty_yield_time_ms(wait_ms), max_output_tokens
            )
        except BaseException:
            # The caller never learns the id, so nobody could stop it later.
            self._forget(process_id)
            await running.stop()
            raise
        if running.error is not None and not update.output:
            raise _exec_failed(command, running.error) from running.error
        return _with_error(update, running)

    async def pty_write_stdin(
        self,
        *,
        session_id: int,
        chars: str,
        yield_time_s: float | None = None,
        max_output_tokens: int | None = None,
    ) -> PtyExecUpdate:
        running = self._resolve_pty_session_entry(
            pty_processes=self._commands, session_id=session_id
        )
        if chars:
            return _message(_NO_TYPING, process_id=session_id)
        wait_ms = resolve_pty_write_yield_time_ms(
            yield_time_ms=250 if yield_time_s is None else int(yield_time_s * 1000),
            input_empty=True,
        )
        update = await self._read_output(session_id, running, wait_ms, max_output_tokens)
        return _with_error(update, running)

    async def pty_terminate_all(self) -> None:
        commands = list(self._commands.values())
        self._commands.clear()
        self._command_ids.clear()
        await asyncio.gather(*(running.stop() for running in commands))

    async def _events(
        self, argv: list[str], limit: int, env: dict[str, str], user: str | None
    ) -> AsyncGenerator[ExecEvent, None]:
        async def enter() -> Any:
            stream = self._cove.vms.exec(
                self.vm_name,
                command=[*_IN_WORKSPACE, self._workspace_root_path().as_posix(), *argv],
                timeout_secs=limit,
                env=env or None,
                user=user,
            )
            return await stream.__aenter__()

        stream = await self._awake(enter)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.__aexit__(None, None, None)

    async def _read_output(
        self,
        process_id: int,
        running: BackgroundCommand,
        wait_ms: int,
        max_output_tokens: int | None,
    ) -> PtyExecUpdate:
        output, tokens, finished = await collect_pty_output(
            output_chunks=running.chunks,
            output_lock=running.lock,
            output_notify=running.notify,
            is_done=running.done.is_set,
            yield_time_ms=wait_ms,
            max_output_tokens=max_output_tokens,
        )
        running.last_used = time.monotonic()
        if finished:
            self._forget(process_id)
        return PtyExecUpdate(
            process_id=None if finished else process_id,
            output=output,
            exit_code=running.exit_code if finished else None,
            original_token_count=tokens,
        )

    async def _make_room(self) -> None:
        if len(self._commands) < PTY_PROCESSES_MAX:
            return
        oldest = process_id_to_prune_from_meta(
            [(pid, c.last_used, c.done.is_set()) for pid, c in self._commands.items()]
        )
        if oldest is not None:
            running = self._commands[oldest]
            self._forget(oldest)
            await running.stop()

    def _forget(self, process_id: int) -> None:
        self._commands.pop(process_id, None)
        self._command_ids.discard(process_id)

    # -- files

    async def _validate_path_access(self, path: Path | str, *, for_write: bool = False) -> Path:
        self.normalize_path(path, for_write=for_write)
        return await self._validate_remote_path_access(path, for_write=for_write)

    def normalize_path(self, path: Path | str, *, for_write: bool = False) -> Path:
        # Anywhere in it: the SDK's tools put the agent's folder in front of what a model gave.
        if "~" in PurePosixPath(path).parts:
            raise TildeError(path)
        return super().normalize_path(path, for_write=for_write)

    async def read(self, path: Path | str, *, user: str | User | None = None) -> io.IOBase:
        if user is not None:
            target = await self._check_read_with_exec(path, user=user)
        else:
            target = await self._validate_path_access(path)
        limit = self._limit(Path(path), "the file", "max_file_bytes")
        try:
            data = await self._on_file(target, lambda real: self._download(real, limit))
        except VmFileNotFoundError as exc:
            raise WorkspaceReadNotFoundError(path=Path(path), cause=exc) from exc
        except CoveError as exc:
            raise _read_failed(Path(path), exc) from exc
        return io.BytesIO(data)

    async def ls(self, path: Path | str, *, user: str | User | None = None) -> list[FileEntry]:
        """List a folder. The SDK reads the names from a command's output, where a part would pass
        for the whole."""
        token = _must_be_whole.set(True)
        try:
            return await super().ls(path, user=user)
        except _CutOff as exc:
            raise ExecTransportError(
                command=("ls", "-la", "--", str(path)),
                cause=exc,
                message=f"the listing of {path} is too long to return in full",
                retryable=False,
            ) from exc
        finally:
            _must_be_whole.reset(token)

    async def _read_bounded(self, path: Path, *, max_bytes: int) -> bytes:
        target = await self._validate_path_access(path)

        async def head(real: str) -> bytes:
            async with self._cove.vms.files.download(
                self.vm_name, real, timeout=ANSWER_TIMEOUT_S
            ) as download:
                return await collect_bounded(download, max_bytes)

        try:
            return await self._on_file(target, head)
        except VmFileNotFoundError as exc:
            raise WorkspaceReadNotFoundError(path=path, cause=exc) from exc
        except CoveError as exc:
            raise _read_failed(path, exc) from exc

    async def write(
        self, path: Path | str, data: io.IOBase, *, user: str | User | None = None
    ) -> None:
        if user is not None:
            await self._check_write_with_exec(path, user=user)
        payload = _payload(data, Path(path))
        target = await self._validate_path_access(path, for_write=True)
        owner = await self._owner(target) if user is not None else ""
        if len(payload) >= _LARGE_FILE:
            await self.mkdir(target.parent, parents=True, user=user)
            target = Path(await self._real_path(target) or target)
        try:
            await self._upload(target.as_posix(), payload)
        except VmFileNotFoundError:
            await self.mkdir(target.parent, parents=True, user=user)
            try:
                await self._upload(target.as_posix(), payload)
            except CoveError as exc:
                raise _write_failed(target, exc) from exc
        except CoveError as exc:
            raise _write_failed(target, exc) from exc
        if user is not None:
            # An upload replaces the file, and the new one belongs to root.
            name = owner or (user.name if isinstance(user, User) else user)
            done = await self.exec("chown", "--", name, target, shell=False)
            if not done.ok():
                raise WorkspaceArchiveWriteError(
                    path=target, context={"reason": "chown_failed", "user": name}
                )

    async def _owner(self, path: Path) -> str:
        """The owner of an existing file, as ``uid:gid``, or "" when there is none."""
        script = 'set -- $(ls -ldnL -- "$1" 2>/dev/null) && [ $# -gt 3 ] && echo "$3:$4"'
        found = await self.exec("sh", "-c", script, "sh", path, shell=False)
        return found.stdout.decode().strip() if found.ok() else ""

    def _limit(self, path: Path, what: str, setting: str) -> _Limit:
        return _Limit(path, what, setting, int(self.state.options.get(setting, FILE_LIMIT)))

    async def _download(self, path: str, limit: _Limit) -> bytes:
        """A whole file. The size the server states is not trusted: the bytes are counted too."""
        async with self._cove.vms.files.download(
            self.vm_name, path, timeout=ANSWER_TIMEOUT_S
        ) as download:
            limit.check(download.size)
            parts: list[bytes] = []
            size = 0
            async for chunk in download:
                size += len(chunk)
                limit.check(size)
                parts.append(chunk)
        return b"".join(parts)

    async def _upload(self, path: str, payload: bytes) -> None:
        files = self._cove.vms.files
        await self._on_file(
            Path(path),
            lambda real: files.upload(self.vm_name, real, payload, timeout=ANSWER_TIMEOUT_S),
        )

    async def _on_file(self, path: Path, call: Callable[[str], Awaitable[T]]) -> T:
        """Run a file call on ``path``, following symlinks, which Cove's file API refuses to do.

        ``path`` has been checked by then: where it leads is inside the workspace or a grant.
        """
        try:
            return await self._awake(lambda: call(path.as_posix()), unavailable=True)
        except FileNotRegularError:
            real = await self._real_path(path)
            if not real or real == path.as_posix():
                raise
        return await self._awake(lambda: call(real), unavailable=True)

    async def _real_path(self, path: Path) -> str:
        """Where ``path`` leads once symlinks are followed, or "" when it leads nowhere."""
        found = await self.exec("readlink", "-f", "--", path, shell=False)
        return found.stdout.decode(errors="replace").removesuffix("\n") if found.ok() else ""

    # -- the whole workspace, as one tar file

    async def persist_workspace(self) -> io.IOBase:
        root = self._workspace_root_path()
        archive = f"/tmp/cove-save-{self.state.session_id.hex}.tar"
        limit = self._limit(root, "the saved workspace", "max_workspace_bytes")
        # Members are named "<folder>/./<path>", for the SDK's function that makes them portable.
        folder = f"{root.name}/."
        excludes = " ".join(
            shlex.quote(f"--exclude={folder}/{skipped.as_posix()}")
            for skipped in sorted(self._persist_workspace_skip_relpaths())
        )
        script = (
            f"tar {excludes} -C {shlex.quote(root.parent.as_posix())} "
            f"-cf {archive} {shlex.quote(folder)}"
        )
        try:
            made = await self._exec_internal("sh", "-c", script, timeout=_ARCHIVE_TIMEOUT_S)
            if not made.ok():
                raise WorkspaceArchiveReadError(
                    path=root, context={"reason": "tar_failed", "output": _text(made)}
                )
            data = await self._awake(lambda: self._download(archive, limit), unavailable=True)
            return await asyncio.to_thread(_portable, data, root, limit)
        except UnsafeTarMemberError as exc:
            # Loading it would fail for the same reason, and by then the VM may be gone.
            raise WorkspaceArchiveReadError(
                path=root,
                context={"reason": exc.reason, "member": exc.member},
                cause=exc,
                retryable=False,
            ) from exc
        except CoveError as exc:
            raise _read_failed(root, exc) from exc
        except (ExecTimeoutError, ExecTransportError) as exc:
            raise WorkspaceArchiveReadError(path=root, cause=exc) from exc
        finally:
            await self._remove(archive)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = self._workspace_root_path()
        archive = f"/tmp/cove-load-{self.state.session_id.hex}.tar"
        payload = _payload(data, root)
        try:
            validate_tar_bytes(payload, allow_external_symlink_targets=False)
        except UnsafeTarMemberError as exc:
            raise WorkspaceArchiveWriteError(
                path=root,
                context={"reason": "unsafe_or_invalid_tar", "member": exc.member},
                cause=exc,
            ) from exc
        payload = bytes(prepare_tar_bytes_for_hydration(payload))
        try:
            await self._prepare_backend_workspace()
            await self._upload(archive, payload)
            done = await self._exec_internal(
                "tar", "-C", root, "-xf", archive, timeout=_ARCHIVE_TIMEOUT_S
            )
            if not done.ok():
                raise WorkspaceArchiveWriteError(
                    path=root, context={"reason": "tar_failed", "output": _text(done)}
                )
        except CoveError as exc:
            raise _write_failed(root, exc) from exc
        except (ExecTimeoutError, ExecTransportError, WorkspaceStartError) as exc:
            raise WorkspaceArchiveWriteError(path=root, cause=exc) from exc
        finally:
            await self._remove(archive)

    async def _remove(self, path: str) -> None:
        try:
            await self._run(["rm", "-f", "--", path], timeout=30, cwd=None)
        except (CoveError, TimeoutError):
            pass  # A leftover in the VM's /tmp; the error that matters is the caller's.


class CoveSession(SandboxSession):
    """What the client hands out: ``async with session:`` never leaves its VM running."""

    _inner: CoveSandboxSession

    async def run_pre_stop_hooks(self) -> None:
        try:
            await super().run_pre_stop_hooks()
        except BaseException as exc:
            self._inner._not_saved(exc)  # the SDK then skips the save
            raise

    async def __aenter__(self) -> Self:
        try:
            return await super().__aenter__()
        except BaseException:
            await self._inner.shutdown()
            raise

    async def _aclose_impl(self) -> None:
        try:
            await super()._aclose_impl()
        finally:
            await self._inner.shutdown()  # skipped by the SDK when the save has failed


def _why(exc: BaseException) -> str:
    """One line on why a save failed: the member and reason if known, else the error."""
    context = getattr(exc, "context", None) or {}
    known = [str(context[key]) for key in ("member", "reason") if context.get(key)]
    return ": ".join(known) or str(exc) or type(exc).__name__


def _portable(data: bytes, root: Path, limit: _Limit) -> io.IOBase:
    """A saved workspace as :meth:`CoveSandboxSession.hydrate_workspace` will accept it.

    Absolute links to files in the workspace become relative. Raises UnsafeTarMemberError for
    anything that could not be loaded again.
    """
    try:
        archive = strip_tar_member_prefix(
            _without_hard_links(data, limit),
            prefix=root.name,
            relativize_symlinks_under=PurePosixPath(root),
        )
    except (tarfile.TarError, OSError) as exc:
        raise UnsafeTarMemberError(member="<tar>", reason=f"unusable archive: {exc}") from exc
    payload = archive.read()
    archive.close()
    validate_tar_bytes(payload, allow_external_symlink_targets=False)
    return io.BytesIO(payload)


def _without_hard_links(data: bytes, limit: _Limit) -> io.IOBase:
    """The same archive with each hard link as a file of its own: the SDK refuses hard links.

    Done here and not by tar, because BusyBox's tar, which Alpine has, cannot do it. The size of the
    result is added up first, also without hard links: a sparse file is longer than its data.
    """
    # Uncompressed only, as the VM's tar was told to make it: nothing else has a size to add up.
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as source:
        members = {member.name: member for member in source}
        entries: list[tuple[tarfile.TarInfo, tarfile.TarInfo]] = []
        size = 2 * tarfile.BLOCKSIZE  # the archive's end
        for member in source.getmembers():
            first = members.get(member.linkname, member) if member.islnk() else member
            entry = copy.copy(first)
            entry.name = member.name
            entry.pax_headers = {}  # they would bring the first name back
            size += len(entry.tobuf())
            if first.isreg():
                size += _round_up(max(first.size, 0), tarfile.BLOCKSIZE)
            limit.check(_round_up(size, tarfile.RECORDSIZE))
            entries.append((entry, first))
        if not any(member.islnk() for member in members.values()):
            return io.BytesIO(data)
        whole = io.BytesIO()
        with tarfile.open(fileobj=whole, mode="w") as target:
            for entry, first in entries:
                target.addfile(entry, source.extractfile(first) if first.isreg() else None)
    whole.seek(0)
    return whole


def _round_up(size: int, unit: int) -> int:
    return -(-size // unit) * unit


def _split_user(argv: list[str]) -> tuple[list[str], str | None]:
    """Turn the base class's ``sudo -u USER -- ...`` into Cove's own ``user``: no sudo needed."""
    if len(argv) > 4 and argv[:2] == ["sudo", "-u"] and argv[3] == "--":
        return argv[4:], argv[2]
    return argv, None


def _message(
    text: str, *, exit_code: int | None = None, process_id: int | None = None
) -> PtyExecUpdate:
    return PtyExecUpdate(
        process_id=process_id, output=text.encode(), exit_code=exit_code, original_token_count=None
    )


def _with_error(update: PtyExecUpdate, running: BackgroundCommand) -> PtyExecUpdate:
    """Say so when a command's output was cut off, in place of an exit code nobody knows."""
    if update.process_id is not None or running.error is None:
        return update
    lost = f"Lost contact with the command: {running.error}. It may have run, in part or in full."
    return PtyExecUpdate(
        process_id=None,
        output=update.output + f"\n[{lost}]".encode(),
        exit_code=None,
        original_token_count=update.original_token_count,
    )


def _payload(data: io.IOBase, path: Path) -> bytes:
    payload = data.read()
    if isinstance(payload, str):
        return payload.encode()
    if not isinstance(payload, (bytes, bytearray)):
        raise WorkspaceWriteTypeError(path=path, actual_type=type(payload).__name__)
    return bytes(payload)


def _text(result: ExecResult) -> str:
    return (result.stderr or result.stdout).decode(errors="replace")[-2000:]


def _retryable(exc: CoveError) -> bool | None:
    if isinstance(exc, (RateLimitError, ServerError)):
        return True
    return False if isinstance(exc, CoveAPIError) else None


def _details(exc: CoveError) -> dict[str, object]:
    details: dict[str, object] = {"backend": "cove", "provider_error": str(exc)}
    if isinstance(exc, CoveAPIError):
        details["http_status"] = exc.status
        if exc.code:
            details["reason"] = exc.code
    return details


def _exec_failed(command: tuple[str | Path, ...], exc: CoveError) -> ExecTransportError:
    unsure = may_have_run(exc)
    return ExecTransportError(
        command=command,
        context=_details(exc),
        cause=exc,
        message=f"Cove could not run the command: {exc}"
        + (". It may have run, in part or in full" if unsure else ""),
        retryable=_retryable(exc) and not unsure,
    )


def _read_failed(path: Path, exc: CoveError) -> WorkspaceArchiveReadError:
    return WorkspaceArchiveReadError(
        path=path, context=_details(exc), cause=exc, retryable=_retryable(exc)
    )


def _write_failed(path: Path, exc: CoveError) -> WorkspaceArchiveWriteError:
    return WorkspaceArchiveWriteError(
        path=path, context=_details(exc), cause=exc, retryable=_retryable(exc)
    )
