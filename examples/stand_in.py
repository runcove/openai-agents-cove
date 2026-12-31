"""A stand-in Cove server inside your own process, for tests and for trying the example offline.

It answers the API calls the adapter makes. A "VM" is a temporary folder, and commands are real
commands that run on YOUR machine, as you: this is no sandbox, so give it only commands you trust.
``/workspace``, ``/tmp`` and the adapter's own folder in a command mean folders inside that
temporary folder.

    async with StandInCove() as server:
        client = CoveSandboxClient(server.client())
"""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from cove_sdk import API_VERSION, AsyncCoveClient

_HEADERS = {"x-cove-api-version": str(API_VERSION)}
_GUEST_PATH = re.compile(r"(?<![\w./-])/(?=(?:workspace|tmp|var/lib/cove-openai-agents)(?![\w.-]))")
_NEXT_STATE = {"start": "stopped", "resume": "paused", "wake": "hibernated"}


@dataclass
class Vm:
    name: str
    root: Path
    request: dict[str, Any]
    state: str = "creating"
    no_wake: str = ""
    """Why Cove will not start or wake it, in Cove's words."""
    sync_pending: int = 0
    """So many starts and wakes are refused because Cove still stores the disk."""


@dataclass
class Call:
    method: str
    path: str
    body: Any
    read_timeout: float | None


@dataclass
class _Fault:
    method: str
    ending: str
    response: httpx.Response | None
    """``None``: no answer ever comes."""


@dataclass
class StandInCove:
    vms: dict[str, Vm] = field(default_factory=dict)
    deleted: list[str] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    running: set[int] = field(default_factory=set)
    """Process ids of the commands running now."""
    new_vm_state: str = "running"
    stop_after_resume: bool = False
    """Someone stops the VM just when it has been woken."""
    start_first: bool = False
    """Someone starts or wakes the VM just before the next such call arrives."""
    hold_downloads: bool = False
    """Keep every download waiting, as a slow server does."""
    go_silent_after: str = ""
    """The next call that ends so is carried out, and its answer never comes."""
    _faults: list[_Fault] = field(default_factory=list)
    _clients: list[AsyncCoveClient] = field(default_factory=list)

    def client(self) -> AsyncCoveClient:
        client = AsyncCoveClient(
            "https://stand-in.invalid", token="none", transport=httpx.MockTransport(self._answer)
        )
        self._clients.append(client)
        return client

    def fail_next(self, method: str, ending: str, status: int, code: str, **headers: str) -> None:
        """Refuse the next ``method`` call whose path ends in ``ending``."""
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        self._faults.append(_Fault(method, ending, _error(status, code, named)))

    def deny_next(self, method: str, ending: str, reason: dict[str, Any]) -> None:
        """Refuse as Cove does for want of quota or room: numbers, and no message."""
        denied = httpx.Response(409, json=reason, headers=_HEADERS)
        self._faults.append(_Fault(method, ending, denied))

    def go_silent(self, method: str, ending: str) -> None:
        """Never answer the next such call. A caller that set a limit is told at once that it is
        over; one that set none waits for good."""
        self._faults.append(_Fault(method, ending, None))

    def execs(self) -> list[dict[str, Any]]:
        return [call.body for call in self.calls if call.path.endswith("/exec")]

    async def until_running(self) -> None:
        """Wait until a command is running."""
        while not self.running:  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    async def until_file(self, name: str, text: str) -> None:
        """Wait until a command has written ``text`` to a file of the workspace."""
        while not any(  # noqa: ASYNC110
            (vm.root / "workspace" / name).is_file()
            and (vm.root / "workspace" / name).read_text() == text
            for vm in self.vms.values()
        ):
            await asyncio.sleep(0.01)

    async def __aenter__(self) -> StandInCove:
        self._dir = Path(tempfile.mkdtemp(prefix="stand-in-cove-")).resolve()
        return self

    async def __aexit__(self, *_: object) -> None:
        for client in self._clients:
            await client.aclose()
        shutil.rmtree(self._dir)

    # -- routes

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        is_json = request.headers.get("content-type", "").startswith("application/json")
        body: Any = json.loads(request.content) if is_json and request.content else None
        read_timeout = request.extensions.get("timeout", {}).get("read")
        self.calls.append(Call(request.method, path, body, read_timeout))
        for fault in self._faults:
            if fault.method == request.method and path.endswith(fault.ending):
                self._faults.remove(fault)
                if fault.response is not None:
                    return fault.response
                if read_timeout is None:
                    await asyncio.Event().wait()
                raise httpx.ReadTimeout("", request=request)
        if path == "/api/vms" and request.method == "POST":
            return self._create(body)
        name, _, action = path.removeprefix("/api/vms/").partition("/")
        vm = self.vms.get(name)
        if vm is None:
            return _error(404, "vm_not_found")
        if not action:
            return self._delete(vm) if request.method == "DELETE" else self._get(vm)
        if action == "stop" or action in _NEXT_STATE:
            if action in ("start", "wake") and vm.state == _NEXT_STATE[action] and vm.sync_pending:
                vm.sync_pending -= 1
                why = f"conflict: VM {vm.name}: sync pending to remote storage"
                return _error(409, "invalid_state_transition", message=why)
            if action in ("start", "wake") and vm.state == _NEXT_STATE[action] and vm.no_wake:
                return _error(409, "invalid_state_transition", message=vm.no_wake)
            if self.start_first and action in ("start", "wake"):
                vm.state = "running"
            if vm.state != _NEXT_STATE.get(action, "running"):
                return _error(409, "invalid_state_transition")
            vm.state = "stopping" if action == "stop" else "running"
            if self.stop_after_resume and action == "resume":
                vm.state = "stopped"
            if self.go_silent_after and path.endswith(self.go_silent_after):
                self.go_silent_after = ""
                await asyncio.Event().wait()
            if action == "stop":
                return httpx.Response(202, json={"schedules_deletion": False}, headers=_HEADERS)
            return httpx.Response(204 if action == "wake" else 200, headers=_HEADERS)
        if vm.state != "running":
            return _error(409, "invalid_state_transition")
        if action == "exec":
            stream = _Exec(self, vm, body)
            return httpx.Response(
                200,
                headers={
                    **_HEADERS,
                    "content-type": "text/event-stream",
                    "x-cove-exec-encoding": "json",
                },
                stream=stream,
            )
        if action == "files":
            while self.hold_downloads and request.method == "GET":  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            return self._file(vm, request)
        return _error(404, "no_such_route")

    def _create(self, body: dict[str, Any]) -> httpx.Response:
        name = body["name"]
        if name in self.vms:
            return _error(409, "vm_name_taken")
        self.add_vm(name, body)
        return httpx.Response(202, json={"name": name}, headers=_HEADERS)

    def add_vm(self, name: str, request: dict[str, Any]) -> None:
        root = self._dir / name
        for folder in ("root", "tmp"):
            (root / folder).mkdir(parents=True)
        self.vms[name] = Vm(name, root, request)

    def _get(self, vm: Vm) -> httpx.Response:
        state = vm.state
        if state == "creating":  # one poll sees it being made; the next finds it ready
            vm.state = self.new_vm_state
        elif state == "stopping":
            vm.state = "stopped"
        at = "2026-01-01T00:00:00Z"
        return httpx.Response(
            200,
            headers=_HEADERS,
            json={
                "auto_pause_policy": {"type": "auto_pause", "idle_timeout_secs": 600},
                "created_at": at,
                "updated_at": at,
                "disk_size_gb": 10,
                "image": "stand-in",
                "mac_address": "02:00:00:00:00:01",
                "memory_mb": 2048,
                "vcpus": 2,
                "name": vm.name,
                "state": state,
                "vm_id": "0199a000-0000-7000-8000-000000000000",
            },
        )

    def _delete(self, vm: Vm) -> httpx.Response:
        del self.vms[vm.name]
        self.deleted.append(vm.name)
        return httpx.Response(202, headers=_HEADERS)

    def _file(self, vm: Vm, request: httpx.Request) -> httpx.Response:
        answer = self._file_answer(vm, request)
        if answer.status_code >= 400 and len(request.content) > 1_000_000:
            # Cove refuses before it has read a large body, and the connection breaks.
            raise httpx.ReadError("", request=request)
        return answer

    def _file_answer(self, vm: Vm, request: httpx.Request) -> httpx.Response:
        target = vm.root / request.url.params["path"].lstrip("/")
        inside = [p for p in (target, *target.parents) if vm.root in p.parents]
        if any(p.is_symlink() or (p.exists() and not p.is_dir()) for p in inside[1:]):
            return _error(422, "file_not_regular")
        if target.is_symlink() or target.is_dir():
            return _error(422, "file_not_regular")
        if request.method == "PUT":
            if not target.parent.is_dir():
                return _error(404, "file_not_found")
            data = request.content
            target.write_bytes(data)
            return httpx.Response(
                200,
                headers=_HEADERS,
                json={
                    "path": request.url.params["path"],
                    "size": len(data),
                    "mode": stat.S_IMODE(target.stat().st_mode),
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
            )
        if not target.exists():
            return _error(404, "file_not_found")
        return httpx.Response(200, headers=_HEADERS, content=target.read_bytes())


class _Exec(httpx.AsyncByteStream):
    """One command and its events. Closing it early kills the command, as Cove does."""

    def __init__(self, server: StandInCove, vm: Vm, body: dict[str, Any]) -> None:
        self._server = server
        self._vm = vm
        self._body = body
        self._process: asyncio.subprocess.Process | None = None

    def _to_host(self, text: str) -> str:
        text = _GUEST_PATH.sub(lambda _: f"{self._vm.root}/", text)
        return text.replace(" -C / ", f" -C {self._vm.root} ")  # where the adapter saves from

    async def __aiter__(self) -> AsyncIterator[bytes]:
        asked = self._body.get("cwd")
        cwd = self._to_host(asked) if asked else f"{self._vm.root}/root"
        if not Path(cwd).is_dir():
            yield _event("error", {"error": f"cwd {asked!r} does not exist or is not a directory"})
            return
        env = {
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            "HOME": f"{self._vm.root}/root",
            "COPYFILE_DISABLE": "1",  # keeps macOS tar from adding files of its own
            **{key: self._to_host(value) for key, value in (self._body.get("env") or {}).items()},
        }
        try:
            process = await asyncio.create_subprocess_exec(
                *[self._to_host(part) for part in self._body["command"]],
                cwd=cwd,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except FileNotFoundError:
            yield _event("exit", {"code": 127, "timed_out": False})
            return
        self._process = process
        self._server.running.add(process.pid)
        events: asyncio.Queue[bytes | None] = asyncio.Queue()
        pumps = [
            asyncio.create_task(self._pump(kind, pipe, events))
            for kind, pipe in (("stdout", process.stdout), ("stderr", process.stderr))
        ]
        timed_out = False
        deadline = asyncio.get_running_loop().time() + (self._body.get("timeout_secs") or 30)
        try:
            still_open = len(pumps)
            while still_open:
                try:
                    async with asyncio.timeout_at(None if timed_out else deadline):
                        event = await events.get()
                except TimeoutError:
                    timed_out = True
                    self._kill()
                    continue
                if event is None:
                    still_open -= 1
                else:
                    yield event
            code = await process.wait()
            if code < 0:
                code = -1  # all that Cove says about a signal
            yield _event("exit", {"code": 124 if timed_out else code, "timed_out": timed_out})
        finally:
            for pump in pumps:
                pump.cancel()

    async def _pump(
        self, kind: str, pipe: asyncio.StreamReader | None, events: asyncio.Queue[bytes | None]
    ) -> None:
        assert pipe is not None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while chunk := await pipe.read(65536):
            text = decoder.decode(chunk).replace(str(self._vm.root), "")
            events.put_nowait(_event(kind, text))
        events.put_nowait(None)

    def _kill(self) -> None:
        if self._process is not None:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass  # it has already gone (macOS answers EPERM for a group of zombies)

    async def aclose(self) -> None:
        if self._process is not None:
            self._kill()
            await self._process.wait()
            self._server.running.discard(self._process.pid)


def _event(kind: str, data: object) -> bytes:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()


def _error(
    status: int, code: str, headers: dict[str, str] | None = None, message: str = ""
) -> httpx.Response:
    body = {"code": code, "message": message or code}
    return httpx.Response(status, json=body, headers={**_HEADERS, **(headers or {})})
