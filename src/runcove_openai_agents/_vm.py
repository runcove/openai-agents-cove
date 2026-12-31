"""The life of one Cove VM: connect, create, revive, delete, and waiting out a busy server."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

from cove_sdk import (
    AsyncCoveClient,
    ConflictError,
    CoveAPIError,
    CoveConfigError,
    CoveConnectionError,
    CoveError,
    NotFoundError,
    RateLimitError,
    UnavailableError,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")
_sleep = asyncio.sleep  # a name of its own, so tests need not wait

RETRY_BUDGET_S = 30.0
"""How long one call may wait, in all, for a busy server."""

_SETTLED = ("running", "stopped", "paused", "hibernated", "failed", "deleted")
_NAME_PREFIX = re.compile(r"[a-z0-9][a-z0-9-]{0,17}[a-z0-9]")
_SYNC_PENDING = "sync pending to remote storage"
"""Cove refuses a start or a wake while it still stores the disk of a VM that it stopped or
hibernated a moment ago. The code is the same as for a VM in another state, but the text always ends
so, also when another host of the cluster refuses. When more follows, somebody has to do something
first, and waiting does not help."""
_WAKE_TRIES = 2
"""So often may Cove refuse to wake a VM that still sleeps a moment later."""
_NAME_TRIES = 3
_LATE_CREATE_S = 2.0
ANSWER_TIMEOUT_S = 120.0
"""How long the server may take over one change to a VM, or be silent during a file's transfer. The
SDK would set no limit at all."""


def client_from_env() -> AsyncCoveClient:
    """A client from ``COVE_API_URL`` and ``COVE_API_KEY`` (or ``COVE_API_KEY_FILE``)."""
    url = os.environ.get("COVE_API_URL", "").strip()
    key = os.environ.get("COVE_API_KEY", "").strip()
    key_file = os.environ.get("COVE_API_KEY_FILE", "").strip()
    if not url:
        raise CoveConfigError("set COVE_API_URL to your Cove server's API address")
    if not key and key_file:
        try:
            key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise CoveConfigError(
                f"cannot read the file COVE_API_KEY_FILE names ({type(exc).__name__})"
            ) from None
    if not key:
        raise CoveConfigError("set COVE_API_KEY, or COVE_API_KEY_FILE to a file holding the key")
    check_key(key)
    return AsyncCoveClient(url, token=key)


def check_key(key: str) -> None:
    """Refuse a key that no HTTP header can carry. Further on, the error would repeat it."""
    if not re.fullmatch(r"[!-~]+", key):
        raise CoveConfigError(
            "the Cove API key has a space, a line break or another character that cannot be in a "
            "key; check COVE_API_KEY, or the file COVE_API_KEY_FILE names"
        )


class NotAwake(CoveError):
    """Cove had paused the VM, and it could not be woken: the refused call never started."""

    def __init__(self, why: BaseException) -> None:
        super().__init__(f"the VM was paused and could not be woken, so this did not run: {why}")


class NotReady(CoveError):
    """The VM did not get where it should be in time."""


def may_have_run(exc: CoveError) -> bool:
    """Whether a command may have started, although no exit code came back."""
    return not (isinstance(exc, NotAwake) or (isinstance(exc, CoveAPIError) and exc.status < 500))


async def when_free(
    call: Callable[[], Awaitable[T]], *, unavailable: bool = False, until: float = math.inf
) -> T:
    """Run ``call``, waiting and trying again while the server says it is busy.

    A 429 is refused before anything happens, so it is always safe to repeat. A 503 is repeated
    only when ``unavailable`` is set, which is for calls that do no harm when they run twice. It
    waits no longer than ``until`` on the monotonic clock.
    """
    deadline = min(time.monotonic() + RETRY_BUDGET_S, until)
    delay = 0.5
    while True:
        try:
            return await call()
        except (RateLimitError, UnavailableError) as exc:
            if isinstance(exc, UnavailableError) and not unavailable:
                raise
            wait = max(delay, float(exc.retry_after_secs or 0))
            if time.monotonic() + wait > deadline:
                raise
        await _sleep(wait)
        delay = min(delay * 2, 8.0)


def check_name_prefix(prefix: str) -> None:
    if not _NAME_PREFIX.fullmatch(prefix):
        raise ValueError(
            "name_prefix must be 2 to 19 lowercase letters, digits or hyphens, "
            "and must not start or end with a hyphen"
        )


def _name_refused(exc: CoveAPIError) -> bool:
    return exc.code == "vm_name_taken" or (
        exc.status == 400 and "name is reserved" in exc.message.lower()
    )


async def create_vm(
    cove: AsyncCoveClient, *, name_prefix: str, ready_timeout: float, request: dict[str, Any]
) -> str:
    """Create a VM and wait until it runs. If anything goes wrong, delete it."""
    name = ""
    for attempt in range(1, _NAME_TRIES + 1):
        name = f"{name_prefix}-{secrets.token_hex(5)}"
        body = {**request, "name": name}
        try:
            await when_free(lambda body=body: cove.vms.create(body, timeout=ANSWER_TIMEOUT_S))  # type: ignore[misc]
            break
        except CoveAPIError as exc:
            if exc.status >= 500:
                await delete_vm(cove, name, unsure=True)
            if attempt == _NAME_TRIES or not _name_refused(exc):
                raise
        except BaseException:
            # The answer was lost or the caller gave up: the VM may exist.
            await delete_vm(cove, name, unsure=True)
            raise
    try:
        vm = await _wait(cove, name, ("running", "failed"), ready_timeout)
        if vm != "running":
            raise CoveError(f"VM {name} failed to start")
    except BaseException:
        await delete_vm(cove, name)
        raise
    logger.info("Created Cove VM %s", name)
    return name


async def revive_vm(
    cove: AsyncCoveClient, name: str, *, ready_timeout: float, stopped: bool = True
) -> bool:
    """Bring a VM back to running, or say that it cannot be: False when it is gone or has failed.

    Cove pauses a VM that has been idle. With ``stopped=False`` only that is undone: a VM that
    someone stopped stays stopped. A caller that is cancelled leaves no VM running that was stopped.
    When Cove refuses to start or wake it, its error is passed on. All of this ends after
    ``ready_timeout`` seconds.
    """
    calls = {"paused": cove.vms.resume, "hibernated": cove.vms.wake}
    if stopped:
        calls["stopped"] = cove.vms.start
    started = False
    deadline = time.monotonic() + ready_timeout
    refusal: ConflictError | None = None
    refusals = 0

    async def settle(states: tuple[str, ...]) -> str:
        return await _wait(cove, name, states, ready_timeout, deadline)

    try:
        state = await settle(_SETTLED)
        while call := calls.get(state):
            started = state == "stopped"
            answer_in = min(ANSWER_TIMEOUT_S, max(1.0, deadline - time.monotonic()))
            try:
                await when_free(
                    lambda call=call, t=answer_in: call(name, timeout=t),  # type: ignore[misc]
                    until=deadline,
                )
                refusal = None
            except ConflictError as exc:
                if exc.code != "invalid_state_transition":
                    raise  # no room for it, or no quota: the VM stays as it is
                started = False  # something else has just done it; the wait below finds out
                refusal = exc
                if state in ("stopped", "hibernated"):  # or Cove will not start or wake this VM
                    refused = state
                    pending = exc.message.endswith(_SYNC_PENDING)
                    refusals += not pending
                    left = max(0.0, deadline - time.monotonic())
                    await _sleep(min(2.0 if pending else 1.0, left))
                    state = await settle(_SETTLED)
                    for_good = not pending and state == refused and refusals >= _WAKE_TRIES
                    if state in calls and (for_good or time.monotonic() >= deadline):
                        raise
                    continue
            ends = ("running", "failed", "deleted") + (() if stopped else ("stopped",))
            state = await settle(ends)
            break
    except NotFoundError:
        return False
    except asyncio.CancelledError:
        if started:
            await stop_vm(cove, name)
        raise
    except NotReady as exc:
        raise refusal or exc from None  # why Cove refused says more
    if state == "failed":
        logger.warning("Cove VM %s has failed; leaving it for you to look at", name)
    return state == "running"


async def delete_vm(cove: AsyncCoveClient, name: str, *, unsure: bool = False) -> None:
    """Delete a VM, to the end even if the caller is cancelled. Never raises over a server error.

    ``unsure`` is for a create whose answer is unknown. The server may still be working on it, so
    a name that it does not know yet is tried once more.
    """

    async def delete(name: str) -> None:
        try:
            await cove.vms.delete(name, timeout=ANSWER_TIMEOUT_S)
        except NotFoundError:
            if not unsure:
                raise
            await _sleep(_LATE_CREATE_S)
            await cove.vms.delete(name, timeout=ANSWER_TIMEOUT_S)

    await _finish(_quietly(delete, name, "delete"))


async def stop_vm(cove: AsyncCoveClient, name: str) -> None:
    """Stop a VM, as :func:`delete_vm` deletes one, and wait until it has stopped."""
    await _finish(_quietly(lambda name: _stop(cove, name), name, "stop"))


async def _stop(cove: AsyncCoveClient, name: str) -> None:
    try:
        await cove.vms.stop(name, timeout=ANSWER_TIMEOUT_S)
    except ConflictError:  # it may be in the middle of its start
        await _wait(cove, name, _SETTLED, ANSWER_TIMEOUT_S)
        await cove.vms.stop(name, timeout=ANSWER_TIMEOUT_S)
    if await _wait(cove, name, ("stopped", "failed", "deleted"), ANSWER_TIMEOUT_S) == "failed":
        raise CoveError(f"VM {name} has failed")


async def _quietly(call: Callable[[str], Awaitable[None]], name: str, verb: str) -> None:
    try:
        await when_free(lambda: call(name), unavailable=True)
        logger.info("Asked Cove to %s VM %s", verb, name)
    except NotFoundError:
        pass
    except CoveError as exc:
        logger.warning("could not %s Cove VM %s (%s); its expiry still applies", verb, name, exc)


async def _finish(work: Awaitable[None]) -> None:
    task = asyncio.ensure_future(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait({task})
        raise


async def _wait(
    cove: AsyncCoveClient,
    name: str,
    states: tuple[str, ...],
    timeout: float,
    deadline: float | None = None,
) -> str:
    """Poll until the VM is in one of ``states``, whatever the connection does.

    With a ``deadline``, these are the last looks of a wait of ``timeout`` seconds that ends then.
    """
    if deadline is None:
        deadline = time.monotonic() + timeout
    while True:
        try:
            look = min(15.0, max(1.0, deadline - time.monotonic()))
            state = str((await cove.vms.get(name, timeout=look)).state)
            if state in states:
                return state
            problem = f"it is {state}"
        except (CoveConnectionError, RateLimitError, UnavailableError) as exc:
            problem = str(exc)
        if time.monotonic() + 1.0 > deadline:
            raise NotReady(f"VM {name} was not ready after {timeout:g} seconds ({problem})")
        await _sleep(1.0)
