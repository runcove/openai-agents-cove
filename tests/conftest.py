from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any, Self

import pytest
from cove_sdk import AsyncCoveClient
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, _vm

NO_WAKE = (
    "the VM's maximum lifetime is over, so Cove would delete it, with its disk, within about a "
    "minute of waking it. To keep it, first run "
    "`cove expiry mine set --max-lifetime <duration, or never>`"
)
"""What Cove says of a hibernated VM that it will not wake."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def server() -> AsyncIterator[StandInCove]:
    async with StandInCove() as server:
        yield server


@pytest.fixture
def client(server: StandInCove) -> CoveSandboxClient:
    return CoveSandboxClient(server.client())


class Download:
    """A file whose stated size need not be true. It counts what was taken from it."""

    def __init__(self, chunks: list[bytes], size: int | None = None) -> None:
        self.size = sum(map(len, chunks)) if size is None else size
        self.taken = 0
        self._chunks = chunks

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        pass

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.taken += len(chunk)
            yield chunk

    async def read(self) -> bytes:
        return b"".join([chunk async for chunk in self])


@pytest.fixture
def downloads(server: StandInCove, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Download]:
    """Make every download give these chunks, and state this size."""

    def give(chunks: list[bytes], size: int | None = None) -> Download:
        download = Download(chunks, size)

        def answer(*_: Any, **__: Any) -> Download:
            return download

        some = AsyncCoveClient("https://stand-in.invalid", token="x")
        monkeypatch.setattr(type(some.vms.files), "download", answer)
        return download

    return give


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The adapter's waits, in seconds, taken without waiting."""
    taken: list[float] = []

    async def note(seconds: float) -> None:
        taken.append(seconds)

    monkeypatch.setattr(_vm, "_sleep", note)
    return taken
