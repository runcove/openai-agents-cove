"""Commands that outlive the call that started them, for ``exec_command`` and ``write_stdin``."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import aclosing

from cove_sdk import CoveError, ExecError, ExecEvent, ExecExit, ExecPaused, ExecStderr, ExecStdout

UNREAD_LIMIT = 4 * 1024 * 1024
"""Output kept for a command nobody is reading. Past this the oldest goes, with a note."""

_DROPPED = b"[older output dropped]\n"


class BackgroundCommand:
    """One running command and the output not read yet. Closing its stream stops the command."""

    def __init__(self, events: AsyncGenerator[ExecEvent, None]) -> None:
        self.chunks: deque[bytes] = deque()
        self.lock = asyncio.Lock()
        self.notify = asyncio.Event()
        self.done = asyncio.Event()
        self.exit_code: int | None = None
        self.error: CoveError | None = None
        self.last_used = time.monotonic()
        self._task = asyncio.create_task(self._pump(events))

    async def _pump(self, events: AsyncGenerator[ExecEvent, None]) -> None:
        try:
            async with aclosing(events):
                async for event in events:
                    if isinstance(event, (ExecStdout, ExecStderr)):
                        await self._add(event.data.encode())
                    elif isinstance(event, ExecExit):
                        self.exit_code = event.code
                        return
                    elif isinstance(event, ExecError):
                        raise CoveError(event.error)
                    elif isinstance(event, ExecPaused):
                        raise CoveError(f"the VM is no longer running ({event.new_state})")
            raise CoveError("the server closed the command's output early")
        except CoveError as exc:
            self.error = exc
        finally:
            self.done.set()
            self.notify.set()

    async def _add(self, data: bytes) -> None:
        async with self.lock:
            self.chunks.append(data)
            size = sum(map(len, self.chunks)) if len(self.chunks) % 64 == 0 else 0
            if size > UNREAD_LIMIT:
                while size > UNREAD_LIMIT // 2:
                    size -= len(self.chunks.popleft())
                self.chunks.appendleft(_DROPPED)
        self.notify.set()

    async def stop(self) -> None:
        self._task.cancel()
        await asyncio.wait({self._task})
