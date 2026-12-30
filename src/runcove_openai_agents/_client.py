"""The sandbox client: makes a Cove VM for each session, brings it back, and removes it."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Literal

from agents.sandbox import Manifest
from agents.sandbox.session import (
    BaseSandboxClient,
    BaseSandboxClientOptions,
    Dependencies,
    Instrumentation,
    SandboxSession,
    SandboxSessionState,
)
from agents.sandbox.snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from cove_sdk import AsyncCoveClient
from pydantic import Field, field_validator

from ._session import FILE_LIMIT, CoveSandboxSession, CoveSandboxSessionState, CoveSession
from ._vm import check_name_prefix, client_from_env, create_vm, delete_vm, revive_vm

logger = logging.getLogger(__name__)


class CoveSandboxClientOptions(BaseSandboxClientOptions):
    """What kind of VM to make. Leave a field out to take the server's default."""

    type: Literal["cove"] = "cove"
    image: str | None = None
    cpus: int | None = Field(default=None, ge=1)
    memory_mb: int | None = Field(default=None, ge=1)
    disk_size_gb: int | None = Field(default=None, ge=1)
    team: str | None = None
    """Charge the VM to this team's quota instead of the key owner's."""
    max_lifetime_secs: int = Field(default=4 * 60 * 60, ge=3600, le=315_360_000)
    """Cove deletes the VM this long after it was made, whatever happened to your program."""
    pause_on_exit: bool = False
    """Stop the VM at the end of a run instead of deleting it, so the session can be resumed."""
    name_prefix: str = "agents"
    """VMs are named ``<name_prefix>-<10 random characters>``."""
    ready_timeout_s: float = Field(default=300.0, gt=0)
    max_file_bytes: int = Field(default=FILE_LIMIT, ge=1)
    """The largest file that is read into your program's memory. A larger one is an error."""
    max_workspace_bytes: int = Field(default=FILE_LIMIT, ge=1)
    """The largest saved workspace, as a tar file with every hard link counted in full."""

    @field_validator("name_prefix")
    @classmethod
    def _valid_prefix(cls, value: str) -> str:
        check_name_prefix(value)
        return value

    def vm_request(self) -> dict[str, Any]:
        wanted = {
            "image": self.image,
            "cpus": self.cpus,
            "memory_mb": self.memory_mb,
            "disk_size_gb": self.disk_size_gb,
            "team": self.team,
        }
        return {
            **{key: value for key, value in wanted.items() if value is not None},
            "ttl_policy": {"max_lifetime_secs": self.max_lifetime_secs},
        }


class CoveSandboxClient(BaseSandboxClient[CoveSandboxClientOptions]):
    """Runs each sandbox session in a Cove VM of its own.

    Without ``cove`` it connects with ``COVE_API_URL`` and ``COVE_API_KEY`` (or
    ``COVE_API_KEY_FILE``) and closes that connection itself. A client you pass in stays yours.
    """

    backend_id = "cove"
    supports_default_options = True

    def __init__(
        self,
        cove: AsyncCoveClient | None = None,
        *,
        instrumentation: Instrumentation | None = None,
        dependencies: Dependencies | None = None,
    ) -> None:
        self._owns_cove = cove is None
        self._cove = client_from_env() if cove is None else cove
        self._instrumentation = instrumentation or Instrumentation()
        self._dependencies = dependencies

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: CoveSandboxClientOptions | None = None,
    ) -> SandboxSession:
        manifest = manifest or Manifest()
        options = options or CoveSandboxClientOptions()
        self._validate_manifest_for_create(manifest)
        session_id = uuid.uuid4()
        # Before the VM exists, so that a bad snapshot setting cannot leave one behind.
        resolved = resolve_snapshot(snapshot, str(session_id))
        vm_name = await self._new_vm(options)
        try:
            state = CoveSandboxSessionState(
                session_id=session_id,
                manifest=manifest,
                snapshot=resolved,
                vm_name=vm_name,
                options=options.model_dump(),
                pause_on_exit=options.pause_on_exit,
            )
            return self._session(state)
        except BaseException:
            await delete_vm(self._cove, vm_name)
            raise

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        if not isinstance(state, CoveSandboxSessionState):
            raise TypeError("CoveSandboxClient.resume expects a CoveSandboxSessionState")
        state.assert_path_grants_rebound()
        options = CoveSandboxClientOptions.model_validate(state.options)
        kept = await revive_vm(self._cove, state.vm_name, ready_timeout=options.ready_timeout_s)
        if not kept:
            logger.info("Cove VM %s is gone; restoring the session in a new one", state.vm_name)
            state.vm_name = await self._new_vm(options)
            state.workspace_root_ready = False
        try:
            return self._session(state, preserved=kept)
        except BaseException:
            if not kept:
                await delete_vm(self._cove, state.vm_name)
            raise

    async def delete(self, session: SandboxSession) -> SandboxSession:
        """Remove the session's VM, or stop it when the session has ``pause_on_exit``."""
        inner = session._inner
        if not isinstance(inner, CoveSandboxSession):
            raise TypeError("CoveSandboxClient.delete expects a session this client made")
        await inner.shutdown()
        return session

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return self._deserialize_session_state_payload(payload, CoveSandboxSessionState)

    async def close(self) -> None:
        if self._owns_cove:
            await self._cove.aclose()

    async def __aenter__(self) -> CoveSandboxClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _new_vm(self, options: CoveSandboxClientOptions) -> str:
        return await create_vm(
            self._cove,
            name_prefix=options.name_prefix,
            ready_timeout=options.ready_timeout_s,
            request=options.vm_request(),
        )

    def _session(
        self, state: CoveSandboxSessionState, *, preserved: bool = False
    ) -> SandboxSession:
        inner = CoveSandboxSession(state=state, cove=self._cove)
        inner._set_start_state_preserved(preserved, system=preserved)
        return CoveSession(
            inner,
            instrumentation=self._instrumentation,
            dependencies=self._resolve_dependencies(),
        )
