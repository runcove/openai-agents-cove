"""How much of a VM's files is read into the memory of the program that runs the agent."""

from __future__ import annotations

import io
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents.sandbox.errors import WorkspaceArchiveReadError
from agents.sandbox.session import SandboxSession
from agents.sandbox.snapshot import LocalSnapshotSpec, NoopSnapshotSpec
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, CoveSandboxClientOptions

pytestmark = pytest.mark.anyio


async def start(client: CoveSandboxClient, **limits: Any) -> SandboxSession:
    session = await client.create(
        options=CoveSandboxClientOptions(**limits), snapshot=NoopSnapshotSpec()
    )
    await session.start()
    return session


def archive(*members: tuple[tarfile.TarInfo, bytes]) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as target:
        for member, data in members:
            target.addfile(member, io.BytesIO(data))
    return raw.getvalue()


def file(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
    member = tarfile.TarInfo(f"workspace/./{name}")
    member.size = len(data)
    return member, data


async def test_a_file_is_read_up_to_the_limit(client: CoveSandboxClient) -> None:
    session = await start(client, max_file_bytes=1000)
    await session.exec("head -c 1000 /dev/zero > most; head -c 1001 /dev/zero > more")
    assert (await session.read(Path("most"))).read() == bytes(1000)
    with pytest.raises(WorkspaceArchiveReadError, match=r"more.*1000 bytes.*max_file_bytes") as no:
        await session.read(Path("more"))
    assert no.value.retryable is False
    assert await session.read_bounded(Path("more"), max_bytes=10) == bytes(10)


@pytest.mark.parametrize(("stated", "taken"), [(3, 1100), (5000, 0)])
async def test_a_wrong_size_does_not_get_a_file_past_the_limit(
    client: CoveSandboxClient, downloads: Callable[..., Any], stated: int, taken: int
) -> None:
    session = await start(client, max_file_bytes=1000)
    download = downloads([b"secret" + bytes(94)] * 50, stated)
    with pytest.raises(WorkspaceArchiveReadError, match="max_file_bytes") as caught:
        await session.read(Path("file"))
    assert download.taken == taken
    assert "secret" not in f"{caught.value} {caught.value.context}"


async def test_hard_links_count_in_full(client: CoveSandboxClient) -> None:
    session = await start(client)
    await session.exec("head -c 100000 /dev/zero > file; for n in $(seq 30); do ln file $n; done")
    options = session.state.options  # type: ignore[attr-defined]
    size = len((await session.persist_workspace()).read())
    assert size > 31 * 100_000
    options["max_workspace_bytes"] = size
    assert len((await session.persist_workspace()).read()) == size
    options["max_workspace_bytes"] = size - 1
    with pytest.raises(WorkspaceArchiveReadError, match=f"{size - 1} bytes.*max_workspace_bytes"):
        await session.persist_workspace()


async def test_a_large_archive_is_not_read_to_its_end(
    client: CoveSandboxClient, downloads: Callable[..., Any]
) -> None:
    session = await start(client, max_workspace_bytes=1000)
    download = downloads([bytes(100)] * 50, 3)
    with pytest.raises(WorkspaceArchiveReadError, match="max_workspace_bytes"):
        await session.persist_workspace()
    assert download.taken == 1100


async def test_a_file_longer_than_its_data_counts_in_full(
    client: CoveSandboxClient, downloads: Callable[..., Any]
) -> None:
    """A sparse file: its header states no data, and a length of 2 MB in another place."""
    member = tarfile.TarInfo("workspace/./sparse")
    member.type = tarfile.GNUTYPE_SPARSE
    header = bytearray(member.tobuf(tarfile.GNU_FORMAT))
    header[483:495] = b"%011o\0" % 2_000_000
    header[148:156] = b" " * 8
    header[148:156] = b"%06o\0 " % sum(header)
    session = await start(client, max_workspace_bytes=1_000_000)
    downloads([bytes(header) + bytes(1024)])
    with pytest.raises(WorkspaceArchiveReadError, match="max_workspace_bytes"):
        await session.persist_workspace()


async def test_an_archive_that_ends_too_early_or_is_compressed_is_refused(
    client: CoveSandboxClient, downloads: Callable[..., Any]
) -> None:
    session = await start(client)
    whole = archive(file("a", bytes(5000)))
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as target:
        target.addfile(*(file("a", b"")[0],))
    for data in (whole[:2000], packed.getvalue()):
        downloads([data])
        with pytest.raises(WorkspaceArchiveReadError) as caught:
            await session.persist_workspace()
        assert "unusable archive" in str(caught.value.context["reason"])


async def test_a_refused_save_keeps_the_vm_and_can_be_made_up_for(
    server: StandInCove,
    client: CoveSandboxClient,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await client.create(
        options=CoveSandboxClientOptions(max_workspace_bytes=200_000),
        snapshot=LocalSnapshotSpec(base_path=tmp_path),
    )
    with pytest.raises(WorkspaceArchiveReadError, match="max_workspace_bytes"):
        async with session:
            await session.exec("head -c 100000 /dev/zero > file; ln file one; ln file two")
    (vm,) = server.vms.values()
    assert vm.state == "stopped" and not server.deleted and not list(tmp_path.iterdir())
    assert vm.name in caplog.text and "raise max_workspace_bytes" in caplog.text
    session.state.options["max_workspace_bytes"] = 400_000  # type: ignore[attr-defined]
    async with await client.resume(session.state) as again:
        assert (await again.exec("cat two | wc -c")).stdout.strip() == b"100000"
    assert server.deleted == [vm.name] and len(list(tmp_path.iterdir())) == 1
