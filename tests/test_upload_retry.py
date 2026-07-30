"""Tests that transient transport/timeout errors during a part upload are retried.

Regression cover for the bug where a slow-link WriteTimeout fell outside the retry
except-set and surfaced as an opaque, empty "Failed to upload" message.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from trossen_cloud_cli.upload import UPLOAD_MAX_RETRIES, upload_part


@pytest.fixture()
def part_file(tmp_path: Path) -> Path:
    p = tmp_path / "part.bin"
    p.write_bytes(b"a" * 100)
    return p


def _client_raising_then_ok(calls: dict, fail_times: int) -> httpx.AsyncClient:
    client = AsyncMock(spec=httpx.AsyncClient)

    async def mock_put(url, content=None, headers=None):
        calls["n"] += 1
        if content is not None:
            async for _ in content:  # drain the streaming body generator
                pass
        if calls["n"] <= fail_times:
            raise httpx.WriteTimeout("")  # empty message: the confounding case
        resp = MagicMock()
        resp.headers = {"ETag": '"etag-ok"'}
        resp.raise_for_status = MagicMock()
        return resp

    client.put = mock_put
    return client


@pytest.mark.asyncio
async def test_write_timeout_is_retried_then_succeeds(part_file: Path, monkeypatch):
    """A WriteTimeout on early attempts is retried; the part eventually uploads."""
    monkeypatch.setattr("trossen_cloud_cli.upload.asyncio.sleep", AsyncMock())
    calls = {"n": 0}
    client = _client_raising_then_ok(calls, fail_times=2)

    etag = await upload_part(
        upload_client=client,
        upload_url="https://storage.example.com/x",
        file_path=part_file,
        part_number=1,
        part_size=100,
        file_size=100,
        progress=None,
        filename="part.bin",
    )

    assert etag == '"etag-ok"'
    assert calls["n"] == 3  # 2 timeouts retried, 3rd succeeds


@pytest.mark.asyncio
async def test_persistent_write_timeout_retries_then_raises(part_file: Path, monkeypatch):
    """A persistent WriteTimeout is retried UPLOAD_MAX_RETRIES times, then re-raised (not
    silently swallowed). Before the fix it escaped on the first attempt, uncaught."""
    monkeypatch.setattr("trossen_cloud_cli.upload.asyncio.sleep", AsyncMock())
    calls = {"n": 0}
    client = _client_raising_then_ok(calls, fail_times=UPLOAD_MAX_RETRIES + 1)

    with pytest.raises(httpx.WriteTimeout):
        await upload_part(
            upload_client=client,
            upload_url="https://storage.example.com/x",
            file_path=part_file,
            part_number=1,
            part_size=100,
            file_size=100,
            progress=None,
            filename="part.bin",
        )

    assert calls["n"] == UPLOAD_MAX_RETRIES
