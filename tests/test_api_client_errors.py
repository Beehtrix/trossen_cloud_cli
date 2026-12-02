"""Tests for ApiClient error handling of 404 and non-JSON responses."""

import httpx
import pytest

from trossen_cloud_cli.api_client import ApiClient, ApiError

BASE = "https://example.test"


def make_client(handler) -> ApiClient:
    client = ApiClient(base_url=BASE)
    client._client = httpx.AsyncClient(base_url=BASE, transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_404_surfaces_server_detail():
    client = make_client(lambda request: httpx.Response(404, json={"detail": "Dataset not found"}))
    with pytest.raises(ApiError) as exc:
        await client.get("/datasets/abc")
    assert exc.value.status_code == 404
    assert exc.value.message == "Dataset not found"


@pytest.mark.asyncio
async def test_404_prefers_detail_when_message_empty():
    client = make_client(
        lambda request: httpx.Response(
            404, json={"message": "", "detail": "Dataset xyz was not found"}
        )
    )
    with pytest.raises(ApiError) as exc:
        await client.get("/datasets/xyz")
    assert exc.value.status_code == 404
    assert exc.value.message == "Dataset xyz was not found"


@pytest.mark.asyncio
async def test_404_prefers_detail_when_message_null():
    client = make_client(
        lambda request: httpx.Response(404, json={"message": None, "detail": "Episode missing"})
    )
    with pytest.raises(ApiError) as exc:
        await client.get("/datasets/abc/episodes/1")
    assert exc.value.status_code == 404
    assert exc.value.message == "Episode missing"


@pytest.mark.asyncio
async def test_404_without_detail_keeps_generic_message():
    client = make_client(lambda request: httpx.Response(404, text="<html>nope</html>"))
    with pytest.raises(ApiError) as exc:
        await client.get("/datasets/abc")
    assert exc.value.status_code == 404
    assert exc.value.message == "Resource not found"


@pytest.mark.asyncio
async def test_non_json_success_names_url_and_hint():
    client = make_client(
        lambda request: httpx.Response(
            200, text="<!doctype html><html></html>", headers={"content-type": "text/html"}
        )
    )
    with pytest.raises(ApiError) as exc:
        await client.get("/datasets")
    assert f"{BASE}/datasets" in exc.value.message
    assert "TROSSEN_API_URL" in exc.value.message


@pytest.mark.asyncio
async def test_empty_success_body_returns_empty_dict():
    client = make_client(lambda request: httpx.Response(200))
    assert await client.get("/datasets") == {}


@pytest.mark.asyncio
async def test_json_success_is_returned():
    client = make_client(lambda request: httpx.Response(200, json={"items": []}))
    assert await client.get("/datasets") == {"items": []}
