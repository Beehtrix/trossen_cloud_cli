"""Tests for UUID and <user>/<name> identifier resolution."""

from unittest.mock import AsyncMock

import pytest

from trossen_cloud_cli.api_client import ApiError
from trossen_cloud_cli.identifiers import (
    is_user_name_format,
    resolve_owned_resource,
)


class TestIsUserNameFormat:
    def test_accepts_user_slash_name(self):
        assert is_user_name_format("alice/demo") is True

    def test_rejects_uuid(self):
        assert is_user_name_format("abc-123") is False

    def test_rejects_absolute_path(self):
        assert is_user_name_format("/alice/demo") is False


class TestResolveOwnedResource:
    @pytest.mark.asyncio
    async def test_uuid_uses_detail_route(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value={"id": "abc-123", "name": "demo"})

        result = await resolve_owned_resource(
            client,
            "abc-123",
            detail_prefix="/datasets",
            user_collection_template="/datasets/users/{user_id}/datasets/",
        )

        assert result["id"] == "abc-123"
        client.get.assert_called_once_with("/datasets/abc-123")

    @pytest.mark.asyncio
    async def test_user_name_resolves_via_user_collection_for_self(self):
        client = AsyncMock()
        detail = {
            "id": "ds-1",
            "name": "demo",
            "username": "alice",
            "user_id": "user-1",
        }

        async def get_side_effect(path, params=None):
            if path == "/users/me":
                return {"id": "user-1", "username": "alice"}
            if path == "/datasets/users/user-1/datasets/":
                assert params == {"limit": 100, "offset": 0}
                return {"items": [{"id": "ds-1", "name": "demo"}], "total": 1}
            if path == "/datasets/ds-1":
                return detail
            raise AssertionError(f"unexpected path {path}")

        client.get = AsyncMock(side_effect=get_side_effect)

        result = await resolve_owned_resource(
            client,
            "alice/demo",
            detail_prefix="/datasets",
            user_collection_template="/datasets/users/{user_id}/datasets/",
        )

        assert result == detail
        assert client.get.await_args_list[0].args[0] == "/users/me"
        assert client.get.await_args_list[1].args[0] == "/datasets/users/user-1/datasets/"
        assert client.get.await_args_list[2].args[0] == "/datasets/ds-1"

    @pytest.mark.asyncio
    async def test_user_name_discovers_user_id_from_catalog(self):
        client = AsyncMock()
        detail = {
            "id": "m-9",
            "name": "act-base",
            "username": "trossen",
            "user_id": "user-9",
        }

        async def get_side_effect(path, params=None):
            if path == "/users/me":
                return {"id": "me-1", "username": "other"}
            if path == "/datasets/":
                return {
                    "items": [
                        {
                            "id": "ds-other",
                            "name": "x",
                            "username": "trossen",
                            "user_id": "user-9",
                        }
                    ],
                    "total": 1,
                }
            if path == "/models/users/user-9/models/":
                return {"items": [{"id": "m-9", "name": "act-base"}], "total": 1}
            if path == "/models/m-9":
                return detail
            raise AssertionError(f"unexpected path {path}")

        client.get = AsyncMock(side_effect=get_side_effect)

        result = await resolve_owned_resource(
            client,
            "trossen/act-base",
            detail_prefix="/models",
            user_collection_template="/models/users/{user_id}/models/",
        )

        assert result == detail

    @pytest.mark.asyncio
    async def test_user_name_missing_raises_404(self):
        client = AsyncMock()

        async def get_side_effect(path, params=None):
            if path == "/users/me":
                return {"id": "user-1", "username": "alice"}
            if path == "/datasets/users/user-1/datasets/":
                return {"items": [{"id": "ds-1", "name": "other"}], "total": 1}
            raise AssertionError(f"unexpected path {path}")

        client.get = AsyncMock(side_effect=get_side_effect)

        with pytest.raises(ApiError) as exc_info:
            await resolve_owned_resource(
                client,
                "alice/demo",
                detail_prefix="/datasets",
                user_collection_template="/datasets/users/{user_id}/datasets/",
            )

        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_invalid_user_name_raises_404(self):
        client = AsyncMock()
        with pytest.raises(ApiError) as exc_info:
            await resolve_owned_resource(
                client,
                "alice/demo/extra",
                detail_prefix="/datasets",
                user_collection_template="/datasets/users/{user_id}/datasets/",
            )
        assert exc_info.value.status_code == 404
        client.get.assert_not_called()
