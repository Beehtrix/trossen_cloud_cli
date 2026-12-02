"""Resolve dataset/model identifiers (UUID or <user>/<name>)."""

from __future__ import annotations

from typing import Any

from .api_client import ApiClient, ApiError


def is_user_name_format(identifier: str) -> bool:
    """
    Check if identifier is in <user>/<name> format.
    """
    return "/" in identifier and not identifier.startswith("/")


def _parse_user_name(identifier: str) -> tuple[str, str]:
    """
    Split a <user>/<name> identifier into its parts.

    :raises ApiError: If the identifier is not exactly two non-empty segments.
    """
    username, sep, name = identifier.partition("/")
    if not sep or not username or not name or "/" in name:
        raise ApiError(404, "Resource not found")
    return username, name


async def _list_page(
    client: ApiClient, path: str, *, limit: int, offset: int
) -> tuple[list[dict[str, Any]], int | None]:
    """
    Fetch one page from a list endpoint and normalize the response shape.
    """
    response = await client.get(path, params={"limit": limit, "offset": offset})
    if isinstance(response, list):
        return response, None
    return response.get("items", []), response.get("total")


async def _resolve_user_id(client: ApiClient, username: str) -> str:
    """
    Resolve a username to the backend user UUID.

    Prefer ``GET /users/me`` when the caller is that user. Otherwise discover
    ``user_id`` from a public catalog entry that exposes ``username``.
    """
    me = await client.get("/users/me")
    if me.get("username") == username:
        user_id = me.get("id") or me.get("user_id")
        if user_id:
            return user_id

    for catalog in ("/datasets/", "/models/"):
        offset = 0
        limit = 100
        while True:
            items, total = await _list_page(client, catalog, limit=limit, offset=offset)
            for item in items:
                if item.get("username") == username and item.get("user_id"):
                    return item["user_id"]
            if len(items) < limit:
                break
            offset += limit
            if total is not None and offset >= total:
                break

    raise ApiError(404, "Resource not found")


async def _find_named_resource(
    client: ApiClient, collection_path: str, name: str
) -> dict[str, Any] | None:
    """
    Page through a per-user collection and return the item with the given name.
    """
    offset = 0
    limit = 100
    while True:
        items, total = await _list_page(client, collection_path, limit=limit, offset=offset)
        for item in items:
            if item.get("name") == name:
                return item
        if len(items) < limit:
            return None
        offset += limit
        if total is not None and offset >= total:
            return None


async def resolve_owned_resource(
    client: ApiClient,
    identifier: str,
    *,
    detail_prefix: str,
    user_collection_template: str,
) -> dict[str, Any]:
    """
    Resolve a UUID or <user>/<name> identifier to a resource detail payload.

    UUID identifiers use ``GET {detail_prefix}/{id}``. The <user>/<name> form
    resolves the username to a user UUID, lists
    ``user_collection_template.format(user_id=...)``, matches on ``name``, then
    fetches the detail route by id.
    """
    if not is_user_name_format(identifier):
        return await client.get(f"{detail_prefix}/{identifier}")

    username, name = _parse_user_name(identifier)
    user_id = await _resolve_user_id(client, username)
    match = await _find_named_resource(
        client, user_collection_template.format(user_id=user_id), name
    )
    if match is None or not match.get("id"):
        raise ApiError(404, "Resource not found")
    return await client.get(f"{detail_prefix}/{match['id']}")
