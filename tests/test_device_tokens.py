"""One access token per device, revocable alone; only the owner manages them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens

MAIN = "main-token-123"


def test_store_keeps_only_hashes_and_revokes(tmp_path: Path) -> None:
    store = DeviceTokens(tmp_path / "devices.json")
    device, token = store.add("Telefono di Ale")
    raw = (tmp_path / "devices.json").read_text()
    assert token not in raw and "token_sha256" in raw
    assert store.match(token)["id"] == device["id"]
    assert store.match(token + "x") is None and store.match(MAIN) is None
    with pytest.raises(ValueError):
        store.add("telefono di ale")  # same name
    with pytest.raises(ValueError):
        store.add("")
    assert store.revoke(device["id"]) and store.match(token) is None
    assert not store.revoke(device["id"])


def test_a_second_process_sees_changes(tmp_path: Path) -> None:
    a, b = DeviceTokens(tmp_path / "d.json"), DeviceTokens(tmp_path / "d.json")
    device, token = a.add("Laptop")
    assert b.match(token) is not None
    a.revoke(device["id"])
    assert b.match(token) is None  # e.g. `localmesh devices revoke` while the server runs


def _app(tmp_path: Path) -> TestClient:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", auth_token=MAIN, devices_path=tmp_path / "devices.json")
    return TestClient(app)


def test_device_token_works_until_revoked(tmp_path: Path) -> None:
    client = _app(tmp_path)
    owner = {"Authorization": f"Bearer {MAIN}"}
    r = client.post("/api/devices", json={"name": "Phone"}, headers=owner)
    assert r.status_code == 200, r.text
    data = r.json()
    token = data["token"]
    assert data["link"].endswith(f"/?token={token}")
    dev = {"Authorization": f"Bearer {token}"}
    assert client.get("/health").status_code == 200
    assert client.get("/api/system", headers=dev).status_code == 200
    assert client.get("/api/system", headers={"X-LocalMesh-Token": token}).status_code == 200
    # a device cannot manage devices (also not through a local proxy)
    assert client.get("/api/devices", headers=dev).status_code == 403
    assert client.post("/api/devices", json={"name": "Evil"}, headers=dev).status_code == 403
    listed = client.get("/api/devices", headers=owner).json()["devices"]
    assert [d["name"] for d in listed] == ["Phone"] and listed[0]["last_used"]
    assert "token_sha256" not in json.dumps(listed)
    assert client.delete(f"/api/devices/{data['device']['id']}", headers=owner).status_code == 200
    assert client.get("/api/system", headers=dev).status_code == 401
    assert client.get("/api/system", headers=owner).status_code == 200  # the main token is unchanged


def test_proxied_requests_need_the_main_token(tmp_path: Path) -> None:
    client = _app(tmp_path)
    owner = {"Authorization": f"Bearer {MAIN}"}
    token = client.post("/api/devices", json={"name": "Tablet"}, headers=owner).json()["token"]
    proxied = {"Authorization": f"Bearer {token}", "X-Forwarded-For": "100.1.2.3", "Tailscale-User-Login": "x@example.com"}
    assert client.get("/api/devices", headers=proxied).status_code == 403
    assert client.get("/api/devices", headers={**owner, "X-Forwarded-For": "100.1.2.3"}).status_code == 200


def test_without_a_main_token_there_are_no_device_tokens(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", devices_path=tmp_path / "d.json"))
    assert client.get("/api/devices").json() == {"enabled": False, "devices": []}
    assert client.post("/api/devices", json={"name": "Phone"}).status_code == 400
