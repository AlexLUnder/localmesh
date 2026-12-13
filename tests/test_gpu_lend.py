"""Lending the GPU to another app (#197): the shared lock file, self-renewing leases, the owner's routes."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.devices import DeviceTokens
from localmesh.runtime.gpu_governor import (LEASE_LOCK_PREFIX, ExternalLeases, ExternalProgramTenant, GpuGovernor,
                                            GpuLend)

from test_gpu_governor import Clock, FakeTenant  # tests/ is on sys.path (rootdir conftest)


def make(lock=None, **kw):
    log: list[str] = []
    clock = Clock()
    tenants = {"llm": FakeTenant("llm", log, loaded=True), "flux": FakeTenant("flux", log),
               "external": ExternalProgramTenant()}
    gov = GpuGovernor(tenants, "llm", min_default_s=0, quiet_s=0, idle_release_s=60, clock=clock,
                      log=lambda m: None, background=False, lock_path=str(lock) if lock else None, **kw)
    leases = ExternalLeases(gov, clock=clock, wall=lambda: 1_700_000_000.0 + clock.t, background=False)
    return gov, leases, tenants, log, clock


# -- the shared GPU lock file -----------------------------------------------------------------------------


def test_a_lease_writes_the_lock_and_removes_it_on_release(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, *_ = make(lock)
    lease = leases.acquire("blender", ttl_s=100)
    assert lock.read_text() == LEASE_LOCK_PREFIX + lease["lease_id"] and lease["lock"]
    assert gov.foreign_lock() is None  # our own lock: the governor keeps working (it does not freeze itself)
    assert leases.release(lease["lease_id"])
    assert not lock.exists()


def test_an_expired_lease_removes_its_lock(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    leases.acquire("render", ttl_s=100)
    clock.t += 50
    leases.reap()
    assert lock.exists()
    clock.t += 51
    leases.reap()
    assert not lock.exists() and leases.status() == []


def test_a_foreign_lock_is_never_touched(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    lock.write_text("other-app-1234")
    gov, leases, t, log, clock = make(lock)
    # the governor waits on a foreign lock as before (it starts and stops nothing), and the lease never writes
    assert gov.foreign_lock() == "other-app-1234" and not gov._may_switch_to("external")
    assert not leases._hold_lock("abc") and lock.read_text() == "other-app-1234"
    leases._drop_lock("abc")
    assert lock.read_text() == "other-app-1234"
    # the foreign program lets go; a lease starts and writes its own lock
    lock.unlink()
    lease = leases.acquire("blender", ttl_s=100)
    assert lock.read_text() == LEASE_LOCK_PREFIX + lease["lease_id"]
    lock.write_text("other-app-5678")  # somebody replaced it (a misbehaving tool): not ours any more
    leases.reap()
    assert lock.read_text() == "other-app-5678"
    leases.release(lease["lease_id"])
    assert lock.read_text() == "other-app-5678"  # not removed: it names another program


def test_a_lock_held_at_start_is_taken_once_it_is_free(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    lock.write_text("localmesh-video-99")  # a governed worker's lock (not foreign, not ours)
    lease = leases.acquire("blender", ttl_s=100)
    assert not lease["lock"] and lock.read_text() == "localmesh-video-99"
    lock.unlink()
    leases.reap()
    assert lock.read_text() == LEASE_LOCK_PREFIX + lease["lease_id"] and leases.status()[0]["lock"]


def test_a_stale_lease_lock_is_cleaned_at_start_but_no_other(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    lock.write_text(LEASE_LOCK_PREFIX + "deadbeef")  # LocalMesh crashed while lending the card
    make(lock)
    assert not lock.exists()
    for owner in ("other-app-1", "localmesh-video-3", "living-table-7", ""):
        lock.write_text(owner)
        make(lock)
        assert lock.exists() and lock.read_text() == owner


# -- self-renewing leases ("until I take it back") -------------------------------------------------------


def test_until_i_take_it_back_renews_itself_and_stops_at_the_cap(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    lend = GpuLend(leases, background=False)
    st = lend.start("blender", "until")
    assert st["state"] == "lent" and st["until_back"] and st["ends_in_s"] == ExternalLeases.MAX_HOLD_S
    # nobody renews it (the browser is closed): the server does, every check
    for _ in range(int(ExternalLeases.MAX_HOLD_S // 300) - 1):
        clock.t += 300
        leases.reap()
    assert lend.status()["state"] == "lent" and lock.exists()
    clock.t += 301
    leases.reap()
    assert lend.status()["state"] == "idle" and not lock.exists() and gov.active["external"] == 0


def test_a_timed_lend_ends_on_time_and_extend_adds_to_it() -> None:
    gov, leases, t, log, clock = make()
    lend = GpuLend(leases, background=False)
    st = lend.start("  game  ", "30m")
    assert st["program"] == "game" and st["ends_in_s"] == 1800 and not st["until_back"]
    clock.t += 1700
    leases.reap()
    assert lend.extend(1800)["ends_in_s"] == 1900
    clock.t += 1899
    leases.reap()
    assert lend.status()["state"] == "lent"
    clock.t += 2
    leases.reap()
    assert lend.status()["state"] == "idle"
    with pytest.raises(KeyError):
        lend.extend(60)


def test_a_lend_waits_for_a_running_job_and_says_so() -> None:
    gov, leases, t, log, clock = make()
    gov.acquire("llm")  # a chat is answering
    lend = GpuLend(leases)
    st = lend.start("", "1h")
    assert st["state"] == "waiting" and st["program"] == "other app"
    deadline = time.time() + 5
    while "working" not in (lend.status().get("waiting_for") or "") and time.time() < deadline:
        time.sleep(0.05)
    assert lend.status()["waiting_for"] == "llm is working on the GPU" and log == []  # never cut
    gov.release("llm")
    while lend.status()["state"] != "lent" and time.time() < deadline:
        time.sleep(0.05)
    assert lend.status()["state"] == "lent" and gov.holder == "external"
    # a chat that comes now hears who has the card and when it comes back
    assert gov._wait_reason("llm").startswith("GPU lent to other app, back at ")
    lend.stop()
    assert lend.status()["state"] == "idle"


def test_take_it_back_while_waiting_cancels_the_lend() -> None:
    gov, leases, t, log, clock = make()
    gov.acquire("llm")
    lend = GpuLend(leases)
    lend.start("render", "2h")
    time.sleep(0.2)
    lend.stop()
    gov.release("llm")
    deadline = time.time() + 5
    while lend.status()["state"] != "idle" and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    assert lend.status()["state"] == "idle" and leases.status() == [] and gov.holder == "llm"


def test_the_wait_note_reaches_a_waiting_chat() -> None:
    gov, leases, t, log, clock = make()
    GpuLend(leases, background=False).start("Blender", "1h")
    heard: list[str] = []
    th = threading.Thread(target=lambda: _try(lambda: gov.acquire("llm", timeout_s=None, notify=heard.append,
                                                                  cancel=stop)), daemon=True)
    stop = threading.Event()
    th.start()
    deadline = time.time() + 5
    while not heard and time.time() < deadline:
        time.sleep(0.05)
    stop.set()
    th.join(5)
    assert heard and heard[0].startswith("waiting for the GPU (GPU lent to Blender, back at ")


def _try(fn) -> None:
    try:
        fn()
    except Exception:
        pass


# -- release the card after chat inactivity ---------------------------------------------------------------


def test_idle_chat_model_releases_the_card_when_set() -> None:
    gov, leases, t, log, clock = make(default_idle_release_s=600)
    clock.t += 599
    gov.tick()
    assert gov.holder == "llm"
    clock.t += 2
    gov.tick()
    assert gov.holder is None and gov.parked and log == ["release llm"]
    clock.t += 3600
    gov.tick()  # parked: nobody brings the chat model back until a chat asks for it
    assert gov.holder is None
    with gov.lease("llm"):
        assert gov.holder == "llm" and not gov.parked
    gov2, *_ = make()  # off by default
    assert gov2.default_idle_release_s is None


# -- the owner's routes --------------------------------------------------------------------------------------


def test_lend_routes_owner_only(tmp_path) -> None:
    gov, leases, *_ = make(tmp_path / "gpu.lock")
    devices = DeviceTokens(tmp_path / "devices.json")
    _, phone = devices.add("Phone")  # a full device token: not the owner
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov, auth_token="owner-secret",
                     devices_path=tmp_path / "devices.json")
    c = TestClient(app)
    own = {"Authorization": "Bearer owner-secret"}
    dev = {"Authorization": f"Bearer {phone}"}
    for method, path, body in (("get", "/api/gpu/lend", None), ("post", "/api/gpu/lend", {"duration": "1h"}),
                               ("post", "/api/gpu/lend/extend", {"minutes": 30}), ("delete", "/api/gpu/lend", None),
                               ("get", "/api/gpu/settings", None), ("put", "/api/gpu/settings", {"idle_release_min": 5})):
        kw = {"json": body} if body is not None else {}
        assert getattr(c, method)(path, headers=dev, **kw).status_code == 403, (method, path)
    assert c.get("/api/gpu/lend", headers=own).json()["state"] == "idle"
    assert c.post("/api/gpu/lend", json={"duration": "3h"}, headers=own).status_code == 400
    r = c.post("/api/gpu/lend", json={"duration": "1h", "program": "Blender " * 20}, headers=own)
    assert r.status_code == 202, r.text
    deadline = time.time() + 5
    while c.get("/api/gpu/lend", headers=own).json()["state"] != "lent" and time.time() < deadline:
        time.sleep(0.05)
    st = c.get("/api/gpu/lend", headers=own).json()
    assert st["state"] == "lent" and len(st["program"]) <= 80 and st["stops"] == "llm" and st["ends_in_s"] == 3600
    assert (tmp_path / "gpu.lock").read_text().startswith(LEASE_LOCK_PREFIX)
    assert c.post("/api/gpu/lend", json={"duration": "1h"}, headers=own).status_code == 409
    assert c.post("/api/gpu/lend/extend", json={"minutes": 30}, headers=own).json()["ends_in_s"] == 5400
    assert c.delete("/api/gpu/lend", headers=own).json()["state"] == "idle"
    assert not (tmp_path / "gpu.lock").exists()
    assert c.post("/api/gpu/lend/extend", json={"minutes": 30}, headers=own).status_code == 404


def test_idle_release_setting_is_persisted(tmp_path) -> None:
    gov, *_ = make()
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov))
    assert c.get("/api/gpu/settings").json() == {"available": True, "idle_release_min": None}
    assert c.put("/api/gpu/settings", json={"idle_release_min": 0}).status_code == 400
    assert c.put("/api/gpu/settings", json={"idle_release_min": 15}).json()["idle_release_min"] == 15
    assert gov.default_idle_release_s == 900
    gov2, *_ = make()
    create_app(mock=True, db_path=tmp_path / "db.sqlite", governor=gov2)  # a restart reads it back
    assert gov2.default_idle_release_s == 900
    assert c.put("/api/gpu/settings", json={"idle_release_min": None}).json()["idle_release_min"] is None
    assert gov.default_idle_release_s is None


def test_without_the_governor_lend_is_unavailable(tmp_path) -> None:
    c = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    assert c.get("/api/gpu/lend").json() == {"available": False}
    assert c.post("/api/gpu/lend", json={"duration": "1h"}).status_code == 404
    assert c.get("/api/gpu/settings").json()["available"] is False
