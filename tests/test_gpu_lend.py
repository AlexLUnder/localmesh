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


# -- review of #200: the park lock, retried removals, safe removal, atomic publish, restart notice ----------


def _parked(lock):
    gov, leases, t, log, clock = make(lock, default_idle_release_s=600)
    clock.t += 601
    gov.tick()
    assert gov.parked and gov.holder is None
    return gov, leases, t, log, clock


def test_parking_holds_a_lock_so_the_turn_guard_leaves_the_chat_model_stopped(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = _parked(lock)
    assert lock.read_text() == gov.park_owner and gov.park_owner.startswith("localmesh-park-")
    assert gov.foreign_lock() is None  # our own: the governor keeps working
    clock.t += 3600
    gov.tick()
    assert lock.read_text() == gov.park_owner and gov.parked  # still parked, still held
    with gov.lease("flux"):  # the next job takes the card: the park lock goes before it runs
        assert not lock.exists() and not gov.parked and gov.holder == "flux"


def test_a_chat_model_restarted_while_parked_is_noticed_by_tick(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = _parked(lock)
    t["llm"].loaded = True  # the node's guard (or the user) started it again
    gov.tick()
    assert gov.holder == "llm" and not gov.parked and not lock.exists()


def test_a_switch_from_nobody_stops_a_chat_model_that_came_back(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = _parked(lock)
    t["llm"].loaded = True  # came back between two ticks
    log.clear()
    with gov.lease("flux"):
        assert log == ["release llm", "prepare flux"] and not t["llm"].loaded  # never both on the card
    assert gov.history[-1]["from"] == "llm" and not lock.exists()


def test_park_takes_the_lock_once_another_holder_lets_go(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock, default_idle_release_s=600)
    lock.write_text("living-table-render-3")  # a governed worker's lock (not foreign): parking goes ahead
    clock.t += 601
    gov.tick()
    assert gov.parked and not gov.park_lock and lock.read_text() == "living-table-render-3"
    lock.unlink()
    gov.tick()
    assert gov.park_lock and lock.read_text() == gov.park_owner


def test_a_stale_park_lock_is_removed_at_start_and_a_foreign_one_is_kept(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    lock.write_text("localmesh-park-1")
    make(lock)
    assert not lock.exists()
    lock.write_text("other-app-park")
    make(lock)
    assert lock.read_text() == "other-app-park"


def test_a_lock_removal_that_fails_is_retried(tmp_path, monkeypatch) -> None:
    import os

    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    lease = leases.acquire("blender", ttl_s=100)
    real = os.rename

    def busy(*a, **k):  # Windows: another process has the file open
        raise PermissionError("in use")

    monkeypatch.setattr(os, "rename", busy)
    leases.release(lease["lease_id"])
    assert lock.read_text() == LEASE_LOCK_PREFIX + lease["lease_id"]
    leases.reap()  # still open elsewhere
    assert lock.exists() and gov.lockfile.pending
    monkeypatch.setattr(os, "rename", real)
    leases.reap()
    assert not lock.exists() and not gov.lockfile.pending
    # the governor's own check retries too, and stops once the file is not ours any more
    lease = leases.acquire("blender", ttl_s=100)
    monkeypatch.setattr(os, "rename", busy)
    leases.release(lease["lease_id"])
    monkeypatch.setattr(os, "rename", real)
    lock.write_text("other-app-1")  # somebody replaced it meanwhile
    gov.tick()
    assert lock.read_text() == "other-app-1" and not gov.lockfile.pending


def test_removal_never_deletes_a_lock_that_replaced_ours(tmp_path, monkeypatch) -> None:
    import os

    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    lease = leases.acquire("blender", ttl_s=100)
    real = os.rename
    calls = {"n": 0}

    def racy(src, dst, *a, **k):
        if str(src) == str(lock) and calls["n"] == 0:
            calls["n"] += 1
            lock.write_text("other-app-1")  # a writer without exclusive create replaced ours after our read
            real(src, dst, *a, **k)
            lock.write_text("other-app-2")  # and another one took the free path before ours went back
            return
        real(src, dst, *a, **k)

    monkeypatch.setattr(os, "rename", racy)
    leases.release(lease["lease_id"])
    assert lock.read_text() == "other-app-2"  # never overwritten
    assert len(gov.lockfile.aside) == 1  # other-app-1 waits aside to be put back
    gov.tick()
    assert lock.read_text() == "other-app-2"
    lock.unlink()  # other-app-2 lets go
    gov.tick()
    assert lock.read_text() == "other-app-1" and not gov.lockfile.aside
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gpu.lock"]  # no temp file left behind


def test_the_lock_is_published_with_its_content_or_not_at_all(tmp_path, monkeypatch) -> None:
    import builtins
    import os

    from localmesh.runtime.gpu_governor import GpuLockFile

    lock = tmp_path / "gpu.lock"
    lf = GpuLockFile(str(lock), lambda m: None)
    real_open = builtins.open

    def crash(path, mode="r", *a, **k):  # the process dies while it writes the name
        if "x" in mode:
            raise OSError("disk full")
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", crash)
    assert not lf.take("localmesh-lease-1") and not lock.exists()
    monkeypatch.setattr(builtins, "open", real_open)
    assert lf.take("localmesh-lease-1") and lock.read_text() == "localmesh-lease-1"
    assert not lf.take("localmesh-lease-2") and lock.read_text() == "localmesh-lease-1"  # exclusive
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gpu.lock"]
    assert lf.drop("localmesh-lease-1") and not lock.exists()

    def no_links(*a, **k):  # a file system without hard links: exclusive create plus write
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(os, "link", no_links)
    assert lf.take("localmesh-lease-3") and lock.read_text() == "localmesh-lease-3"
    assert not lf.take("localmesh-lease-4")
    assert lf.drop("localmesh-lease-3") and not lock.exists()


def test_an_old_empty_lock_is_removed_at_start_but_not_a_fresh_one(tmp_path) -> None:
    import os

    lock = tmp_path / "gpu.lock"
    lock.write_text("")
    make(lock)
    assert lock.exists()  # might be a writer between its create and its write
    old = time.time() - 11 * 60
    os.utime(lock, (old, old))
    make(lock)
    assert not lock.exists()
    lock.write_text("other-app")
    os.utime(lock, (old, old))
    make(lock)
    assert lock.read_text() == "other-app"


def test_a_lend_cut_by_a_restart_is_told_once(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    lock.write_text(LEASE_LOCK_PREFIX + "cafe")
    gov, leases, *_ = make(lock)
    assert not lock.exists()
    lend = GpuLend(leases, background=False)
    first = lend.status()
    assert first["state"] == "idle" and first["interrupted_at"] > 0
    assert "interrupted_at" not in lend.status()
    gov2, leases2, *_ = make(lock)  # a clean start says nothing
    assert "interrupted_at" not in GpuLend(leases2, background=False).status()


def test_a_put_back_lock_is_never_put_back_twice_when_its_spare_name_cannot_be_removed(tmp_path, monkeypatch) -> None:
    """Re-check of #200: after the set-aside lock is linked back, a failed delete of the spare name must not keep it
    'aside', or a lock its owner released later would be put back by a retry and stay there for good."""
    import os

    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = make(lock)
    lf = gov.lockfile
    spare = tmp_path / ".gpu.lock.drop-test"
    spare.write_text("other-app")
    lf.aside.add(str(spare))
    real = os.remove

    def busy(path, *a, **k):
        if str(path) == str(spare):
            raise PermissionError("in use")
        real(path, *a, **k)

    monkeypatch.setattr(os, "remove", busy)
    lf.retry()
    assert lock.read_text() == "other-app" and not lf.aside
    monkeypatch.setattr(os, "remove", real)
    lock.unlink()  # the owner lets go
    lf.retry()
    assert not lock.exists()  # never brought back


def test_close_removes_our_park_and_lease_locks_but_no_other(tmp_path) -> None:
    lock = tmp_path / "gpu.lock"
    gov, leases, t, log, clock = _parked(lock)
    assert lock.read_text() == gov.park_owner
    gov.close()
    assert not lock.exists()
    gov2, leases2, *_ = make(lock)
    lease = leases2.acquire("blender", ttl_s=100)
    assert lock.read_text() == LEASE_LOCK_PREFIX + lease["lease_id"]
    leases2.close()
    assert not lock.exists()
    lock.write_text("other-app")
    gov3, leases3, *_ = make(lock)
    leases3.close()
    gov3.close()
    assert lock.read_text() == "other-app"
