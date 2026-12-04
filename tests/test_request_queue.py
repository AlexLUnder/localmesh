"""Per-server request queue: FIFO when the model server's slots are all busy, with a visible position."""

from __future__ import annotations

import threading
import time

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def _profile():
    return HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)


class _OneSlot(MockBackend):
    """A server with one slot that records how many requests ran at the same time."""

    def __init__(self, capacity: int = 1) -> None:
        super().__init__()
        self.capacity = capacity
        self.now = 0
        self.peak = 0
        self.order: list[str] = []
        self.gate = threading.Event()
        self._l = threading.Lock()

    def slot_capacity(self, model):
        return self.capacity

    def generate(self, model, system_prompt, user_prompt, **kw):
        with self._l:
            self.now += 1
            self.peak = max(self.peak, self.now)
            self.order.append(user_prompt)
        self.gate.wait(5)
        with self._l:
            self.now -= 1
        return super().generate(model, system_prompt, user_prompt, **{k: v for k, v in kw.items() if k == "max_tokens"})


def _coder():
    return ModelRegistry.load_default().select_best_model(SpecialistRole.CODER, _profile())


def test_requests_beyond_the_slots_wait_in_order_and_see_their_position() -> None:
    backend = _OneSlot(1)
    pool = ModelPoolManager(backend, _profile())
    coder = _coder()
    positions: dict[str, list[int]] = {"b": [], "c": []}
    threads = []
    for name in ("a", "b", "c"):
        t = threading.Thread(target=pool.generate, args=(coder, "sys", name),
                             kwargs={"on_queue": (positions[name].append if name in positions else None)})
        t.start()
        threads.append(t)
        time.sleep(0.15)  # deterministic arrival order
    assert pool.queue_depth() and sum(q["waiting"] for q in pool.queue_depth().values()) == 2
    backend.gate.set()
    for t in threads:
        t.join(10)
    assert backend.peak == 1 and backend.order == ["a", "b", "c"]
    assert positions["b"][0] == 1 and positions["c"][0] == 2
    assert positions["c"] == sorted(positions["c"], reverse=True)  # only ever moves forward
    assert positions["b"][-1] == 0 and positions["c"][-1] == 0  # told when its turn starts (label cleared)
    assert pool.queue_depth() == {}


def test_two_slots_run_two_at_once() -> None:
    backend = _OneSlot(2)
    pool = ModelPoolManager(backend, _profile())
    coder = _coder()
    threads = [threading.Thread(target=pool.generate, args=(coder, "sys", str(i))) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.4)
    backend.gate.set()
    for t in threads:
        t.join(10)
    assert backend.peak == 2


def test_cancel_while_queued_returns_without_generating() -> None:
    backend = _OneSlot(1)
    pool = ModelPoolManager(backend, _profile())
    coder = _coder()
    first = threading.Thread(target=pool.generate, args=(coder, "sys", "first"))
    first.start()
    time.sleep(0.15)
    ev = threading.Event()
    threading.Timer(0.2, ev.set).start()
    res, _ = pool.generate(coder, "sys", "second", cancel_event=ev)
    assert res.content == "" and backend.order == ["first"]
    backend.gate.set()
    first.join(10)
    assert pool.queue_depth() == {}


def test_unknown_capacity_is_not_limited() -> None:
    pool = ModelPoolManager(MockBackend(), _profile())
    res, _ = pool.generate(_coder(), "sys", "hi", max_tokens=32)
    assert res.content
