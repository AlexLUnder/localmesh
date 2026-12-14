"""scripts/measure_gpu_queue.py scores the intervals shown against the real times (D12), on canned data."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_gpu_queue.py"
_spec = importlib.util.spec_from_file_location("measure_gpu_queue", SCRIPT)
mgq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mgq)


def _job(i: int, took, low=120, high=180, state="completed", estimate=True):
    return {"id": f"video_{i}", "kind": "video", "state": state, "took_s": took,
            "estimate": {"low_s": low, "high_s": high, "samples": 9, "covers": "render"} if estimate else None}


def test_eight_of_ten_inside_meets_the_target() -> None:
    jobs = [_job(i, 150) for i in range(8)] + [_job(8, 181), _job(9, 119)]
    r = mgq.score(jobs, 10)
    assert (r["inside"], r["n"], r["met"]) == (8, 10, True)
    lines: list[str] = []
    mgq.report(r, 10, out=lines.append)
    assert lines[-1] == "GPU queue: 8/10 real times inside the interval shown (target 8/10) -> MET"


def test_seven_of_ten_does_not_and_bounds_count_as_inside() -> None:
    jobs = [_job(0, 120), _job(1, 180)] + [_job(i, 150) for i in range(2, 7)] + [_job(i, 400) for i in range(7, 10)]
    r = mgq.score(jobs, 10)
    assert (r["inside"], r["n"], r["met"]) == (7, 10, False)


def test_jobs_without_an_interval_or_a_real_time_are_listed_not_scored() -> None:
    jobs = [_job(0, None, state="failed"), _job(1, 150, estimate=False), _job(2, None, state="cancelled")]
    jobs += [_job(i, 150) for i in range(3, 13)]
    r = mgq.score(jobs, 10)
    assert (r["inside"], r["n"], r["met"]) == (10, 10, True)
    assert [why for _, why in r["skipped"]] == ["failed: no real time",
                                                "no interval shown (fewer than 5 comparable jobs)",
                                                "cancelled: no real time"]


def test_too_few_scorable_jobs_never_meet_the_target() -> None:
    r = mgq.score([_job(i, 150) for i in range(6)], 10)
    assert (r["inside"], r["n"], r["met"]) == (6, 6, False)
    lines: list[str] = []
    mgq.report(r, 10, out=lines.append)
    assert "only 6 scorable" in lines[-1] and lines[-1].endswith("NOT MET")


def test_only_the_newest_scorable_jobs_count() -> None:
    jobs = [_job(i, 150) for i in range(10)] + [_job(i, 999) for i in range(10, 20)]  # newest first
    assert mgq.score(jobs, 10)["inside"] == 10


class _Node:
    """The node as the script sees it: a POST the server accepted, then a Ctrl-C before the script read the answer."""

    def __init__(self, delete_code: int = 200) -> None:
        self.delete_code = delete_code
        self.posts: list[str] = []
        self.deleted: list[str] = []
        self.status = "in_progress"

    def post(self, path, **kw):
        self.posts.append(path)
        if path.endswith("/cancel"):
            self.status = "cancelled"
            return {"status": "stop_requested"}
        return {"id": "music_1", "status": "queued", "estimate": None}

    def get(self, path, **kw):
        return {"id": "music_1", "status": self.status, "library_id": "music_1"}

    def delete(self, path):
        self.deleted.append(path)
        return self.delete_code


def test_a_ctrl_c_during_the_submit_still_records_the_job_and_cleanup_deletes_it() -> None:
    import signal
    import threading

    import pytest

    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signals need the main thread")
    node = _Node()
    runner = mgq.Runner(node, "music", timeout=5, log=lambda m: None)
    real_post = node.post

    def post_then_ctrl_c(path, **kw):
        answer = real_post(path, **kw)
        signal.raise_signal(signal.SIGINT)  # the server accepted it; Ctrl-C lands before the answer is read
        return answer

    node.post = post_then_ctrl_c
    with pytest.raises(KeyboardInterrupt):
        runner.run(1)
    assert runner.job_ids == ["music_1"] and runner.active == "music_1"  # recorded although Ctrl-C came first
    node.post = real_post
    runner.cleanup()
    assert "/api/jobs/music/music_1/cancel" in node.posts and node.deleted == ["/api/library/music_1"]
    assert runner.cleaned is True


def test_cleanup_is_not_reported_as_done_when_an_item_could_not_be_deleted() -> None:
    node = _Node(delete_code=500)
    runner = mgq.Runner(node, "music", timeout=5, log=lambda m: None)
    runner.job_ids = ["music_1"]
    runner.cleanup()
    assert runner.cleaned is False
    runner.node = _Node(delete_code=404)  # nothing filed under that id: nothing left behind
    runner.cleanup()
    assert runner.cleaned is True
