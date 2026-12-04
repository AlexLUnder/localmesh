"""Model selection uses the per-machine benchmark: a smaller model wins only when measured clearly better."""

from __future__ import annotations

from types import SimpleNamespace

from localmesh.hardware.profiler import GPUInfo, HardwareProfiler
from localmesh.registry.catalog import ModelRegistry, SpecialistRole


def _4090():
    return HardwareProfiler.classify(
        os_name="Windows", cpu_arch="AMD64", cpu_cores_physical=16, cpu_cores_logical=32, ram_total_gb=64.0,
        ram_available_gb=48.0,
        gpus=[GPUInfo(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_total_gb=23.99, vram_free_gb=23.0)],
    )


def _reg(results: dict[str, tuple[int, float]], downloaded: set[str]):
    reg = ModelRegistry.load_default()
    reg.availability = lambda m: m.id in downloaded
    by_file = {reg.get(mid).filename: SimpleNamespace(tasks_passed=p, tasks_total=10, write_tok_s=s, error="")
               for mid, (p, s) in results.items()}
    reg.measured = lambda m: by_file.get(m.filename)
    return reg


BIG, SMALL = "qwen3.8-27b-coder", "qwen3.5-9b-coder"


def test_largest_model_stays_without_measurements_or_with_a_small_gap() -> None:
    prof = _4090()
    for results in ({}, {BIG: (8, 100.0)}, {BIG: (8, 100.0), SMALL: (9, 150.0)}, {SMALL: (10, 150.0)}):
        reg = _reg(results, {BIG, SMALL})
        assert reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == BIG
        assert reg.selection_reason(SpecialistRole.CODER, prof) is None


def test_smaller_model_wins_when_it_passed_clearly_more_tasks() -> None:
    prof = _4090()
    reg = _reg({BIG: (6, 100.0), SMALL: (9, 150.0)}, {BIG, SMALL})
    assert reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == SMALL
    reason = reg.selection_reason(SpecialistRole.CODER, prof)
    assert "9/10 code tasks" in reason and "6/10" in reason
    # the recommended (ideal) lineup is not changed by measurements
    assert reg.select_best_model(SpecialistRole.CODER, prof).id != SMALL


def test_unusably_slow_model_is_replaced_by_a_much_faster_one_of_similar_quality() -> None:
    prof = _4090()
    reg = _reg({BIG: (10, 1.2), SMALL: (9, 14.0)}, {BIG, SMALL})
    assert reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == SMALL
    assert "tok/s" in reg.selection_reason(SpecialistRole.CODER, prof)
    slow_but_ok = _reg({BIG: (10, 4.0), SMALL: (9, 40.0)}, {BIG, SMALL})  # 4 tok/s is slow, not unusable
    assert slow_but_ok.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == BIG
    much_worse = _reg({BIG: (10, 1.2), SMALL: (5, 40.0)}, {BIG, SMALL})  # fast but clearly worse: keep quality
    assert much_worse.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == BIG


def test_code_tasks_do_not_decide_the_writer_role() -> None:
    prof = _4090()
    reg = ModelRegistry.load_default()
    writers = [m for m in reg.by_role(SpecialistRole.WRITER) if not m.opt_in]
    reg.availability = lambda m: True
    big = reg.select_best_model(SpecialistRole.WRITER, prof, prefer_available=True)
    reg.measured = lambda m: SimpleNamespace(tasks_passed=(3 if m.filename == big.filename else 10), tasks_total=10,
                                             write_tok_s=80.0, error="")
    assert len(writers) > 1 and reg.select_best_model(SpecialistRole.WRITER, prof, prefer_available=True).id == big.id


def test_a_failed_measurement_is_ignored() -> None:
    prof = _4090()
    reg = _reg({BIG: (0, 0.0), SMALL: (9, 150.0)}, {BIG, SMALL})
    by = reg.measured
    reg.measured = lambda m: (SimpleNamespace(tasks_passed=0, tasks_total=10, write_tok_s=0.0, error="RuntimeError: OOM")
                              if m.filename == reg.get(BIG).filename else by(m))
    assert reg.select_best_model(SpecialistRole.CODER, prof, prefer_available=True).id == BIG
