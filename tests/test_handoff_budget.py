from localmesh.orchestrator.handoff import HandoffPacket
from localmesh.registry.catalog import SpecialistRole


def test_long_goal_never_drops_task_or_artifacts_and_omits_base64():
    packet = HandoffPacket(
        original_goal="G" * 3300 + " FINAL-REQUIREMENT",
        token_budget=600,
        compressed_context="previous step summary " * 40,
        artifacts={"coder_chart": "data:image/png;base64," + "A" * 8000, "coder_code": "print(42)"},
    )
    rendered = packet.render_for_specialist(SpecialistRole.WRITER)
    assert len(rendered) <= 600 * 4
    assert "YOUR TASK (WRITER)" in rendered
    assert "print(42)" in rendered
    assert "AAAAAAAA" not in rendered
    assert "FINAL-REQUIREMENT" in rendered  # tail of the goal survives middle-trimming
