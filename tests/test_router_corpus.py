"""Italian/English routing corpus: guards against substring misroutes ("api" in "capire")."""

from __future__ import annotations

import pytest

from localmesh.orchestrator.memory import ConversationMemory, _is_social_reply
from localmesh.orchestrator.router import TaskRouter, detect_3d_intent, detect_diagram_intent

CODER = "coder"


@pytest.mark.parametrize(
    "prompt",
    [
        "Quali sono i migliori ristoranti a Roma?",
        "Aiutami a capire la relatività",
        "Cos'è il codice fiscale?",
        "scrivi una mail sul flusso di cassa",
        "Scrivi una guida alla stampa 3D",
        "best immersion blender",
        "Give me an explanation of photosynthesis",
    ],
)
def test_prose_requests_do_not_go_to_the_coder(prompt):
    steps = [r.value for r in TaskRouter.heuristic_plan(prompt).steps]
    assert CODER not in steps, steps
    assert not detect_3d_intent(prompt)
    assert not detect_diagram_intent(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "Crea un gioco snake in HTML",
        "Mostrami le top 5 righe del csv ordinate per prezzo",
        "Scrivi uno script python che legge un json",
        "Crea un modello 3D di una sedia low poly",
        "Disegna un diagramma di flusso del login",
        "Crea in Blender una scena con un cubo",
    ],
)
def test_code_requests_reach_the_coder(prompt):
    steps = [r.value for r in TaskRouter.heuristic_plan(prompt).steps]
    assert CODER in steps, steps


def test_3d_and_diagram_detection():
    assert detect_3d_intent("Crea un modello 3D di una sedia low poly")
    assert detect_3d_intent("Crea in Blender una scena con un cubo")
    assert detect_diagram_intent("Disegna un diagramma di flusso del login")
    assert detect_diagram_intent("fammi uno schema dell'architettura del sistema")


@pytest.mark.parametrize("reply", ["grazie!", "Grazie mille", "ok", "thanks!", "perfetto.", "👍"])
def test_social_replies_do_not_inherit_previous_task(reply):
    assert _is_social_reply(reply)


def test_action_followups_still_inherit():
    assert not _is_social_reply("aggiungi un pulsante pausa")
    assert isinstance(ConversationMemory, type)


def test_edit_followup_carries_previous_code():
    mem = ConversationMemory()
    game = "<!DOCTYPE html><html><body><canvas id='c'></canvas><script>let snake=[];</script></body></html>"
    mem.record_turn("s1", "Crea un gioco snake in HTML", f"Ecco il gioco:\n```html\n{game}\n```\nBuon divertimento")
    enriched = mem.build_enriched_prompt("s1", "aggiungi un pulsante pausa")
    assert "PREVIOUS CODE TO MODIFY" in enriched
    assert "let snake=[]" in enriched
    # Non-edit questions don't drag the code along
    assert "PREVIOUS CODE" not in mem.build_enriched_prompt("s1", "grazie!")
    assert "PREVIOUS CODE" not in mem.build_enriched_prompt("s1", "Quali sono i migliori ristoranti a Roma?")


def test_long_edit_followup_inherits_routing_intent():
    mem = ConversationMemory()
    mem.record_turn("s2", "Crea un gioco snake in HTML", "```html\n<html><body>snake</body></html>\n```")
    ctx = mem.build_routing_context("s2", "aggiungi un pulsante pausa e un contatore dei punti in alto a destra")
    assert "snake" in ctx.lower()
    steps = [r.value for r in TaskRouter.heuristic_plan(ctx).steps]
    assert CODER in steps


def test_rewind_removes_last_exchange_from_store_and_memory(tmp_path):
    from localmesh.storage.db import SessionStore

    store = SessionStore(db_path=tmp_path / "s.db")
    store.upsert_session("s9", title="t")
    for role, text in [("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")]:
        store.append_message("s9", role, text)
    assert store.remove_last_exchange("s9") == 2
    assert [m["content"] for m in store.get_session("s9")["messages"]] == ["q1", "a1"]

    mem = ConversationMemory()
    mem.record_turn("s9", "q1", "a1")
    mem.record_turn("s9", "q2", "a2")
    assert mem.drop_last_turn("s9") is True
    assert "q2" not in mem.build_enriched_prompt("s9", "next")


def _coder_prompt_for(request: str) -> str:
    from localmesh.hardware.profiler import HardwareProfiler, HardwareTier
    from localmesh.orchestrator.pipeline import CollaborationPipeline
    from localmesh.registry.catalog import ModelRegistry, SpecialistRole
    from localmesh.runtime.backend import MockBackend
    from localmesh.runtime.pool import ModelPoolManager

    prompts: dict[str, str] = {}

    class Spy(MockBackend):
        def generate(self, model, system_prompt, user_prompt, **kw):
            prompts[model.role.value] = user_prompt
            return super().generate(model, system_prompt, user_prompt, **kw)

    profile = HardwareProfiler.detect(override_tier=HardwareTier.TIER_1_CONSUMER)
    with ModelPoolManager(Spy(), profile) as pool:
        CollaborationPipeline(ModelRegistry.load_default(), profile, pool).run(
            request, explicit_roles=[SpecialistRole.CODER], use_router_model=False
        )
    return prompts["coder"]


def test_3d_blender_request_with_draw_verb_gets_only_the_blender_instruction():
    """Regression: "Disegna un modello 3d in blender di un albero" got bpy AND matplotlib instructions."""
    prompt = _coder_prompt_for("Disegna un modello 3d in blender di un albero")
    assert "Blender Python (`bpy`)" in prompt
    assert "matplotlib" not in prompt


def test_real_chart_request_still_gets_the_matplotlib_instruction():
    prompt = _coder_prompt_for("Disegna un grafico a barre delle vendite mensili")
    assert "matplotlib.pyplot" in prompt
