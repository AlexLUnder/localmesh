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
