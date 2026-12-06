"""Recent turns reach the model in full; older ones become summaries when the memory budget is full."""

from __future__ import annotations

from localmesh.orchestrator.memory import MAX_TURN_TEXT_CHARS, ConversationMemory

GAME = ("<!DOCTYPE html><html><body><script>" + "const filler = 1;\n" * 40
        + "const PLAYER_COLOR = '#ff8800';</script></body></html>")


def test_a_follow_up_sees_the_previous_answer_not_a_summary() -> None:
    mem = ConversationMemory(max_history_chars=20000, max_turns=10)
    long_answer = "Ecco la ricetta completa. " + "Passaggio dettagliato. " * 40 + "Ingrediente segreto: zafferano."
    mem.record_turn("s", "Dammi una ricetta di risotto", long_answer)
    prompt = mem.build_enriched_prompt("s", "Quale era l'ingrediente segreto?")
    assert "Ingrediente segreto: zafferano." in prompt  # beyond the old 260-character summary


def test_older_turns_become_summaries_when_the_full_texts_do_not_fit() -> None:
    mem = ConversationMemory(max_history_chars=2500, max_turns=10)
    for i in range(4):
        mem.record_turn("s", f"domanda {i}", f"RISPOSTA-{i} " + "x" * 900 + f" FINE-{i}")
    prompt = mem.build_enriched_prompt("s", "e quindi?")
    assert "FINE-3" in prompt and "FINE-2" in prompt  # the two most recent fit in full
    assert "FINE-0" not in prompt and "domanda 0" in prompt  # the oldest is there as its summary
    assert prompt.index("domanda 0") < prompt.index("domanda 3")  # chronological order kept
    info = mem.compaction_info("s")
    assert info["used_chars"] <= 2500 and info["context_pct"] <= 100


def test_edit_follow_up_does_not_carry_the_code_twice() -> None:
    mem = ConversationMemory(max_history_chars=20000)
    mem.record_turn("s", "Crea un gioco in HTML", f"```html\n{GAME}\n```")
    prompt = mem.build_enriched_prompt("s", "cambia il colore del giocatore in blu")
    assert prompt.count("PLAYER_COLOR") == 1  # in PREVIOUS CODE TO MODIFY only


def test_huge_answers_and_inline_images_are_trimmed() -> None:
    mem = ConversationMemory(max_history_chars=60000)
    img = "data:image/png;base64," + "A" * 5000
    mem.record_turn("s", "grafico", f"Ecco: ![c]({img}) " + "y" * (MAX_TURN_TEXT_CHARS * 2))
    turn = mem._sessions["s"].turns[-1]
    assert "base64" not in turn.assistant_full and len(turn.assistant_full) <= MAX_TURN_TEXT_CHARS + 40
