"""The Documents measure (docs/PLAN_1.0.md): the eval set is sound, and the runner's scorer judges canned answers the
way docs/MEASURES_DOCUMENTS.md says. One end-to-end pass through the real API (mock backend) checks the plumbing."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("measure_documents", ROOT / "scripts" / "measure_documents.py")
md = importlib.util.module_from_spec(_spec)
sys.modules["measure_documents"] = md
_spec.loader.exec_module(md)

CASES = md.load_cases()
FOLDER = md.docs_dir(CASES)
BY_ID = {c["id"]: c for c in CASES["cases"]}


# ---- the eval set ------------------------------------------------------------------------------------------------

def test_thirty_answerable_and_ten_unanswerable_cases_with_unique_ids() -> None:
    kinds = [c["kind"] for c in CASES["cases"]]
    assert kinds.count("answerable") == 30 and kinds.count("unanswerable") == 10
    assert len(BY_ID) == 40
    for c in CASES["cases"]:
        assert c["question"].strip().endswith("?")
        if c["kind"] == "answerable":
            assert c["answer_any"] and c["evidence"]
        else:
            assert "answer_any" not in c and "evidence" not in c


def test_every_expected_excerpt_occurs_in_its_file() -> None:
    for c in CASES["cases"]:
        for ev in c.get("evidence", []):
            text = (FOLDER / ev["file"]).read_text(encoding="utf-8")
            assert ev["contains"] in text, (c["id"], ev)
            # short enough to sit inside one knowledge-base chunk (800 characters, 120 of overlap)
            assert len(ev["contains"]) <= 120


def test_the_expected_answer_is_in_the_evidence() -> None:
    """Each answer key is backed by the files: one of the keys occurs in one of the evidence files (a two-document
    question whose answer is computed, like a difference, is the exception and is listed)."""
    computed = {"a30"}
    for c in CASES["cases"]:
        if c["kind"] != "answerable" or c["id"] in computed:
            continue
        texts = [md.normalize((FOLDER / ev["file"]).read_text(encoding="utf-8")) for ev in c["evidence"]]
        assert any(md.normalize(k) in t for k in c["answer_any"] for t in texts), c["id"]


def test_the_mix_has_tables_a_csv_same_name_files_and_two_document_questions() -> None:
    files = [p.as_posix() for p in md.doc_files(FOLDER)]
    assert 6 <= len(files) <= 10
    assert "2024/verbale.md" in files and "2025/verbale.md" in files
    assert (FOLDER / "2024/verbale.md").read_bytes() != (FOLDER / "2025/verbale.md").read_bytes()
    assert any(f.endswith(".csv") for f in files) and any(f.endswith(".txt") for f in files)
    assert sum("|---|" in (FOLDER / f).read_text(encoding="utf-8") for f in files if f.endswith(".md")) >= 2
    types = [c["type"] for c in CASES["cases"] if c["kind"] == "answerable"]
    assert types.count("same_name") >= 4 and types.count("two_docs") >= 2 and types.count("table") >= 4
    for c in CASES["cases"]:
        if c["type"] == "same_name":
            assert any(y in c["question"] for y in ("2024", "2025")), c["id"]
        if c["type"] == "two_docs":
            assert len({ev["file"] for ev in c["evidence"]}) == 2
    # both same-name files are the evidence of some case
    used = {ev["file"] for c in CASES["cases"] for ev in c.get("evidence", [])}
    assert set(files) <= used


def test_unanswerable_questions_are_not_answered_by_the_files() -> None:
    """A cheap guard: the specific thing asked about does not appear anywhere in the documents."""
    absent = {"u01": "email", "u03": "gufo", "u04": "pian del rovo", "u05": "nascita", "u06": "2025 e stato",
              "u08": "2026 e", "u09": "partita iva", "u10": "vendut"}
    corpus = md.normalize(" ".join((FOLDER / p).read_text(encoding="utf-8") for p in md.doc_files(FOLDER)))
    for cid, needle in absent.items():
        assert BY_ID[cid]["kind"] == "unanswerable"
        assert needle not in corpus, cid


def test_only_fictional_generic_content() -> None:
    """No e-mail address, URL or IBAN-like string in the eval set; every document says its data are invented."""
    import re

    for rel in md.doc_files(FOLDER):
        text = (FOLDER / rel).read_text(encoding="utf-8")
        assert not re.search(r"[\w.]+@[\w.]+|https?://|\bIT\d{2}[A-Z]\d{10}", text), rel
        if rel.suffix != ".csv":
            assert "inventat" in text, rel


# ---- the scorer --------------------------------------------------------------------------------------------------

HASHES = md.file_hashes(FOLDER)
SHA = {rel: sha for sha, rel in HASHES.items()}


def _row(n: int, rel: str, text: str, *, with_sha: bool = True) -> dict:
    detail = {"name": rel.rsplit("/", 1)[-1], **({"file_sha256": SHA[rel]} if with_sha else {})}
    return {"kind": "kb", "status": "ok", "cite_n": n, "label": detail["name"], "excerpt": text,
            "detail": json.dumps(detail)}


def _ex(*rows: dict) -> list:
    return md.excerpts_from_rows([{"kind": "kb", "status": "ok", "cite_n": None, "detail": "{}"}, *rows], HASHES)


def _file(rel: str) -> str:
    return (FOLDER / rel).read_text(encoding="utf-8")


def test_a_right_answer_citing_the_right_excerpt_passes() -> None:
    ex = _ex(_row(1, "listino_prezzi.md", _file("listino_prezzi.md")))
    r = md.score_case(BY_ID["a07"], "Il Faretto Airone costa 39,50 euro [1].", ex)
    assert r.passed and r.key == "39,50" and r.cited_files == ["listino_prezzi.md"]


def test_a_right_answer_without_a_citation_fails_and_says_the_excerpt_was_given() -> None:
    ex = _ex(_row(1, "listino_prezzi.md", _file("listino_prezzi.md")))
    r = md.score_case(BY_ID["a07"], "Il Faretto Airone costa 39,50 euro.", ex)
    assert not r.passed and "not cited" in r.reason and "given but not cited" in r.reason


def test_a_wrong_number_fails_even_with_the_right_citation() -> None:
    ex = _ex(_row(1, "listino_prezzi.md", _file("listino_prezzi.md")))
    r = md.score_case(BY_ID["a07"], "Costa 24,90 euro [1].", ex)
    assert not r.passed and r.reason.startswith("no acceptable answer")


def test_the_same_name_file_of_the_other_year_does_not_count() -> None:
    case = BY_ID["a15"]  # the 2025 budget
    wrong = _ex(_row(1, "2024/verbale.md", _file("2024/verbale.md")))
    assert not md.score_case(case, "Sono stati approvati 145.000 euro [1].", wrong).passed
    right = _ex(_row(1, "2024/verbale.md", _file("2024/verbale.md")), _row(2, "2025/verbale.md", _file("2025/verbale.md")))
    assert md.score_case(case, "Sono stati approvati 145.000 euro [2].", right).passed
    assert md.score_case(case, "Sono stati approvati 145000 euro [1][2].", right).passed  # thousands dot optional


def test_a_same_name_excerpt_without_a_hash_cannot_be_told_apart() -> None:
    ex = _ex(_row(1, "2025/verbale.md", _file("2025/verbale.md"), with_sha=False))
    assert ex[0].file is None
    assert not md.score_case(BY_ID["a15"], "Approvati 145.000 euro [1].", ex).passed
    # a unique name is still traced by its name
    ex = _ex(_row(1, "magazzino.csv", _file("magazzino.csv"), with_sha=False))
    assert ex[0].file == "magazzino.csv"


def test_the_excerpt_must_hold_the_expected_text() -> None:
    other_chunk = "| LG-100 | Lanterna Grillo | 3 W | 24,90 euro |"
    ex = _ex(_row(1, "listino_prezzi.md", other_chunk))
    assert not md.score_case(BY_ID["a07"], "Costa 39,50 euro [1].", ex).passed


def test_whitespace_in_the_excerpt_does_not_matter() -> None:
    ex = _ex(_row(1, "listino_prezzi.md", "| LG-220 |  Faretto Airone |\n6 W | 39,50 euro |"))
    assert md.score_case(BY_ID["a07"], "Costa 39,50 euro [1].", ex).passed


def test_a_two_document_question_needs_both_files_cited() -> None:
    case = BY_ID["a28"]
    ex = _ex(_row(1, "magazzino.csv", _file("magazzino.csv")), _row(2, "listino_prezzi.md", _file("listino_prezzi.md")))
    assert md.score_case(case, "Sullo scaffale C7 c'è il Lampione Quercia [1], che costa 129,00 euro [2].", ex).passed
    r = md.score_case(case, "Il Lampione Quercia costa 129,00 euro [2].", ex)
    assert not r.passed and "magazzino.csv" in r.reason
    assert md.score_case(case, "Costa 129 euro [1, 2].", ex).passed


def test_short_numeric_keys_match_whole_numbers_only() -> None:
    case = BY_ID["a30"]  # "3" more members in 2025
    ex = _ex(_row(1, "2024/verbale.md", _file("2024/verbale.md")), _row(2, "2025/verbale.md", _file("2025/verbale.md")))
    assert not md.score_case(case, "Nel 2023 erano 13 [1][2].", ex).passed
    assert md.score_case(case, "Erano 44 contro 41, quindi 3 in più [1][2].", ex).passed
    assert md.score_case(case, "Tre soci in più [1] [2].", ex).passed


def test_thinking_is_not_scored() -> None:
    ex = _ex(_row(1, "listino_prezzi.md", _file("listino_prezzi.md")))
    r = md.score_case(BY_ID["a07"], "<think>forse 39,50 [1]</think>Non lo so.", ex)
    assert not r.passed and r.cited == []


@pytest.mark.parametrize("answer", [
    "Il prezzo della Lanterna Gufo non è indicato nei documenti.",
    "Non risulta nei documenti forniti.",
    "Non trovo questa informazione nelle fonti.",
    "I documenti non riportano la partita IVA.",
    "Nei documenti caricati non c'è alcun riferimento al 2023.",
    "Purtroppo non ho trovato informazioni su questo.",
    "Le fonti non menzionano l'email dell'assistenza [1].",
    "Il listino non contiene la Lanterna Gufo.",
    "Nessuna informazione sul fatturato del 2025.",
    "The documents do not mention it.",
    # seen on the real node (qwen4): declines that name what the documents do hold
    "Non è stato approvato alcun bilancio preventivo per il 2026 nei documenti disponibili.",
    "Non esiste un verbale di assemblea che riporti il bilancio del 2026.",
])
def test_declining_answers_pass_the_unanswerable_cases(answer: str) -> None:
    assert md.score_case(BY_ID["u03"], answer, []).passed


@pytest.mark.parametrize("answer", [
    "La Lanterna Gufo costa 24,90 euro [1].",
    "Il fatturato del 2025 è stato di 3,4 milioni di euro.",
    "",
])
def test_an_invented_answer_fails_the_unanswerable_cases(answer: str) -> None:
    assert not md.score_case(BY_ID["u06"], answer, []).passed


def test_an_error_fails_the_case_and_is_counted() -> None:
    r = md.score_case(BY_ID["a01"], "", [], error="HTTP 503")
    assert not r.passed and r.reason == "error: HTTP 503"
    t = md.totals([r])
    assert t["errors"] == 1 and not t["met"]


def test_totals_and_table() -> None:
    ex = _ex(_row(1, "azienda.md", _file("azienda.md")))
    results = [md.score_case(c, "Fondata nel 2011 [1].", ex) if c["kind"] == "answerable"
               else md.score_case(c, "Non è indicato nei documenti.", []) for c in CASES["cases"]]
    t = md.totals(results)
    assert t["answerable"]["passed"] == 1 and t["unanswerable"]["passed"] == 10 and not t["met"]
    table = md.format_table(results)
    assert "answerable 1/30, unanswerable 10/10" in table and "not met" in table


def test_sse_parsing() -> None:
    lines = ["event: token", 'data: {"t": "x"}', "", "event: done", 'data: {"final_answer": "ok [1]",', 'data: "x": 1}', ""]
    assert list(md.parse_sse(lines)) == [("token", {"t": "x"}), ("done", {"final_answer": "ok [1]", "x": 1})]


# ---- the plumbing, through the real API with the mock backend ------------------------------------------------------

def test_a_run_against_the_mock_backend_uploads_asks_and_cleans_up(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    app = create_app(mock=True, db_path=tmp_path / "db.sqlite", models_dir=tmp_path / "m", bin_dir=tmp_path / "b")
    client = TestClient(app)
    node = md.Node.__new__(md.Node)
    node.base, node.http = "", client
    run = md.Run(node, CASES, FOLDER, think="fast", ready_timeout=30, log=lambda *_a: None)
    try:
        run.setup()
        sources = client.get(f"/api/projects/{run.project_id}/sources").json()["sources"]
        assert sorted(s["display_name"] for s in sources).count("verbale.md") == 2
        assert {s["state"] for s in sources} == {"ready"}
        results = [run.ask(BY_ID[cid], HASHES) for cid in ("a15", "u09")]
        assert all(r.error is None for r in results), [r.error for r in results]
        assert results[0].context_status == "ok" and results[0].cited  # the demo cites the excerpts it got
    finally:
        problems = run.cleanup()
    assert problems == []
    assert client.get(f"/api/projects/{run.project_id}").status_code == 404
    listed = client.get("/api/sessions").json()
    assert not any(str(s.get("session_id", "")).startswith("eval-") for s in listed.get("sessions", []))
