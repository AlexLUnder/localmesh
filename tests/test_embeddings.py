"""/v1/embeddings and knowledge-base search by meaning."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient

from localmesh.api import create_app
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.embedder import QUERY_INSTRUCTION, Embedder, normalise
from localmesh.storage.knowledge import KnowledgeBase

# a tiny "meaning" space: words that mean the same thing share an axis, across languages
_AXES = {
    "restart": 0, "riavvia": 0, "riavviare": 0, "reboot": 0,
    "pasta": 1, "carbonara": 1, "recipe": 1, "ricetta": 1,
    "invoice": 2, "fattura": 2, "bolletta": 2,
}


def fake_embed(texts: list[str], query: bool = False) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0, 0.0, 0.0, 0.01]
        for w in t.lower().replace(".", " ").replace("?", " ").split():
            if w in _AXES:
                v[_AXES[w]] += 1.0
        out.append(normalise(v))
    return out


def test_embedder_role_has_one_cpu_model() -> None:
    reg = ModelRegistry.load_default()
    models = reg.by_role(SpecialistRole.EMBEDDER)
    assert [m.id for m in models] == ["qwen3-embedding-0.6b"] and models[0].gpu_layers == 0
    assert normalise([3.0, 4.0, 12.0], 2) == [0.6, 0.8]


def test_meaning_finds_what_keywords_miss(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "server.md").write_text("To reboot the service run systemctl. Restart takes a minute.")
    (docs / "cucina.md").write_text("Ricetta della carbonara: guanciale, uova, pecorino.")
    (docs / "casa.md").write_text("La bolletta della luce arriva ogni due mesi.")
    plain = KnowledgeBase(tmp_path / "plain.db")
    plain.index_folder(docs)
    assert plain.search("come riavviare il server?") == []  # no shared keyword
    kb = KnowledgeBase(tmp_path / "kb.db", embed=fake_embed)
    kb.index_folder(docs)
    hits = kb.search("come riavviare?", top_k=2)
    assert hits and hits[0].source.endswith("server.md")
    assert kb.search("invoice", top_k=1)[0].source.endswith("casa.md")
    st = kb.status()
    assert st["semantic"] and st["vectors"] == st["chunks"] == 3


def test_missing_vectors_are_filled_in_later(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Reboot the router when the light is red.")
    ready = {"v": False}
    kb = KnowledgeBase(tmp_path / "kb.db", embed=fake_embed, embed_ready=lambda: ready["v"])
    kb.index_folder(docs)
    assert kb.status()["vectors"] == 0  # embedder not downloaded yet: keyword index only
    ready["v"] = True
    assert kb.embed_missing() == 1
    assert kb.status()["vectors"] == 1
    assert kb.search("riavvia", top_k=1)[0].source.endswith("a.md")
    kb.clear()
    assert kb.status()["vectors"] == 0


def test_v1_embeddings_shape_in_mock_mode(tmp_path: Path) -> None:
    client = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite"))
    r = client.post("/v1/embeddings", json={"model": "x", "input": ["ciao", "mondo"], "dimensions": 16})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "list" and [d["index"] for d in body["data"]] == [0, 1]
    assert len(body["data"][0]["embedding"]) == 16 and body["usage"]["prompt_tokens"] > 0
    assert client.post("/v1/embeddings", json={"input": [1, 2]}).status_code == 400


def test_embedder_sends_query_instruction_and_cuts_vectors(tmp_path: Path, monkeypatch) -> None:
    seen: list[list[str]] = []
    emb = Embedder(ModelRegistry.load_default(), tmp_path, dims=2, idle_stop_s=3600)

    def raw(texts):
        seen.append(texts)
        return [[3.0, 4.0, 100.0] for _ in texts], 7

    monkeypatch.setattr(emb, "_raw", raw)
    vecs, tokens = emb.embed(["dove sono le chiavi"], query=True)
    assert seen[0][0] == QUERY_INSTRUCTION + "dove sono le chiavi"
    assert vecs == [[0.6, 0.8]] and tokens == 7
    full, _ = emb.embed(["doc"], dims=0)
    assert math.isclose(sum(x * x for x in full[0]), 1.0) and len(full[0]) == 3
    assert seen[1] == ["doc"]


class _DownEmbedder:
    """An embedder whose server cannot start: every call raises EmbedderUnavailable."""

    def available(self) -> bool:
        return True

    def model(self):
        return None

    def embed(self, *a, **k):
        from localmesh.runtime.embedder import EmbedderUnavailable

        raise EmbedderUnavailable("The embedding server did not start in 90 s.")


def test_an_unavailable_embedder_is_a_503_not_a_500(tmp_path: Path) -> None:
    app = create_app(mock=True, db_path=tmp_path / "db.sqlite")
    app.state.ctx.embedder = _DownEmbedder()
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post("/v1/embeddings", json={"input": "hello"})
    assert r.status_code == 503 and "did not start" in r.json()["error"]["message"]
