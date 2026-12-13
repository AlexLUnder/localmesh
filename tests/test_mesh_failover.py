"""Mesh failover mid-stream: a peer that stops halfway is replaced, and the answer continues instead of
starting over (the user has already seen the first part)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, PeerDecision, PeerStreamBroken
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import MockBackend
from localmesh.runtime.pool import ModelPoolManager


def _chunk(text: str, finish: str | None = None) -> bytes:
    return f"data: {json.dumps({'choices': [{'delta': {'content': text}, 'finish_reason': finish}]})}\n\n".encode()


class _Peer(BaseHTTPRequestHandler):
    """'dying' streams two tokens and drops the connection; 'healthy' answers to the end."""

    prompts: dict[str, list[str]] = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind = self.server.kind  # type: ignore[attr-defined]
        type(self).prompts.setdefault(kind, []).append(body["messages"][-1]["content"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if kind == "dying":
            self.wfile.write(_chunk("def add(a, b):") + _chunk("\n    return"))
            self.wfile.flush()
            self.close_connection = True
            return  # no [DONE], no finish_reason
        self.wfile.write(_chunk(" a + b\n") + _chunk("", "stop") + b"data: [DONE]\n\n")


def _server(kind: str) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Peer)
    srv.kind = kind  # type: ignore[attr-defined]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture()
def peers():
    _Peer.prompts = {}
    dying, healthy = _server("dying"), _server("healthy")
    yield (MeshPeer(name="dying", url=f"http://127.0.0.1:{dying.server_address[1]}", tier=3),
           MeshPeer(name="healthy", url=f"http://127.0.0.1:{healthy.server_address[1]}", tier=3))
    dying.shutdown()
    healthy.shutdown()


def test_broken_stream_reports_what_arrived(peers) -> None:
    dying, _ = peers
    got: list[str] = []
    with pytest.raises(PeerStreamBroken) as exc:
        MeshCoordinator(peers=[dying]).invoke_remote(dying, SpecialistRole.CODER, "x", on_token=got.append)
    assert exc.value.partial == "def add(a, b):\n    return" == "".join(got)


def _pipeline(monkeypatch, order: list[MeshPeer]):
    profile = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=8,
                                        ram_total_gb=16.0, ram_available_gb=8.0)
    mesh = MeshCoordinator(peers=order)

    def select(role, tier, exclude=None, **_k):
        return next((p for p in order if p.name not in (exclude or set())), None)

    # the pipeline asks decide_peer (the decision the route preview shares)
    monkeypatch.setattr(mesh, "decide_peer", lambda role, tier, **k: PeerDecision(select(role, tier, **k), "test"))
    return CollaborationPipeline(ModelRegistry.load_default(), profile, ModelPoolManager(MockBackend(), profile), mesh=mesh)


def test_next_peer_continues_the_answer(monkeypatch, peers) -> None:
    dying, healthy = peers
    shown: list[str] = []
    starts: list[str] = []
    res = _pipeline(monkeypatch, [dying, healthy]).run(
        "Write add()", explicit_roles=[SpecialistRole.CODER],
        on_token=lambda i, t, r, tok: shown.append(tok), on_step_start=lambda i, t, r, mid: starts.append(mid))
    step = res.steps[0]
    assert step.output == "def add(a, b):\n    return a + b\n" == "".join(shown)  # nothing repeated
    assert step.model_id.startswith("healthy/") and step.notice == "dying stopped mid-answer; healthy continued it."
    cont = _Peer.prompts["healthy"][0]
    assert "<answer_so_far>\ndef add(a, b):\n    return\n</answer_so_far>" in cont and "Do not repeat" in cont
    assert starts == ["dying/coder", "healthy/coder"]


def test_this_node_continues_when_no_peer_is_left(monkeypatch, peers) -> None:
    dying, _ = peers
    seen_prompts: list[str] = []
    pipe = _pipeline(monkeypatch, [dying])
    real = pipe.pool.generate

    def spy(model, system, prompt, **kw):
        seen_prompts.append(prompt)
        return real(model, system, prompt, **kw)

    monkeypatch.setattr(pipe.pool, "generate", spy)
    res = pipe.run("Write add()", explicit_roles=[SpecialistRole.CODER])
    step = res.steps[0]
    assert step.output.startswith("def add(a, b):\n    return") and len(step.output) > len("def add(a, b):\n    return")
    assert "stopped mid-answer, so this device continued it" in step.notice
    assert "<answer_so_far>" in seen_prompts[-1]
