"""Web apps: per-type syntax check (import maps are JSON, modules are .mjs) + real run + full-file fix."""

from __future__ import annotations

import os
import shutil

import pytest

_REAL_HOME = os.path.expanduser("~")  # collection time: before conftest isolates HOME (browser cache lives there)

from localmesh.hardware.profiler import HardwareProfiler
from localmesh.orchestrator.handoff import extract_best_html_block
from localmesh.orchestrator.pipeline import CollaborationPipeline
from localmesh.registry.catalog import ModelRegistry, SpecialistRole
from localmesh.runtime.backend import GenerationResult, InferenceBackend
from localmesh.runtime.code_exec import validate_html_js
from localmesh.runtime.pool import ModelPoolManager

THREE_GAME = """<!DOCTYPE html><html><head>
<script type="importmap">{"imports":{"three":"https://unpkg.com/three@0.160.0/build/three.module.js"}}</script>
<script type="x-shader/x-vertex" id="vs">void main(){ gl_Position = vec4(0.0); }</script>
</head><body><script type="module">
import * as THREE from 'three';
const scene = new THREE.Scene();
let score = 0;
function loop(){ score++; requestAnimationFrame(loop); }
loop();
</script></body></html>"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@needs_node
def test_three_js_game_with_import_map_passes_the_syntax_check() -> None:
    """The import map used to be checked as JavaScript: every Three.js game 'failed' and was rewritten."""
    assert validate_html_js(THREE_GAME) is None


@needs_node
def test_real_errors_are_still_caught_per_script_type() -> None:
    bad_module = THREE_GAME.replace("let score = 0;", "let score = ;")
    assert "SyntaxError" in (validate_html_js(bad_module) or "")
    bad_map = THREE_GAME.replace('{"imports"', "{imports")
    assert "not valid JSON" in (validate_html_js(bad_map) or "")
    classic = "<!DOCTYPE html><html><body><script>function f( { }</script></body></html>"
    assert validate_html_js(classic) is not None


GOOD = "<!DOCTYPE html><html><body><canvas></canvas><script>let x = 1; /* END-OF-GAME-MARKER */</script></body></html>"
FIXED = "<!DOCTYPE html><html><body><canvas></canvas><script>let x = 2;</script></body></html>"


class _Coder(InferenceBackend):
    def __init__(self, second: str) -> None:
        self.loaded: set[str] = set()
        self.prompts: list[str] = []
        self.second = second

    def load(self, model, profile) -> float:
        self.loaded.add(model.id)
        return 1.0

    def unload(self, model_id: str) -> None:
        self.loaded.discard(model_id)

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self.loaded

    def generate(self, model, system_prompt: str, user_prompt: str, **kwargs) -> GenerationResult:
        self.prompts.append(user_prompt)
        html = GOOD if len(self.prompts) == 1 else self.second
        return GenerationResult(content=f"```html\n{html}\n```", model_id=model.id, prompt_tokens=10,
                                completion_tokens=10, ttft_ms=1.0, total_time_ms=2.0, tokens_per_second=100.0)

    def close(self) -> None:
        self.loaded.clear()


def _run(backend: _Coder, smoke):
    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)
    labels: list[str] = []
    with ModelPoolManager(backend, prof) as pool:
        res = CollaborationPipeline(ModelRegistry.load_default(), prof, pool, html_smoke_test=smoke).run(
            "Crea un gioco arcade giocabile in HTML", explicit_roles=[SpecialistRole.CODER],
            on_step_start=lambda i, n, r, m: labels.append(m),
        )
    return res, labels


def test_runtime_crash_gets_fixed_with_the_complete_file() -> None:
    backend = _Coder(FIXED)
    res, labels = _run(backend, lambda html: "TypeError: boom" if "x = 1" in html else None)
    assert len(backend.prompts) == 2
    assert "END-OF-GAME-MARKER" in backend.prompts[1] and "TypeError: boom" in backend.prompts[1]
    assert extract_best_html_block(res.steps[0].output) == FIXED
    assert "fixed automatically" in (res.steps[0].notice or "")
    assert any(label.endswith("· testing the app") for label in labels)
    assert any(label.endswith("· fixing the app") for label in labels)


def test_a_fix_that_still_crashes_keeps_the_original_and_warns() -> None:
    backend = _Coder(GOOD)  # the "fix" is the same broken app
    res, _ = _run(backend, lambda html: "TypeError: boom")
    assert extract_best_html_block(res.steps[0].output) == GOOD
    assert "may not work" in (res.steps[0].notice or "")


def test_clean_app_is_not_regenerated() -> None:
    backend = _Coder(FIXED)
    res, _ = _run(backend, lambda html: None)
    assert len(backend.prompts) == 1 and res.steps[0].notice is None


def _chromium_ready() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    from localmesh.runtime.html_smoke import _launch

    try:
        with sync_playwright() as p:
            _launch(p).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _chromium_ready(), reason="playwright chromium not installed")
def test_smoke_test_runs_the_app_presses_play_and_blocks_local_network(monkeypatch) -> None:
    from localmesh.runtime.html_smoke import smoke_test_html

    monkeypatch.setenv("HOME", _REAL_HOME)

    clean = "<!DOCTYPE html><html><head></head><body><script>localStorage.setItem('best','1');</script></body></html>"
    assert smoke_test_html(clean, settle_ms=300, play_ms=300) is None  # storage shim, like the canvas
    on_play = ("<!DOCTYPE html><html><head></head><body><button id='b'>GIOCA</button>"
               "<script>b.onclick=()=>{ undefinedThing.start(); };</script></body></html>")
    err = smoke_test_html(on_play, settle_ms=300, play_ms=300)
    assert err and "undefinedThing" in err
    import threading
    import uuid
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hits: list[str] = []

    class _Spy(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Spy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        # unique paths: other local tools probe any new listening port with GET / (moshi-hook did, which made
        # this test fail about 1 run in 15), so only the requests the page itself makes count
        tag = uuid.uuid4().hex
        probe = ("<!DOCTYPE html><html><head></head><body><script>"
                 f"fetch('http://127.0.0.1:{port}/steal-{tag}',{{mode:'no-cors'}}).catch(()=>{{}});"
                 f"new Image().src='http://127.0.0.1:{port}/img-{tag}';</script></body></html>")
        smoke_test_html(probe, settle_ms=600, play_ms=200)
        assert [h for h in hits if tag in h] == []  # a generated app never reaches local services
    finally:
        srv.shutdown()
        srv.server_close()


def test_second_fix_round_uses_the_new_error_and_the_notice_is_one_line() -> None:
    class _TwoRounds(_Coder):
        def generate(self, model, system_prompt, user_prompt, **kwargs):
            self.prompts.append(user_prompt)
            html = {1: GOOD, 2: GOOD.replace("x = 1", "x = 3"), 3: FIXED}[len(self.prompts)]
            return GenerationResult(content=f"```html\n{html}\n```", model_id=model.id, prompt_tokens=10,
                                    completion_tokens=10, ttft_ms=1.0, total_time_ms=2.0, tokens_per_second=100.0)

    backend = _TwoRounds(FIXED)
    errs = {"x = 1": "TypeError: first\n  at line 3", "x = 3": "ReferenceError: second"}
    res, _ = _run(backend, lambda html: next((e for k, e in errs.items() if k in html), None))
    assert len(backend.prompts) == 3
    assert "ReferenceError: second" in backend.prompts[2] and "x = 3" in backend.prompts[2]
    assert extract_best_html_block(res.steps[0].output) == FIXED
    assert res.steps[0].notice == "The app crashed in a test run (TypeError: first), so it was fixed automatically."


@needs_node
def test_syntax_error_names_the_html_line_and_shows_the_code() -> None:
    html = "<!DOCTYPE html><html><body>\n<p>hi</p>\n<script type=\"module\">\nlet a = 1;\nfor (let i = 0; i < 3; ci = 0; i++) {}\n</script></body></html>"
    err = validate_html_js(html)
    assert err.splitlines()[0] == "SyntaxError: Unexpected token ';' (line 5 of the HTML, module script)"
    assert "for (let i = 0; i < 3; ci = 0; i++)" in err and "localmesh_js_" not in err


def _peer_pipeline(monkeypatch, peer_outputs):
    """The coder step runs on a mesh peer (this node has no coder weights: local generation raises)."""
    from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer, PeerDecision
    from localmesh.orchestrator.handoff import StepResult

    class _NoWeights(_Coder):
        def generate(self, *a, **k):
            raise FileNotFoundError("GGUF file not found for 'qwen3.5-4b-coder'")

    prof = HardwareProfiler.classify(os_name="Linux", cpu_arch="x86_64", cpu_cores_physical=8, cpu_cores_logical=16,
                                     ram_total_gb=32.0, ram_available_gb=24.0)
    peer = MeshPeer(name="alexlunder", url="http://100.96.72.125:8000", engine="localmesh", tier=2)
    mesh = MeshCoordinator(peers=[peer])
    monkeypatch.setattr(mesh, "decide_peer",
                        lambda role, tier, **k: PeerDecision(peer if role == SpecialistRole.CODER else None, "test"))
    prompts: list[str] = []

    def invoke(p, role, prompt, **k):
        prompts.append(prompt)
        out = peer_outputs[min(len(prompts), len(peer_outputs)) - 1]
        if isinstance(out, Exception):
            raise out
        return StepResult(role=role, model_id="alexlunder/qwen4-35b-a3b-coder", output=f"```html\n{out}\n```",
                          compressed_summary="", ttft_ms=1, generation_time_ms=2, swap_time_ms=0, tokens_per_second=1,
                          prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(mesh, "invoke_remote", invoke)
    pool = ModelPoolManager(_NoWeights(FIXED), prof)
    pipe = CollaborationPipeline(ModelRegistry.load_default(), prof, pool, mesh=mesh,
                                 html_smoke_test=lambda html: "TypeError: boom" if "x = 1" in html else None)
    return pipe, prompts


def test_the_fix_goes_back_to_the_peer_that_wrote_the_app(monkeypatch) -> None:
    pipe, prompts = _peer_pipeline(monkeypatch, [GOOD, FIXED])
    res = pipe.run("Crea un gioco arcade giocabile in HTML", explicit_roles=[SpecialistRole.CODER])
    assert len(prompts) == 2 and "TypeError: boom" in prompts[1]
    assert extract_best_html_block(res.steps[0].output) == FIXED
    assert "fixed automatically" in (res.steps[0].notice or "")


def test_a_failed_fix_keeps_the_app_instead_of_failing_the_answer(monkeypatch) -> None:
    import httpx

    pipe, prompts = _peer_pipeline(monkeypatch, [GOOD, httpx.ConnectError("connection lost")])
    res = pipe.run("Crea un gioco arcade giocabile in HTML", explicit_roles=[SpecialistRole.CODER])
    assert extract_best_html_block(res.steps[0].output) == GOOD
    assert "may not work" in (res.steps[0].notice or "")


def test_a_peer_step_asks_for_the_peers_reply_limit_not_this_nodes(monkeypatch) -> None:
    from localmesh.mesh.coordinator import PeerHealth

    pipe, prompts = _peer_pipeline(monkeypatch, [FIXED])
    seen = []
    orig = pipe.mesh.invoke_remote
    monkeypatch.setattr(pipe.mesh, "invoke_remote", lambda p, r, pr, **k: seen.append(k["max_tokens"]) or orig(p, r, pr, **k))
    monkeypatch.setattr(pipe.mesh, "cached_health", lambda peer, **k: PeerHealth(name=peer.name, url=peer.url, online=True,
                                                                                 max_output_tokens=32768))
    pipe.run("Crea un gioco arcade giocabile in HTML", explicit_roles=[SpecialistRole.CODER], max_tokens=4096)
    assert seen == [32768]


def test_an_app_cut_off_before_the_end_says_so(monkeypatch) -> None:
    from localmesh.orchestrator.pipeline import _INCOMPLETE_APP_NOTICE

    half = "<!DOCTYPE html><html><body><script>const hotbar = [1, 2,"
    pipe, _ = _peer_pipeline(monkeypatch, [half])
    # the peer answer is an unclosed ```html block
    orig = pipe.mesh.invoke_remote

    def cut(p, r, pr, **k):
        res = orig(p, r, pr, **k)
        return res.model_copy(update={"output": res.output.rsplit("```", 1)[0]})

    monkeypatch.setattr(pipe.mesh, "invoke_remote", cut)
    res = pipe.run("Crea un gioco arcade giocabile in HTML", explicit_roles=[SpecialistRole.CODER])
    assert _INCOMPLETE_APP_NOTICE in (res.steps[0].notice or "")


def test_health_tells_peers_how_long_an_answer_it_writes(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from localmesh.api import create_app

    h = TestClient(create_app(mock=True, db_path=tmp_path / "db.sqlite")).get("/health").json()
    assert isinstance(h["max_output_tokens"], int) and h["max_output_tokens"] > 0
