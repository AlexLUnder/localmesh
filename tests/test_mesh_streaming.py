"""Delegated mesh steps stream from the peer and Stop closes the remote run."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import uvicorn

from localmesh.api import create_app
from localmesh.hardware.profiler import HardwareTier
from localmesh.mesh.coordinator import MeshCoordinator, MeshPeer
from localmesh.registry.catalog import SpecialistRole

DISCONNECTED = threading.Event()


class _SlowPeer(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for i in range(100):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': f'tok{i} '}}]})}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.05)
        except ConnectionError:  # BrokenPipe/ConnectionReset on POSIX, ConnectionAborted (WinError 10053) on Windows
            DISCONNECTED.set()
            return
        self.wfile.write(b"data: [DONE]\n\n")


def test_cancel_closes_remote_stream_quickly():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowPeer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    peer = MeshPeer(name="slow", url=f"http://127.0.0.1:{srv.server_address[1]}", tier=3)
    coord = MeshCoordinator(peers=[peer])
    cancel = threading.Event()
    got: list[str] = []

    def on_token(t: str) -> None:
        got.append(t)
        if len(got) == 3:
            cancel.set()

    t0 = time.perf_counter()
    res = coord.invoke_remote(peer, SpecialistRole.CODER, "x", on_token=on_token, cancel_event=cancel)
    assert time.perf_counter() - t0 < 2.0  # not the full 5s stream
    assert res.output.startswith("tok0 tok1 tok2")
    assert res.ttft_ms < res.generation_time_ms
    assert DISCONNECTED.wait(3.0)  # the peer saw the socket close
    srv.shutdown()


def _serve(app) -> tuple[str, uvicorn.Server, threading.Thread]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        try:
            httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server, th


def test_two_real_nodes_stream_a_delegated_step(tmp_path):
    b_app = create_app(mock=True, override_tier=HardwareTier.TIER_2_PROSUMER, models_dir=tmp_path, bin_dir=tmp_path, db_path=tmp_path / "b.db")
    b_url, b_srv, b_th = _serve(b_app)
    try:
        mesh = MeshCoordinator(peers=[MeshPeer(name="node-b", url=b_url, tier=2)], preferred_node="node-b")
        a_app = create_app(
            mock=True, override_tier=HardwareTier.TIER_0_ULTRALIGHT, models_dir=tmp_path, bin_dir=tmp_path,
            db_path=tmp_path / "a.db", mesh=mesh,
        )
        a_url, a_srv, a_th = _serve(a_app)
        try:
            with httpx.stream(
                "POST",
                f"{a_url}/v1/chat/completions",
                json={"model": "localmesh-auto", "stream": True, "messages": [{"role": "user", "content": "Scrivi uno script python che somma una lista"}]},
                timeout=30,
            ) as r:
                chunks = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and "[DONE]" not in line]
            text = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for c in chunks)
            assert len([c for c in chunks if (c.get("choices") or [{}])[0].get("delta", {}).get("content")]) > 3  # streamed, not one blob
            assert text.strip()
            telemetry = next(c["localmesh_telemetry"] for c in chunks if c.get("localmesh_telemetry"))
            assert telemetry["steps"] and all(st["model_id"].startswith("node-b/") for st in telemetry["steps"])
        finally:
            a_srv.should_exit = True
            a_th.join(5)
    finally:
        b_srv.should_exit = True
        b_th.join(5)
