"""Character loops: every expression in a few variants from the reference photo, saved with a manifest."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from localmesh.character_loops import EXPRESSIONS, render_loops


def test_loops_are_rendered_saved_and_skipped_when_already_there(tmp_path: Path) -> None:
    char = tmp_path / "claudia"
    (char / "face").mkdir(parents=True)
    (char / "face" / "front.jpg").write_bytes(b"\xff\xd8photo")
    (char / "character.json").write_text(json.dumps({"name": "Claudia", "loops": {
        "reference": "face/front.jpg", "look": "A woman with a black bob.", "size": "832x1056"}}), encoding="utf-8")
    posted: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            posted.append(json.loads(req.content))
            return httpx.Response(200, json={"id": f"video_{len(posted)}", "status": "queued"})
        if req.url.path.endswith("/content"):
            return httpx.Response(200, content=b"mp4")
        return httpx.Response(200, json={"status": "completed", "size": "832x1056"})

    client = httpx.Client(base_url="http://gpu-node:8000", transport=httpx.MockTransport(handler))
    done = render_loops(char, "http://gpu-node:8000", "tok", expressions=["listen", "smile"], variants=2, say=lambda m: None,
                        poll_s=0, client=client)
    assert [d["file"] for d in done] == ["listen-1.mp4", "listen-2.mp4", "smile-1.mp4", "smile-2.mp4"]
    assert posted[0]["prompt"].startswith("A woman with a black bob.") and posted[0]["size"] == "832x1056"
    assert posted[2]["negative_prompt"] == EXPRESSIONS["smile"]["negative"] and posted[0]["seed"] != posted[1]["seed"]
    manifest = json.loads((char / "face" / "loops" / "loops.json").read_text(encoding="utf-8"))
    assert len(manifest["clips"]) == 4 and (char / "face" / "loops" / "smile-2.mp4").read_bytes() == b"mp4"
    again = render_loops(char, "http://gpu-node:8000", "tok", expressions=["listen", "smile"], variants=2, say=lambda m: None,
                         poll_s=0, client=client)
    assert again == [] and len(posted) == 4  # nothing rendered twice


def test_a_job_the_gpu_node_forgot_is_skipped_not_waited_for_forever(tmp_path: Path) -> None:
    char = tmp_path / "claudia"
    (char / "face").mkdir(parents=True)
    (char / "face" / "front.jpg").write_bytes(b"\xff\xd8photo")
    (char / "character.json").write_text(json.dumps({"loops": {"reference": "face/front.jpg"}}), encoding="utf-8")
    said: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            return httpx.Response(200, json={"id": "video_1", "status": "queued"})
        return httpx.Response(404, json={"error": {"message": "not found"}})  # the node restarted meanwhile

    client = httpx.Client(base_url="http://gpu-node:8000", transport=httpx.MockTransport(handler))
    done = render_loops(char, "http://gpu-node:8000", "tok", expressions=["talk"], variants=1, say=said.append,
                        poll_s=0, client=client)
    assert done == [] and any("lost" in m for m in said) and not (char / "face" / "loops" / "talk-1.mp4").exists()
