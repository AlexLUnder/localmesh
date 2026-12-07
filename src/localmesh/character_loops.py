"""Short video loops of a character's expressions, rendered ahead of time on a node with the video model.

``localmesh character-loops <id> --url http://<gpu-node>:8000`` asks that node's ``/v1/videos`` for each
expression in a few variants, from the character's reference photo, and saves them in the character's folder:

    face/loops/<expression>-<n>.mp4   and   face/loops/loops.json   (prompt, seed, size, time per clip)

The clips are rendered one at a time under the GPU governor (the chat model is stopped and restarted by it), so
a full set takes an hour or two: run it when the GPU node is not needed. The lips stay closed in every loop: the
face's own mouth layer does the talking.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Callable, Optional

import httpx

EXPRESSIONS: dict[str, dict[str, str]] = {
    "listen": {
        "prompt": "She listens quietly to someone off camera. Her lips stay closed and still, she does not speak. "
                  "Calm attentive expression, eyes open with natural short blinks, a slight nod, tiny head movements.",
        "negative": "talking, open mouth, teeth, closed eyes, sleepy, drowsy",
    },
    "think": {
        "prompt": "She thinks about a question: her eyes move up and to the side for a moment, then back to the camera, "
                  "lips closed, a small thoughtful frown, tiny head tilt.",
        "negative": "talking, open mouth, teeth, closed eyes",
    },
    "smile": {
        "prompt": "She hears something pleasant and smiles softly with her lips pressed together, a small restrained "
                  "closed-lip smile, then a gentle nod. Eyes open with natural short blinks.",
        "negative": "teeth, open mouth, grin, laughing, wide smile, talking, closed eyes",
    },
    "nod": {
        "prompt": "She agrees: two slow small nods, lips closed, calm friendly expression, eyes on the camera.",
        "negative": "talking, open mouth, teeth, closed eyes",
    },
    "surprised": {
        "prompt": "She is mildly surprised: her eyebrows rise and her eyes widen a little for a moment, lips closed, "
                  "then she relaxes.",
        "negative": "talking, open mouth, teeth, screaming, closed eyes",
    },
    # played while the character speaks, under the face's own mouth layer: the head, brows and eyes move like
    # someone talking, the mouth stays almost still so the overlaid mouth is the only one that speaks
    "talk": {
        "prompt": "She tells a friend a short story, looking into the camera: lively eyebrows, small expressive head "
                  "movements and tilts, eyes on the camera with natural short blinks, a slight shoulder shrug. "
                  "Her mouth stays relaxed and almost closed.",
        "negative": "wide open mouth, teeth, shouting, laughing, singing, closed eyes, hands, looking away",
    },
}
STYLE = "Static camera, photorealistic, soft even light, plain light grey wall."


def render_loops(
    char_dir: Path,
    url: str,
    token: Optional[str],
    *,
    expressions: Optional[list[str]] = None,
    variants: int = 2,
    seconds: int = 3,
    say: Callable[[str], None] = print,
    poll_s: float = 20.0,
    client: Optional[httpx.Client] = None,
) -> list[dict]:
    meta = json.loads((char_dir / "character.json").read_text(encoding="utf-8"))
    loops_cfg = meta.get("loops") or {}
    photo = char_dir / str(loops_cfg.get("reference") or "face/reference.jpg")
    if not photo.is_file():
        raise FileNotFoundError(f"reference photo not found: {photo} (set loops.reference in character.json)")
    look = str(loops_cfg.get("look") or "").strip()
    size = str(loops_cfg.get("size") or "832x1056")
    image = base64.b64encode(photo.read_bytes()).decode()
    out_dir = char_dir / "face" / "loops"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "loops.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"clips": []}
    http = client or httpx.Client(base_url=url.rstrip("/"), timeout=60,
                                  headers={"Authorization": f"Bearer {token}"} if token else {})
    done: list[dict] = []
    for name in expressions or list(EXPRESSIONS):
        spec = EXPRESSIONS[name]
        for n in range(1, variants + 1):
            target = out_dir / f"{name}-{n}.mp4"
            if target.exists():
                say(f"{target.name}: already there, skipped")
                continue
            seed = 1000 * n + 7
            body = {"prompt": f"{look} {spec['prompt']} {STYLE}".strip(), "negative_prompt": spec["negative"],
                    "seconds": str(seconds), "size": size, "seed": seed, "input_reference_base64": image,
                    "session_id": f"character-loops-{char_dir.name}"}
            t0 = time.time()
            r = http.post("/v1/videos", json=body)
            r.raise_for_status()
            vid = r.json()["id"]
            say(f"{target.name}: rendering ({vid})")
            while True:
                time.sleep(poll_s)
                resp = http.get(f"/v1/videos/{vid}")
                if resp.status_code == 404:  # the node restarted: the job is gone, do not wait for it forever
                    job = {"status": "lost", "error": "the GPU node no longer knows this clip (restarted?)"}
                    break
                job = resp.json()
                if job.get("status") in {"completed", "failed", "cancelled"}:
                    break
            if job.get("status") != "completed":
                say(f"{target.name}: {job.get('status')} {job.get('error')}")
                continue
            target.write_bytes(http.get(f"/v1/videos/{vid}/content").content)
            entry = {"expression": name, "file": target.name, "seed": seed, "size": job.get("size"),
                     "seconds": seconds, "render_s": round(time.time() - t0), "prompt": body["prompt"],
                     "negative": spec["negative"], "chosen": None}
            manifest["clips"] = [c for c in manifest["clips"] if c.get("file") != target.name] + [entry]
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            done.append(entry)
            say(f"{target.name}: done in {entry['render_s']} s")
    return done
