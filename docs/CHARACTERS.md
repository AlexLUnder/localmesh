# Characters

A character gives the voice mode a persona, its own voices and, optionally, a face. Each one is a folder on the
node that speaks, under `~/.localmesh/characters/<id>/` (or `$LOCALMESH_CHARACTERS`). The id is lowercase letters,
digits, `-` and `_`. Nothing about a character lives in this repository: images, persona and face renderer stay on
the owner's disk.

```
~/.localmesh/characters/claudia/
  character.json
  persona.md
  face/face.js        (plus whatever the face loads: photos, meshes, atlases, videos)
```

`character.json`:

```json
{
  "name": "Claudia",
  "description": "One line shown to whoever picks a character.",
  "persona": "persona.md",
  "voices": {"it": "it_IT-paola-medium", "en": "en_GB-cori-high"},
  "face": {"module": "face/face.js", "aspect": "887:1112"},
  "credits": "Claudia by anabology"
}
```

- **persona**: a file (or `{"it": "persona.it.md", "en": "..."}`) with the character's own instructions. It goes to
  the model before the voice rules on every spoken turn; it is never saved in the chat. A character talks in its
  own conversation, separate from the chat that is open.
- **voices**: the Piper voice per language (`localmesh voice install <voice>`); a voice that is not installed falls
  back to the language's default.
- **face** (optional): an ES module the folder ships. LocalMesh imports it and calls
  `createFace(canvas, baseUrl)`, which returns:
  - `setExpression(name)`: `neutral`, `happy`, `surprised`, `sad`, `thinking` or `angry`, set shortly before the
    sentence that carries it;
  - `speak(visemes, startMs, durationMs, loudness)`: the mouth shapes of one sentence (`[{"t", "d", "p", "v"}]`,
    the 15 Oculus visemes, times in ms from `startMs`, a `performance.now()` time when the sound reaches the
    speaker). Sentences are queued ahead. The times are estimated for most Piper voices (those without alignment
    output, Paola and Cori included) and can drift by a syllable or two; `loudness` (`{step: 10, values}`, how loud
    the audio is every 10 ms, 0..1) is exact: a face opens the mouth with it and takes only the shape (wide,
    round) from the visemes. The short "let me think" said while the model is late comes with no visemes, only
    its loudness;
  - `setState(name)` (optional): what the voice mode is doing, `idle`, `recording` (the user talks), `sending`,
    `thinking` or `speaking`, so a face made of video loops can play listening, thinking or talking ones;
  - `stop()` (interrupted) and `destroy()` (another character, or the panel closed).

  The module and its files are served under `/characters/<id>/<key>/...`. The key is random, changes at every
  start and is handed out by the signed-in `GET /api/characters`. Only face file types are served (code, JSON,
  images, audio, video, glTF), never the persona.

  `aspect` (optional, `"W:H"`, `"W/H"` or a number): the face's shape. With it the canvas keeps that shape, whole
  and centred at the top of the space, on the panel's own background (like a video-call tile); without it the
  canvas fills the space and the module frames itself. Give it for a photo: filling a wide screen cropped
  Claudia's photo and showed an imitation of its background around it.
- **credits**: shown over the face; put there what the character's licence asks for.

The web app lists the characters as chips at the top of the voice panel ("Voice only" first). The choice is
remembered per device.

## Expression loops (video)

`localmesh character-loops <id> --url http://<gpu-node>:8000` renders short clips of the character's
expressions (listen, think, smile, nod, surprised, talk), in a few variants each, from a reference photo, on a node
with the video model, and saves them as `face/loops/<expression>-<n>.mp4` with `face/loops/loops.json` (prompt,
seed, size, render time; `chosen` to mark the keepers). The lips stay closed in every loop: the face's mouth layer
does the talking. `talk` is the one played while the character speaks: head, brows and eyes move like someone
talking, the mouth stays almost still under the overlaid one. Settings in `character.json`:

```json
"loops": {"reference": "face/claudia-front.jpg", "look": "A woman with a glossy black jaw-length bob, ...",
          "size": "832x1056"}
```

Clips are rendered one at a time under the GPU governor (the chat model is stopped and restarted by it): about
6-12 minutes each on an RTX 4090, so a full set is an hour or two. Clips already in the folder are skipped, so an
interrupted run can simply be started again.
