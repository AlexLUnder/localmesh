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
  "face": {"module": "face/face.js"},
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
  - `speak(visemes, startMs, durationMs)`: the mouth shapes of one sentence (`[{"t", "d", "p", "v"}]`, the 15
    Oculus visemes, times in ms from `startMs`, a `performance.now()` time). Sentences are queued ahead;
  - `stop()` (interrupted) and `destroy()` (another character, or the panel closed).

  The module and its files are served under `/characters/<id>/<key>/...`. The key is random, changes at every
  start and is handed out by the signed-in `GET /api/characters`. Only face file types are served (code, JSON,
  images, audio, video, glTF), never the persona.
- **credits**: shown over the face; put there what the character's licence asks for.

The web app lists the characters as chips at the top of the voice panel ("Voice only" first). The choice is
remembered per device.
