# Voice test on the Fold

A step-by-step check of hands-free voice on the Galaxy Z Fold, closed (cover screen, about 411 px) and opened
(about 750-884 px). It measures what [PLAN_1.0.md](PLAN_1.0.md) "How we measure" asks for in 0.11.0: the latency
to the first useful sentence (median and p95, 30 Italian sentences), false barge-ins and lost syllables (#157).

It takes about 25 minutes per posture. Run it on both nodes you use for voice if they differ.

## What is measured

Every turn is timed **from the end of your speech** (the page subtracts the silence it waited to be sure you had
finished):

| On the overlay | Meaning |
|---|---|
| Heard | the transcript is back |
| First token | the model wrote its first word (node time + upload) |
| First sentence | the first sentence of the answer reached the phone |
| **Audible** | the first sentence of the answer starts playing: **latency to the first useful sentence**. A "Mmh, fammi pensare" filler does not count. |
| Median, p95 | over the answered turns of this visit (Audible) |
| Barge-ins | you talked over the answer and were understood |
| False barge-ins | speech was detected over the answer (so it stopped) but no words came out: a cough, the TV, the answer's own echo |
| Chunks retried / lost | audio pieces that had to be sent again / that never reached the node. Lost is always also said in a message. |

Only numbers are kept: no audio, no words. The node keeps the last 100 turns in memory.

## Targets

The plan asks to measure first and then improve without more errors. First targets, to be revised after the first
run:

| Measure | Target |
|---|---|
| Audible, median | 2.0 s or less |
| Audible, p95 | 3.5 s or less |
| Chunks lost | 0 in 30 turns |
| Sentences with the last word missing in the transcript | 0 in 30 |
| False barge-ins | 2 or fewer in the 10 noise tries below |
| True barge-ins | 10 of 10 tries stop the answer and get the new question answered |

## Before you start

1. On the node: a local Whisper (`localmesh voice install whisper`) or a speech server, and a Piper Italian voice.
   The overlay works with any setup, but the numbers only compare between runs on the same setup.
2. On the phone, in Chrome or Samsung Internet (not the installed app, it drops the address), open
   `https://<your node>/?debug=voice`. Language: Italiano.
3. Open the voice conversation, turn on **Hands-free**. The **Misure della voce** box appears above the talk button.
4. Quiet room, phone at arm's length, speaker volume about 60%, no Bluetooth headset (it adds its own delay; test it
   separately if you use one).
5. Reload the page before each posture: the overlay counts only the turns of this visit.

## 1. Thirty sentences (latency and lost syllables)

Say each sentence normally, then wait for the answer to finish. The last word of each one matters: check it in your
bubble ("you" text) on screen. A missing or cut last word is a lost syllable: note the number of the sentence.

1. Che ore sono a Tokyo adesso?
2. Dimmi una parola che fa rima con cuore.
3. Quanto fa diciassette per ventitré?
4. Come si dice farfalla in inglese?
5. Qual è la capitale dell'Australia?
6. Raccontami una barzelletta molto breve.
7. Quanti giorni ci sono a febbraio nel duemilaventotto?
8. Dammi un consiglio per dormire meglio.
9. Che differenza c'è tra un lago e uno stagno?
10. Suggeriscimi un nome per un gatto nero.
11. Converti cento gradi Fahrenheit in Celsius.
12. Chi ha scritto I promessi sposi?
13. Quale pianeta è il più vicino al Sole?
14. Dimmi tre frutti che sono rossi.
15. Come si prepara una moka di caffè?
16. Quanto dura un anno su Marte?
17. Scrivi una frase con la parola ombrello.
18. Perché il cielo è azzurro?
19. Qual è il contrario di generoso?
20. Quante zampe ha un ragno?
21. Consigliami un film da vedere stasera.
22. Che tempo fa di solito a Palermo in aprile?
23. Ripeti dopo di me: trentatré trentini.
24. Qual è l'animale più veloce del mondo?
25. Come si chiama il figlio di mio zio?
26. Dimmi un proverbio sulla pazienza.
27. Quanti minuti ci sono in tre ore e mezza?
28. In che anno è caduto il muro di Berlino?
29. Spiegami cos'è un arcobaleno in una frase.
30. Grazie, per oggi abbiamo finito.

After the 30th, read off the overlay: **Median**, **p95**, **Chunks retried**, **Chunks lost**.

## 2. Ten true barge-ins

Ask something with a long answer ("Raccontami la storia di Roma in breve"). As soon as you hear it, talk over it
with a new question ("Aspetta, dimmi invece che ore sono"). It counts when the answer stops and the new question is
answered. Ten times. The overlay's **Barge-ins** should grow by 10.

## 3. Ten noise tries (false barge-ins)

Ask for a long answer again, and while it plays: cough, clap once, tap the table, say "mmh", let the TV talk, put
the phone down on the table... one each, ten times. The answer should go on. Each time it stops with nothing
transcribed, **False barge-ins** grows by one.

## 4. Closed and opened

Do 1-3 on the cover screen (closed), then reload and do them again opened. The overlay must never cover the talk
button, the hands-free switch or Close; if it does, take a screenshot.

## Write down

| Posture | Median | p95 | Lost syllables (sentence numbers) | Chunks lost | Chunks retried | Barge-ins (of 10) | False barge-ins (of 10) |
|---|---|---|---|---|---|---|---|
| Closed |  |  |  |  |  |  |  |
| Opened |  |  |  |  |  |  |  |

## The same numbers on the node

- `GET /api/voice/stats` (this machine, or with the access token) gives the recent turns and a summary, numbers
  only:

  ```
  curl -s -H "Authorization: Bearer $LOCALMESH_TOKEN" https://<your node>/api/voice/stats | python -m json.tool
  ```

  `summary.first_useful_sentence_ms` has the median and p95 (`measured_by: page` when the phone reported the
  audible time). Each turn also has the node's own times from the end of the utterance: `transcript_ms`,
  `first_token_ms`, `first_sentence_ms`, and `early` (`answer` when the answer was already started at a pause).
- The log has one line per turn, `voice turn <id>: mode=hands-free outcome=answered first_audible_ms=... chunks=...
  chunks_lost=...` (a warning when audio was lost), e.g. `journalctl -u localmesh | grep "voice turn"` on Linux.

Attach the table, the `/api/voice/stats` output and any screenshot to issue #157 (or the follow-up issue).
