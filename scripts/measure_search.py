"""Measure chat search latency on this node (1.0 threshold "Search", docs/PLAN_1.0.md "How we measure").

    python scripts/measure_search.py [--chats 10000] [--queries 240] [--port 18210] [--keep]

What it does, in order:

1. Makes a fresh, temporary LocalMesh home under ~/.cache/lm-measure (never ~/.localmesh) and fills its
   sessions.db with `--chats` synthetic chats through the real storage layer (`SessionStore.save_turn`, the call
   every chat answer goes through). The FTS5 search index is kept by the store's own triggers, so once the chats
   are saved the index is built the way the product builds it. The text is generic English and Italian words
   with a fixed random seed: no personal data, the same database on every run.
2. Starts a real `localmesh serve --mock` on a loopback port (18200-18299) with HOME pointed at that home.
3. Sends the queries through GET /api/sessions/search, the endpoint behind the web app's chat search: single
   words, two words, Italian and English, common and rare terms, a prefix while typing and no-hit queries. A
   few warm-up queries are sent first and not counted.
4. Prints p50, p95, p99 and the share of searches under 300 ms, stops the server and deletes the home.

Exit code 1 when fewer than 95% of the searches answer in under 300 ms (the threshold), 2 on a setup error.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

THRESHOLD_MS = 300.0
THRESHOLD_SHARE = 0.95
WORK_ROOT = Path.home() / ".cache" / "lm-measure"
SEED = 20261213

# common words first: the generator draws them with a Zipf-like weight, so the first ones are in most chats
EN = (
    "the project plan time work data file note list week meeting report idea question answer model test code "
    "page image music video garden recipe travel train weather budget kitchen bicycle library window market "
    "river mountain coffee summer winter school family museum concert battery printer keyboard network "
    "server backup screen camera ticket hotel airport invoice salary insurance doctor pharmacy dentist "
    "painting theatre festival harbour lighthouse glacier volcano orchard vineyard tapestry telescope "
    "compass lantern meadow canyon archipelago saxophone origami calligraphy marathon sculpture"
).split()
IT = (
    "progetto piano tempo lavoro dati nota lista settimana riunione domanda risposta modello prova pagina "
    "immagine musica giardino ricetta viaggio treno meteo bilancio cucina bicicletta biblioteca finestra "
    "mercato fiume montagna caffè estate inverno scuola famiglia museo concerto batteria stampante tastiera "
    "rete schermo fotocamera biglietto albergo aeroporto fattura stipendio assicurazione medico farmacia "
    "dentista quadro teatro festa porto faro ghiacciaio vulcano frutteto vigneto arazzo cannocchiale "
    "bussola lanterna prato canyon arcipelago sassofono calligrafia maratona scultura"
).split()
FILLER_EN = "a an and or of to in on for with about from how what why can you please is are was it this that".split()
FILLER_IT = "un una e o di a in su per con da come cosa perché puoi per favore è sono era questo quello".split()
# planted in a handful of chats only: the rare terms a person looks for months later
RARE = ("zanzibar", "quokka", "fenicottero", "xilofono", "ornitorinco", "kilimanjaro", "tamburello", "abaco")
NO_HIT = ("qwzxv", "plorkt", "zzyzxq", "frumbleq", "vjxkwop")


def _weights(n: int) -> list[float]:
    return [1.0 / (i + 1) ** 0.9 for i in range(n)]


class Text:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.w_en, self.w_it = _weights(len(EN)), _weights(len(IT))

    def sentence(self, lang: str, words: int) -> str:
        vocab, w, filler = (EN, self.w_en, FILLER_EN) if lang == "en" else (IT, self.w_it, FILLER_IT)
        out = []
        for _ in range(words):
            out.append(self.rng.choice(filler) if self.rng.random() < 0.35 else self.rng.choices(vocab, w)[0])
        return " ".join(out).capitalize() + "."

    def paragraph(self, lang: str, sentences: int) -> str:
        return " ".join(self.sentence(lang, self.rng.randint(6, 16)) for _ in range(sentences))


def fill(db_path: Path, chats: int, rng: random.Random) -> tuple[int, dict[str, int]]:
    """`chats` chats of 1-6 exchanges; returns the number of messages and how many chats hold each rare term."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from localmesh.storage.db import SessionStore

    store = SessionStore(db_path)
    text = Text(rng)
    planted: dict[str, set[str]] = {t: set() for t in RARE}
    messages = 0
    for i in range(chats):
        lang = "it" if rng.random() < 0.5 else "en"
        sid = f"measure-{i:05d}"
        title = text.sentence(lang, rng.randint(2, 5)).rstrip(".")
        for _turn in range(rng.randint(1, 6)):
            user = text.sentence(lang, rng.randint(5, 20))
            answer = text.paragraph(lang, rng.randint(2, 8))
            if rng.random() < 0.0008:
                term = rng.choice(RARE)
                planted[term].add(sid)
                answer += f" {term.capitalize()} {text.sentence(lang, 5)}"
            store.save_turn(sid, user, answer, title=title)
            messages += 2
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} chats saved", flush=True)
    return messages, {t: len(v) for t, v in planted.items()}


def queries(rng: random.Random, count: int) -> list[tuple[str, str]]:
    """(kind, query) pairs, in a shuffled but fixed order."""
    out: list[tuple[str, str]] = []
    common_en, common_it = EN[:15], IT[:15]
    mid_en, mid_it = EN[15:60], IT[15:60]
    tail_en, tail_it = EN[60:], IT[60:]
    per = max(1, count // 12)
    for _ in range(per):
        out.append(("common word (en)", rng.choice(common_en)))
        out.append(("common word (it)", rng.choice(common_it)))
        out.append(("mid word (en)", rng.choice(mid_en)))
        out.append(("mid word (it)", rng.choice(mid_it)))
        out.append(("tail word", rng.choice(tail_en + tail_it)))
        out.append(("rare planted term", rng.choice(RARE)))
        out.append(("two common words (en)", " ".join(rng.sample(common_en, 2))))
        out.append(("two common words (it)", " ".join(rng.sample(common_it, 2))))
        out.append(("two words, mixed", f"{rng.choice(mid_en + mid_it)} {rng.choice(tail_en + tail_it)}"))
        word = rng.choice(mid_en + mid_it)
        out.append(("prefix while typing", word[: max(2, len(word) // 2)]))
        out.append(("three words", " ".join(rng.sample(EN[:40], 3))))
        out.append(("no hit", rng.choice(NO_HIT)))
    rng.shuffle(out)
    return out[:count] if len(out) >= count else out


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(p / 100.0 * len(s) + 0.5)) - 1))
    return s[k]


def wait_up(base: str, proc: subprocess.Popen, timeout: float = 90.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with code {proc.returncode}")
        try:
            if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise RuntimeError("the server did not answer /health in time")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chats", type=int, default=10000)
    ap.add_argument("--queries", type=int, default=240)
    ap.add_argument("--port", type=int, default=18210)
    ap.add_argument("--keep", action="store_true", help="keep the temporary home (its path is printed)")
    args = ap.parse_args()
    if not 18200 <= args.port <= 18299:
        print("--port must be in 18200-18299", file=sys.stderr)
        return 2
    if args.queries < 200:
        print("--queries must be at least 200", file=sys.stderr)
        return 2

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="search-", dir=WORK_ROOT))
    data = home / ".localmesh"
    data.mkdir()
    proc = None
    try:
        rng = random.Random(SEED)
        print(f"Filling {args.chats} synthetic chats (seed {SEED}) ...", flush=True)
        t0 = time.perf_counter()
        n_msgs, planted = fill(data / "sessions.db", args.chats, rng)
        fill_s = time.perf_counter() - t0
        size_mb = (data / "sessions.db").stat().st_size / 1e6
        print(f"  {args.chats} chats, {n_msgs} messages, sessions.db {size_mb:.0f} MB, {fill_s:.0f} s", flush=True)

        env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home)}
        cmd = [sys.executable, "-m", "localmesh.cli", "serve", "--mock", "--host", "127.0.0.1",
               "--port", str(args.port)]
        proc = subprocess.Popen(cmd, env=env, cwd=home, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{args.port}"
        wait_up(base, proc)

        qs = queries(random.Random(SEED + 1), args.queries)
        rows: list[tuple[str, str, float, int]] = []
        with httpx.Client(base_url=base, timeout=30) as client:
            for q in ("plan", "giardino", "two words", "zz"):  # warm-up, not counted
                client.get("/api/sessions/search", params={"q": q})
            for kind, q in qs:
                t = time.perf_counter()
                r = client.get("/api/sessions/search", params={"q": q, "limit": 20})
                ms = (time.perf_counter() - t) * 1000.0
                if r.status_code != 200:
                    print(f"search {q!r} answered {r.status_code}: {r.text[:200]}", file=sys.stderr)
                    return 2
                rows.append((kind, q, ms, len(r.json()["results"])))

        lat = [r[2] for r in rows]
        under = sum(1 for v in lat if v < THRESHOLD_MS) / len(lat)
        no_hit_ok = all(r[3] == 0 for r in rows if r[0] == "no hit")
        rare_ok = all(r[3] == min(20, planted.get(r[1], 0)) for r in rows if r[0] == "rare planted term")
        print()
        print(f"Searches: {len(rows)} through GET /api/sessions/search on a real `localmesh serve --mock`")
        print(f"p50 {pct(lat, 50):.1f} ms   p95 {pct(lat, 95):.1f} ms   p99 {pct(lat, 99):.1f} ms   "
              f"max {max(lat):.1f} ms   mean {statistics.fmean(lat):.1f} ms")
        print(f"Under {THRESHOLD_MS:.0f} ms: {under * 100:.1f}% (threshold {THRESHOLD_SHARE * 100:.0f}%)")
        print()
        print("By kind (p95 ms, median results):")
        for kind in sorted({r[0] for r in rows}):
            ks = [r for r in rows if r[0] == kind]
            print(f"  {kind:24s} n={len(ks):3d}  p95 {pct([r[2] for r in ks], 95):7.1f}  "
                  f"results {statistics.median([r[3] for r in ks]):.0f}")
        slow = sorted(rows, key=lambda r: -r[2])[:5]
        print("Slowest:", ", ".join(f"{q!r} {ms:.0f} ms" for _k, q, ms, _n in slow))
        print(f"No-hit queries found nothing: {'yes' if no_hit_ok else 'NO'}; "
              f"rare terms found in every chat that holds them: {'yes' if rare_ok else 'NO'}")
        passed = under >= THRESHOLD_SHARE
        print(f"Result: {'PASS' if passed else 'MISS'}")
        return 0 if passed and no_hit_ok and rare_ok else 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if args.keep:
            print(f"Home kept at {home}")
        else:
            shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
