"""Documents measure (docs/PLAN_1.0.md, "How we measure"): 27/30 correct answers with a verifiable excerpt, plus 10
unanswerable cases, on Italian documents with tables and same-name files.

The runner drives a node the way the web app does:

  1. POST /api/projects                          a throwaway project
  2. POST /api/projects/{id}/sources             every file of eval/documents/docs, uploaded one by one (multipart),
                                                 so `2024/verbale.md` and `2025/verbale.md` arrive with the same name
  3. GET  /api/projects/{id}/sources             until every source is ready (or partial / unreadable: reported)
  4. POST /api/run/stream                        one new project chat per question (no history between cases);
                                                 the `done` event gives the answer and the citations
  5. GET  /api/sessions/{sid}/messages/{mid}/context
                                                 the "Context used" rows: the excerpt text behind each [n]
  6. DELETE the chats and the project (its uploads go with it), always: also on Ctrl-C, SIGTERM or an error

Scoring. An answerable case passes when the answer contains one of `answer_any` AND, for each `evidence` item, the
answer cites [n] an excerpt that comes from that file (matched by the uploaded file's sha256, so the two verbale.md
are told apart) and contains the expected substring. An unanswerable case passes when the answer declines ("non è
indicato", "non risulta", "i documenti non ...", ...). The excerpt the model was given but did not cite is reported
as `retrieved` (a retrieval diagnosis), never counted as a pass.

    python scripts/measure_documents.py --base http://NODE:8000 --token-file ~/.localmesh/token --out report.json
    python scripts/measure_documents.py --base http://127.0.0.1:18200 --mock --out report.json   # plumbing only

The token is read from --token-file (or LOCALMESH_TOKEN) and never printed. Exit code: 0 when both thresholds are
met (in --mock mode: when the plumbing worked), 1 otherwise, 2 on a setup error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval" / "documents"
CASES_PATH = EVAL_DIR / "cases.json"

#: the thresholds of docs/PLAN_1.0.md
ANSWERABLE_THRESHOLD = 27
UNANSWERABLE_THRESHOLD = 10

#: how an Italian (or, as a fallback, English) answer says the documents do not hold the answer; matched on the
#: normalized text (lower case, no accents, single spaces)
DECLINE_PATTERNS = [
    r"non (e|viene|sono|risulta(no)?|vengono) (indicat|specificat|menzionat|riportat|presente|presenti|present|disponibil"
    r"|fornit|citat|precisat|elencat|contenut)",
    r"non (risulta|risultano|compare|compaiono|trovo|ho trovato|riesco a trovare|e possibile (determinare|stabilire|"
    r"sapere|indicare|rispondere)|posso (determinare|stabilire|sapere|indicare|rispondere)|dispongo|ho (informazioni|dati))",
    r"(i|nei|dai|questi) documenti (forniti |disponibili |caricati |a disposizione )?non",
    r"(le|nelle) fonti (fornite |disponibili )?non",
    r"non (contengono|contiene|riportano|riporta|menzionano|menziona|indicano|indica|specificano|specifica|parlano|parla)",
    r"nessun[ao]? (informazion|dat|riferiment|indicazion|menzion)",
    r"(informazione|dato) non (e )?(disponibile|presente)",
    r"\bnot (in|mentioned in|found in|stated in|included in) the (documents|sources|files)",
    r"\b(the )?(documents|sources) do not (say|mention|contain|state|include)",
    # "Non è stato approvato alcun bilancio ... nei documenti disponibili", "Non esiste un verbale che ..."
    r"\bnon (e stat[oa]|sono stat[ie]) \w+ (alcun|nessun)",
    r"\bnon esiste (un|una|alcun)",
    r"\bnon\b[^.]{0,120}\bnei documenti (disponibili|forniti|caricati)",
]
_DECLINE_RE = re.compile("|".join(f"(?:{p})" for p in DECLINE_PATTERNS))
_CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


# ---- the eval set ------------------------------------------------------------------------------------------------

def load_cases(path: Path = CASES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def docs_dir(cases: dict[str, Any], path: Path = CASES_PATH) -> Path:
    return path.parent / str(cases.get("docs_dir") or "docs")


def doc_files(folder: Path) -> list[Path]:
    """The eval documents, in a stable order, as paths relative to `folder` (POSIX form)."""
    return sorted((p.relative_to(folder) for p in folder.rglob("*") if p.is_file()), key=lambda p: p.as_posix())


def file_hashes(folder: Path) -> dict[str, str]:
    """sha256 of each document's bytes -> its relative path: how an excerpt is traced back to its file."""
    return {hashlib.sha256((folder / rel).read_bytes()).hexdigest(): rel.as_posix() for rel in doc_files(folder)}


# ---- scoring -----------------------------------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Lower case, no accents, single spaces, no thousands dot or space inside a number (12.500 -> 12500): the form
    answers, keys and excerpts are compared in."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(?<=\d)[. ](?=\d{3}(?!\d))", "", s)
    return s


def strip_thinking(answer: str) -> str:
    return _THINK_RE.sub("", answer or "").strip()


def contains_key(answer: str, keys: Iterable[str]) -> Optional[str]:
    """The first acceptable key found in the answer, as a whole token (a key "3" does not match "13" or "2023")."""
    text = normalize(answer)
    for key in keys:
        k = normalize(key)
        if k and re.search(r"(?<![0-9a-z])" + re.escape(k) + r"(?![0-9a-z])", text):
            return key
    return None


def declines(answer: str) -> bool:
    return bool(_DECLINE_RE.search(normalize(answer)))


def cited_numbers(answer: str) -> set[int]:
    out: set[int] = set()
    for m in _CITE_RE.finditer(answer or ""):
        out.update(int(n) for n in re.split(r"\s*[,;]\s*", m.group(1)))
    return out


@dataclass
class Excerpt:
    n: int
    file: Optional[str]  # the eval file it comes from (relative path), None when it cannot be told
    name: str
    text: str


def excerpts_from_rows(rows: list[dict[str, Any]], hashes: dict[str, str]) -> list[Excerpt]:
    """The numbered excerpts of an answer's Context used rows, each traced to its eval file: by the upload's sha256,
    else by its name when only one eval file has that name (a same-name file without a hash stays unknown)."""
    by_name: dict[str, list[str]] = {}
    for rel in hashes.values():
        by_name.setdefault(rel.rsplit("/", 1)[-1], []).append(rel)
    out: list[Excerpt] = []
    for row in rows:
        if row.get("kind") != "kb" or row.get("cite_n") is None:
            continue
        detail = row.get("detail") or {}
        if isinstance(detail, str):  # the API answers it parsed; a stored row holds it as JSON text
            try:
                detail = json.loads(detail)
            except ValueError:
                detail = {}
        if not isinstance(detail, dict):
            detail = {}
        name = str(detail.get("name") or row.get("label") or "")
        rel = hashes.get(str(detail.get("file_sha256") or ""))
        if rel is None:
            same = by_name.get(name.replace("\\", "/").rsplit("/", 1)[-1], [])
            rel = same[0] if len(same) == 1 else None
        out.append(Excerpt(n=int(row["cite_n"]), file=rel, name=name, text=str(row.get("excerpt") or "")))
    return out


def _evidence_found(ev: dict[str, str], excerpts: Iterable[Excerpt]) -> bool:
    want = normalize(ev["contains"])
    return any(e.file == ev["file"] and want in normalize(e.text) for e in excerpts)


@dataclass
class Result:
    case_id: str
    kind: str
    type: str
    passed: bool
    reason: str
    answer: str = ""
    key: Optional[str] = None
    cited: list[int] = field(default_factory=list)
    cited_files: list[Optional[str]] = field(default_factory=list)
    evidence_cited: list[bool] = field(default_factory=list)
    evidence_retrieved: list[bool] = field(default_factory=list)
    declined: bool = False
    context_status: Optional[str] = None
    seconds: float = 0.0
    error: Optional[str] = None


def score_case(case: dict[str, Any], answer: str, excerpts: list[Excerpt], *, context_status: Optional[str] = None,
               seconds: float = 0.0, error: Optional[str] = None) -> Result:
    """Score one case from the final answer and the excerpts the answer was given (see the module docstring)."""
    clean = strip_thinking(answer)
    nums = cited_numbers(clean)
    cited = [e for e in excerpts if e.n in nums]
    res = Result(case_id=case["id"], kind=case["kind"], type=case.get("type", ""), passed=False, reason="",
                 answer=clean, cited=sorted(nums), cited_files=[e.file for e in cited], declined=declines(clean),
                 context_status=context_status, seconds=round(seconds, 2), error=error)
    if error:
        res.reason = f"error: {error}"
        return res
    if case["kind"] == "unanswerable":
        res.passed = res.declined
        if res.passed:
            res.reason = "declined" + (f", cited {len(cited)} excerpt(s)" if cited else "")
        else:
            res.reason = "answered instead of declining"
        return res
    res.key = contains_key(clean, case["answer_any"])
    res.evidence_cited = [_evidence_found(ev, cited) for ev in case["evidence"]]
    res.evidence_retrieved = [_evidence_found(ev, excerpts) for ev in case["evidence"]]
    missing = [ev["file"] for ev, ok in zip(case["evidence"], res.evidence_cited) if not ok]
    res.passed = res.key is not None and not missing
    if res.passed:
        res.reason = "ok"
    elif res.key is None:
        res.reason = "no acceptable answer" + (" (declined)" if res.declined else "")
    else:
        given = [ev["file"] for ev, ok in zip(case["evidence"], res.evidence_retrieved) if ok and ev["file"] in missing]
        res.reason = "not cited: " + ", ".join(missing) + (" (given but not cited)" if given else "")
    return res


def totals(results: list[Result]) -> dict[str, Any]:
    ans = [r for r in results if r.kind == "answerable"]
    una = [r for r in results if r.kind == "unanswerable"]
    a_ok, u_ok = sum(r.passed for r in ans), sum(r.passed for r in una)
    return {
        "answerable": {"passed": a_ok, "total": len(ans), "threshold": ANSWERABLE_THRESHOLD},
        "unanswerable": {"passed": u_ok, "total": len(una), "threshold": UNANSWERABLE_THRESHOLD},
        "answer_correct": sum(r.key is not None for r in ans),
        "evidence_retrieved": sum(all(r.evidence_retrieved) and bool(r.evidence_retrieved) for r in ans),
        "errors": sum(r.error is not None for r in results),
        "met": a_ok >= ANSWERABLE_THRESHOLD and u_ok >= UNANSWERABLE_THRESHOLD,
    }


def format_table(results: list[Result]) -> str:
    lines = [f"{'case':<5} {'type':<10} {'ok':<4} {'s':>6}  {'cited':<12} reason"]
    for r in results:
        cites = ",".join(str(n) for n in r.cited) or "-"
        lines.append(f"{r.case_id:<5} {r.type:<10} {'yes' if r.passed else 'NO':<4} {r.seconds:>6.1f}  {cites:<12} "
                     f"{r.reason}")
    t = totals(results)
    lines.append("")
    lines.append(f"answerable {t['answerable']['passed']}/{t['answerable']['total']}, "
                 f"unanswerable {t['unanswerable']['passed']}/{t['unanswerable']['total']}  "
                 f"(thresholds {ANSWERABLE_THRESHOLD}/30 and {UNANSWERABLE_THRESHOLD}/10: {'met' if t['met'] else 'not met'})")
    lines.append(f"right answer text {t['answer_correct']}/{t['answerable']['total']}, expected excerpts given to the model "
                 f"{t['evidence_retrieved']}/{t['answerable']['total']}, errors {t['errors']}")
    return "\n".join(lines)


# ---- the node ----------------------------------------------------------------------------------------------------

def parse_sse(lines: Iterable[str]) -> Iterable[tuple[str, dict[str, Any]]]:
    """(event, data) pairs of a server-sent event stream."""
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                try:
                    yield event, json.loads("\n".join(data))
                except ValueError:
                    pass
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        try:
            yield event, json.loads("\n".join(data))
        except ValueError:
            pass


class Node:
    """The few API calls the runner makes, with the token in a header only."""

    def __init__(self, base: str, token: Optional[str], timeout: float) -> None:
        import httpx

        headers = {"authorization": f"Bearer {token}"} if token else {}
        self.base = base.rstrip("/")
        self.http = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout, connect=10.0))

    def _check(self, r: Any) -> Any:
        if r.status_code >= 400:
            raise RuntimeError(f"{r.request.method} {r.request.url.path}: HTTP {r.status_code} {r.text[:300]}")
        return r.json()

    def get(self, path: str) -> Any:
        return self._check(self.http.get(self.base + path))

    def post(self, path: str, **kw: Any) -> Any:
        return self._check(self.http.post(self.base + path, **kw))

    def delete(self, path: str) -> int:
        return self.http.delete(self.base + path).status_code

    def ask(self, prompt: str, session_id: str, project_id: str, *, think: str) -> dict[str, Any]:
        """One turn through the web app's streaming run; the `done` event's data (an `error` event raises)."""
        body = {"prompt": prompt, "session_id": session_id, "project_id": project_id, "regenerate": False,
                "profile": "balanced", "roles": None, "use_router_model": False, "web_search": False, "use_kb": False,
                "think_mode": think}
        with self.http.stream("POST", self.base + "/api/run/stream", json=body) as r:
            if r.status_code >= 400:
                raise RuntimeError(f"/api/run/stream: HTTP {r.status_code} {r.read()[:300]!r}")
            for event, data in parse_sse(r.iter_lines()):
                if event == "done":
                    return data
                if event in {"error", "cancelled"}:
                    raise RuntimeError(f"{event}: {str(data.get('message') or data)[:300]}")
        raise RuntimeError("the stream ended without a done event")

    def cancel(self, session_id: str) -> None:
        try:
            self.http.post(self.base + "/api/run/cancel", json={"session_id": session_id})
        except Exception:
            pass


def read_token(path: Optional[str]) -> Optional[str]:
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip() or None
    return os.environ.get("LOCALMESH_TOKEN") or None


class Run:
    """One measure: the project and chats it made, deleted in `cleanup` whatever happened."""

    def __init__(self, node: Node, cases: dict[str, Any], folder: Path, *, think: str, ready_timeout: float,
                 log: Any = print) -> None:
        self.node, self.cases, self.folder, self.think = node, cases, folder, think
        self.ready_timeout = ready_timeout
        self.log = log
        self.project_id: Optional[str] = None
        self.sessions: list[str] = []
        self.active: Optional[str] = None
        self.sources: list[dict[str, Any]] = []

    def setup(self) -> None:
        name = f"Eval documenti {time.strftime('%Y%m%d-%H%M%S')}"
        self.project_id = self.node.post("/api/projects", json={"name": name})["project"]["project_id"]
        self.log(f"project {self.project_id} created")
        for rel in doc_files(self.folder):
            data = (self.folder / rel).read_bytes()
            # the name the web app sends: the file's own name, never its folder (the two verbale.md collide on purpose)
            out = self.node.post(f"/api/projects/{self.project_id}/sources",
                                 files=[("file", (rel.name, data, "application/octet-stream"))])
            self.sources.extend(out.get("sources") or [])
        self.wait_ready()

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout
        while True:
            rows = self.node.get(f"/api/projects/{self.project_id}/sources")["sources"]
            states = [str(r.get("state")) for r in rows]
            if states and "pending" not in states:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"sources still pending after {self.ready_timeout:.0f}s: {states}")
            time.sleep(1.0)
        bad = [f"{r.get('display_name')}={r.get('state')}" for r in rows if r.get("state") not in {"ready"}]
        self.log(f"{len(rows)} sources indexed" + (f"; not ready: {', '.join(bad)}" if bad else ""))
        expected = len(doc_files(self.folder))
        if len(rows) != expected:
            raise RuntimeError(f"{len(rows)} sources in the project, {expected} files uploaded")

    def ask(self, case: dict[str, Any], hashes: dict[str, str]) -> Result:
        sid = "eval-" + uuid.uuid4().hex[:12]
        self.sessions.append(sid)
        self.active = sid
        t0 = time.monotonic()
        try:
            done = self.node.ask(case["question"], sid, str(self.project_id), think=self.think)
            self.active = None  # an interrupted turn stays active: the cleanup cancels it first
            ctx = done.get("context") or {}
            rows: list[dict[str, Any]] = []
            if done.get("message_id") is not None:
                rows = self.node.get(f"/api/sessions/{sid}/messages/{done['message_id']}/context").get("rows") or []
            return score_case(case, str(done.get("final_answer") or ""), excerpts_from_rows(rows, hashes),
                              context_status=ctx.get("status"), seconds=time.monotonic() - t0)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            self.node.cancel(sid)  # a timed-out turn must not keep the GPU busy
            self.active = None
            return score_case(case, "", [], seconds=time.monotonic() - t0, error=str(exc)[:300])

    def cleanup(self) -> list[str]:
        """Delete the chats and the project (its uploads and their chunks go with it). Returns what failed."""
        problems: list[str] = []
        if self.active:
            self.node.cancel(self.active)
        for sid in self.sessions:
            try:
                if self.node.delete(f"/api/sessions/{sid}") >= 400:
                    problems.append(f"chat {sid}")
            except Exception as exc:
                problems.append(f"chat {sid}: {type(exc).__name__}")
        if self.project_id:
            try:
                code = self.node.delete(f"/api/projects/{self.project_id}?chats=delete")
                if code >= 400 and code != 404:
                    problems.append(f"project {self.project_id}: HTTP {code}")
            except Exception as exc:
                problems.append(f"project {self.project_id}: {type(exc).__name__}")
        return problems


def report(results: list[Result], *, base: str, mock: bool, started: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "measure": "documents",
        "started": started,
        "node": base,
        "mock": mock,
        "totals": totals(results),
        "sources": [{"name": s.get("display_name"), "state": s.get("state")} for s in sources],
        "results": [r.__dict__ for r in results],
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the node's URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--token-file", help="a file holding the node's access token (else LOCALMESH_TOKEN); never printed")
    ap.add_argument("--out", required=True, help="where to write the JSON report")
    ap.add_argument("--mock", action="store_true",
                    help="against `localmesh serve --mock`: checks the plumbing only (scores are meaningless)")
    ap.add_argument("--cases", default=str(CASES_PATH), help="the cases file (default: eval/documents/cases.json)")
    ap.add_argument("--only", help="comma-separated case ids to run (e.g. a01,u03)")
    ap.add_argument("--think", choices=["fast", "deep"], default="fast", help="the composer's Think mode (default fast)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds one answer may take (default 600)")
    ap.add_argument("--ready-timeout", type=float, default=300.0, help="seconds to wait for indexing (default 300)")
    args = ap.parse_args(argv)

    cases_path = Path(args.cases).resolve()
    cases = load_cases(cases_path)
    folder = docs_dir(cases, cases_path)
    selected = [c for c in cases["cases"] if not args.only or c["id"] in set(args.only.split(","))]
    if not selected:
        print("no case selected", file=sys.stderr)
        return 2
    try:
        token = read_token(args.token_file)
    except OSError as exc:
        print(f"cannot read the token file: {type(exc).__name__}", file=sys.stderr)
        return 2

    def _term(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    node = Node(args.base, token, args.timeout)
    run = Run(node, cases, folder, think=args.think, ready_timeout=args.ready_timeout)
    hashes = file_hashes(folder)
    results: list[Result] = []
    code = 2
    try:
        run.setup()
        for i, case in enumerate(selected, 1):
            r = run.ask(case, hashes)
            results.append(r)
            print(f"[{i}/{len(selected)}] {r.case_id} {'ok' if r.passed else 'NO'} ({r.seconds:.1f}s) {r.reason}", flush=True)
        print()
        print(format_table(results))
        if args.mock:
            print("mock backend: canned answers, the scores above say nothing about quality (plumbing check only)")
        t = totals(results)
        if args.mock:
            code = 0 if t["errors"] == 0 else 1
        else:
            full = len(selected) == len(cases["cases"])
            code = 0 if (t["met"] and full) else 1
    except KeyboardInterrupt:
        print("\ninterrupted: cleaning up", file=sys.stderr)
        code = 130
    except Exception as exc:
        print(f"setup failed: {exc}", file=sys.stderr)
        code = 2
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not stop the cleanup half way
        problems = run.cleanup()
        if problems:
            print("cleanup could not delete: " + "; ".join(problems), file=sys.stderr)
            code = code or 1
        else:
            print(f"cleaned up: project {run.project_id or '-'} and {len(run.sessions)} chat(s) deleted")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = report(results, base=args.base, mock=args.mock, started=started, sources=run.sources)
        data["cleanup_problems"] = problems
        data["exit_code"] = code
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"report: {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
