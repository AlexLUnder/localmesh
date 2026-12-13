"""LocalMesh governs the GPU: one queue decides which service holds the card.

A GPU shared by several services (the chat model, an image worker, a video model, Ollama) needs one referee.
Before this module each service ran its own turns (the image worker stopped the chat model when it had
work), and LocalMesh could only wait. Now LocalMesh is the referee:

* every job asks for a **lease** on a tenant ("llm", "flux", "video"); leases of the tenant that holds the
  GPU run at once, others wait while the governor switches: the current holder releases the card (the chat
  server is stopped, the image model unloaded, the video worker closed) and the next one is prepared;
* a holder that is working is never interrupted: a switch waits for its active leases to end and for the
  service itself to be idle (the chat server's /slots, the image worker's GPU lock);
* the default tenant (the chat model) comes first: it gets the card back as soon as another holder is idle,
  and after a switch back it keeps the card for `min_default_s` while chats keep coming, so images and
  chats do not ping-pong; a batch of images or videos runs in one turn, up to `max_turn_s` when chats wait;
* when nothing asks for a non-default holder for `idle_release_s`, the card goes back to the chat model;
  when the same holder comes back soon after its last turn (images asked one at a time, a few seconds or
  minutes apart), that wait doubles each time, up to `max_idle_release_s`: handing the card back costs a
  minute of chat model restart that the next image would wait out. A chat still takes the card at once;
* Ollama is not a tenant (it loads models by itself) but is kept in check: models it left idle in VRAM are
  unloaded, and all of them when the card changes hands.

Tenants are small objects with four methods (`is_loaded`, `busy`, `release`, `prepare`) so the policy is
tested with fakes and the real services live in their own classes below.
"""

from __future__ import annotations

import logging
import os
import secrets
import shlex
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Protocol

import httpx

from localmesh.runtime.probe import probe_timeout

_log = logging.getLogger("localmesh.gpu")

#: owner name of the shared GPU lock file while a program outside LocalMesh holds a lease (#197): the node's own
#: guards (e.g. a chat model turn guard) see the card is taken and leave the chat model alone
LEASE_LOCK_PREFIX = "localmesh-lease-"
#: owner name of the shared GPU lock file while the chat model is released for inactivity (`localmesh-park-<pid>`):
#: the node's turn guard sees the card is taken on purpose and does not start the chat model again
PARK_LOCK_PREFIX = "localmesh-park-"
#: an empty lock file older than this was left by a writer that crashed before writing its name: removed at start
EMPTY_LOCK_STALE_S = 600.0


class GpuLockFile:
    """The shared GPU lock file (`gpu.lock`) that LocalMesh and the user's other programs take in turn.

    LocalMesh writes it under its own names only and never removes or overwrites a lock that is not its own:

    * taking it publishes the name atomically: the content goes to a temp file first, which is then hard-linked to
      the lock path (`os.link` fails when the lock exists), so a crash never leaves an empty lock behind; where
      links are not supported, an exclusive create plus write;
    * removing it moves the lock to a unique temp name first and reads it there: only a lock that still names us
      is deleted, anything else (a writer that does not create exclusively replaced it meanwhile) is put back
      without overwriting a newer lock; when one is there already, the moved lock stays aside and is put back later;
    * a removal that fails (on Windows a lock another process has open cannot be moved) is retried by `retry()`,
      called from the governor's and the lease reaper's checks, until it succeeds or the lock is not ours any more.
    """

    def __init__(self, path: str, log: Callable[[str], None]) -> None:
        self.path = str(path)
        self.log = log
        self._mu = threading.RLock()
        self.pending: set[str] = set()  # our owner names whose removal failed: retried
        self.aside: set[str] = set()  # temp files holding a lock that is not ours, to be put back

    def _tmp(self, kind: str) -> str:
        d, base = os.path.split(self.path)
        return os.path.join(d, f".{base}.{kind}-{os.getpid()}-{secrets.token_hex(4)}")

    def owner(self) -> Optional[str]:
        """Who the lock names now ("" when it is empty or unreadable), None when there is none."""
        return _read_owner(self.path)

    def take(self, name: str, *, quiet: bool = False) -> bool:
        """Make the lock name `name` if nobody holds it. True when it names `name`."""
        with self._mu:
            owner = self.owner()
            if owner == name:
                self.pending.discard(name)
                return True
            if owner is not None:
                return False
            tmp = self._tmp("new")
            try:
                with open(tmp, "x", encoding="utf-8") as fh:
                    fh.write(name)
                try:
                    os.link(tmp, self.path)  # atomic and exclusive, with the content already in place
                except FileExistsError:
                    return False
                except (OSError, NotImplementedError, AttributeError) as exc:
                    if isinstance(exc, PermissionError) and os.path.exists(self.path):
                        return False
                    return self._take_excl(name)  # a file system without hard links
            except OSError as exc:
                if not quiet:
                    self.log(f"could not write the GPU lock {name}: {exc}")
                return False
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            self.pending.discard(name)
            return True

    def _take_excl(self, name: str) -> bool:
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(name)
        return True

    def drop(self, name: str) -> bool:
        """Remove the lock if it names `name`. True when it no longer does (removed, or somebody else's now);
        False when it could not be removed now: kept in `pending` and retried."""
        with self._mu:
            done = self._remove_if(lambda owner: owner == name)
            if done:
                self.pending.discard(name)
            else:
                self.pending.add(name)
            return done

    def clear_empty(self, min_age_s: float = EMPTY_LOCK_STALE_S) -> bool:
        """Remove an EMPTY lock older than `min_age_s` (a writer crashed before writing its name). Startup only."""
        with self._mu:
            try:
                st = os.stat(self.path)
            except OSError:
                return False
            if st.st_size or time.time() - st.st_mtime < min_age_s:
                return False
            tmp = self._tmp("drop")
            try:
                os.rename(self.path, tmp)
            except OSError:
                return False
            try:
                empty = os.path.getsize(tmp) == 0
            except OSError:
                empty = False
            if empty:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return True
            self.aside.add(tmp)  # written meanwhile: somebody's lock, put back
            self._put_back(tmp)
            return False

    def _remove_if(self, pred: Callable[[str], bool]) -> bool:
        owner = self.owner()
        if owner is None or not pred(owner):
            return True  # not there, or not ours: nothing to do
        tmp = self._tmp("drop")
        try:
            os.rename(self.path, tmp)  # unique target: never overwrites; fails while another process has it open
        except FileNotFoundError:
            return True
        except OSError as exc:
            self.log(f"could not remove the GPU lock {owner} (retried): {exc}")
            return False
        moved = _read_owner(tmp)
        if moved is not None and pred(moved):
            try:
                os.remove(tmp)
            except OSError as exc:  # ours, set aside under a temp name: the lock path is already free
                self.log(f"could not delete {tmp}: {exc}")
            return True
        # somebody else's lock replaced ours between the read and the move: put it back, never over a newer one
        self.aside.add(tmp)
        self._put_back(tmp)
        return True

    def _put_back(self, tmp: str) -> None:
        try:
            try:
                os.link(tmp, self.path)
            except FileExistsError:
                self.log(f"a GPU lock appeared while another one was set aside: {tmp} is put back later")
                return
            except (OSError, NotImplementedError, AttributeError):
                if os.path.exists(self.path):
                    self.log(f"a GPU lock appeared while another one was set aside: {tmp} is put back later")
                    return
                os.rename(tmp, self.path)  # no hard links here: rename only onto a path that is free
                self.aside.discard(tmp)
                return
            # the lock is back at its path: tmp is only a second name of the same file now. Forget it first, so a
            # failed delete (Windows: a reader has it open) can never put a released lock back later.
            self.aside.discard(tmp)
            try:
                os.remove(tmp)
            except OSError as exc:
                self.log(f"could not remove the spare name {tmp} of a GPU lock that is back in place: {exc}")
        except FileNotFoundError:
            self.aside.discard(tmp)
        except OSError as exc:
            self.log(f"could not put the GPU lock back from {tmp} (retried): {exc}")

    def retry(self) -> None:
        """Finish removals and put-backs that failed before."""
        with self._mu:
            for name in list(self.pending):
                self.drop(name)
            for tmp in list(self.aside):
                self._put_back(tmp)


def _read_owner(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except FileNotFoundError:
        return None
    except OSError:
        return ""  # there, but unreadable: somebody's, never ours to touch


class Tenant(Protocol):
    name: str

    def is_loaded(self) -> bool: ...  # holds VRAM now
    def busy(self) -> bool: ...  # working on something LocalMesh did not lease (must not be stopped)
    def release(self) -> None: ...  # free the card; blocks until it is free
    def prepare(self) -> None: ...  # make the service ready on the card; blocks until it is


class GpuBusy(RuntimeError):
    """The lease could not be had in time (or was cancelled)."""


class TenantStartError(RuntimeError):
    """The tenant taking the card could not be started (its prepare() failed): not the previous holder's stop."""

    def __init__(self, tenant: str, cause: BaseException) -> None:
        super().__init__(str(cause) or type(cause).__name__)
        self.tenant = tenant
        self.cause = cause


class GpuGovernor:
    def __init__(
        self,
        tenants: dict[str, Tenant],
        default: str,
        *,
        min_default_s: float = 120.0,
        quiet_s: float = 45.0,
        max_turn_s: float = 300.0,
        idle_release_s: float = 60.0,
        max_idle_release_s: float = 480.0,
        burst_window_s: float = 600.0,
        janitor: Optional["OllamaJanitor"] = None,
        lock_path: Optional[str] = None,
        own_lock_prefixes: tuple[str, ...] = ("living-table-", "localmesh-"),
        default_idle_release_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = lambda m: print(f"[LocalMesh GPU] {m}", file=sys.stderr),
        background: bool = True,
    ) -> None:
        if default not in tenants:
            raise ValueError(f"default tenant '{default}' is not configured")
        self.tenants = tenants
        self.default = default
        self.min_default_s = min_default_s
        self.quiet_s = quiet_s
        self.max_turn_s = max_turn_s
        self.idle_release_s = idle_release_s
        self.max_idle_release_s = max(idle_release_s, max_idle_release_s)
        self.burst_window_s = burst_window_s
        self.janitor = janitor
        self.lock_path = lock_path
        self.own_lock_prefixes = own_lock_prefixes
        #: release the card when the default tenant (the chat model) has been idle this long; None: never
        #: (the setting "release the card after N minutes of chat inactivity", off by default)
        self.default_idle_release_s = default_idle_release_s
        self.parked = False  # the default tenant was released for inactivity: nobody holds the card on purpose
        #: the shared GPU lock file; while parked it names `park_owner`, so the node's own guards (a turn guard that
        #: restarts the chat model when no lock exists) leave the chat model stopped
        self.lockfile: Optional[GpuLockFile] = GpuLockFile(lock_path, log) if lock_path else None
        self.park_owner = PARK_LOCK_PREFIX + str(os.getpid())
        self.park_lock = False
        self.clock = clock
        self.log = log
        self._cv = threading.Condition()
        self.active = {n: 0 for n in tenants}
        self.waiting = {n: 0 for n in tenants}
        now = clock()
        self.last_used = {n: now for n in tenants}
        self.switching: Optional[tuple[str, str]] = None  # (from, to) while a switch runs
        self.turn_started = now
        self.turn_ended: dict[str, float] = {}  # when each tenant last lost the card
        self.streak = {n: 0 for n in tenants}  # turns of a tenant that came back soon after the previous one
        self._clear_stale_locks()
        self.holder: Optional[str] = self._detect_holder()
        self.history: list[dict] = []  # recent switches, for the UI
        self._stop = threading.Event()
        if background:
            threading.Thread(target=self._loop, name="gpu-governor", daemon=True).start()

    # -- the shared GPU lock file --------------------------------------------------------------
    def _clear_stale_locks(self) -> None:
        """At start LocalMesh holds no lock: a park lock left by a previous run is removed, and so is an empty lock
        older than `EMPTY_LOCK_STALE_S` (a writer crashed before writing its name). Lease locks: ExternalLeases."""
        lf = self.lockfile
        if lf is None:
            return
        owner = lf.owner()
        if owner and owner.startswith(PARK_LOCK_PREFIX):
            lf.drop(owner)  # retried by tick if it cannot be removed now
            self.log(f"removed the GPU lock of a previous run's idle release ({owner})")
        elif owner == "" and lf.clear_empty():
            self.log(f"removed an empty GPU lock older than {EMPTY_LOCK_STALE_S / 60:.0f} min")

    def _drop_park_lock(self) -> None:
        """The card is not parked any more: give the lock back (only while it still names us; retried if it fails)."""
        self.park_lock = False
        if self.lockfile is not None:
            self.lockfile.drop(self.park_owner)

    def _check_parked(self) -> None:
        """While parked, look again who is on the card: the node's own guard (or the user) may have started the
        chat model again. Then it holds the card and the governor stops it before anyone else takes it."""
        with self._cv:
            if not self.parked or self.switching is not None:
                return
        found = self._detect_holder()  # probes over HTTP: without the lock
        with self._cv:
            if not self.parked or self.switching is not None:
                return
            if found is None:
                if self.lockfile is not None and not self.park_lock:
                    # somebody held the lock when the card was parked: take it once it is free (under the lock, so
                    # a switch that starts now drops it after this)
                    self.park_lock = self.lockfile.take(self.park_owner, quiet=True)
                return
            self.log(f"{found} came back on the GPU while it was released for inactivity: it holds the card again")
            now = self.clock()
            self.holder = found
            self.parked = False
            self.turn_started = now
            self.last_used[found] = now
            self._drop_park_lock()
            self._cv.notify_all()

    # -- state ---------------------------------------------------------------------------------
    def foreign_lock(self) -> Optional[str]:
        """Who holds the shared GPU lock when it is a program LocalMesh does not govern (e.g. a test of another
        app), else None. While it is held nobody is started or stopped: the card is that program's."""
        if not self.lock_path:
            return None
        try:
            with open(self.lock_path, encoding="utf-8", errors="replace") as fh:
                owner = fh.read().strip()
        except OSError:
            return None
        if owner.startswith(LEASE_LOCK_PREFIX) or owner.startswith(self.own_lock_prefixes):
            return None  # the image worker's per-render lock or LocalMesh's video worker: governed tenants
        return owner or "another program"

    def _detect_holder(self) -> Optional[str]:
        try:
            if self.tenants[self.default].is_loaded():
                return self.default
            for name, t in self.tenants.items():
                if name != self.default and t.is_loaded():
                    return name
        except Exception as exc:  # a probe failed: decide on the first lease
            self.log(f"could not tell who holds the GPU: {exc}")
        return None

    def status(self) -> dict:
        with self._cv:
            now = self.clock()
            return {
                "holder": self.holder,
                "foreign_lock": self.foreign_lock(),
                "switching": list(self.switching) if self.switching else None,
                "active": dict(self.active),
                "waiting": dict(self.waiting),
                "held_for_s": round(now - self.turn_started),
                "idle_release_s": (round(self.idle_release_for(self.holder))
                                   if self.holder and self.holder != self.default else None),
                "history": self.history[-10:],
                "default_idle_release_s": self.default_idle_release_s,
                "parked": self.parked,
                # programs outside LocalMesh holding a lease (ExternalProgramTenant), shown instead of "external"
                "external_programs": [p for t in self.tenants.values() for p in dict(getattr(t, "holders", {}) or {}).values()],
            }

    def holder_busy(self) -> bool:
        """The current holder is working (leased or by itself): a newcomer would wait for it to finish."""
        with self._cv:
            holder = self.holder
            if holder is None or self.switching:
                return bool(self.switching)
            if self.active.get(holder):
                return True
        try:
            return self.tenants[holder].busy()
        except Exception:
            return False

    def idle_release_for(self, name: str) -> float:
        """How long an idle non-default holder keeps the card: longer while its jobs come in bursts."""
        return min(self.idle_release_s * 2 ** self.streak.get(name, 0), self.max_idle_release_s)

    # -- policy --------------------------------------------------------------------------------
    def _may_switch_to(self, name: str) -> bool:
        """Called with the lock held, when `name` waits and the holder is someone else."""
        if self.foreign_lock():
            return False  # another program owns the card: start or stop nothing until it lets go
        holder = self.holder
        if holder is None:
            return True
        if self.active[holder]:
            return False
        now = self.clock()
        if name == self.default:
            # the chat model comes first, but a batch of the holder's own jobs may finish (up to max_turn_s)
            return not (self.waiting[holder] and now - self.turn_started < self.max_turn_s)
        if holder == self.default:
            recent_chat = now - self.last_used[self.default] < self.quiet_s
            if recent_chat and now - self.turn_started < self.min_default_s:
                return False  # just switched back and chats keep coming: let them have the card
        return True

    def _must_drain(self, name: str) -> bool:
        """New leases of the holder wait (so it drains) when others have waited a full turn."""
        if name != self.holder:
            return False
        others = any(self.waiting[n] for n in self.tenants if n != name)
        return others and self.clock() - self.turn_started >= self.max_turn_s

    # -- leases --------------------------------------------------------------------------------
    @contextmanager
    def lease(self, name: str, *, cancel: Optional[threading.Event] = None, timeout_s: Optional[float] = None,
              notify: Optional[Callable[[str], None]] = None,
              on_phase: Optional[Callable[[str, str], None]] = None) -> Iterator[None]:
        self.acquire(name, cancel=cancel, timeout_s=timeout_s, notify=notify, on_phase=on_phase)
        try:
            yield
        finally:
            self.release(name)

    def acquire(self, name: str, *, cancel: Optional[threading.Event] = None, timeout_s: Optional[float] = None,
                notify: Optional[Callable[[str], None]] = None,
                on_phase: Optional[Callable[[str, str], None]] = None) -> None:
        """Take the card for `name`. `on_phase(phase, detail)` hears the timed phases: "queue" (with what the
        lease waits for, again when that changes), "gpu_switch" (the holder gives the card back) and "load"."""
        if name not in self.tenants:
            raise KeyError(f"unknown GPU tenant '{name}'")
        deadline = None if timeout_s is None else self.clock() + timeout_s
        told = False
        said = ""  # the last wait reason on_phase heard
        with self._cv:
            self.waiting[name] += 1
        try:
            while True:
                switch_from: Optional[str] = None
                with self._cv:
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise GpuBusy("cancelled")
                        if deadline is not None and self.clock() >= deadline:
                            raise GpuBusy(f"the GPU stayed with {self.holder} for {timeout_s:.0f} s")
                        if self.switching is None and self.holder == name and not self._must_drain(name):
                            self.active[name] += 1
                            self.last_used[name] = self.clock()
                            return
                        holder_busy: Optional[bool] = None  # probed only when the switch hinges on it
                        if self.switching is None and self.holder != name and self._may_switch_to(name):
                            holder_busy = self._holder_busy_unlocked()
                            if not holder_busy:
                                switch_from = self.holder
                                self.switching = (switch_from or "", name)
                                break
                        if notify is not None and not told:
                            told = True
                            note = self._lend_note()
                            notify(f"waiting for the GPU ({note or (self.holder or 'nobody') + ' has it'})")
                        if on_phase is not None:
                            reason = self._wait_reason(name, holder_busy)
                            if reason != said:
                                said = reason
                                # never call out with the lock held: the hook writes to the job log
                                self._cv.release()
                                try:
                                    _tell(on_phase, "queue", reason)
                                finally:
                                    self._cv.acquire()
                                continue  # the state may have changed meanwhile: look again before waiting
                        self._cv.wait(1.0)
                self._switch(switch_from, name, notify, on_phase)
        finally:
            with self._cv:
                self.waiting[name] -= 1
                self._cv.notify_all()

    def _wait_reason(self, name: str, holder_busy: Optional[bool] = None) -> str:
        """What a lease for `name` waits for, in words (called with the lock held). `holder_busy`: what the
        acquire loop learnt from the holder this round (None: it did not ask); never probed here, under the lock."""
        foreign = self.foreign_lock()
        if foreign:
            return f"another program holds the GPU lock ({foreign})"
        if self.switching is not None:
            return f"the GPU is switching from {self.switching[0] or 'nobody'} to {self.switching[1] or 'nobody'}"
        note = self._lend_note()
        if note:
            return note
        holder = self.holder
        if holder == name:
            return f"{name} lets the others take a turn first"
        if holder is not None and holder_busy:
            return f"{holder} is working on the GPU"
        if holder is not None:
            return f"{holder} has the GPU for its minimum turn"
        return "waiting for the GPU"

    def _lend_note(self) -> Optional[str]:
        """"GPU lent to Blender, back at 14:30" while a program outside LocalMesh holds the card (no lock taken)."""
        holder = self.holder
        if holder is None or holder not in self.tenants:
            return None
        note = getattr(self.tenants[holder], "wait_note", None)
        try:
            return note() if callable(note) else None
        except Exception:
            return None

    def _holder_busy_unlocked(self) -> bool:
        holder = self.holder
        if holder is None:
            return False
        try:
            return self.tenants[holder].busy()
        except Exception:
            return False

    def release(self, name: str) -> None:
        with self._cv:
            self.active[name] = max(0, self.active[name] - 1)
            self.last_used[name] = self.clock()
            self._cv.notify_all()

    def _switch(self, frm: Optional[str], to: str, notify: Optional[Callable[[str], None]] = None,
                on_phase: Optional[Callable[[str, str], None]] = None) -> None:
        """Runs without the lock; `self.switching` keeps everybody else out."""
        t0 = self.clock()
        ok = False
        try:
            if notify is not None:
                notify(f"switching the GPU from {frm or 'nobody'} to {to}")
            self.log(f"switch {frm or '-'} -> {to}")
            if frm is None:
                # nobody holds it as far as the governor knows (parked, a failed switch): look again, a service
                # started outside LocalMesh (the node's turn guard) must leave the card before `to` is loaded
                found = self._detect_holder()
                if found is not None and found != to:
                    self.log(f"{found} is on the GPU although nobody took it: it is stopped first")
                    frm = found
                    with self._cv:
                        self.switching = (frm, to)
            if self.parked or self.park_lock:
                with self._cv:
                    self._drop_park_lock()
                    self.parked = False
            if on_phase is not None:
                _tell(on_phase, "gpu_switch", f"{frm or 'nobody'} → {to}")
            if frm:
                self.tenants[frm].release()
            if self.janitor is not None:
                self.janitor.free(everything=True)
            if on_phase is not None:
                _tell(on_phase, "load", to)
            try:
                self.tenants[to].prepare()
            except Exception as exc:
                raise TenantStartError(to, exc) from exc
            ok = True
        finally:
            with self._cv:
                if ok:
                    now = self.clock()
                    if frm:
                        self.turn_ended[frm] = now
                    if to != self.default:
                        back_soon = now - self.turn_ended.get(to, float("-inf")) < self.burst_window_s
                        self.streak[to] = self.streak[to] + 1 if back_soon else 0
                    self.holder = to
                    self.parked = False
                    self.turn_started = now
                    self.last_used[to] = self.turn_started
                else:
                    self.holder = self._detect_holder()
                self.history.append({"from": frm, "to": to, "ok": ok, "seconds": round(self.clock() - t0, 1),
                                     "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
                del self.history[:-50]
                self.switching = None
                self._cv.notify_all()

    # -- background ----------------------------------------------------------------------------
    def tick(self) -> None:
        """Give the card back to the default tenant after an idle non-default turn; keep Ollama in check."""
        if self.lockfile is not None:
            self.lockfile.retry()  # removals of our locks that failed (Windows: the file was open elsewhere)
        if self.foreign_lock():
            return  # another program owns the card (and its own lock): leave everything as it is
        self._check_parked()
        go = None
        park = False
        with self._cv:
            h = self.holder
            if (self.switching is None and h is not None and h != self.default and not self.active[h]
                    and not any(self.waiting.values()) and self.clock() - self.last_used[h] >= self.idle_release_for(h)
                    and not self._holder_busy_unlocked()):
                go = h
                self.switching = (h, self.default)
            elif self.switching is None and h is None and not self.parked and not any(self.waiting.values()):
                go = ""  # nobody holds it (e.g. a failed switch): bring the default back
                self.switching = ("", self.default)
            elif (self.default_idle_release_s and self.switching is None and h == self.default and not self.active[h]
                    and not any(self.waiting.values())
                    and self.clock() - self.last_used[h] >= self.default_idle_release_s
                    and not self._holder_busy_unlocked()):
                self.switching = (h, "")
                park = True
        if park:
            self._park()
        elif go is not None:
            try:
                self._switch(go or None, self.default)
            except Exception as exc:
                self.log(f"could not give the GPU back to {self.default}: {exc}")
        if self.janitor is not None:
            try:
                self.janitor.free(everything=False)
            except Exception as exc:
                self.log(f"Ollama check failed: {exc}")

    def _park(self) -> None:
        """The chat model was idle for `default_idle_release_s`: free the card for other apps. The next chat
        brings it back (a switch from nobody); until then the card stays free (`parked`)."""
        ok = False
        t0 = self.clock()
        try:
            self.log(f"{self.default} idle for {self.default_idle_release_s:.0f} s: releasing the GPU")
            self.tenants[self.default].release()
            if self.janitor is not None:
                self.janitor.free(everything=True)
            ok = True
            if self.lockfile is not None:
                # `switching` keeps every switch out until this is written: the lock never outlives the park
                self.park_lock = self.lockfile.take(self.park_owner)
                if not self.park_lock:
                    self.log(f"the GPU lock is held by {self.lockfile.owner() or 'another program'}: "
                             "the idle release takes it once it is free")
        except Exception as exc:
            self.log(f"could not release {self.default} after inactivity: {exc}")
        finally:
            with self._cv:
                if ok:
                    self.turn_ended[self.default] = self.clock()
                    self.holder = None
                    self.parked = True
                self.history.append({"from": self.default, "to": None, "ok": ok, "seconds": round(self.clock() - t0, 1),
                                     "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "why": "idle"})
                del self.history[:-50]
                self.switching = None
                self._cv.notify_all()

    def _loop(self) -> None:
        while not self._stop.wait(5.0):
            try:
                self.tick()
            except Exception as exc:
                self.log(f"tick failed: {exc}")

    def close(self) -> None:
        """Stop the loop and never leave our park lock behind: a LocalMesh that is not started again must not
        keep the other programs (and the node's own turn guard) waiting on it."""
        self._stop.set()
        if self.park_lock:
            self._drop_park_lock()


# --------------------------------------------------------------------------------------------
# Programs outside LocalMesh: leases over HTTP / MCP
# --------------------------------------------------------------------------------------------


class ExternalProgramTenant:
    """A program LocalMesh does not run (a training job, another app's test) that takes the card with a lease.

    The governor frees the card for it like for any tenant (the chat model is stopped, FLUX unloaded, Ollama
    emptied); the program frees the card itself before it gives the lease back, so release/prepare do nothing.
    """

    def __init__(self, name: str = "external") -> None:
        self.name = name
        self.holders: dict[str, str] = {}  # lease id -> program name
        self.ends_at: dict[str, float] = {}  # lease id -> when it gives the card back (wall clock), if it is known

    def is_loaded(self) -> bool:
        return bool(self.holders)

    def busy(self) -> bool:
        return bool(self.holders)

    def release(self) -> None:
        pass

    def prepare(self) -> None:
        pass

    def wait_note(self) -> Optional[str]:
        """What a LocalMesh job that waits for the card is told: "GPU lent to Blender, back at 14:30"."""
        for lease_id, program in list(self.holders.items()):
            ends = self.ends_at.get(lease_id)
            if ends:
                return f"GPU lent to {program}, back at {time.strftime('%H:%M', time.localtime(ends))}"
            return f"GPU lent to {program}"
        return None


class ExternalLeases:
    """Leases on the card for programs outside LocalMesh, one program at a time, each with an expiry.

    `acquire` blocks until the governor hands the card over (or `wait_s` passes). A lease lasts `ttl_s` and is
    extended with `renew`; one that is neither renewed nor released expires and the card goes back to the
    chat model, so a program that crashed cannot keep the GPU. A lease taken with `hold_s` (the owner lending
    the card from the web app) renews itself here, server side, until `hold_s` has passed (at most `MAX_HOLD_S`):
    closing the browser does not drop it.

    While a lease holds the card, the shared GPU lock file (`gov.lock_path`) names it (`localmesh-lease-<id>`), so
    the node's own guards see the card is taken. The file is written only when nobody holds it, and removed
    only while it still names that lease: another program's lock is never touched.
    """

    MAX_TTL_S = 3600.0
    MAX_WAIT_S = 1800.0
    MAX_HOLD_S = 8 * 3600.0  # "until I take it back" stops here, so a forgotten lend cannot keep the card for days
    SELF_RENEW_S = 600.0  # a self-renewing lease is extended by this much on every check

    def __init__(self, gov: GpuGovernor, tenant: str = "external", *, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time, background: bool = True) -> None:
        program_tenant = gov.tenants.get(tenant)
        if not isinstance(program_tenant, ExternalProgramTenant):
            raise ValueError(f"tenant '{tenant}' is not an ExternalProgramTenant")
        self.program_tenant = program_tenant
        self.gov = gov
        self.tenant = tenant
        self.clock = clock
        self.wall = wall
        self._one = threading.Lock()  # one program on the card at a time; released by whoever ends the lease
        self._mu = threading.Lock()
        self.leases: dict[str, dict] = {}
        self._stop = threading.Event()
        #: when a lend that a previous run had going was found cut by the restart (wall clock), until it is told
        self.interrupted_at: Optional[float] = None
        self._clear_stale_lock()
        if background:
            threading.Thread(target=self._loop, name="gpu-leases", daemon=True).start()

    # -- the shared GPU lock file --------------------------------------------------------------
    def _lock_owner(self) -> Optional[str]:
        """Who the lock file names now ("" when it is empty), None when there is none (or no lock is configured)."""
        lf = self.gov.lockfile
        return lf.owner() if lf is not None else None

    def _clear_stale_lock(self) -> None:
        """At start no lease exists: a lock naming one was left by a LocalMesh that crashed, was killed or was
        restarted while it lent the card. It is removed, and the web app hears once that the lend ended."""
        lf = self.gov.lockfile
        owner = lf.owner() if lf is not None else None
        if lf is None or not owner or not owner.startswith(LEASE_LOCK_PREFIX):
            return
        self.interrupted_at = self.wall()
        _log.warning("a GPU lend was interrupted by a LocalMesh restart (stale lock %s)", owner)
        if lf.drop(owner):
            self.gov.log(f"removed a stale GPU lock of a previous run ({owner}): its lend ended with the restart")
        else:
            self.gov.log(f"could not remove the stale GPU lock {owner} yet: retried")

    def _hold_lock(self, lease_id: str, *, quiet: bool = False) -> bool:
        """Make the lock file name this lease; never overwrite anybody else's. True when it names the lease.
        `quiet`: the reaper's retry every few seconds, which does not log the same failure again."""
        lf = self.gov.lockfile
        return lf.take(LEASE_LOCK_PREFIX + lease_id, quiet=quiet) if lf is not None else False

    def _drop_lock(self, lease_id: str) -> None:
        """Remove the lease's lock if it still names it; a removal that fails now is retried by every check."""
        lf = self.gov.lockfile
        if lf is not None:
            lf.drop(LEASE_LOCK_PREFIX + lease_id)

    # -- leases --------------------------------------------------------------------------------
    def _clamp(self, value: Optional[float], default: float, top: float) -> float:
        try:
            v = float(value) if value is not None else default
        except (TypeError, ValueError):
            v = default
        return max(1.0, min(v, top))

    def _view(self, lease_id: str, lease: dict) -> dict:
        now = self.clock()
        out = {"lease_id": lease_id, "program": lease["program"], "held_s": round(now - lease["started"]),
               "expires_in_s": max(0, round(lease["expires"] - now)),
               # None: no lock file on this node; False: another program holds it (the node's guard may act)
               "lock": bool(lease.get("lock")) if self.gov.lockfile is not None else None}
        if lease.get("until") is not None:
            ends_in = max(0.0, lease["until"] - now)
            out.update(ends_in_s=round(ends_in), ends_at=round(self.wall() + ends_in),
                       until_back=bool(lease.get("until_back")), self_renewing=True)
        return out

    def _set_end(self, lease_id: str, lease: dict) -> None:
        if lease.get("until") is not None:
            self.program_tenant.ends_at[lease_id] = self.wall() + max(0.0, lease["until"] - self.clock())

    def acquire(self, program: str, *, ttl_s: Optional[float] = None, wait_s: Optional[float] = None,
                cancel: Optional[threading.Event] = None, hold_s: Optional[float] = None,
                until_back: bool = False) -> dict:
        program = (str(program or "").strip() or "external program")[:80]
        ttl = self._clamp(ttl_s, 600.0, self.MAX_TTL_S)
        wait = self._clamp(wait_s, 600.0, self.MAX_WAIT_S)
        deadline = self.clock() + wait
        if not self._acquire_one(wait, cancel):
            if cancel is not None and cancel.is_set():
                raise GpuBusy("cancelled")
            with self._mu:
                who = ", ".join(lease["program"] for lease in self.leases.values()) or "another program"
            raise GpuBusy(f"the GPU stayed with {who} for {wait:.0f} s")
        try:
            self.gov.acquire(self.tenant, timeout_s=max(1.0, deadline - self.clock()), cancel=cancel)
        except BaseException:
            self._one.release()
            raise
        lease_id = secrets.token_hex(8)
        now = self.clock()
        lease: dict[str, Any] = {"program": program, "started": now, "expires": now + ttl}
        if hold_s is not None:
            hold = self._clamp(hold_s, self.MAX_HOLD_S, self.MAX_HOLD_S)
            lease.update(until=now + hold, until_back=bool(until_back),
                         expires=now + min(self.SELF_RENEW_S, hold))
        with self._mu:
            self.leases[lease_id] = lease
            self.program_tenant.holders[lease_id] = program
            self._set_end(lease_id, lease)
        lease["lock"] = self._hold_lock(lease_id)
        if self.gov.lock_path and not lease["lock"]:
            self.gov.log(f"lease {lease_id}: the GPU lock is held by {self._lock_owner() or 'another program'}, "
                         "left as it is")
        self.gov.log(f"lease {lease_id} to {program} for "
                     f"{(lease['until'] - now) if 'until' in lease else ttl:.0f} s")
        return self._view(lease_id, lease)

    def _acquire_one(self, wait: float, cancel: Optional[threading.Event]) -> bool:
        """Wait for the program before (if any), a second at a time so Take it back ends the wait (real time:
        a thread lock waits in seconds whatever `clock` says)."""
        end = time.monotonic() + wait
        while True:
            if self._one.acquire(timeout=min(1.0, max(0.0, end - time.monotonic()))):
                return True
            if (cancel is not None and cancel.is_set()) or time.monotonic() >= end:
                return False

    def renew(self, lease_id: str, ttl_s: Optional[float] = None) -> dict:
        ttl = self._clamp(ttl_s, 600.0, self.MAX_TTL_S)
        with self._mu:
            lease = self.leases.get(lease_id)
            if lease is None:
                raise KeyError(lease_id)
            lease["expires"] = self.clock() + ttl
            if lease.get("until") is not None:
                lease["until"] = max(lease["until"], lease["expires"])
                self._set_end(lease_id, lease)
            return self._view(lease_id, lease)

    def extend(self, lease_id: str, add_s: float) -> dict:
        """Lend the card for `add_s` more (a self-renewing lease), never past `MAX_HOLD_S` from now."""
        add = self._clamp(add_s, 1800.0, self.MAX_HOLD_S)
        with self._mu:
            lease = self.leases.get(lease_id)
            if lease is None:
                raise KeyError(lease_id)
            now = self.clock()
            base = lease["until"] if lease.get("until") is not None else lease["expires"]
            lease["until"] = min(max(base, now) + add, now + self.MAX_HOLD_S)
            lease["expires"] = min(max(lease["expires"], now + min(self.SELF_RENEW_S, add)), lease["until"])
            self._set_end(lease_id, lease)
            return self._view(lease_id, lease)

    def release(self, lease_id: str, *, why: str = "released") -> bool:
        with self._mu:
            lease = self.leases.pop(lease_id, None)
            if lease is None:
                return False
            self.program_tenant.holders.pop(lease_id, None)
            self.program_tenant.ends_at.pop(lease_id, None)
        self._drop_lock(lease_id)  # before the chat model is brought back: the card is free from now
        self.gov.release(self.tenant)
        self._one.release()
        self.gov.log(f"lease {lease_id} of {lease['program']} {why} after {self.clock() - lease['started']:.0f} s")
        return True

    def reap(self) -> None:
        if self.gov.lockfile is not None:
            self.gov.lockfile.retry()
        now = self.clock()
        with self._mu:
            for lease in self.leases.values():
                until = lease.get("until")
                if until is not None and lease["expires"] < until:
                    # self-renewing: the server keeps it alive (no client needed) up to its end
                    lease["expires"] = min(max(lease["expires"], now + self.SELF_RENEW_S), until)
            expired = [lid for lid, lease in self.leases.items() if lease["expires"] <= now]
            alive = [lid for lid in self.leases if lid not in expired]
        for lid in expired:
            self.release(lid, why="expired")
        for lid in alive:
            # the lock was taken by somebody when the lease started, or removed meanwhile: take it once it is free
            held = self._hold_lock(lid, quiet=True)
            with self._mu:
                if lid in self.leases:
                    self.leases[lid]["lock"] = held
                elif held:
                    self._drop_lock(lid)  # released while we wrote it

    def status(self) -> list[dict]:
        with self._mu:
            return [self._view(lid, lease) for lid, lease in self.leases.items()]

    def _loop(self) -> None:
        while not self._stop.wait(5.0):
            try:
                self.reap()
            except Exception as exc:
                self.gov.log(f"lease check failed: {exc}")

    def close(self) -> None:
        """Stop the loop and remove the locks of the leases still open (only while they still name them)."""
        self._stop.set()
        with self._mu:
            ids = list(self.leases)
        for lease_id in ids:
            self._drop_lock(lease_id)


class GpuLend:
    """The owner lends the card to another app from the web app (#197): one lend at a time.

    Starting returns at once: the lease is taken in the background, after any LocalMesh job that is running
    (never cut), and the web app shows what it waits for. The lease renews itself on the server until the chosen
    time is over, or for "until I take it back" up to `ExternalLeases.MAX_HOLD_S`.
    """

    DURATIONS: dict[str, Optional[float]] = {"30m": 1800.0, "1h": 3600.0, "2h": 7200.0, "until": None}
    PROGRAM_MAX = 80

    def __init__(self, leases: ExternalLeases, *, background: bool = True) -> None:
        self.leases = leases
        self.background = background
        self._mu = threading.Lock()
        self.pending: Optional[dict] = None  # a lend waiting for the card: program, duration, cancel event
        self.lease_id: Optional[str] = None
        self.last_error: Optional[str] = None

    def _current(self) -> Optional[dict]:
        if self.lease_id is None:
            return None
        for view in self.leases.status():
            if view["lease_id"] == self.lease_id:
                return view
        self.lease_id = None  # expired or taken back elsewhere
        return None

    def start(self, program: str, duration: str) -> dict:
        if duration not in self.DURATIONS:
            raise ValueError(f"duration must be one of {', '.join(self.DURATIONS)}")
        program = " ".join(str(program or "").split())[: self.PROGRAM_MAX] or "other app"
        with self._mu:
            if self.pending is not None or self._current() is not None:
                raise GpuBusy("the GPU is already lent")
            cancel = threading.Event()
            self.pending = {"program": program, "duration": duration, "cancel": cancel}
            self.last_error = None
        hold = self.DURATIONS[duration] or ExternalLeases.MAX_HOLD_S
        args = (program, hold, duration == "until", cancel)
        if self.background:
            threading.Thread(target=self._run, args=args, name="gpu-lend", daemon=True).start()
        else:
            self._run(*args)
        return self.status()

    def _run(self, program: str, hold: float, until_back: bool, cancel: threading.Event) -> None:
        try:
            lease = self.leases.acquire(program, hold_s=hold, until_back=until_back,
                                        wait_s=ExternalLeases.MAX_WAIT_S, cancel=cancel)
        except Exception as exc:
            with self._mu:
                self.pending = None
                self.last_error = None if cancel.is_set() else (str(exc) or type(exc).__name__)
            return
        with self._mu:
            self.pending = None
            if not cancel.is_set():
                self.lease_id = lease["lease_id"]
                return
        self.leases.release(lease["lease_id"], why="taken back")  # Take it back came while it was starting

    def extend(self, add_s: float) -> dict:
        with self._mu:
            if self._current() is None:
                raise KeyError("not lent")
            assert self.lease_id is not None
            self.leases.extend(self.lease_id, add_s)
        return self.status()

    def stop(self) -> dict:
        with self._mu:
            lease_id, self.lease_id = self.lease_id, None
            if self.pending is not None:
                self.pending["cancel"].set()
        if lease_id is not None:
            self.leases.release(lease_id, why="taken back")
        return self.status()

    def status(self) -> dict:
        gov = self.leases.gov
        busy = gov.holder_busy() if self.pending is not None else None  # probed without the governor's lock
        with gov._cv:
            waiting = sorted(n for n, c in gov.waiting.items() if c and n != self.leases.tenant)
            reason = gov._wait_reason(self.leases.tenant, busy)
        with self._mu:
            out: dict[str, Any] = {"state": "idle", "waiting_jobs": waiting, "error": self.last_error,
                                   "durations": list(self.DURATIONS), "max_hold_s": ExternalLeases.MAX_HOLD_S}
            if self.leases.interrupted_at is not None:
                # told once: "The GPU lend ended when LocalMesh restarted"
                out["interrupted_at"] = round(self.leases.interrupted_at)
                self.leases.interrupted_at = None
            if self.pending is not None:
                others = [v["program"] for v in self.leases.status()]
                out.update(state="waiting", program=self.pending["program"], duration=self.pending["duration"],
                           waiting_for=(f"GPU lent to {others[0]}" if others else reason))
                return out
            cur = self._current()
        if cur is not None:
            out.update(state="lent", program=cur["program"], lease_id=cur["lease_id"], ends_at=cur.get("ends_at"),
                       ends_in_s=cur.get("ends_in_s"), until_back=cur.get("until_back", False), held_s=cur["held_s"],
                       lock=cur["lock"])
        return out



# --------------------------------------------------------------------------------------------
# Ollama: not a tenant, kept in check
# --------------------------------------------------------------------------------------------


class OllamaJanitor:
    """Unloads models Ollama left idle in VRAM (and all of them when the card changes hands).

    Ollama moves a model's `expires_at` forward on every use, so an `expires_at` that has not changed for
    `idle_s` means nobody used the model in that time.
    """

    def __init__(self, urls: list[str], *, idle_s: float = 120.0, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = lambda m: print(f"[LocalMesh GPU] {m}", file=sys.stderr)) -> None:
        self.urls = [u.rstrip("/") for u in urls if u]
        self.idle_s = idle_s
        self.clock = clock
        self.log = log
        self._seen: dict[tuple[str, str], tuple[str, float]] = {}  # (url, model) -> (expires_at, first seen)
        self.unloaded: list[dict] = []

    def _ps(self, url: str) -> list[dict]:
        try:
            r = httpx.get(f"{url}/api/ps", timeout=probe_timeout(url, 3.0))
            return r.json().get("models", []) if r.status_code == 200 else []
        except (httpx.HTTPError, ValueError):
            return []

    def _unload(self, url: str, model: str, why: str) -> None:
        try:
            httpx.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30.0)
            self.log(f"unloaded Ollama model {model} at {url} ({why})")
            self.unloaded.append({"url": url, "model": model, "why": why, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            del self.unloaded[:-50]
        except httpx.HTTPError as exc:
            self.log(f"could not unload Ollama model {model} at {url}: {exc}")

    def loaded(self) -> list[dict]:
        return [{"url": u, "model": m.get("name"), "vram_gb": round((m.get("size_vram") or 0) / 1e9, 1)}
                for u in self.urls for m in self._ps(u)]

    def free(self, *, everything: bool) -> None:
        now = self.clock()
        alive = set()
        for url in self.urls:
            for m in self._ps(url):
                name = str(m.get("name") or "")
                if not name or not (m.get("size_vram") or 0):
                    continue  # CPU-only models do not take VRAM
                key = (url, name)
                alive.add(key)
                expires = str(m.get("expires_at") or "")
                prev = self._seen.get(key)
                if prev is None or prev[0] != expires:
                    self._seen[key] = (expires, now)
                    prev = self._seen[key]
                if everything:
                    self._unload(url, name, "the GPU changes hands")
                elif now - prev[1] >= self.idle_s:
                    self._unload(url, name, f"idle for {int(now - prev[1])} s")
        for key in list(self._seen):
            if key not in alive:
                self._seen.pop(key, None)


# --------------------------------------------------------------------------------------------
# Real tenants
# --------------------------------------------------------------------------------------------


def split_command(cmd: str, *, windows: Optional[bool] = None) -> list[str]:
    """A command line as argv. On Windows backslashes are path separators (non-POSIX split), and the quotes
    that group a task name like "\\LivingTable\\LT turn stop" must not reach the program."""
    win = sys.platform.startswith("win") if windows is None else windows
    argv = shlex.split(cmd, posix=not win)
    if win:
        argv = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] == '"' else a for a in argv]
    return argv


def _run_command(cmd: str, timeout_s: float = 60.0) -> None:
    res = subprocess.run(split_command(cmd), check=False, capture_output=True, timeout=timeout_s)
    if res.returncode != 0:
        out = (res.stdout or b"").decode(errors="replace") + (res.stderr or b"").decode(errors="replace")
        raise RuntimeError(f"command failed ({res.returncode}): {cmd} :: {out.strip()[:300]}")


def _wait(cond: Callable[[], bool], timeout_s: float, poll_s: float = 2.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            if cond():
                return True
        except Exception:
            pass
        time.sleep(poll_s)
    return False


class ExternalLlmTenant:
    """A llama-server LocalMesh does not own (e.g. the user's Qwen4), stopped and started by commands."""

    def __init__(self, name: str, base_url: str, *, stop_cmd: str, start_cmd: str, stop_timeout_s: float = 90.0,
                 start_timeout_s: float = 300.0) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.stop_cmd = stop_cmd
        self.start_cmd = start_cmd
        self.stop_timeout_s = stop_timeout_s
        self.start_timeout_s = start_timeout_s

    def is_loaded(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/health", timeout=probe_timeout(self.base_url, 2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    def busy(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/slots", timeout=probe_timeout(self.base_url, 2.0))
            return r.status_code == 200 and any(s.get("is_processing") for s in r.json())
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    def release(self) -> None:
        _run_command(self.stop_cmd)
        if not _wait(lambda: not self.is_loaded(), self.stop_timeout_s):
            raise RuntimeError(f"{self.name} did not stop within {self.stop_timeout_s:.0f} s")
        time.sleep(3.0)  # let the driver hand the VRAM back

    def prepare(self) -> None:
        if self.is_loaded():
            return
        _run_command(self.start_cmd)
        if not _wait(self.is_loaded, self.start_timeout_s, poll_s=3.0):
            raise RuntimeError(f"{self.name} did not come back within {self.start_timeout_s:.0f} s")


class ProcessLlmTenant:
    """A second chat model for the same GPU slot (e.g. an abliterated variant of the main one): a llama-server that
    LocalMesh starts with the owner's command when a request names it, and stops when the card goes back."""

    def __init__(self, name: str, base_url: str, command: str, *, log_path: Optional[str] = None,
                 start_timeout_s: float = 300.0) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.command = command
        self.log_path = log_path
        self.start_timeout_s = start_timeout_s
        self.proc: Optional[subprocess.Popen] = None

    def is_loaded(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/health", timeout=probe_timeout(self.base_url, 2.0)).status_code == 200
        except httpx.HTTPError:
            return False

    def busy(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/slots", timeout=probe_timeout(self.base_url, 2.0))
            return r.status_code == 200 and any(s.get("is_processing") for s in r.json())
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    def prepare(self) -> None:
        if self.is_loaded():
            return
        argv = split_command(self.command)
        log = open(self.log_path, "wb") if self.log_path else subprocess.DEVNULL
        kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT if self.log_path else subprocess.DEVNULL}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(argv, **kwargs)
        try:  # tie its life to LocalMesh's (Windows has no parent-death signal)
            from localmesh.runtime.backend import _windows_job

            if sys.platform == "win32":
                _windows_job().assign(self.proc)
        except Exception:
            pass
        end = time.monotonic() + self.start_timeout_s
        while time.monotonic() < end:
            if self.is_loaded():
                return
            if self.proc.poll() is not None:
                code = self.proc.returncode
                self.proc = None
                raise RuntimeError(f"{self.name} exited while loading (code {code}); see {self.log_path or 'its log'}")
            time.sleep(2.0)
        self.release()
        raise RuntimeError(f"{self.name} did not load within {self.start_timeout_s:.0f} s")

    def release(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
            self.proc = None
        if not _wait(lambda: not self.is_loaded(), 30.0, poll_s=1.0):
            raise RuntimeError(f"{self.name} is still answering after it was stopped (started outside LocalMesh?)")
        time.sleep(3.0)  # let the driver hand the VRAM back


class OllamaTenant:
    """Ollama, for models LocalMesh forwards to it (apps that pick an Ollama model through LocalMesh's Ollama API).

    Ollama loads a model by itself when a request arrives, so preparing is nothing; giving the card back unloads
    every model it holds (keep_alive 0) and waits until its VRAM is free."""

    def __init__(self, name: str, url: str, *, release_timeout_s: float = 60.0) -> None:
        self.name = name
        self.url = url.rstrip("/")
        self.release_timeout_s = release_timeout_s

    def _ps(self) -> list[dict]:
        try:
            r = httpx.get(f"{self.url}/api/ps", timeout=probe_timeout(self.url, 3.0))
            return r.json().get("models", []) if r.status_code == 200 else []
        except (httpx.HTTPError, ValueError):
            return []

    def is_loaded(self) -> bool:
        return bool(self._ps())

    def busy(self) -> bool:
        return False  # requests through LocalMesh hold leases; Ollama itself does not report work in progress

    def prepare(self) -> None:
        return None

    def release(self) -> None:
        for m in self._ps():
            try:
                httpx.post(f"{self.url}/api/generate", json={"model": m.get("name"), "keep_alive": 0}, timeout=30.0)
            except httpx.HTTPError:
                pass
        if not _wait(lambda: not self._ps(), self.release_timeout_s, poll_s=1.0):
            raise RuntimeError(f"Ollama at {self.url} still holds models after unloading them")
        time.sleep(2.0)


class FluxTenant:
    """The FLUX image worker with its own turns switched off: LocalMesh frees the card, the worker renders."""

    def __init__(self, name: str, url: str, *, token: Optional[str] = None) -> None:
        self.name = name
        self.url = url.rstrip("/").removesuffix("/health")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def _health(self) -> dict:
        try:
            r = httpx.get(f"{self.url}/health", headers=self.headers, timeout=probe_timeout(self.url, 3.0))
            return r.json() if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            return {}

    def is_loaded(self) -> bool:
        return bool(self._health().get("warm"))

    def busy(self) -> bool:
        return bool(self._health().get("busy"))  # the shared GPU lock exists: a render is running

    def release(self) -> None:
        def unloaded() -> bool:
            r = httpx.post(f"{self.url}/unload", headers=self.headers, timeout=30.0)
            return r.status_code == 200
        if not _wait(unloaded, 300.0, poll_s=3.0):
            raise RuntimeError("the image worker kept the GPU (a render did not finish within 5 min)")
        time.sleep(2.0)

    def prepare(self) -> None:
        return None  # the worker loads FLUX on its first /generate


def _tell(on_phase: Optional[Callable[[str, str], None]], phase: str, detail: str) -> None:
    """A timed phase for whoever listens: timing a job never fails it or the GPU's bookkeeping."""
    if on_phase is None:
        return
    try:
        on_phase(phase, detail)
    except Exception as exc:  # pragma: no cover - a hook that broke
        _log.debug("phase hook failed (%s): %s", phase, exc)


def _post_timed(url: str, body: dict, timeout_s: float,
                on_phase: Optional[Callable[[str, str], None]] = None) -> httpx.Response:
    """POST and read the answer, telling `on_phase` when a finished file starts coming (generation over,
    transfer on). An error answer is no transfer: the phase stays "generate" until the caller fails the job."""
    if on_phase is None:  # nobody times the phases: one plain request
        return httpx.post(url, json=body, timeout=timeout_s)
    with httpx.stream("POST", url, json=body, timeout=timeout_s) as r:
        if r.status_code == 200:
            _tell(on_phase, "transfer", "")
        r.read()
    return r


@contextmanager
def _turn(lock: Any, on_phase: Optional[Callable[[str, str], None]], what: str) -> Iterator[None]:
    """The worker's render turn; with `on_phase`, waiting for it is "queue" and "generate" starts once held."""
    if on_phase is not None and not lock.acquire(blocking=False):
        _tell(on_phase, "queue", f"another {what} is rendering on the worker")
        lock.acquire()
    elif on_phase is None:
        lock.acquire()
    try:
        _tell(on_phase, "generate", "")
        yield
    finally:
        lock.release()


class VideoTenant:
    """LocalMesh's video worker (runtime/video_worker.py in its own Python environment): started when it gets
    the card, closed when it gives it back, so the VRAM is free for the others. MusicTenant reuses all of it."""

    script_name = "video_worker.py"
    what = "video"  # in messages and in the worker's GPU lock name (localmesh-<what>-<pid>-...)

    def __init__(self, name: str, python: str, model_dir: str, *, port: int = 11437, lock_path: Optional[str] = None,
                 load_timeout_s: float = 900.0) -> None:
        from pathlib import Path

        self.name = name
        self.python = python
        self.model_dir = model_dir
        self.port = port
        self.lock_path = lock_path
        self._render_turn = threading.Lock()  # one job at a time on the worker
        self.load_timeout_s = load_timeout_s
        self.url = f"http://127.0.0.1:{port}"
        self.script = str(Path(__file__).with_name(self.script_name))
        self.proc: Optional[subprocess.Popen] = None
        self.last_error = ""

    def _argv(self) -> list[str]:
        return [self.python, self.script, "--model", self.model_dir, "--port", str(self.port)]

    def _log_file(self):
        from pathlib import Path

        return Path(self.model_dir).parent / "worker.log"

    def _health(self) -> dict:
        try:
            r = httpx.get(f"{self.url}/health", timeout=probe_timeout(self.url, 2.0))
            return r.json() if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            return {}

    def is_loaded(self) -> bool:
        return bool(self._health().get("loaded"))

    def busy(self) -> bool:
        return bool(self._health().get("busy"))

    def _kill_leftovers(self) -> None:
        """Workers left by earlier attempts (a crash, a killed parent) would hold VRAM beside the new one."""
        try:
            import psutil
        except ImportError:
            return
        for proc in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmd = " ".join(proc.info.get("cmdline") or [])
                if self.script_name in cmd and f"--port {self.port}" in cmd:
                    proc.kill()
            except (psutil.Error, OSError):
                continue

    def prepare(self) -> None:
        if self.is_loaded():
            return
        self._kill_leftovers()
        self._clear_stale_lock()
        argv = self._argv()
        if self.lock_path:
            argv += ["--lock", self.lock_path]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # its output goes to a file next to the model: a pipe nobody reads fills up with progress bars and blocks
        self.log_path = self._log_file()
        self._log = open(self.log_path, "ab")
        env = {**__import__("os").environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen(argv, stdout=self._log, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        end = time.monotonic() + self.load_timeout_s
        while time.monotonic() < end:
            h = self._health()
            if h.get("loaded"):
                return
            if h.get("error") or (self.proc.poll() is not None):
                err = h.get("error") or self.log_tail()
                self.last_error = err
                self.release()
                raise RuntimeError(f"the {self.what} worker did not start: {err}")
            time.sleep(3.0)
        self.release()
        raise RuntimeError(f"the {self.what} model did not load within {self.load_timeout_s:.0f} s")

    def release(self) -> None:
        try:
            httpx.post(f"{self.url}/unload", timeout=10.0)
        except httpx.HTTPError:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
        _wait(lambda: not self._health(), 30.0, poll_s=1.0)
        self._clear_stale_lock()
        time.sleep(2.0)

    def _clear_stale_lock(self) -> None:
        """A worker that crashed or was killed cannot remove its GPU lock: once it is gone, LocalMesh does."""
        if not self.lock_path:
            return
        try:
            from pathlib import Path

            owner = Path(self.lock_path).read_text(encoding="utf-8").strip()
            if owner.startswith(f"localmesh-{self.what}-") and (self.proc is None or self.proc.poll() is not None):
                if not self._health():
                    Path(self.lock_path).unlink()
        except OSError:
            pass

    def log_tail(self, n: int = 1500) -> str:
        try:
            return self.log_path.read_bytes()[-n:].decode(errors="replace")
        except (OSError, AttributeError):
            return ""

    def generate(self, body: dict, timeout_s: float = 3600.0,
                 on_phase: Optional[Callable[[str, str], None]] = None) -> bytes:
        """One clip. Clips asked together take turns: the worker renders one at a time (a second one got
        "HTTP 409: a clip is already rendering" and failed), and the video lease lets them in together.
        `on_phase("transfer", "")` when the worker starts sending the finished clip."""
        with _turn(self._render_turn, on_phase, "clip"):
            return self._generate(body, timeout_s, on_phase)

    def _generate(self, body: dict, timeout_s: float, on_phase: Optional[Callable[[str, str], None]] = None) -> bytes:
        if self.proc is not None and self.proc.poll() is not None:
            # the worker restarted itself after running out of memory (see video_worker): start a fresh one
            self.proc = None
            self.prepare()
        try:
            r = _post_timed(f"{self.url}/generate", body, timeout_s, on_phase)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"the {self.what} worker stopped while rendering ({exc}); its log ends with: "
                               f"{self.log_tail(600)}") from exc
        if r.status_code != 200:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:300]
            raise RuntimeError(f"{self.what} worker HTTP {r.status_code}: {detail}")
        return r.content

    def cancel(self) -> Optional[str]:
        """Stop the clip being rendered (the worker ends it at the next denoising step). None when the worker took
        the request, else why not (the stop is then reported as failed, not assumed)."""
        try:
            r = httpx.post(f"{self.url}/cancel", timeout=probe_timeout(self.url, 5.0))
        except httpx.HTTPError as exc:
            return f"The {self.what} worker did not answer the stop ({type(exc).__name__})."
        if r.status_code != 200:
            return f"The {self.what} worker refused the stop (HTTP {r.status_code})."
        return None

    def progress(self) -> float:
        return float(self._health().get("progress") or 0.0)


def song_info(headers: Any) -> dict[str, Any]:
    """What the music worker says a song was made with (X-Seed, X-Steps, X-Model, X-Model-Version)."""
    out: dict[str, Any] = {}
    for key, header in (("seed", "x-seed"), ("steps", "x-steps")):
        try:
            value = headers.get(header)
            if value not in (None, ""):
                out[key] = int(value)
        except (TypeError, ValueError):
            pass
    for key, header in (("model", "x-model"), ("model_version", "x-model-version")):
        value = headers.get(header)
        if value:
            out[key] = str(value)[:80]
    return out


class MusicTenant(VideoTenant):
    """LocalMesh's music worker (runtime/music_worker.py, run by ACE-Step 1.5's own Python environment): songs
    with sung lyrics or instrumentals. Same life as the video worker: up in its GPU turn, gone after it."""

    script_name = "music_worker.py"
    what = "music"

    def __init__(self, name: str, python: str, ace_dir: str, *, model: str = "acestep-v15-xl-turbo",
                 lm: str = "acestep-5Hz-lm-1.7B", port: int = 11438, lock_path: Optional[str] = None,
                 load_timeout_s: float = 600.0) -> None:
        super().__init__(name, python, ace_dir, port=port, lock_path=lock_path, load_timeout_s=load_timeout_s)
        self.model = model
        self.lm = lm

    def _argv(self) -> list[str]:
        return [self.python, self.script, "--ace", self.model_dir, "--model", self.model, "--lm", self.lm,
                "--port", str(self.port)]

    def _log_file(self):
        from pathlib import Path

        return Path(self.model_dir).parent / "music-worker.log"

    def generate_song(self, body: dict, timeout_s: float = 1800.0,
                      on_phase: Optional[Callable[[str, str], None]] = None) -> tuple[bytes, str, dict]:
        """One song: (audio bytes, media type, what it was made with). `on_phase` hears "queue" while another song
        renders, "generate" once this one has the worker, "transfer" when the worker starts sending it. The third
        item holds what the worker reports in its headers: seed, steps, model, model_version (absent when an older
        worker does not say)."""
        with _turn(self._render_turn, on_phase, "song"):
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None
                self.prepare()
            try:
                r = _post_timed(f"{self.url}/generate", body, timeout_s, on_phase)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"the music worker stopped while composing ({exc}); its log ends with: "
                                   f"{self.log_tail(600)}") from exc
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail")
                except ValueError:
                    detail = r.text[:300]
                raise RuntimeError(f"music worker HTTP {r.status_code}: {detail}")
            return r.content, r.headers.get("content-type", "audio/flac").split(";")[0], song_info(r.headers)
