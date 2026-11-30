"""Is each check's part of Chirp all right *right now*? Pure, no I/O.

Two halves, split by thread:

* :class:`HealthPublisher` runs on the **GUI thread**, from the UI tick
  (≈1 Hz). It reads each entity's own status flags — the same ones the
  sidebar badges read — into an immutable :class:`Snapshot`, and keeps
  the per-stream "bad since" clock that debounces problems. Reading
  entities here, rather than from the pinger thread, means the pinger
  never touches an entity, and it gives liveness for free: see below.
* :func:`check_verdict` runs on the **pinger thread**: a pure function of
  one snapshot, one check and the clock, deciding OK / FAIL / WITHHOLD
  and composing the ping body.

**Liveness is "still publishing", not "a timer fired".** The snapshot
is only refreshed by the UI tick; a snapshot that stopped moving means
the GUI thread is wedged (the AnyDesk/OpenGL freeze, a hung driver
call) or Chirp is shutting down. The pinger then sends NOTHING, and the
silence turns into a notification on the far side. A pinger that pinged
on its own schedule regardless would report a frozen Chirp as healthy —
worse than no watchdog, because it would be believed. (npxkeeper made
the same call for the same reason.)

**What counts as a stream problem.** Things that mean audio is not
being recorded, or is being recorded wrong, *and that Chirp is not
already fixing*: acquisition stopped, recording not armed, the device
stopped delivering frames, the ingest thread died, the input is being
zero-filled. Each must persist for ``fail_after_sec`` before it fails a
check, which absorbs Chirp's own auto-recoveries (a stall reconnect, an
inserted-silence restart) and gives the operator a grace at launch to
press Start. A stream switched **Off** (the sidebar On/Off switch) is
excluded — that switch already means "this stream is parked on
purpose", so it is also how to silence one stream's check during a
planned pause without touching healthchecks.io.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from chirp.heartbeat.prefs import HeartbeatCheck

#: A snapshot older than this means the GUI thread stopped publishing.
#: Long enough for a config load (the plot timer is stopped while one
#: runs) and the GUI watchdog's own 8 s stall threshold; far shorter
#: than any sensible grace period on the far side.
DEFAULT_STALE_SEC = 120.0

#: Cap on the ping body. healthchecks.io keeps the first 100 kB; this
#: only stops a 40-stream rig from turning a ping into an upload.
BODY_LIMIT = 4000

KIND_OK = 'ok'
KIND_FAIL = 'fail'
KIND_WITHHOLD = 'withhold'


@dataclass(frozen=True)
class StreamFacts:
    """One stream, as read on the GUI thread."""

    name: str
    enabled: bool
    acquiring: bool
    rec_armed: bool
    output_dir: str
    zero_pct: float
    saturated: bool
    files: int
    last_file_wall: Optional[float]
    #: Problems right now (before debouncing). Empty = healthy.
    problems: tuple = ()
    #: Monotonic time the current run of problems started, or None.
    bad_since: Optional[float] = None


@dataclass(frozen=True)
class Snapshot:
    at: float                    # monotonic, when published
    started_wall: float          # time.time() when Chirp started
    version: str
    streams: tuple = ()
    write_errors_total: int = 0
    last_write_error: str = ''


@dataclass(frozen=True)
class Verdict:
    kind: str                    # KIND_OK / KIND_FAIL / KIND_WITHHOLD
    body: str = ''
    #: Due problems (FAIL), or why the ping is withheld (WITHHOLD).
    reasons: tuple = ()
    #: Stream output dirs this check covers (for the disk lookup).
    output_dirs: tuple = field(default=())


def stream_problems(e, zero_limit_pct: float) -> list[str]:
    """The not-recording-properly reasons for one RecordingEntity.

    Reads only flags the UI tick already maintains (``check_capture_
    stalled``, ``check_ingest_alive`` and ``consume_zero_run_count`` run
    earlier in the same tick), so this costs a handful of getattr calls.
    """
    out: list[str] = []
    if not getattr(e, 'acq_running', False):
        out.append('acquisition stopped')
        return out   # nothing below is meaningful without acquisition
    if not getattr(e, 'rec_enabled', False):
        out.append('recording not armed (Start Rec)')
    if getattr(e, 'capture_stalled', False):
        out.append('input device stopped delivering audio')
    if getattr(e, '_ingest_dead_latched', False):
        out.append('ingest thread died — audio is not being processed')
    try:
        pct = float(getattr(e, 'zero_sample_frac', 0.0) or 0.0) * 100.0
    except (TypeError, ValueError):
        pct = 0.0
    if zero_limit_pct > 0 and pct >= zero_limit_pct:
        out.append(f'inserted silence: {pct:.0f}% of audio is digital zeros')
    return out


class HealthPublisher:
    """GUI-thread side: entities → immutable :class:`Snapshot`.

    The debounce clock is keyed by entity identity, not by name, so a
    rename or a reorder doesn't reset (or transfer) a running problem.
    """

    def __init__(self, version: str = '', *,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time):
        self._clock = clock
        self.started_wall = wall()
        self.version = version
        self._lock = threading.Lock()
        self._snapshot: Optional[Snapshot] = None
        self._bad_since: dict[int, float] = {}

    def publish(self, entities: Iterable, *, zero_limit_pct: float = 5.0,
                write_errors: tuple = (False, 0, None),
                files_lookup: Callable[[str], tuple] | None = None
                ) -> Snapshot:
        now = self._clock()
        facts = []
        alive_ids = set()
        for e in entities:
            key = id(e)
            alive_ids.add(key)
            enabled = bool(getattr(e, 'stream_enabled', True))
            probs = tuple(stream_problems(e, zero_limit_pct)) if enabled else ()
            if probs:
                since = self._bad_since.setdefault(key, now)
            else:
                self._bad_since.pop(key, None)
                since = None
            name = str(getattr(e, 'name', '') or '')
            files, last_wall = 0, None
            if files_lookup is not None:
                try:
                    files, last_wall = files_lookup(name)
                except Exception:
                    pass
            try:
                zero_pct = float(getattr(e, 'zero_sample_frac', 0.0)) * 100.0
            except (TypeError, ValueError):
                zero_pct = 0.0
            facts.append(StreamFacts(
                name=name, enabled=enabled,
                acquiring=bool(getattr(e, 'acq_running', False)),
                rec_armed=bool(getattr(e, 'rec_enabled', False)),
                output_dir=str(getattr(e, 'output_dir', '') or ''),
                zero_pct=zero_pct,
                saturated=bool(getattr(e, 'saturated_ever', False)),
                files=int(files or 0), last_file_wall=last_wall,
                problems=probs, bad_since=since))
        # Forget removed streams so a reused id() can't inherit a clock.
        for k in list(self._bad_since):
            if k not in alive_ids:
                del self._bad_since[k]
        has_err, total, last = write_errors
        snap = Snapshot(at=now, started_wall=self.started_wall,
                        version=self.version, streams=tuple(facts),
                        write_errors_total=int(total or 0),
                        last_write_error=str(last or ''))
        with self._lock:
            self._snapshot = snap
        return snap

    def snapshot(self) -> Optional[Snapshot]:
        """Latest snapshot (any thread)."""
        with self._lock:
            return self._snapshot


# ── verdict (pinger thread; pure) ────────────────────────────────────────────

def select_streams(snap: Snapshot, check: HeartbeatCheck
                   ) -> tuple[list[StreamFacts], list[str], list[str]]:
    """``(watched, off_names, missing_names)`` for one check.

    ``watched`` = enabled streams the check covers. An all-streams check
    covers every enabled stream; a named check covers every stream with
    a listed name (duplicate names all count — Chirp doesn't forbid
    them, and silently picking one would hide the other).
    """
    if check.all_streams:
        watched = [s for s in snap.streams if s.enabled]
        off = [s.name for s in snap.streams if not s.enabled]
        return watched, off, []
    watched, off, missing = [], [], []
    for name in check.streams:
        matches = [s for s in snap.streams if s.name == name]
        if not matches:
            missing.append(name)
            continue
        for s in matches:
            if s.enabled:
                watched.append(s)
            else:
                off.append(s.name)
    return watched, off, missing


def _ago(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f'{seconds:.0f} s'
    if seconds < 5400:
        return f'{seconds / 60:.0f} min'
    if seconds < 172800:
        return f'{seconds / 3600:.1f} h'
    return f'{seconds / 86400:.1f} d'


def check_verdict(snap: Optional[Snapshot], check: HeartbeatCheck, *,
                  now: float, wall_now: float,
                  fail_after_sec: float,
                  stale_sec: float = DEFAULT_STALE_SEC,
                  disk_free_gb: dict | None = None,
                  min_free_gb: float = 0.0,
                  new_write_errors: int = 0) -> Verdict:
    """OK, FAIL or WITHHOLD for one check, plus the ping body.

    ``disk_free_gb`` maps output_dir → free GB (None = unknown); the
    pinger fills it, because measuring a disk is I/O and this is not
    allowed any. ``new_write_errors`` is how many WAV write failures
    the pool has counted since this check was last told.
    """
    if snap is None:
        return Verdict(KIND_WITHHOLD, reasons=('Chirp has not published '
                                               'its status yet',))
    age = now - snap.at
    if age > stale_sec:
        return Verdict(KIND_WITHHOLD, reasons=(
            f'Chirp has not published its status for {_ago(age)} '
            f'(window frozen or shutting down)',))

    disk_free_gb = disk_free_gb or {}
    watched, off, missing = select_streams(snap, check)
    due: list[str] = []
    lines: list[str] = []

    for s in watched:
        state = ('ACQ+REC' if s.acquiring and s.rec_armed else
                 'ACQ only' if s.acquiring else 'STOPPED')
        parts = [state, f'{s.files} file{"s" if s.files != 1 else ""}']
        if s.last_file_wall is not None:
            parts[-1] += f' (last {_ago(wall_now - s.last_file_wall)} ago)'
        free = disk_free_gb.get(s.output_dir)
        if free is not None:
            parts.append(f'{free:.0f} GB free' if free >= 10
                         else f'{free:.1f} GB free')
        if s.zero_pct > 0:
            parts.append(f'silence {s.zero_pct:.1f}%')
        if s.saturated:
            parts.append('clipped')
        stream_due = []
        if s.problems and s.bad_since is not None:
            held = now - s.bad_since
            if held >= fail_after_sec:
                stream_due.extend(f'{p} (for {_ago(held)})' for p in s.problems)
            else:
                parts.append('pending: ' + '; '.join(s.problems)
                             + f' ({_ago(held)})')
        if free is not None and min_free_gb > 0 and free < min_free_gb:
            stream_due.append(f'output drive nearly full ({free:.1f} GB free)')
        due.extend(f'{s.name}: {p}' for p in stream_due)
        lines.append(f'- {s.name}: ' + ', '.join(parts))

    for name in missing:
        due.append(f'{name}: not in the loaded configuration')
    if new_write_errors > 0:
        msg = (f'{new_write_errors} WAV write failure'
               f'{"s" if new_write_errors != 1 else ""} since the last report')
        if snap.last_write_error:
            msg += f' (last: {snap.last_write_error[:160]})'
        due.append(msg)

    kind = KIND_FAIL if due else KIND_OK
    head = (f'Chirp {snap.version} — up {_ago(wall_now - snap.started_wall)}'
            f' — {"PROBLEM" if due else "OK"}'
            f' — {len(watched)} stream{"s" if len(watched) != 1 else ""}'
            f'{" (all)" if check.all_streams else ""}')
    body = [head]
    if due:
        body.append('PROBLEM:')
        body.extend(f'! {d}' for d in due)
    if not watched and not missing:
        body.append('No enabled streams are assigned to this check.')
    body.extend(lines)
    if off:
        body.append('Switched off: ' + ', '.join(off))
    text = '\n'.join(body)
    if len(text) > BODY_LIMIT:
        text = text[:BODY_LIMIT - 1] + '…'
    return Verdict(kind, body=text, reasons=tuple(due),
                   output_dirs=tuple(sorted({s.output_dir for s in watched})))
