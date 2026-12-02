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

import os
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
BODY_LIMIT = 10000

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
    #: Folder the next WAV lands in — today's day-subfolder when the
    #: reference date is on, else ``output_dir`` itself. The pinger
    #: counts this stream's WAVs there (directory I/O is not allowed on
    #: the GUI thread).
    rec_dir: str = ''
    #: Filename prefix / suffix, to tell this stream's files apart from
    #: other streams writing to the same folder.
    file_prefix: str = ''
    file_suffix: str = ''
    #: To turn the folder's WAV bytes into minutes of audio (16-bit PCM).
    sample_rate: int = 0
    channels: int = 1
    #: Raw input level over the last minute, dBFS: 10th-percentile chunk
    #: RMS (noise floor) and the loudest sample. None = no audio yet.
    level_floor_db: Optional[float] = None
    level_peak_db: Optional[float] = None
    #: Events saved / dropped (min total crossing) in the trailing
    #: ``events_window_sec`` (an hour, or since launch if shorter).
    events_saved: int = 0
    events_dropped: int = 0
    events_window_sec: float = 0.0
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


def files_key(s: 'StreamFacts') -> tuple:
    """Key of the pinger's per-round file count for one stream."""
    return (s.rec_dir, s.file_prefix, s.file_suffix)


@dataclass(frozen=True)
class FolderStats:
    """One stream's WAVs in its current folder (pinger thread, per round)."""

    count: int = 0
    total_bytes: int = 0
    newest_mtime: Optional[float] = None
    oldest_mtime: Optional[float] = None
    #: How many of them were published clipped *by this Chirp process*.
    clipped: int = 0


@dataclass(frozen=True)
class MachineFacts:
    """The PC, measured on the pinger thread. None fields = unknown."""

    boot_wall: Optional[float] = None
    reboot_pending: Optional[str] = None   # why, e.g. 'Windows Update'


#: Trailing window for the saved/dropped event count.
EVENTS_WINDOW_SEC = 3600.0
#: WAV header both write paths produce (scipy + soundfile, PCM_16).
WAV_HEADER_BYTES = 44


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


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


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
        self._wall = wall
        self.version = version
        self._lock = threading.Lock()
        self._snapshot: Optional[Snapshot] = None
        self._bad_since: dict[int, float] = {}

    def publish(self, entities: Iterable, *, zero_limit_pct: float = 5.0,
                write_errors: tuple = (False, 0, None)) -> Snapshot:
        now = self._clock()
        wall_now = self._wall()
        ev_since = max(self.started_wall, wall_now - EVENTS_WINDOW_SEC)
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
            out_dir = str(getattr(e, 'output_dir', '') or '')
            rec_dir = out_dir
            eff = getattr(e, '_effective_output_dir', None)
            if callable(eff):
                try:
                    rec_dir = str(eff() or out_dir)
                except Exception:
                    pass
            try:
                zero_pct = float(getattr(e, 'zero_sample_frac', 0.0)) * 100.0
            except (TypeError, ValueError):
                zero_pct = 0.0
            acquiring = bool(getattr(e, 'acq_running', False))
            level = None
            saved = dropped = 0
            if enabled and acquiring:
                try:
                    level = e.level_stats()
                except Exception:
                    level = None
                try:
                    saved, dropped = e.event_counts(ev_since)
                except Exception:
                    pass
            facts.append(StreamFacts(
                name=name, enabled=enabled,
                acquiring=acquiring,
                rec_armed=bool(getattr(e, 'rec_enabled', False)),
                output_dir=out_dir,
                zero_pct=zero_pct,
                saturated=bool(getattr(e, 'saturated_ever', False)),
                rec_dir=rec_dir,
                file_prefix=str(getattr(e, 'filename_prefix', '') or ''),
                file_suffix=str(getattr(e, 'filename_suffix', '') or ''),
                sample_rate=_int(getattr(e, 'sample_rate', 0)),
                channels=2 if getattr(e, 'channel_mode', '') == 'Stereo' else 1,
                level_floor_db=level[0] if level else None,
                level_peak_db=level[1] if level else None,
                events_saved=int(saved), events_dropped=int(dropped),
                events_window_sec=max(0.0, wall_now - ev_since),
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


_ABSENT = object()


def _dbfs(x: Optional[float]) -> str:
    if x is None or x != x:
        return '?'
    if x == float('-inf') or x < -150:
        return '-inf'
    return f'{x:.0f}'


def _level_text(floor_db: float, peak_db: Optional[float]) -> str:
    """``"level -63 dBFS (peak -21)"``. Digital zero throughout is
    spelled out — it means no signal reaches Chirp at all."""
    if floor_db == float('-inf') and (peak_db is None
                                      or peak_db == float('-inf')):
        return 'level: digital silence'
    return f'level {_dbfs(floor_db)} dBFS (peak {_dbfs(peak_db)})'


def _size_text(nbytes: float) -> str:
    gb = nbytes / 1e9
    if gb >= 10:
        return f'{gb:.0f} GB'
    if gb >= 0.1:
        return f'{gb:.1f} GB'
    mb = nbytes / 1e6
    return f'{mb:.0f} MB' if mb >= 10 else f'{mb:.1f} MB'


def _duration_text(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 90:
        return f'{sec:.0f} s'
    if sec < 5400:
        return f'{sec / 60:.0f} min'
    return f'{sec / 3600:.1f} h'


def _files_text(s: StreamFacts, snap: Snapshot, fs, wall_now: float) -> str:
    """``"12 files in day_45 (1.2 GB, 2.2 h audio; last 4 min ago)"`` —
    the stream's WAVs in the folder it is writing to now. Counted from
    disk, so it survives a Chirp restart and rolls over with the
    day-subfolder; it includes files from before this launch, which is
    the point. Audio length is derived from the byte count at the
    stream's current rate/channels (16-bit PCM), so it is approximate
    if those changed during the folder's life."""
    if fs is _ABSENT:
        return ''
    folder = os.path.basename(os.path.normpath(s.rec_dir)) or s.rec_dir
    if fs is None:
        return f'files in {folder}: unreadable'
    n = fs.count
    txt = f'{n} file{"s" if n != 1 else ""} in {folder}'
    extra = []
    if n:
        extra.append(_size_text(fs.total_bytes))
        bps = s.sample_rate * s.channels * 2
        if bps > 0:
            pcm = max(0, fs.total_bytes - WAV_HEADER_BYTES * n)
            extra.append(_duration_text(pcm / bps) + ' audio')
    if fs.newest_mtime is not None:
        last = f'last {_ago(wall_now - fs.newest_mtime)} ago'
        extra = [', '.join(extra) + '; ' + last] if extra else [last]
    if extra:
        txt += f' ({extra[0]})'
    key = files_key(s)
    sharing = sorted({o.name for o in snap.streams
                      if o is not s and files_key(o) == key and o.name != s.name})
    if sharing:
        txt += ' incl. ' + ', '.join(sharing) + ' (same folder + name)'
    return txt


def _machine_text(m: Optional[MachineFacts], wall_now: float) -> str:
    """``"PC: up 3.2 d (since 28 Nov 04:12); Windows reboot pending
    (Windows Update)"`` — a pending reboot is the warning that the rig
    may restart on its own."""
    if m is None:
        return ''
    parts = []
    if m.boot_wall is not None:
        txt = f'up {_ago(wall_now - m.boot_wall)}'
        try:
            txt += time.strftime(' (since %d %b %H:%M)',
                                 time.localtime(m.boot_wall))
        except (OSError, OverflowError, ValueError):
            pass
        parts.append(txt)
    if m.reboot_pending:
        parts.append(f'Windows reboot pending ({m.reboot_pending})')
    return ('PC: ' + '; '.join(parts)) if parts else ''


def check_verdict(snap: Optional[Snapshot], check: HeartbeatCheck, *,
                  now: float, wall_now: float,
                  fail_after_sec: float,
                  stale_sec: float = DEFAULT_STALE_SEC,
                  disk_free_gb: dict | None = None,
                  min_free_gb: float = 0.0,
                  new_write_errors: int = 0,
                  folder_files: dict | None = None,
                  disk_days_left: dict | None = None,
                  machine: Optional[MachineFacts] = None) -> Verdict:
    """OK, FAIL or WITHHOLD for one check, plus the ping body.

    ``disk_free_gb`` maps output_dir → free GB (None = unknown); the
    pinger fills it, because measuring a disk is I/O and this is not
    allowed any. ``new_write_errors`` is how many WAV write failures
    the pool has counted since this check was last told.
    ``folder_files`` maps :func:`files_key` → :class:`FolderStats` of
    the stream's WAVs in its current folder (None = unreadable; key
    absent = not counted this round); ``disk_days_left`` maps
    output_dir → days until the drive is full at the recent rate (None
    = not filling / not enough history); ``machine`` describes the PC.
    All three are filled by the pinger.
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
    folder_files = folder_files or {}
    disk_days_left = disk_days_left or {}
    watched, off, missing = select_streams(snap, check)
    due: list[str] = []
    lines: list[str] = []

    for s in watched:
        state = ('ACQ+REC' if s.acquiring and s.rec_armed else
                 'ACQ only' if s.acquiring else 'STOPPED')
        parts = [state]
        if s.acquiring and s.level_floor_db is not None:
            parts.append(_level_text(s.level_floor_db, s.level_peak_db))
        fs = folder_files.get(files_key(s), _ABSENT)
        files_txt = _files_text(s, snap, fs, wall_now)
        if files_txt:
            parts.append(files_txt)
        clipped_files = fs.clipped if isinstance(fs, FolderStats) else 0
        if clipped_files:
            since_launch = (fs.oldest_mtime is not None
                            and fs.oldest_mtime < snap.started_wall)
            parts.append(f'{clipped_files} clipped'
                         + (' since Chirp started' if since_launch else ''))
        elif s.saturated:
            parts.append('input clipped')
        if s.acquiring and s.events_window_sec >= 1:
            ev = (f'last {_ago(s.events_window_sec)}: '
                  f'{s.events_saved} saved')
            if s.events_dropped:
                ev += f', {s.events_dropped} dropped (min total crossing)'
            parts.append(ev)
        free = disk_free_gb.get(s.output_dir)
        if free is not None:
            txt = (f'{free:.0f} GB free' if free >= 10
                   else f'{free:.1f} GB free')
            days = disk_days_left.get(s.output_dir)
            if days is not None:
                txt += (' (> 1 yr to full)' if days > 365 else
                        f' (~{days:.0f} d to full)' if days >= 2 else
                        f' (~{days * 24:.0f} h to full)')
            parts.append(txt)
        if s.zero_pct > 0:
            parts.append(f'silence {s.zero_pct:.1f}%')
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
    machine_txt = _machine_text(machine, wall_now)
    if machine_txt:
        body.append(machine_txt)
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
