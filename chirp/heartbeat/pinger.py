"""The heartbeat sender — one daemon thread, one request in flight.

It can never cost a recording (the same invariant npxkeeper's watchdog
lives by):

* Its own daemon thread. Nothing in acquisition, triggering or writing
  waits on it, joins it, or reads its result; it reads an immutable
  :class:`~chirp.heartbeat.health.Snapshot` and never touches an entity.
* Sequential requests, so there is exactly one in flight ever: a slow
  endpoint delays the next ping, it cannot pile up threads or sockets.
* An explicit timeout on every request, and every exception logged by
  TYPE and swallowed.

**Nothing the endpoint returns is interpreted.** The HTTP status code is
read and decides one thing — whether this attempt counts as delivered.
No body is downloaded, no header changes behaviour, and **no redirect is
followed** (a 30x must not carry the body to a host nobody configured).
TLS is verified against the Windows certificate store and there is no
switch to turn that off. A compromised ping service can make this module
believe its ping failed; that is the whole of its power over Chirp.

**The URL is the check's credential**: it is never logged, never put in
an exception message we log (only ``type(exc).__name__`` is), and never
shown outside the settings dialog. Log lines name the check by its label.

What is sent, per check, per interval (healthchecks.io's URL convention):

* healthy                   → ``POST <url>``        with a status body
* a stream problem that has
  persisted ``fail_after``  → ``POST <url>/fail``   with the reasons
* Chirp not publishing      → **nothing** — the silence is the message
* clean exit                → ``POST <url>/log``    (only if the last
  ping got through, so a rig with no network pays no timeout on quit).
  The check still goes down afterwards: a stopped Chirp *is* a reason
  to look, and a planned stop wants the check paused on the service.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from chirp.heartbeat.health import (KIND_FAIL, KIND_OK, KIND_WITHHOLD,
                                    DEFAULT_STALE_SEC, Snapshot,
                                    FolderStats, MachineFacts,
                                    check_verdict, files_key)
from chirp.heartbeat.prefs import (HeartbeatCheck, HeartbeatSettings,
                                   normalize_url)

#: Seconds for each request (urllib applies it to connect and to each
#: socket read).
PING_TIMEOUT = 10.0
#: The farewell runs inside closeEvent, so it gets less.
FAREWELL_TIMEOUT = 4.0
#: Consecutive failed deliveries before saying so in chirp_errors.log.
#: One is a hiccup; three at one-minute spacing is a few minutes during
#: which nobody would be told if the rig died.
FAILURES_BEFORE_ALERT = 3
#: Delay before the first ping, so the UI tick has published a snapshot
#: (otherwise the first verdict is always "withhold").
FIRST_PING_DELAY_SEC = 5.0

SUFFIX_OK = ''
SUFFIX_FAIL = '/fail'
SUFFIX_LOG = '/log'


def _user_agent() -> str:
    try:
        from chirp import __version__
    except Exception:  # pragma: no cover
        __version__ = '?'
    # Generic on purpose: no hostname, no user.
    return f'Chirp/{__version__}'


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: urllib then raises HTTPError(30x), which
    :func:`post_text` turns into the status code."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def post_text(url: str, body: str, timeout: float = PING_TIMEOUT) -> int:
    """POST ``body`` as UTF-8 text; return the HTTP status code.

    Nothing else about the response is read — the response is closed
    without touching its body. Raises on network errors (the caller
    logs the exception type only).
    """
    req = urllib.request.Request(
        url, data=body.encode('utf-8'), method='POST',
        headers={'User-Agent': _user_agent(),
                 'Content-Type': 'text/plain; charset=utf-8'})
    try:
        resp = _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        try:
            exc.close()
        except Exception:
            pass
        return code
    try:
        return int(resp.status)
    finally:
        try:
            resp.close()
        except Exception:
            pass


def disk_free_gb(path: str) -> Optional[float]:
    """Free space on the drive holding ``path`` (walks up to the first
    existing ancestor — output folders are created lazily). None when
    it can't be measured."""
    try:
        p = os.path.abspath(path or '.')
        while not os.path.exists(p):
            parent = os.path.dirname(p)
            if parent == p:
                return None
            p = parent
        return shutil.disk_usage(p).free / 1e9
    except Exception:
        return None


def list_wavs(folder: str) -> Optional[list[tuple[str, float, int]]]:
    """``[(name, mtime, size), …]`` of the ``.wav`` files directly in
    ``folder``; ``[]`` when it doesn't exist yet (today's day-folder is
    created by the first recording); None when it can't be read.

    ``os.scandir`` on Windows returns mtime and size with the directory
    listing, so this is one directory read, no per-file stat — tens of
    thousands of files cost tens of ms, once per ping round, on this
    thread.
    """
    try:
        if not folder or not os.path.isdir(folder):
            return []
        out = []
        with os.scandir(folder) as it:
            for de in it:
                if de.name[-4:].lower() != '.wav':
                    continue
                try:
                    if de.is_file():
                        st = de.stat()
                        out.append((de.name, st.st_mtime, st.st_size))
                except OSError:
                    continue
        return out
    except Exception:
        return None


def count_stream_files(listing: Optional[list], prefix: str, suffix: str,
                       folder: str = '',
                       clipped: frozenset = frozenset()
                       ) -> Optional[FolderStats]:
    """One stream's :class:`FolderStats` from a :func:`list_wavs`
    listing, matched on its prefix/suffix (see
    ``writer.recording_name_pattern``). ``clipped`` holds normcased
    absolute paths of clipped files (``writer.clipped_paths``)."""
    if listing is None:
        return None
    from chirp.recording.writer import recording_name_pattern
    pat = recording_name_pattern(prefix, suffix)
    base = os.path.normcase(os.path.abspath(folder)) if folder else ''
    n = nbytes = n_clip = 0
    newest = oldest = None
    for name, mtime, size in listing:
        if not pat.fullmatch(name):
            continue
        n += 1
        nbytes += int(size)
        if newest is None or mtime > newest:
            newest = mtime
        if oldest is None or mtime < oldest:
            oldest = mtime
        if clipped and base and os.path.join(
                base, os.path.normcase(name)) in clipped:
            n_clip += 1
    return FolderStats(count=n, total_bytes=nbytes, newest_mtime=newest,
                       oldest_mtime=oldest, clipped=n_clip)


def _clipped_paths() -> frozenset:
    try:
        from chirp.recording.writer import clipped_paths
        return clipped_paths()
    except Exception:
        return frozenset()


#: Disk-fill rate: history kept, and the minimum span before a
#: "days to full" figure is given (shorter is noise — a single long
#: event, or the pagefile growing).
DISK_HISTORY_SEC = 24 * 3600.0
DISK_RATE_MIN_SPAN_SEC = 1800.0
#: Free space growing by more than this between rounds is a cleanup
#: (files moved off): the history restarts instead of averaging a
#: negative rate into the next day.
DISK_JUMP_RESET_GB = 1.0


class DiskTrend:
    """Days until a drive fills, from how fast its free space has been
    falling over (up to) the last 24 h. Measured on the drive, not from
    Chirp's own files, so the answer includes everything else writing
    there — which is what "when will it be full" has to mean."""

    def __init__(self):
        self._hist: dict[str, list[tuple[float, float]]] = {}

    def add(self, key: str, wall: float, free_gb: Optional[float]
            ) -> Optional[float]:
        if free_gb is None:
            return None
        h = self._hist.setdefault(key, [])
        if h and free_gb - h[-1][1] > DISK_JUMP_RESET_GB:
            h.clear()
        h.append((wall, free_gb))
        while len(h) > 2 and wall - h[0][0] > DISK_HISTORY_SEC:
            h.pop(0)
        t0, f0 = h[0]
        span = wall - t0
        if span < DISK_RATE_MIN_SPAN_SEC:
            return None
        rate = (f0 - free_gb) / span          # GB per second
        if rate <= 0:
            return None
        return free_gb / rate / 86400.0

    def forget_except(self, keys) -> None:
        for k in list(self._hist):
            if k not in keys:
                del self._hist[k]


def machine_facts() -> Optional[MachineFacts]:
    """Boot time and a pending Windows reboot (Windows only). Registry
    keys checked are the ones Windows Update and servicing set; the
    noisy ``PendingFileRenameOperations`` is deliberately not used."""
    if os.name != 'nt':
        return None
    boot = pending = None
    try:
        import ctypes
        f = ctypes.windll.kernel32.GetTickCount64
        f.restype = ctypes.c_uint64
        boot = time.time() - f() / 1000.0
    except Exception:
        pass
    try:
        import winreg
        for sub, why in (
                (r'SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate'
                 r'\Auto Update\RebootRequired', 'Windows Update'),
                (r'SOFTWARE\Microsoft\Windows\CurrentVersion'
                 r'\Component Based Servicing\RebootPending',
                 'servicing')):
            try:
                winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, sub))
                pending = why
                break
            except OSError:
                continue
    except Exception:
        pass
    return MachineFacts(boot_wall=boot, reboot_pending=pending)


def _default_log(category: str, stream: str, message: str) -> None:
    try:
        from chirp import error_log
        error_log.log(category, stream, message)
    except Exception:
        pass


@dataclass
class CheckStatus:
    """What happened to one check last time. Read by the UI."""

    kind: Optional[str] = None       # KIND_* of the last verdict
    delivered: Optional[bool] = None  # did the last send get a 2xx
    at_wall: Optional[float] = None
    detail: str = ''
    failures: int = 0                 # consecutive failed deliveries
    unreachable_said: bool = False
    write_err_seen: Optional[int] = None
    reasons: tuple = ()


class HeartbeatPinger:
    """Pings every active check on its own thread.

    ``snapshot_fn`` returns the latest :class:`Snapshot` (or None) and
    must not block — in Chirp it is ``HealthPublisher.snapshot``.
    """

    def __init__(self, settings: HeartbeatSettings,
                 snapshot_fn: Callable[[], Optional[Snapshot]], *,
                 post: Callable[[str, str, float], int] | None = None,
                 disk_fn: Callable[[str], Optional[float]] = disk_free_gb,
                 list_fn: Callable[[str], Optional[list]] = list_wavs,
                 clipped_fn: Callable[[], frozenset] = _clipped_paths,
                 machine_fn: Callable[[], Optional[MachineFacts]] = machine_facts,
                 log: Callable[[str, str, str], None] = _default_log,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time,
                 stale_sec: float = DEFAULT_STALE_SEC,
                 first_delay_sec: float = FIRST_PING_DELAY_SEC):
        self._settings = settings
        self._snapshot_fn = snapshot_fn
        # Resolved at call time (not bound here) so tests can patch the
        # module attribute.
        self._post = post
        self._disk_fn = disk_fn
        self._list_fn = list_fn
        self._clipped_fn = clipped_fn
        self._machine_fn = machine_fn
        self._disk_trend = DiskTrend()
        self._log = log
        self._clock = clock
        self._wall = wall
        self.stale_sec = float(stale_sec)
        self.first_delay_sec = float(first_delay_sec)
        self._lock = threading.Lock()
        self._states: dict[tuple, CheckStatus] = {}
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._wake = threading.Event()
        self._do_farewell = True
        self.stats = {'sent': 0, 'failed': 0, 'withheld': 0, 'fail_sent': 0}

    # ── configuration ─────────────────────────────────────────────────
    @property
    def settings(self) -> HeartbeatSettings:
        return self._settings

    def update_settings(self, settings: HeartbeatSettings) -> None:
        """Swap the check list (from the settings dialog). State is kept
        for checks whose (name, url) survived, and a ping goes out
        promptly so the dialog's result is visible at once."""
        keep = {c.key() for c in settings.checks}
        with self._lock:
            self._settings = settings
            for k in list(self._states):
                if k not in keep:
                    del self._states[k]
        self._wake.set()

    # ── lifecycle ─────────────────────────────────────────────────────
    def start(self) -> 'HeartbeatPinger':
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stopping.clear()
        self._wake.clear()
        self._thread = threading.Thread(target=self._run,
                                        name='chirp-heartbeat', daemon=True)
        self._thread.start()
        return self

    def stop(self, farewell: bool = True,
             timeout: Optional[float] = None) -> None:
        """Stop the thread (bounded wait; never raises). ``farewell``
        sends the clean-exit ``/log`` to every check whose last ping
        got through."""
        self._do_farewell = bool(farewell)
        t = self._thread
        if t is None:
            return
        self._stopping.set()
        self._wake.set()
        if timeout is None:
            n = len(self._settings.active_checks) if farewell else 0
            # One in-flight ping may have to time out first.
            timeout = min(PING_TIMEOUT + FAREWELL_TIMEOUT * n + 1.0, 30.0)
        if t is not threading.current_thread():
            t.join(timeout)
        self._thread = None

    def _run(self) -> None:
        delay = self.first_delay_sec
        while True:
            self._wake.wait(delay)
            self._wake.clear()
            if self._stopping.is_set():
                break
            try:
                self.tick()
            except Exception as exc:  # pragma: no cover - belt and braces
                self._log('heartbeat', '',
                          f'heartbeat tick failed: {type(exc).__name__}')
            delay = self._settings.interval_sec
        if self._do_farewell:
            self._farewell()

    # ── status for the UI ─────────────────────────────────────────────
    def status(self) -> dict[tuple, CheckStatus]:
        with self._lock:
            return {k: CheckStatus(**vars(v)) for k, v in self._states.items()}

    def summary(self) -> tuple[str, str]:
        """``(level, text)`` for the toolbar button. level ∈ off / wait /
        ok / problem / silent / unreachable (worst wins)."""
        active = self._settings.active_checks
        if not active:
            return 'off', 'no checks configured'
        st = self.status()
        rank = {'off': 0, 'ok': 1, 'wait': 2, 'problem': 3, 'silent': 4,
                'unreachable': 5}
        worst, lines = 'ok', []
        for c in active:
            s = st.get(c.key())
            if s is None or s.kind is None:
                lvl, txt = 'wait', 'no ping sent yet'
            elif s.failures >= FAILURES_BEFORE_ALERT:
                lvl, txt = 'unreachable', (f'cannot reach the check '
                                           f'({s.failures} failures: {s.detail})')
            elif s.kind == KIND_WITHHOLD:
                lvl, txt = 'silent', 'withholding pings — ' + s.detail
            elif s.kind == KIND_FAIL:
                lvl, txt = 'problem', 'reporting a problem — ' + '; '.join(s.reasons)
            else:
                lvl, txt = 'ok', 'OK'
            if s is not None and s.at_wall:
                txt += time.strftime(' (at %H:%M:%S)', time.localtime(s.at_wall))
            lines.append(f'{c.label}: {txt}')
            if rank[lvl] > rank[worst]:
                worst = lvl
        return worst, '\n'.join(lines)

    # ── one round (pinger thread; callable directly in tests) ─────────
    def tick(self) -> None:
        settings = self._settings
        active = settings.active_checks
        if not active:
            return
        try:
            snap = self._snapshot_fn()
        except Exception:
            snap = None
        now, wall = self._clock(), self._wall()

        # One disk measurement and one directory listing per distinct
        # folder per round, however many checks report the stream.
        disk: dict[str, Optional[float]] = {}
        days: dict[str, Optional[float]] = {}
        files: dict[tuple, Optional[FolderStats]] = {}
        machine = None
        if snap is not None and snap.at >= now - self.stale_sec:
            listings: dict[str, Optional[list]] = {}
            try:
                clipped = self._clipped_fn()
            except Exception:
                clipped = frozenset()
            for s in snap.streams:
                if not s.enabled:
                    continue
                if s.output_dir not in disk:
                    disk[s.output_dir] = self._disk_fn(s.output_dir)
                    days[s.output_dir] = self._disk_trend.add(
                        s.output_dir, wall, disk[s.output_dir])
                key = files_key(s)
                if key in files:
                    continue
                if s.rec_dir not in listings:
                    try:
                        listings[s.rec_dir] = self._list_fn(s.rec_dir)
                    except Exception:
                        listings[s.rec_dir] = None
                try:
                    files[key] = count_stream_files(
                        listings[s.rec_dir], s.file_prefix, s.file_suffix,
                        s.rec_dir, clipped)
                except Exception:
                    files[key] = None
            self._disk_trend.forget_except(disk)
            try:
                machine = self._machine_fn()
            except Exception:
                machine = None

        for check in active:
            if self._stopping.is_set():
                return
            self._tick_check(check, snap, now, wall, settings, disk, files,
                             days, machine)

    def _state(self, check: HeartbeatCheck) -> CheckStatus:
        with self._lock:
            return self._states.setdefault(check.key(), CheckStatus())

    def _tick_check(self, check, snap, now, wall, settings, disk,
                    files=None, days=None, machine=None) -> None:
        st = self._state(check)
        new_err = 0
        if snap is not None:
            if (st.write_err_seen is None
                    or snap.write_errors_total < st.write_err_seen):
                # First sight: don't replay failures from before this
                # check existed. Lower than seen: the user cleared the
                # badge (``reset_error_stats``) — rebase on the new count.
                st.write_err_seen = snap.write_errors_total
            new_err = max(0, snap.write_errors_total - st.write_err_seen)
        v = check_verdict(snap, check, now=now, wall_now=wall,
                          fail_after_sec=settings.fail_after_sec,
                          stale_sec=self.stale_sec, disk_free_gb=disk,
                          min_free_gb=settings.min_free_gb,
                          new_write_errors=new_err, folder_files=files,
                          disk_days_left=days, machine=machine)
        prev_kind = st.kind

        if v.kind == KIND_WITHHOLD:
            self.stats['withheld'] += 1
            why = '; '.join(v.reasons)
            with self._lock:
                st.kind, st.at_wall, st.detail, st.reasons = (
                    KIND_WITHHOLD, wall, why, v.reasons)
            if prev_kind != KIND_WITHHOLD:
                self._emit(check, f'withholding pings — {why}')
            return

        suffix = SUFFIX_FAIL if v.kind == KIND_FAIL else SUFFIX_OK
        ok = self._send(check, st, suffix, v.body, wall)
        with self._lock:
            st.kind, st.reasons = v.kind, v.reasons
        if v.kind == KIND_FAIL:
            self.stats['fail_sent'] += 1
        if ok and snap is not None:
            # Consumed only once someone was actually told.
            st.write_err_seen = snap.write_errors_total
        if v.kind == KIND_FAIL and prev_kind != KIND_FAIL:
            self._emit(check, 'reporting a problem: ' + '; '.join(v.reasons)
                       + ('' if ok else ' (NOT delivered)'))
        elif v.kind == KIND_OK and prev_kind in (KIND_FAIL, KIND_WITHHOLD):
            self._emit(check, 'healthy again — pinging OK')

    def _send(self, check: HeartbeatCheck, st: CheckStatus, suffix: str,
              body: str, wall: float, timeout: float = PING_TIMEOUT) -> bool:
        code: Optional[int] = None
        err = ''
        post = self._post or post_text
        try:
            code = post(normalize_url(check.url).rstrip('/') + suffix, body, timeout)
        except Exception as exc:
            # The type only: urllib puts the URL — the credential — in
            # some exception messages.
            err = type(exc).__name__
        ok = code is not None and 200 <= int(code) < 300
        if code is not None and not ok:
            err = f'HTTP {code}'
        with self._lock:
            st.delivered = ok
            st.at_wall = wall
            st.detail = err or ('ping' + suffix)
            st.failures = 0 if ok else st.failures + 1
            failures = st.failures
        self.stats['sent' if ok else 'failed'] += 1
        if ok:
            if st.unreachable_said:
                st.unreachable_said = False
                self._emit(check, 'check reachable again')
        elif failures >= FAILURES_BEFORE_ALERT and not st.unreachable_said:
            st.unreachable_said = True
            self._emit(check, f'cannot reach the check — {failures} pings in '
                              f'a row failed ({err}). Recording is unaffected, '
                              f'but until this works nobody will be told if '
                              f'this rig goes down.')
        return ok

    def _emit(self, check: HeartbeatCheck, message: str) -> None:
        try:
            print(f'[Chirp] heartbeat "{check.label}": {message}')
            self._log('heartbeat', check.label, message)
        except Exception:
            pass

    def _farewell(self) -> None:
        for check in self._settings.active_checks:
            st = self._states.get(check.key())
            if st is None or st.delivered is not True:
                continue
            try:
                (self._post or post_text)(
                    normalize_url(check.url).rstrip('/') + SUFFIX_LOG,
                    'Chirp was closed (clean exit). No further pings until '
                    'it is started again.', FAREWELL_TIMEOUT)
            except Exception:
                pass


def send_test_ping(url: str, timeout: float = PING_TIMEOUT) -> tuple[bool, str]:
    """One synchronous ``/log`` ping for the dialog's Test button.

    ``/log`` records an event on healthchecks.io WITHOUT changing the
    check's state — a test must not mark a check that is currently
    failing for a real reason as healthy. Returns ``(ok, detail)``.
    Never called from the pipeline; the dialog runs it on a worker.
    """
    from chirp.heartbeat.prefs import url_problem
    problem = url_problem(url)
    if problem:
        return False, problem
    try:
        code = post_text(normalize_url(url).rstrip('/') + SUFFIX_LOG,
                         f'Chirp test ping from the Heartbeat settings '
                         f'dialog ({_user_agent()}). This tests the URL, '
                         f'not the recording.', timeout)
    except Exception as exc:
        return False, type(exc).__name__
    if 200 <= code < 300:
        # hc-ping.com answers 200 even for a UUID it doesn't know (it
        # won't confirm which checks exist), so a 2xx proves the network
        # path and TLS, not the URL. Say so rather than claim success.
        return True, (f'HTTP {code} — sent. Confirm a "Chirp test ping" '
                      f'event appears in this check\'s log on the service')
    if code == 404:
        return False, 'HTTP 404 — no such check (wrong URL / ping key?)'
    return False, f'HTTP {code}'
