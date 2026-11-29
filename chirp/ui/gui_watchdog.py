"""GUI-thread stall watchdog.

The remote-access freeze reports ("Chirp freezes under AnyDesk") never
came with evidence of *where* the GUI thread was stuck, so each fix had
to be inferred. This watchdog turns the next freeze — whatever its cause
— into a log line:

* The GUI thread calls :meth:`GuiStallWatchdog.heartbeat` from a QTimer
  of its own (never the plot timer, which a config load legitimately
  stops).
* A daemon thread checks the heartbeat's age once per ``poll_sec``. When
  it exceeds ``threshold_sec`` it logs ``gui_stall`` once, with the GUI
  thread's current Python stack; when heartbeats resume it logs how long
  the stall lasted.

Reading the stack: if the top frame is ``app.exec_()`` (or another Qt
call), the GUI thread is blocked inside Qt / a driver — rendering, a
window-system call — not in Chirp's Python code. Acquisition, triggering
and WAV writing run on their own threads and normally keep going through
a GUI stall; the log line says so, because a frozen window is easily
mistaken for a dead recorder and force-killed (which does lose data).

Nothing here touches Qt from the watchdog thread; it only reads a float
and ``sys._current_frames()``.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Callable

#: A GUI thread silent this long is reported. Long enough that a config
#: load or a device open (both legitimately block the GUI for a moment)
#: rarely trips it; short enough that a real freeze is logged while the
#: user is still looking at it.
DEFAULT_THRESHOLD_SEC = 8.0


def _default_log(category: str, stream: str, message: str) -> None:
    try:
        from chirp import error_log
        error_log.log(category, stream, message)
    except Exception:
        pass


class GuiStallWatchdog:
    def __init__(self, *, threshold_sec: float = DEFAULT_THRESHOLD_SEC,
                 poll_sec: float = 1.0,
                 log: Callable[[str, str, str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 gui_thread_id: int | None = None):
        self.threshold_sec = float(threshold_sec)
        self.poll_sec = float(poll_sec)
        self._log = log or _default_log
        self._clock = clock
        self._gui_tid = (gui_thread_id if gui_thread_id is not None
                         else threading.get_ident())
        self._last_beat = clock()
        self._in_stall = False
        self._stall_from = 0.0
        self.stall_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ── GUI-thread side ───────────────────────────────────────────────
    def heartbeat(self) -> None:
        self._last_beat = self._clock()

    # ── lifecycle ─────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self.heartbeat()
        t = threading.Thread(target=self._loop, name='chirp-gui-watchdog',
                             daemon=True)
        self._thread = t
        t.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_sec):
            try:
                self.check()
            except Exception:
                pass

    # ── detection (watchdog thread; callable directly in tests) ──────
    def check(self, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        last = self._last_beat
        age = now - last
        if not self._in_stall:
            if age >= self.threshold_sec:
                self._in_stall = True
                self._stall_from = last
                self.stall_count += 1
                msg = (f'GUI thread unresponsive for {age:.1f} s (window '
                       f'frozen; acquisition / recording run on background '
                       f'threads and should continue — do not force-kill). '
                       f'GUI-thread stack: {self._gui_stack()}')
                print(f'[Chirp] {msg}')
                self._log('gui_stall', '', msg)
        elif age < self.threshold_sec:
            # Heartbeats are back: ``last`` is the first one after the
            # stall, so the stall spanned stall_from → last.
            self._in_stall = False
            msg = (f'GUI thread responsive again after a '
                   f'{last - self._stall_from:.1f} s stall')
            print(f'[Chirp] {msg}')
            self._log('gui_stall', '', msg)

    @property
    def in_stall(self) -> bool:
        return self._in_stall

    def _gui_stack(self) -> str:
        try:
            frame = sys._current_frames().get(self._gui_tid)
            if frame is None:
                return '<unavailable>'
            lines = traceback.format_stack(frame, limit=12)
            return ' <- '.join(
                ' '.join(part.strip() for part in ln.strip().splitlines())
                for ln in reversed(lines))
        except Exception as exc:
            return f'<unavailable: {exc}>'
