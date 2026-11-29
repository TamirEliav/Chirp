"""GUI-stall watchdog (chirp/ui/gui_watchdog.py).

Driven with a fake clock and direct ``check()`` calls so the tests are
deterministic; one test runs the real thread briefly.
"""

from __future__ import annotations

import threading
import time

from chirp.ui.gui_watchdog import GuiStallWatchdog


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _make(threshold=5.0):
    clock = _Clock()
    logged = []
    wd = GuiStallWatchdog(threshold_sec=threshold, clock=clock,
                          log=lambda c, s, m: logged.append((c, m)))
    return wd, clock, logged


def test_healthy_gui_logs_nothing():
    wd, clock, logged = _make()
    for _ in range(20):
        clock.t += 1.0
        wd.heartbeat()
        wd.check()
    assert logged == []
    assert not wd.in_stall


def test_stall_logged_once_with_stack_then_recovery_with_duration():
    wd, clock, logged = _make(threshold=5.0)
    wd.heartbeat()
    clock.t += 4.9
    wd.check()
    assert logged == []                       # under threshold
    clock.t += 0.2
    wd.check()
    assert len(logged) == 1
    cat, msg = logged[0]
    assert cat == 'gui_stall'
    assert 'unresponsive' in msg and 'stack' in msg
    # This test's own frame is on the "GUI" thread's stack (the watchdog
    # was built on this thread).
    assert 'test_stall_logged_once' in msg
    # Still stalled: no repeat.
    clock.t += 30.0
    wd.check()
    assert len(logged) == 1
    # GUI comes back.
    wd.heartbeat()
    clock.t += 0.5
    wd.check()
    assert len(logged) == 2
    assert 'responsive again' in logged[1][1]
    assert '35.1 s' in logged[1][1]
    assert not wd.in_stall
    assert wd.stall_count == 1


def test_second_stall_is_logged_again():
    wd, clock, logged = _make(threshold=2.0)
    for _ in range(2):
        wd.heartbeat()
        clock.t += 3.0
        wd.check()
        wd.heartbeat()
        wd.check()
    assert [m for _, m in logged if 'unresponsive' in m].__len__() == 2
    assert wd.stall_count == 2


def test_real_thread_detects_and_stops():
    logged = []
    ev = threading.Event()

    def _log(c, s, m):
        logged.append(m)
        ev.set()

    wd = GuiStallWatchdog(threshold_sec=0.15, poll_sec=0.03, log=_log)
    wd.start()
    try:
        assert ev.wait(2.0), 'watchdog never reported the stall'
    finally:
        wd.stop()
    assert wd._thread is None
    assert any('unresponsive' in m for m in logged)
