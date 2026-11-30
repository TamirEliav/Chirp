"""Startup auto-start: a rig that Windows rebooted resumes on its own.

The setting is per MACHINE (QSettings, next to the startup-config
preference), never in the config JSON — config files are copied between
rigs. ``tests/conftest.py`` points QSettings at a throwaway INI file for
every test, so nothing here touches the real registry.

Covered:
  * the preference persists, defaults to off, and reads anything unknown
    as off;
  * ``_apply_startup_config`` arms the deferred start only after a
    SUCCESSFUL load — never on the empty-config fallback (startup mode
    empty, file missing, or load failure) and never when the setting is
    off;
  * the start runs the Start All Acq / Start All Rec handlers, so
    disabled streams are skipped, and it logs what started and what
    failed;
  * a stream whose saved input device was missing at load (and so fell
    back to the default input) is held, not started;
  * a person pressing Stop All, loading another config, or closing the
    window during the grace period cancels the pending start;
  * the Startup Configuration dialog edits and persists the setting.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (QApplication, QComboBox, QDialog, QGroupBox,
                             QMainWindow, QRadioButton)

import chirp.ui.window as window_mod
from chirp.config import startup
from chirp.ui.window import ChirpWindow


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def logged(monkeypatch):
    """Capture ``chirp_errors.log`` lines as (category, stream, message)."""
    lines: list[tuple[str, str, str]] = []
    monkeypatch.setattr(window_mod, '_err_log',
                        lambda cat, stream, msg, *a, **k:
                        lines.append((cat, stream, msg)))
    return lines


class FakeEntity:
    """Just the surface the bulk start/stop handlers touch."""

    def __init__(self, name, *, enabled=True, opens=True,
                 unresolved_device=''):
        self.name = name
        self.stream_enabled = enabled
        self.unresolved_device_name = unresolved_device
        self.acq_running = False
        self.rec_enabled = False
        self.last_ingest_error = None
        self._opens = opens
        self.display_resets = 0

    def reset_display(self):
        self.display_resets += 1

    def start_acq(self):
        if self.acq_running:
            return
        if self._opens:
            self.acq_running = True
        else:
            self.last_ingest_error = ('could not start acquisition — '
                                      'device unavailable')

    def stop_acq(self):
        self.acq_running = False

    def start_rec(self):
        if not self.acq_running:
            self.start_acq()
        self.rec_enabled = True

    def stop_rec(self):
        self.rec_enabled = False


def _win(entities=()):
    win = ChirpWindow.__new__(ChirpWindow)
    # ChirpWindow.__init__ would build the whole app and open audio
    # devices; the timer and dialogs only need the QMainWindow base.
    QMainWindow.__init__(win)
    win._entities = list(entities)
    win._refresh_transport_ui = MagicMock()
    return win


def _pinned_config(tmp_path):
    cfg = tmp_path / 'rig.json'
    cfg.write_text('{}', encoding='utf-8')
    startup.set_startup_mode(startup.MODE_FILE)
    startup.set_startup_file(str(cfg))
    return str(cfg)


def _armed(win) -> bool:
    t = getattr(win, '_auto_start_timer', None)
    return t is not None and t.isActive()


# ── The preference ────────────────────────────────────────────────────

def test_auto_start_defaults_to_off():
    assert startup.get_auto_start() == startup.AUTO_START_OFF


@pytest.mark.parametrize('mode', [startup.AUTO_START_OFF,
                                  startup.AUTO_START_ACQ,
                                  startup.AUTO_START_REC])
def test_auto_start_round_trips(mode):
    startup.set_auto_start(mode)
    assert startup.get_auto_start() == mode


def test_unknown_values_read_as_off():
    startup.set_auto_start(startup.AUTO_START_REC)
    startup.set_auto_start('always')            # invalid write → off
    assert startup.get_auto_start() == startup.AUTO_START_OFF
    startup._set(startup._KEY_AUTO, 'record-everything')  # foreign value
    assert startup.get_auto_start() == startup.AUTO_START_OFF


def test_auto_start_is_independent_of_startup_mode():
    startup.set_auto_start(startup.AUTO_START_ACQ)
    startup.set_startup_mode(startup.MODE_LAST)
    assert startup.get_auto_start() == startup.AUTO_START_ACQ
    assert startup.get_startup_mode() == startup.MODE_LAST


def test_auto_start_is_not_in_the_config_file():
    """Config files travel between rigs; the setting must not."""
    import inspect

    from chirp.config import schema
    assert 'auto_start' not in inspect.getsource(schema)


# ── Arming: only after a successful load ─────────────────────────────

def test_armed_after_successful_load(qapp, tmp_path, logged):
    cfg = _pinned_config(tmp_path)
    startup.set_auto_start(startup.AUTO_START_ACQ)
    win = _win()
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()

    win._apply_startup_config()

    win._load_settings_from_path.assert_called_once_with(cfg, silent=True)
    win._add_recording.assert_not_called()
    assert _armed(win)
    assert win._auto_start_timer.interval() == int(
        startup.AUTO_START_DELAY_SEC * 1000)
    assert any(c == 'auto_start' and 'scheduled' in m for c, _, m in logged)
    win._cancel_auto_start(None)


def test_not_armed_when_setting_is_off(qapp, tmp_path, logged):
    _pinned_config(tmp_path)
    win = _win()
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()

    win._apply_startup_config()

    assert not _armed(win)
    assert logged == []


def test_not_armed_when_load_fails(qapp, tmp_path, logged):
    _pinned_config(tmp_path)
    startup.set_auto_start(startup.AUTO_START_REC)
    win = _win()
    win._load_settings_from_path = MagicMock(return_value=False)
    win._add_recording = MagicMock()

    win._apply_startup_config()

    win._add_recording.assert_called_once()   # empty-config fallback
    assert not _armed(win)
    assert any(c == 'auto_start' and 'skipped' in m for c, _, m in logged)


def test_not_armed_when_startup_file_is_missing(qapp, tmp_path, logged):
    startup.set_startup_mode(startup.MODE_FILE)
    startup.set_startup_file(str(tmp_path / 'gone.json'))
    startup.set_auto_start(startup.AUTO_START_ACQ)
    win = _win()
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()

    win._apply_startup_config()

    win._load_settings_from_path.assert_not_called()
    win._add_recording.assert_called_once()
    assert not _armed(win)


def test_not_armed_for_empty_startup_mode(qapp, logged):
    startup.set_startup_mode(startup.MODE_EMPTY)
    startup.set_auto_start(startup.AUTO_START_REC)
    win = _win()
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()

    win._apply_startup_config()

    win._load_settings_from_path.assert_not_called()
    win._add_recording.assert_called_once()
    assert not _armed(win)


# ── What the start does ──────────────────────────────────────────────

def test_acquisition_mode_starts_enabled_streams_only(qapp, logged):
    a, b = FakeEntity('A'), FakeEntity('B')
    off = FakeEntity('Off', enabled=False)
    win = _win([a, b, off])

    win._run_auto_start(startup.AUTO_START_ACQ, 'rig.json')

    assert a.acq_running and b.acq_running
    assert not off.acq_running
    assert not (a.rec_enabled or b.rec_enabled)
    # Same path as the button: displays reset before the start.
    assert a.display_resets == 1 and off.display_resets == 0
    summary = [m for c, s, m in logged if c == 'auto_start' and s == '']
    assert summary and 'started 2/2' in summary[-1]
    assert '[A, B]' in summary[-1]


def test_recording_mode_also_starts_recording(qapp, logged):
    a = FakeEntity('A')
    off = FakeEntity('Off', enabled=False)
    win = _win([a, off])

    win._run_auto_start(startup.AUTO_START_REC, 'rig.json')

    assert a.acq_running and a.rec_enabled
    assert not off.acq_running and not off.rec_enabled
    assert 'acquisition + recording' in logged[-1][2]


def test_failed_start_is_logged_per_stream(qapp, logged):
    good, bad = FakeEntity('Good'), FakeEntity('Bad', opens=False)
    win = _win([good, bad])

    win._run_auto_start(startup.AUTO_START_ACQ, 'rig.json')

    assert good.acq_running and not bad.acq_running
    per_stream = [(s, m) for c, s, m in logged if c == 'auto_start' and s]
    assert ('Bad', 'failed to start — could not start acquisition — '
                   'device unavailable') in per_stream
    assert '1 failed to start' in logged[-1][2]


def test_stream_with_missing_device_is_held(qapp, logged):
    """It fell back to the default input at load; starting it unattended
    would record the wrong microphone all night."""
    ok = FakeEntity('OK')
    lost = FakeEntity('Lost', unresolved_device='Scarlett 18i20 In 3-4')
    win = _win([ok, lost])

    win._run_auto_start(startup.AUTO_START_REC, 'rig.json')

    assert ok.acq_running and ok.rec_enabled
    assert not lost.acq_running and not lost.rec_enabled
    assert lost.stream_enabled is True      # its switch is left as it was
    held = [m for c, s, m in logged if c == 'auto_start' and s == 'Lost']
    assert held and 'Scarlett 18i20 In 3-4' in held[0]
    assert '1 held' in logged[-1][2]


def test_load_warnings_reach_the_log(qapp, logged):
    win = _win([FakeEntity('A')])
    win._last_load_warnings = ["Device 'X' not found — using default"]

    win._run_auto_start(startup.AUTO_START_ACQ, 'rig.json')

    assert "Device 'X' not found" in logged[-1][2]


def test_exception_is_logged_not_raised(qapp, logged):
    win = _win([FakeEntity('A')])
    win._on_start_all_acq = MagicMock(side_effect=RuntimeError('boom'))

    win._run_auto_start(startup.AUTO_START_ACQ, 'rig.json')   # no raise

    assert 'RuntimeError: boom' in logged[-1][2]


def test_timer_fires_the_start(qapp, tmp_path, logged, monkeypatch):
    monkeypatch.setattr(startup, 'AUTO_START_DELAY_SEC', 0.05)
    _pinned_config(tmp_path)
    startup.set_auto_start(startup.AUTO_START_ACQ)
    a = FakeEntity('A')
    win = _win([a])
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()

    win._apply_startup_config()
    assert not a.acq_running          # deferred, not immediate
    QTest.qWait(300)

    assert a.acq_running
    assert not _armed(win)


# ── Cancelling during the grace period ───────────────────────────────

def _armed_window(tmp_path, monkeypatch, entities):
    monkeypatch.setattr(startup, 'AUTO_START_DELAY_SEC', 0.1)
    _pinned_config(tmp_path)
    startup.set_auto_start(startup.AUTO_START_REC)
    win = _win(entities)
    win._load_settings_from_path = MagicMock(return_value=True)
    win._add_recording = MagicMock()
    win._apply_startup_config()
    assert _armed(win)
    return win


@pytest.mark.parametrize('handler', ['_on_stop_all_acq', '_on_stop_all_rec'])
def test_stop_all_cancels_pending_start(qapp, tmp_path, monkeypatch, logged,
                                        handler):
    a = FakeEntity('A')
    win = _armed_window(tmp_path, monkeypatch, [a])

    getattr(win, handler)()
    QTest.qWait(300)

    assert not a.acq_running
    assert any(c == 'auto_start' and 'cancelled' in m for c, _, m in logged)


def test_manual_load_cancels_pending_start(qapp, tmp_path, monkeypatch, logged):
    a = FakeEntity('A')
    win = _armed_window(tmp_path, monkeypatch, [a])
    other = tmp_path / 'other.json'
    other.write_text('{}', encoding='utf-8')

    with patch.object(window_mod.QFileDialog, 'getOpenFileName',
                      return_value=(str(other), '')):
        win._load_settings()
    QTest.qWait(300)

    assert not a.acq_running
    assert any('another configuration' in m for _, _, m in logged)


def test_cancel_without_pending_start_is_silent(qapp, logged):
    win = _win([FakeEntity('A')])
    win._on_stop_all_acq()
    assert logged == []


# ── Device that did not resolve at load ──────────────────────────────

def test_from_dict_flags_a_missing_device(monkeypatch):
    import chirp.recording.entity as ent
    monkeypatch.setattr(ent, 'find_device_by_name',
                        lambda name, hostapi: (None, f"'{name}' not found"))
    e, _ = ent.RecordingEntity.from_dict(
        {'name': 'lost', 'device_name': 'Gone Mic'})
    try:
        assert e.unresolved_device_name == 'Gone Mic'
        # Choosing a device explicitly clears it.
        e.change_device(None, 1)
        assert e.unresolved_device_name == ''
    finally:
        e.close()


def test_from_dict_does_not_flag_default_or_found_devices(monkeypatch):
    import chirp.recording.entity as ent
    # No device saved = the default input on purpose.
    e, _ = ent.RecordingEntity.from_dict({'name': 'default'})
    try:
        assert e.unresolved_device_name == ''
    finally:
        e.close()


# ── The dialog ───────────────────────────────────────────────────────

def _run_prefs(win, accept, tweak=None):
    captured = {}

    def _fake_exec(self):
        captured['dlg'] = self
        if tweak is not None:
            tweak(self)
        return QDialog.Accepted if accept else QDialog.Rejected

    with patch.object(QDialog, 'exec_', _fake_exec):
        win._open_startup_prefs()
    return captured['dlg']


def _auto_box(dlg):
    return next(b for b in dlg.findChildren(QGroupBox)
                if b.title() == 'AUTO-START ON LAUNCH')


def _radio(dlg, prefix):
    return next(r for r in dlg.findChildren(QRadioButton)
                if r.text().startswith(prefix))


def test_dialog_persists_choice(qapp):
    win = _win()

    def tweak(dlg):
        _radio(dlg, 'Last used').setChecked(True)
        combo = _auto_box(dlg).findChild(QComboBox)
        combo.setCurrentIndex(combo.findData(startup.AUTO_START_REC))

    _run_prefs(win, accept=True, tweak=tweak)

    assert startup.get_auto_start() == startup.AUTO_START_REC
    assert startup.get_startup_mode() == startup.MODE_LAST


def test_dialog_cancel_changes_nothing(qapp):
    win = _win()

    def tweak(dlg):
        combo = _auto_box(dlg).findChild(QComboBox)
        combo.setCurrentIndex(combo.findData(startup.AUTO_START_ACQ))

    _run_prefs(win, accept=False, tweak=tweak)

    assert startup.get_auto_start() == startup.AUTO_START_OFF


def test_dialog_shows_current_value(qapp):
    startup.set_startup_mode(startup.MODE_LAST)
    startup.set_auto_start(startup.AUTO_START_ACQ)
    seen = {}

    def tweak(dlg):
        seen['value'] = _auto_box(dlg).findChild(QComboBox).currentData()

    _run_prefs(_win(), accept=False, tweak=tweak)
    assert seen['value'] == startup.AUTO_START_ACQ


def test_dialog_greys_out_auto_start_for_empty_startup(qapp):
    startup.set_startup_mode(startup.MODE_EMPTY)
    seen = {}

    def tweak(dlg):
        seen['empty'] = _auto_box(dlg).isEnabled()
        _radio(dlg, 'A specific').setChecked(True)
        seen['file'] = _auto_box(dlg).isEnabled()

    _run_prefs(_win(), accept=False, tweak=tweak)

    assert seen == {'empty': False, 'file': True}
